// src/runtime/08_linear_bf16.cuh — Blackwell BF16 tensor-core dense linear kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/08_linear_bf16.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// 4b. Native Blackwell BF16 Tensor-Core Dense Linear (`mma.m16n8k16`)
//     Used by LM Head [32320, 5120], Router [384, 5120], mHC [24, 20480],
//     Compressor [512, 5120], Indexer weights_proj [32, 5120]!
//     EPILOGUE: 0 = *scale_out, 1 = *row_scale[m] (mHC), 2 = sqrt(softplus(x)) (Router),
//           3 = BF16 round then FP32 * 1/64 (index weights)
// ============================================================================
template <int EPILOGUE>
__device__ __forceinline__ float dev_apply_dense_epilogue(
    float v, float scale_out, const float* row_scale, int gm
) {
    if constexpr (EPILOGUE == 0) {
        return v * scale_out;
    } else if constexpr (EPILOGUE == 1) {
        return v * row_scale[gm];
    } else if constexpr (EPILOGUE == 3) {
        // Match lctx_scale_index_weights_kernel including the BF16 boundary.
        return __bfloat162float(__float2bfloat16_rn(v)) * (1.0f / 64.0f);
    } else {
        // Exact PyTorch FP32 sqrt(softplus(v)) — 64x faster than 1/64-rate GB10 FP64 log1p/exp/sqrt!
        const float sp = (v > 20.0f) ? v : log1pf(expf(v));
        return sqrtf(sp);
    }
}

// Small-M (M <= 16) BF16 TC MMA: M_TILE=16, K_STEP=32, N_TILE=8 (32 thr) or N_TILE=64 (256 thr)
template <bool OUT_BF16, int EPILOGUE, int N_TILE, int THREADS>
__global__ __launch_bounds__(THREADS, 4) void rt_linear_bf16_mma_smallm_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    void* __restrict__ Y,                // [M, N]
    int M, int N, int K,
    float scale_out,
    const float* __restrict__ row_scale
) {
    constexpr int M_TILE = 16;
    constexpr int SM_STRIDE = 40; // 32 + 8 BF16 pad = 80B (16B aligned, 0 bank conflicts!)

    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = warp_id * 8; // 1 warp = 1 N8 tile (N_TILE = (THREADS/32)*8!)

    __shared__ __align__(16) __nv_bfloat16 smA[2][M_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB[2][N_TILE][SM_STRIDE];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    auto issue_k32 = [&](int k0, int buf) {
        #pragma unroll
        for (int u = static_cast<int>(threadIdx.x); u < M_TILE * 4; u += THREADS) {
            const int r = u >> 2;
            const int c8 = u & 3;
            const int gm = m_cta + r;
            if (gm < M) {
                dev_cp_async_16b(&smA[buf][r][c8 * 8], X + static_cast<size_t>(gm) * K + k0 + c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&smA[buf][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int u = static_cast<int>(threadIdx.x); u < N_TILE * 4; u += THREADS) {
            const int r = u >> 2;
            const int c8 = u & 3;
            const int gn = n_cta + r;
            if (gn < N) {
                dev_cp_async_16b(&smB[buf][r][c8 * 8], W + static_cast<size_t>(gn) * K + k0 + c8 * 8);
            } else {
                *reinterpret_cast<uint4*>(&smB[buf][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dev_cp_async_commit();
    };

    const int n_steps = K >> 5;
    int cur = 0;
    if (n_steps > 0) {
        issue_k32(0, cur);
        dev_cp_async_wait0();
        if constexpr (THREADS > 32) __syncthreads(); else __syncwarp();
    }
    for (int step = 0; step < n_steps; ++step) {
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) issue_k32((step + 1) * 32, nxt);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smA[cur][g    ][ko + t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smA[cur][g + 8][ko + t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smA[cur][g    ][ko + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smA[cur][g + 8][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][wn + g][ko + t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][wn + g][ko + 8 + t * 2]);
            dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        if (step + 1 < n_steps) {
            dev_cp_async_wait0();
            if constexpr (THREADS > 32) __syncthreads(); else __syncwarp();
        }
        cur = nxt;
    }

    const int gr0 = m_cta + g;
    const int gr1 = gr0 + 8;
    const int c0 = n_cta + wn + t * 2;
    if (gr0 < M) {
        if (c0 < N) {
            float v0 = dev_apply_dense_epilogue<EPILOGUE>(d0, scale_out, row_scale, gr0);
            if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr0) * N + c0] = __float2bfloat16(v0);
            else                    static_cast<float*>(Y)[static_cast<size_t>(gr0) * N + c0] = v0;
        }
        if (c0 + 1 < N) {
            float v1 = dev_apply_dense_epilogue<EPILOGUE>(d1, scale_out, row_scale, gr0);
            if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr0) * N + c0 + 1] = __float2bfloat16(v1);
            else                    static_cast<float*>(Y)[static_cast<size_t>(gr0) * N + c0 + 1] = v1;
        }
    }
    if (gr1 < M) {
        if (c0 < N) {
            float v2 = dev_apply_dense_epilogue<EPILOGUE>(d2, scale_out, row_scale, gr1);
            if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr1) * N + c0] = __float2bfloat16(v2);
            else                    static_cast<float*>(Y)[static_cast<size_t>(gr1) * N + c0] = v2;
        }
        if (c0 + 1 < N) {
            float v3 = dev_apply_dense_epilogue<EPILOGUE>(d3, scale_out, row_scale, gr1);
            if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr1) * N + c0 + 1] = __float2bfloat16(v3);
            else                    static_cast<float*>(Y)[static_cast<size_t>(gr1) * N + c0 + 1] = v3;
        }
    }
}

// Pass 7A: 2-Stage cp.async.cg.L2::cache_hint Multi-Warp Blackwell BF16 Decode MMA (`mma.m16n8k16`)
// Every warp owns EXACTLY 16 M-rows x 8 N-cols; all M_WARPS warps share double-buffered smB loaded via
// contiguous 128B/256B/512B L2::evict_first async bursts (4 KB in flight per SM even at M_WARPS=1!).
// 0-ULP BIT-EXACT to rt_linear_bf16_mma_smallm_kernel / rt_linear_bf16_mma_large_kernel!
// Pass 13A: 4-warp cooperative cp.async loader for M_WARPS=1,2 (3x faster @ M<=32, 0-ULP exact to M=1..384!)
template <bool OUT_BF16, int EPILOGUE, int M_WARPS>
__global__ __launch_bounds__((M_WARPS < 4 ? 128 : M_WARPS * 32), (M_WARPS <= 2 ? 4 : 2))
void rt_linear_bf16_tc_decode_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    void* __restrict__ Y,                // [M, N]
    int M, int N, int K,
    float scale_out,
    const float* __restrict__ row_scale
) {
    constexpr int LOAD_WARPS = (M_WARPS < 4) ? 4 : M_WARPS;
    constexpr int M_TILE     = M_WARPS * 16;
    constexpr int N_TILE     = 8;
    constexpr int K16_STEP   = (M_WARPS == 1) ? 16 : ((M_WARPS <= 4) ? 8 : 4);
    constexpr int K_U4       = K16_STEP * 2; // 32 (512B), 16 (256B), or 8 (128B)
    constexpr int K_U4_SH    = (K16_STEP == 16) ? 5 : ((K16_STEP == 8) ? 4 : 3);
    constexpr int THREADS    = LOAD_WARPS * 32;

    const int m_cta   = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta   = static_cast<int>(blockIdx.x) * N_TILE;
    const int m_valid = min(M_TILE, max(0, M - m_cta));
    if (m_valid <= 0 || n_cta >= N) return;

    const int tid   = static_cast<int>(threadIdx.x);
    const int mw    = tid >> 5;  // 0 .. M_WARPS - 1
    const int lane  = tid & 31;  // 0 .. 31
    const int g     = lane >> 2; // 0 .. 7
    const int t     = lane & 3;  // 0 .. 3

    const int k16_total = K >> 4;
    const uint64_t ef   = dev_evict_first_pol();
    const uint64_t el   = dev_evict_last_pol();

    __shared__ __align__(16) uint4 smA[2][M_TILE][K_U4];
    __shared__ __align__(16) uint4 smB[2][8][K_U4];

    if (m_valid < M_TILE) {
        const int pad_u4 = (M_TILE - m_valid) * K_U4;
        for (int u = tid; u < pad_u4; u += THREADS) {
            const int r = m_valid + (u >> K_U4_SH);
            const int c = u & (K_U4 - 1);
            smA[0][r][c] = make_uint4(0u, 0u, 0u, 0u);
            smA[1][r][c] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    auto issue_stage = [&](int k16_0, int buf) {
        const int rem    = min(K16_STEP, k16_total - k16_0);
        const int rem_u4 = rem * 2;
        if (rem == K16_STEP) {
            const int tot_a = m_valid * K_U4;
            for (int u = tid; u < tot_a; u += THREADS) {
                const int r   = u >> K_U4_SH;
                const int c16 = u & (K_U4 - 1);
                dev_cp_async_16b_pol(
                    &smA[buf][r][c16 ^ (r & 7)],
                    X + static_cast<size_t>(m_cta + r) * K + k16_0 * 16 + c16 * 8,
                    el);
            }
            const int tot_b = 8 * K_U4;
            for (int u = tid; u < tot_b; u += THREADS) {
                const int r   = u >> K_U4_SH;
                const int c16 = u & (K_U4 - 1);
                const int gn  = n_cta + r;
                if (gn < N) {
                    dev_cp_async_16b_pol(
                        &smB[buf][r][c16 ^ (r & 7)],
                        W + static_cast<size_t>(gn) * K + k16_0 * 16 + c16 * 8,
                        ef);
                } else {
                    smB[buf][r][c16 ^ (r & 7)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const int tot_a = m_valid * rem_u4;
            for (int u = tid; u < tot_a; u += THREADS) {
                const int r   = u / rem_u4;
                const int c16 = u - r * rem_u4;
                dev_cp_async_16b_pol(
                    &smA[buf][r][c16 ^ (r & 7)],
                    X + static_cast<size_t>(m_cta + r) * K + k16_0 * 16 + c16 * 8,
                    el);
            }
            const int tot_b = 8 * rem_u4;
            for (int u = tid; u < tot_b; u += THREADS) {
                const int r   = u / rem_u4;
                const int c16 = u - r * rem_u4;
                const int gn  = n_cta + r;
                if (gn < N) {
                    dev_cp_async_16b_pol(
                        &smB[buf][r][c16 ^ (r & 7)],
                        W + static_cast<size_t>(gn) * K + k16_0 * 16 + c16 * 8,
                        ef);
                } else {
                    smB[buf][r][c16 ^ (r & 7)] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        dev_cp_async_commit();
    };

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r0 = mw * 16 + g;
    const int r1 = r0 + 8;

    const int n_steps = (k16_total + K16_STEP - 1) / K16_STEP;
    if (n_steps > 0) issue_stage(0, 0);

    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int k16_0 = step * K16_STEP;
        const int rem   = min(K16_STEP, k16_total - k16_0);

        if (step + 1 < n_steps) {
            issue_stage((step + 1) * K16_STEP, nxt);
            dev_cp_async_wait_n<1>();
        } else {
            dev_cp_async_wait0();
        }
        __syncthreads();

        if (mw < M_WARPS) {
            if (rem == K16_STEP) {
                #pragma unroll 2
                for (int ks = 0; ks < K16_STEP; ++ks) {
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(ks * 2 + 0) ^ (g & 7)])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(ks * 2 + 1) ^ (g & 7)])[t];
                    const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 0) ^ (r0 & 7)])[t];
                    const uint32_t a1 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 0) ^ (r1 & 7)])[t];
                    const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)])[t];
                    const uint32_t a3 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)])[t];
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            } else {
                for (int ks = 0; ks < rem; ++ks) {
                    const uint32_t b0 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(ks * 2 + 0) ^ (g & 7)])[t];
                    const uint32_t b1 = reinterpret_cast<const uint32_t*>(&smB[cur][g][(ks * 2 + 1) ^ (g & 7)])[t];
                    const uint32_t a0 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 0) ^ (r0 & 7)])[t];
                    const uint32_t a1 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 0) ^ (r1 & 7)])[t];
                    const uint32_t a2 = reinterpret_cast<const uint32_t*>(&smA[cur][r0][(ks * 2 + 1) ^ (r0 & 7)])[t];
                    const uint32_t a3 = reinterpret_cast<const uint32_t*>(&smA[cur][r1][(ks * 2 + 1) ^ (r1 & 7)])[t];
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
        }
        if (step + 1 < n_steps) __syncthreads();
    }

    if (mw >= M_WARPS) return;
    const int c0  = n_cta + t * 2;
    const int gr0 = m_cta + r0;
    const int gr1 = m_cta + r1;
    if (gr0 < M) {
        if (c0 < N) {
            float v0 = dev_apply_dense_epilogue<EPILOGUE>(d0, scale_out, row_scale, gr0);
            if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr0) * N + c0] = __float2bfloat16(v0);
            else                    static_cast<float*>(Y)[static_cast<size_t>(gr0) * N + c0] = v0;
        }
        if (c0 + 1 < N) {
            float v1 = dev_apply_dense_epilogue<EPILOGUE>(d1, scale_out, row_scale, gr0);
            if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr0) * N + c0 + 1] = __float2bfloat16(v1);
            else                    static_cast<float*>(Y)[static_cast<size_t>(gr0) * N + c0 + 1] = v1;
        }
    }
    if (gr1 < M) {
        if (c0 < N) {
            float v2 = dev_apply_dense_epilogue<EPILOGUE>(d2, scale_out, row_scale, gr1);
            if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr1) * N + c0] = __float2bfloat16(v2);
            else                    static_cast<float*>(Y)[static_cast<size_t>(gr1) * N + c0] = v2;
        }
        if (c0 + 1 < N) {
            float v3 = dev_apply_dense_epilogue<EPILOGUE>(d3, scale_out, row_scale, gr1);
            if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr1) * N + c0 + 1] = __float2bfloat16(v3);
            else                    static_cast<float*>(Y)[static_cast<size_t>(gr1) * N + c0 + 1] = v3;
        }
    }
}

// Large-M (M > 16) High-Throughput 2-Stage cp.async BF16 TC MMA
// Instantiations: (M_TILE=64, N_TILE=128, MW=4, NW=2) and (M_TILE=32, N_TILE=32, MW=2, NW=4)
template <bool OUT_BF16, int EPILOGUE, int M_TILE, int N_TILE, int M_WARPS, int N_WARPS>
__global__ __launch_bounds__(256, 2) void rt_linear_bf16_mma_large_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K,
    float scale_out,
    const float* __restrict__ row_scale
) {
    constexpr int SM_STRIDE = 40; // 32 + 8 BF16 pad = 80B
    constexpr int WM_SUB = (M_TILE / M_WARPS) / 16;
    constexpr int WN_SUB = (N_TILE / N_WARPS) / 8;

    const int m_cta = static_cast<int>(blockIdx.y) * M_TILE;
    const int n_cta = static_cast<int>(blockIdx.x) * N_TILE;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = (warp_id / N_WARPS) * (M_TILE / M_WARPS);
    const int wn = (warp_id % N_WARPS) * (N_TILE / N_WARPS);

    __shared__ __align__(16) __nv_bfloat16 smA[2][M_TILE][SM_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 smB[2][N_TILE][SM_STRIDE];

    float d0[WM_SUB][WN_SUB], d1[WM_SUB][WN_SUB], d2[WM_SUB][WN_SUB], d3[WM_SUB][WN_SUB];
    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi)
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni)
            d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

    auto issue_k32 = [&](int k0, int buf) {
        #pragma unroll
        for (int u = static_cast<int>(threadIdx.x); u < M_TILE * 4; u += 256) {
            const int r = u >> 2, c8 = u & 3, gm = m_cta + r;
            if (gm < M) dev_cp_async_16b(&smA[buf][r][c8 * 8], X + static_cast<size_t>(gm) * K + k0 + c8 * 8);
            else        *reinterpret_cast<uint4*>(&smA[buf][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int u = static_cast<int>(threadIdx.x); u < N_TILE * 4; u += 256) {
            const int r = u >> 2, c8 = u & 3, gn = n_cta + r;
            if (gn < N) dev_cp_async_16b(&smB[buf][r][c8 * 8], W + static_cast<size_t>(gn) * K + k0 + c8 * 8);
            else        *reinterpret_cast<uint4*>(&smB[buf][r][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
        dev_cp_async_commit();
    };

    const int n_steps = K >> 5;
    int cur = 0;
    if (n_steps > 0) {
        issue_k32(0, cur);
        dev_cp_async_wait0();
        __syncthreads();
    }
    for (int step = 0; step < n_steps; ++step) {
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) issue_k32((step + 1) * 32, nxt);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16;
            uint32_t a0[WM_SUB], a1[WM_SUB], a2[WM_SUB], a3[WM_SUB];
            #pragma unroll
            for (int mi = 0; mi < WM_SUB; ++mi) {
                const int r0 = wm + mi * 16 + g, r1 = r0 + 8;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][ko + t * 2]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][ko + t * 2]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&smA[cur][r0][ko + 8 + t * 2]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&smA[cur][r1][ko + 8 + t * 2]);
            }
            #pragma unroll
            for (int ni = 0; ni < WN_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smB[cur][col][ko + t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smB[cur][col][ko + 8 + t * 2]);
                #pragma unroll
                for (int mi = 0; mi < WM_SUB; ++mi) {
                    dev_mma_m16n8k16_bf16(d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                          a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                }
            }
        }
        if (step + 1 < n_steps) {
            dev_cp_async_wait0();
            __syncthreads();
        }
        cur = nxt;
    }

    #pragma unroll
    for (int mi = 0; mi < WM_SUB; ++mi) {
        const int gr0 = m_cta + wm + mi * 16 + g;
        const int gr1 = gr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < WN_SUB; ++ni) {
            const int c0 = n_cta + wn + ni * 8 + t * 2;
            if (gr0 < M) {
                if (c0 < N) {
                    float v0 = dev_apply_dense_epilogue<EPILOGUE>(d0[mi][ni], scale_out, row_scale, gr0);
                    if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr0) * N + c0] = __float2bfloat16(v0);
                    else                    static_cast<float*>(Y)[static_cast<size_t>(gr0) * N + c0] = v0;
                }
                if (c0 + 1 < N) {
                    float v1 = dev_apply_dense_epilogue<EPILOGUE>(d1[mi][ni], scale_out, row_scale, gr0);
                    if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr0) * N + c0 + 1] = __float2bfloat16(v1);
                    else                    static_cast<float*>(Y)[static_cast<size_t>(gr0) * N + c0 + 1] = v1;
                }
            }
            if (gr1 < M) {
                if (c0 < N) {
                    float v2 = dev_apply_dense_epilogue<EPILOGUE>(d2[mi][ni], scale_out, row_scale, gr1);
                    if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr1) * N + c0] = __float2bfloat16(v2);
                    else                    static_cast<float*>(Y)[static_cast<size_t>(gr1) * N + c0] = v2;
                }
                if (c0 + 1 < N) {
                    float v3 = dev_apply_dense_epilogue<EPILOGUE>(d3[mi][ni], scale_out, row_scale, gr1);
                    if constexpr (OUT_BF16) static_cast<__nv_bfloat16*>(Y)[static_cast<size_t>(gr1) * N + c0 + 1] = __float2bfloat16(v3);
                    else                    static_cast<float*>(Y)[static_cast<size_t>(gr1) * N + c0 + 1] = v3;
                }
            }
        }
    }
}

// Generic dense BF16/FP32 fallback linear (vectorized uint4 when BF16 & K%8==0; used for N=1 or F32 weights)
template <bool OUT_BF16>
__global__ void rt_linear_dense_kernel(
    const __nv_bfloat16* __restrict__ x, // [M, K]
    const void* __restrict__ w,          // [N, K]
    uint32_t w_dtype,
    void* __restrict__ y,                // [M, N]
    int M, int N, int K, float scale_out
) {
    const int m = static_cast<int>(blockIdx.y);
    const int n = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (m >= M || n >= N) return;
    const int lane = static_cast<int>(threadIdx.x);

    const __nv_bfloat16* xm = x + static_cast<size_t>(m) * K;
    const size_t w_base = static_cast<size_t>(n) * K;
    float acc = 0.0f;
    if (w_dtype == ds41::pack::DTYPE_BF16 && ((K & 7) == 0)) {
        const uint4* xv4 = reinterpret_cast<const uint4*>(xm);
        const uint4* wv4 = reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(w) + w_base);
        const int n8 = K >> 3;
        for (int i = lane; i < n8; i += 32) {
            const uint4 xv = __ldg(xv4 + i);
            const uint4 wv = __ldg(wv4 + i);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
            const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
            const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            const float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
            const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
            const float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
            const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
            acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc));
            acc = fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc));
            acc = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, acc));
            acc = fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc));
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            acc = fmaf(__bfloat162float(__ldg(xm + k)), dev_load_dense_elem(w, w_dtype, w_base + k), acc);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        acc *= scale_out;
        if constexpr (OUT_BF16) {
            static_cast<__nv_bfloat16*>(y)[static_cast<size_t>(m) * N + n] = __float2bfloat16(acc);
        } else {
            static_cast<float*>(y)[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

// High-Bandwidth Multi-Token Vectorized BF16 GEMV for M = 1..8 (reads W ONCE via 128-bit uint4!)
// Pass 9C: MLP=2 software-pipelined L2::evict_first loads + EXACT_M specialization (0-ULP bit-exact!).
template <bool OUT_BF16, int EPILOGUE, int M_MAX, bool EXACT_M = false>
__global__ __launch_bounds__(128, 8) void rt_linear_bf16_gemv_multi_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    void* __restrict__ Y,                // [M, N]
    int M, int N, int K,
    float scale_out,
    const float* __restrict__ row_scale
) {
    const int n = static_cast<int>(blockIdx.x * blockDim.y + threadIdx.y);
    if (n >= N) return;
    const int lane = static_cast<int>(threadIdx.x); // 0..31
    const int n8 = K >> 3;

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
                float vo = dev_apply_dense_epilogue<EPILOGUE>(v, scale_out, row_scale, mi);
                const size_t idx = static_cast<size_t>(mi) * N + n;
                if constexpr (OUT_BF16) {
                    static_cast<__nv_bfloat16*>(Y)[idx] = __float2bfloat16(vo);
                } else {
                    static_cast<float*>(Y)[idx] = vo;
                }
            }
        }
    }
}

template <bool OUT_BF16, int EPILOGUE = 0>
cudaError_t launch_linear_dense(
    const __nv_bfloat16* d_x,
    const void* d_w,
    uint32_t w_dtype,
    void* d_y,
    int M, int N, int K,
    float scale_out,
    const float* d_row_scale,
    cudaStream_t stream,
    bool force_prefill_kernels = false,
    int batch_inv_override = -1,
    int tc_decode_gemv_override = -1,
    int prefill_attn_opt_override = -1,
    bool w_once = false // decode router of 49 to 64 rows: DS41_DECODE_EVICT_FIRST bit 2
) {
    const bool use_tc = (w_dtype == ds41::pack::DTYPE_BF16) && ((K & 31) == 0) && (N >= 8) &&
                        ((reinterpret_cast<uintptr_t>(d_w) & 15u) == 0u);
    if (use_tc) {
        const auto* w_bf16 = static_cast<const __nv_bfloat16*>(d_w);
        const int batch_inv = (batch_inv_override >= 0)
            ? batch_inv_override
            : (g_tl_linear_cfg_override_active ? g_tl_binv_exact_override : env_batch_invariant_exact());
        const int tc_min_m = (batch_inv != 0) ? 1 : 8;
        const bool use_tc_gemv = (tc_decode_gemv_override >= 0)
            ? (tc_decode_gemv_override != 0)
            : (g_tl_linear_cfg_override_active ? g_tl_lin_tc_decode_gemv_override : env_tc_decode_gemv());
        const bool use_pf_attn_opt = (prefill_attn_opt_override >= 0)
            ? (prefill_attn_opt_override != 0)
            : (g_tl_linear_cfg_override_active ? g_tl_prefill_attn_opt_override : env_prefill_attn_opt());
        if (!force_prefill_kernels && use_tc_gemv &&
            ((M >= 1 && M <= 16) || (M >= tc_min_m && M <= 128 && N <= 512))) {
            // Pass 7A-v3/12H/13A/16H: 0-ULP batch-invariant ascending-K BF16 TC MMA across M = 1..128!
            // Pass 16H: Closes the M=97..128 1-warp smallm cliff (11.3 ms -> 3.0 ms/40L @ M=108!) and
            // uses 64x128x64 cp.async opt kernel for M=33..128, N>=128 (0-ULP identical ascending-K MMA!).
            if (M >= 33 && N >= 128 && use_pf_attn_opt &&
                ((K & 63) == 0) && ((N & 1) == 0) &&
                (((reinterpret_cast<uintptr_t>(d_x) | reinterpret_cast<uintptr_t>(w_bf16)) & 15u) == 0u)) {
                if constexpr (!OUT_BF16 && EPILOGUE == 2) {
                    if (w_once) {
                        return ds41::prefill_attn_opt::launch_router_bf16_once(
                            d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale, stream);
                    }
                }
                ds41::prefill_attn_opt::launch_prefill_bf16_opt<OUT_BF16, EPILOGUE>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale, stream);
            } else if (M <= 16) {
                rt_linear_bf16_tc_decode_kernel<OUT_BF16, EPILOGUE, 1><<<dim3((N + 7) / 8, 1), 128, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            } else if (M <= 32) {
                rt_linear_bf16_tc_decode_kernel<OUT_BF16, EPILOGUE, 2><<<dim3((N + 7) / 8, 1), 128, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            } else if (M <= 64) {
                rt_linear_bf16_tc_decode_kernel<OUT_BF16, EPILOGUE, 4><<<dim3((N + 7) / 8, 1), 128, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            } else if (M <= 96) {
                rt_linear_bf16_tc_decode_kernel<OUT_BF16, EPILOGUE, 6><<<dim3((N + 7) / 8, 1), 192, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            } else {
                rt_linear_bf16_tc_decode_kernel<OUT_BF16, EPILOGUE, 8><<<dim3((N + 7) / 8, 1), 256, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            }
            return cudaPeekAtLastError();
        }
        if (batch_inv == 0 && !force_prefill_kernels && M <= 8) {
            dim3 block(32, 4);
            dim3 grid((N + 3) / 4, 1);
            if (M == 1) {
                rt_linear_bf16_gemv_multi_kernel<OUT_BF16, EPILOGUE, 1, true><<<grid, block, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            } else if (M == 6) {
                rt_linear_bf16_gemv_multi_kernel<OUT_BF16, EPILOGUE, 6, true><<<grid, block, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            } else if (M <= 4) {
                rt_linear_bf16_gemv_multi_kernel<OUT_BF16, EPILOGUE, 4, false><<<grid, block, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            } else {
                rt_linear_bf16_gemv_multi_kernel<OUT_BF16, EPILOGUE, 8, false><<<grid, block, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            }
        } else if (!force_prefill_kernels && M <= 128 && N <= 512) {
            // Saturate all 48 GB10 SMs on Router (N=384), Compressor (N=512), Indexer (N=32) at M=9..128!
            dim3 grid((N + 7) / 8, (M + 15) / 16);
            rt_linear_bf16_mma_smallm_kernel<OUT_BF16, EPILOGUE, 8, 32><<<grid, 32, 0, stream>>>(
                d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
        } else if (!force_prefill_kernels && M <= 16) {
            dim3 grid((N + 63) / 64, (M + 15) / 16);
            rt_linear_bf16_mma_smallm_kernel<OUT_BF16, EPILOGUE, 64, 256><<<grid, 256, 0, stream>>>(
                d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
        } else if (N < 64) {
            dim3 grid((N + 31) / 32, (M + 31) / 32);
            rt_linear_bf16_mma_large_kernel<OUT_BF16, EPILOGUE, 32, 32, 2, 4><<<grid, 256, 0, stream>>>(
                d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
        } else {
            if (M >= 129 && env_prefill_opt_enabled() && prefill_cublaslt_allowed() && EPILOGUE == 0 &&
                (batch_inv == 0 || (batch_inv == 1 && M > 1024))) {
                bool fatal = false;
                const bool ok = env_prefill_superbatch()
                    ? ds41::prefill_sb::launch_prefill_rowsplit_bf16(
                          d_x, w_bf16, d_y, OUT_BF16, M, N, K, scale_out, stream,
                          ds41::prefill_sb::frozen_rowsplit_config(), &fatal, /*allow_alloc=*/false)
                    : ds41_prefill_try_cublaslt_bf16(
                          d_x, w_bf16, d_y, OUT_BF16, M, N, K, scale_out, stream, &fatal, /*allow_alloc=*/false);
                if (ok) {
                    ++g_tl_prefill_cublaslt_gemms;
                    return cudaPeekAtLastError();
                }
                if (fatal) {
                    const cudaError_t perr = cudaPeekAtLastError();
                    const cudaError_t ferr = (perr != cudaSuccess) ? perr : cudaErrorLaunchFailure;
                    ds41_record_cublaslt_fatal(ferr);
                    return ferr;
                }
                if (const cudaError_t perr = cudaPeekAtLastError(); perr != cudaSuccess) {
                    return perr;
                }
            }
            if (M >= 129 && env_prefill_opt_enabled() && N >= 64 && N <= 512 &&
                (batch_inv == 0 || (batch_inv == 1 && M > 1024)) &&
                ((K & 63) == 0) && ((N & 1) == 0) &&
                (((N + 127) / 128) * ((M + 127) / 128) < 48)) {
                dim3 grid((N + 63) / 64, (M + 63) / 64);
                rt_prefill_bf16_gemm_64x64_kernel<OUT_BF16, EPILOGUE><<<grid, 128, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            } else if (M > 64 && N >= 128) {
                dim3 grid((N + 127) / 128, (M + 127) / 128);
                rt_linear_bf16_mma_large_kernel<OUT_BF16, EPILOGUE, 128, 128, 4, 2><<<grid, 256, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            } else {
                dim3 grid((N + 127) / 128, (M + 63) / 64);
                rt_linear_bf16_mma_large_kernel<OUT_BF16, EPILOGUE, 64, 128, 4, 2><<<grid, 256, 0, stream>>>(
                    d_x, w_bf16, d_y, M, N, K, scale_out, d_row_scale);
            }
        }
        return cudaPeekAtLastError();
    }
    if constexpr (EPILOGUE == 0) {
        rt_linear_dense_kernel<OUT_BF16><<<dim3((N + 3) / 4, M), dim3(32, 4), 0, stream>>>(
            d_x, d_w, w_dtype, d_y, M, N, K, scale_out);
    }
    return cudaPeekAtLastError();
}

