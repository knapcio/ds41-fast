#pragma once
// ============================================================================
// include/ds41_mhc_split40.cuh — Pass 7A-v3/9C/13A/17B Split-K=40 TC mHC
//   Projection + Last-CTA Fused Sinkhorn-20 + On-the-Fly FP32->3xBF16 Split
//
// Included inside `namespace ds41::runtime { namespace { ... } }` from
// `src/ds41_tp4_runtime.cu` (and standalone GB10 GPU verification tests).
// ============================================================================

// Pass 7A-v3/9C/13A/17B: 120-CTA Single-Pass Split-K=40 Tensor-Core mHC Projection + Last-CTA Fused Sinkhorn!
// Pass 13A: 4-warp cooperative 2-stage cp.async for M_WARPS=1,2 (2.5x faster @ M<=32, 0-ULP exact to M=1..384!)
// Pass 17B (`OnTheFlyF32=true`): Reads raw FP32 `hc_fn[24, 4*H]` (1.97 MB/sublayer vs 2.95 MB pre-split,
// -33.3% DRAM, -236 MB RAM/Spark!) and splits exact 3-term BF16 (hi, mid, lo) in registers with
// 1 coalesced `float4`/thread (`tid < 128`), 0 extra SMEM, and 1 barrier/step -> 0-ULP bit-identical!
template <int M_WARPS, bool OnTheFlyF32 = false, bool Paired = false>
__global__ __launch_bounds__((M_WARPS < 4 ? 128 : M_WARPS * 32), (M_WARPS <= 4 ? 4 : 2))
void rt_mhc_project_hilo_tc_split40_kernel(
    const __nv_bfloat16* __restrict__ h4,         // [M, 4, H]
    const void* __restrict__ hc_fn_ptr,           // OnTheFlyF32 ? float[24, 4*H] : bf16[H/64, 4, 3, 24, 64]
    float* __restrict__ out_split40,              // [M, 24, 40]
    int M, int H,
    uint32_t* __restrict__ arrive_ctr = nullptr,
    const float* __restrict__ rsqrt_vals = nullptr,
    const void* __restrict__ hc_scale = nullptr, uint32_t scale_dtype = 0,
    const void* __restrict__ hc_base  = nullptr, uint32_t base_dtype  = 0,
    float* __restrict__ out_pre  = nullptr,
    float* __restrict__ out_post = nullptr,
    float* __restrict__ out_comb = nullptr
) {
    constexpr int LOAD_WARPS = (M_WARPS < 4) ? 4 : M_WARPS;
    constexpr int M_TILE     = M_WARPS * 16;
    constexpr int THREADS    = LOAD_WARPS * 32;
    const int n8_id = static_cast<int>(blockIdx.x); // 0..2 (8 cols each of 24)
    const int sk    = static_cast<int>(blockIdx.z); // 0..39
    const int n_blks = H >> 6;                      // 80 for H=5120
    const int blk_per_sk = (n_blks + 39) / 40;      // 2
    const int db_beg = sk * blk_per_sk;
    const int db_end = min(n_blks, db_beg + blk_per_sk);
    if (n8_id >= 3 || sk >= 40) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int mw   = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int a_row = mw * 16 + (lane & 15);
    const int a_swz = lane & 7;
    const int a_c1  = lane >> 4;
    const int b_row = lane & 7;
    const int b_swz = (n8_id * 8 + b_row) & 7;
    const int b_c3  = (lane >> 3) & 3;

    const int m_valid = min(M_TILE, M);
    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) uint4 smA[2][M_TILE][8];
    __shared__ __align__(16) uint4 smB[2][3][8][8]; // 6 KB double-buffered!

    if (m_valid < M_TILE) {
        const int pad = (M_TILE - m_valid) * 8;
        for (int u = tid; u < pad; u += THREADS) {
            const int mr = m_valid + (u >> 3);
            const int c8 = u & 7;
            smA[0][mr][c8] = make_uint4(0u, 0u, 0u, 0u);
            smA[1][mr][c8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int tot_a = m_valid * 8;
    const int total_steps = (db_end - db_beg) * 4;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float dm0 = 0.0f, dm1 = 0.0f, dm2 = 0.0f, dm3 = 0.0f;
    float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;

    if constexpr (OnTheFlyF32) {
        const float* hc_fn_f32 = static_cast<const float*>(hc_fn_ptr);
        const int H4 = 4 * H;
        const int w_lr    = tid >> 4;       // 0..7 (for tid < 128)
        const int w_idx4  = tid & 15;       // 0..15 (16 float4s = 64 floats)
        const int w_c8    = w_idx4 >> 1;    // 0..7
        const int w_half  = w_idx4 & 1;     // 0..1
        const int w_swz   = w_c8 ^ w_lr;    // ((n8_id * 8 + w_lr) & 7) == w_lr
        const size_t w_row_base = static_cast<size_t>(n8_id * 8 + w_lr) * static_cast<size_t>(H4) + static_cast<size_t>(w_idx4 << 2);

        auto issue_step_a = [&](int step, int buf) {
            const int d_blk = db_beg + (step >> 2);
            const int r     = step & 3;
            const int col   = d_blk << 6;
            for (int u = tid; u < tot_a; u += THREADS) {
                const int mr = u >> 3;
                const int c8 = u & 7;
                dev_cp_async_16b_pol(
                    &smA[buf][mr][c8 ^ (mr & 7)],
                    reinterpret_cast<const uint4*>(h4 + (static_cast<size_t>(mr) * 4 + r) * H + col) + c8, el);
            }
            dev_cp_async_commit();
        };

        auto load_w_step = [&](int step) -> float4 {
            const int d_blk = db_beg + (step >> 2);
            const int r     = step & 3;
            const int col   = d_blk << 6;
            const float* src = hc_fn_f32 + w_row_base + static_cast<size_t>(r) * H + col;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            float4 v;
            asm("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                : "l"(src), "l"(ef));
            return v;
#else
            return *reinterpret_cast<const float4*>(src);
#endif
        };

        auto split_store_w = [&](const float4& f, int buf) {
            uint32_t hi0, mid0, lo0, hi1, mid1, lo1;
            dev_mhc_split_pair3_f32(f.x, f.y, hi0, mid0, lo0);
            dev_mhc_split_pair3_f32(f.z, f.w, hi1, mid1, lo1);
            reinterpret_cast<uint2*>(&smB[buf][0][w_lr][w_swz])[w_half] = make_uint2(hi0, hi1);
            reinterpret_cast<uint2*>(&smB[buf][1][w_lr][w_swz])[w_half] = make_uint2(mid0, mid1);
            reinterpret_cast<uint2*>(&smB[buf][2][w_lr][w_swz])[w_half] = make_uint2(lo0, lo1);
        };

        auto run_mma_cur = [&](int cur) {
            if (mw < M_WARPS) {
                #pragma unroll
                for (int ks2 = 0; ks2 < 2; ++ks2) {
                    const int c4 = ks2 * 4;
                    uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
                    uint32_t b0, b1, b2, b3;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &smA[cur][a_row][(c4 + a_c1) ^ a_swz]);
                    dev_ldmatrix_x4(na0, na1, na2, na3, &smA[cur][a_row][(c4 + 2 + a_c1) ^ a_swz]);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB[cur][0][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB[cur][1][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB[cur][2][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
                }
            }
        };

        if constexpr (M_WARPS <= 2) {
            // 4-deep scalar register prefetch ring (0 stack frame, 4x DRAM MLP -> saturates GB10 LPDDR5X!)
            float4 w0{}, w1{}, w2{}, w3{};
            if (total_steps > 0) {
                issue_step_a(0, 0);
                if (tid < 128) {
                    w0 = load_w_step(0);
                    if (1 < total_steps) w1 = load_w_step(1);
                    if (2 < total_steps) w2 = load_w_step(2);
                    if (3 < total_steps) w3 = load_w_step(3);
                    split_store_w(w0, 0);
                }
                dev_cp_async_wait0();
                __syncthreads();
            }

            auto run_step4 = [&](int step, const float4& w_nxt, float4& w_refill) {
                const int cur = step & 1;
                const int nxt = cur ^ 1;
                if (step + 1 < total_steps) {
                    issue_step_a(step + 1, nxt);
                    if (step + 4 < total_steps && tid < 128) {
                        w_refill = load_w_step(step + 4);
                    }
                }
                run_mma_cur(cur);
                if (step + 1 < total_steps) {
                    if (tid < 128) split_store_w(w_nxt, nxt);
                    dev_cp_async_wait0();
                    __syncthreads();
                }
            };

            for (int base = 0; base < total_steps; base += 4) {
                run_step4(base + 0, w1, w0);
                if (base + 1 < total_steps) run_step4(base + 1, w2, w1);
                if (base + 2 < total_steps) run_step4(base + 2, w3, w2);
                if (base + 3 < total_steps) run_step4(base + 3, w0, w3);
            }
        } else {
            // 2-deep scalar prefetch keeps registers <= 120 for M_WARPS >= 4 (full occupancy, 0 stack frame).
            float4 w_cur{}, w_nxt{};
            if (total_steps > 0) {
                issue_step_a(0, 0);
                if (tid < 128) {
                    w_cur = load_w_step(0);
                    if (1 < total_steps) w_nxt = load_w_step(1);
                    split_store_w(w_cur, 0);
                }
                dev_cp_async_wait0();
                __syncthreads();
            }
            for (int step = 0; step < total_steps; ++step) {
                const int cur = step & 1;
                const int nxt = cur ^ 1;
                if (step + 1 < total_steps) {
                    issue_step_a(step + 1, nxt);
                    if (step + 2 < total_steps && tid < 128) {
                        w_cur = load_w_step(step + 2);
                    }
                }
                run_mma_cur(cur);
                if (step + 1 < total_steps) {
                    if (tid < 128) {
                        split_store_w(w_nxt, nxt);
                        w_nxt = w_cur;
                    }
                    dev_cp_async_wait0();
                    __syncthreads();
                }
            }
        }
    } else {
        const uint4* w_hilo_u4 = reinterpret_cast<const uint4*>(hc_fn_ptr);
        auto issue_step = [&](int step, int buf) {
            const int d_blk = db_beg + (step >> 2);
            const int r     = step & 3;
            const int col   = d_blk << 6;
            const size_t r_base = static_cast<size_t>(d_blk) * 2304 + static_cast<size_t>(r) * 576;
            for (int u = tid; u < 192; u += THREADS) {
                const int term = u >> 6;
                const int lr   = (u >> 3) & 7;
                const int c8   = u & 7;
                const size_t w_off = r_base + static_cast<size_t>(term) * 192 + static_cast<size_t>(n8_id * 8 + lr) * 8 + c8;
                dev_cp_async_16b_pol(&smB[buf][term][lr][c8], w_hilo_u4 + w_off, ef);
            }
            for (int u = tid; u < tot_a; u += THREADS) {
                const int mr = u >> 3;
                const int c8 = u & 7;
                dev_cp_async_16b_pol(
                    &smA[buf][mr][c8 ^ (mr & 7)],
                    reinterpret_cast<const uint4*>(h4 + (static_cast<size_t>(mr) * 4 + r) * H + col) + c8, el);
            }
            dev_cp_async_commit();
        };

        if (total_steps > 0) issue_step(0, 0);
        for (int step = 0; step < total_steps; ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            if (step + 1 < total_steps) {
                issue_step(step + 1, nxt);
                dev_cp_async_wait_n<1>();
            } else {
                dev_cp_async_wait0();
            }
            __syncthreads();

            if (mw < M_WARPS) {
                #pragma unroll
                for (int ks2 = 0; ks2 < 2; ++ks2) {
                    const int c4 = ks2 * 4;
                    uint32_t a0, a1, a2, a3, na0, na1, na2, na3;
                    uint32_t b0, b1, b2, b3;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &smA[cur][a_row][(c4 + a_c1) ^ a_swz]);
                    dev_ldmatrix_x4(na0, na1, na2, na3, &smA[cur][a_row][(c4 + 2 + a_c1) ^ a_swz]);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB[cur][0][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB[cur][1][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                    dev_ldmatrix_x4(b0, b1, b2, b3, &smB[cur][2][b_row][(c4 + b_c3) ^ b_swz]);
                    dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                    dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
                }
            }
            if (step + 1 < total_steps) __syncthreads();
        }
    }

    if (mw < M_WARPS) {
        const int gr0 = mw * 16 + g;
        const int gr1 = gr0 + 8;
        const int c0  = n8_id * 8 + t * 2;
        if (gr0 < M) {
            out_split40[(static_cast<size_t>(gr0) * 24 + c0 + 0) * 40 + sk] = d0 + (dm0 + dl0);
            out_split40[(static_cast<size_t>(gr0) * 24 + c0 + 1) * 40 + sk] = d1 + (dm1 + dl1);
        }
        if (gr1 < M) {
            out_split40[(static_cast<size_t>(gr1) * 24 + c0 + 0) * 40 + sk] = d2 + (dm2 + dl2);
            out_split40[(static_cast<size_t>(gr1) * 24 + c0 + 1) * 40 + sk] = d3 + (dm3 + dl3);
        }
    }

    if (arrive_ctr != nullptr) {
        __threadfence();
        __syncthreads();
        __shared__ int sm_is_last;
        if (tid == 0) {
            const uint32_t total_ctas = gridDim.x * gridDim.y * gridDim.z;
            sm_is_last = ds41::prim::last_arrival_gpu(arrive_ctr, total_ctas) ? 1 : 0;
        }
        __syncthreads();
        if (sm_is_last) {
            // Each Sinkhorn matrix occupies 16 lanes. Two independent
            // rows per warp finish M=5..8 in one pass on the last CTA.
            constexpr int rows_per_warp = Paired ? 2 : 1;
            const int first = mw * rows_per_warp + (Paired ? lane / 16 : 0);
            for (int m = first; m < M; m += rows_per_warp * LOAD_WARPS) {
                if (Paired || lane < 16) {
                    dev_mhc_split_sinkhorn_warp16<40, Paired>(
                        m, lane & 15, out_split40, rsqrt_vals,
                        hc_scale, scale_dtype, hc_base, base_dtype,
                        out_pre, out_post, out_comb);
                }
            }
        }
    }
}

// One-time pre-split & XOR-swizzled packer for F32 mHC projection weights [24, 4*H] ->
// [H/64, 4, 3, 24, 64] BF16 (0-ULP exact hi + mid + lo 3-term BF16 split, 2.8125 MB/sublayer;
// empirically verified 0/39,321,600 nonzero residuals & 0-ULP max diff on real 1214 rank0.ds41!).
// Layout is 1:1 copyable into SMEM via contiguous 36 KB cp.async.cg for zero-bank-conflict ldmatrix.x4!
__global__ void rt_split_pack_hc_fn_f32_kernel(
    const float* __restrict__ hc_fn,          // [24, 4*H] FP32
    __nv_bfloat16* __restrict__ hc_fn_hilo,   // [H/64, 4, 3, 24, 64] BF16
    int H
) {
    const int d_blk = static_cast<int>(blockIdx.x); // 0 .. H/64 - 1
    const int r     = static_cast<int>(blockIdx.y); // 0 .. 3
    const int u     = static_cast<int>(threadIdx.x); // 0 .. 191
    if (u >= 24 * 8) return;
    const int nr = u >> 3; // 0 .. 23
    const int c8 = u & 7;  // 0 .. 7 (8 elems)
    const int H4 = 4 * H;
    const float* src = hc_fn + static_cast<size_t>(nr) * H4 + r * H + d_blk * 64 + c8 * 8;
    const float4 f0 = *reinterpret_cast<const float4*>(src + 0);
    const float4 f1 = *reinterpret_cast<const float4*>(src + 4);

    uint4 hi_u4, mid_u4, lo_u4;
    dev_mhc_split_pair3_f32(f0.x, f0.y, hi_u4.x, mid_u4.x, lo_u4.x);
    dev_mhc_split_pair3_f32(f0.z, f0.w, hi_u4.y, mid_u4.y, lo_u4.y);
    dev_mhc_split_pair3_f32(f1.x, f1.y, hi_u4.z, mid_u4.z, lo_u4.z);
    dev_mhc_split_pair3_f32(f1.z, f1.w, hi_u4.w, mid_u4.w, lo_u4.w);

    uint4* dst_u4 = reinterpret_cast<uint4*>(hc_fn_hilo);
    const size_t base_r = (static_cast<size_t>(d_blk) * 4 + r) * (3 * 24 * 8);
    const int swz_c = c8 ^ (nr & 7);
    dst_u4[base_r + (0 * 24 + nr) * 8 + swz_c] = hi_u4;
    dst_u4[base_r + (1 * 24 + nr) * 8 + swz_c] = mid_u4;
    dst_u4[base_r + (2 * 24 + nr) * 8 + swz_c] = lo_u4;
}
