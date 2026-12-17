// src/runtime/14_moe_prefill.cuh — MoE prefill W1+W3 and ticket-ordered W2 MMA kernels
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/14_moe_prefill.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// PATH A4 (Row-Major Zero-Copy): M_TILE(64 or 128) x N_TILE=96 x K_STEP=128
//   Blackwell Prefill W1+W3 + ZERO-SMEM In-Reg Block-32 Exact-1214 Epilogue!
//   - 384 threads (4 M-warps x 3 N-warps), N_W=32 = 1 exact block-32/warp!
//   - Reads row-major PackVmmLoader weights directly via cp.async.cg (0 extra RAM!)
//   - Supports BOTH raw F8_E8M0 and hybrid DTYPE_SCALE_HYB scales!
// ============================================================================
template <int M_TILE>
__global__ __launch_bounds__(384, 1) void rt_moe_prefill_w1w3_a4_kernel(
    const uint8_t* __restrict__ x_fp8,         // [M, K=5120]
    const uint8_t* __restrict__ x_scale,       // [M, 160]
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
    uint8_t* __restrict__ act_fp8_out,         // [M*6, N]
    uint8_t* __restrict__ act_sc_out,          // [M*6, N/32]
    int K, int N
) {
    constexpr int N_TILE = 96;
    constexpr int K_STEP = 128;
    constexpr int M_WARPS = 4;
    constexpr int N_WARPS = 3;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16); // 1 for M64, 2 for M128
    constexpr int N_SUB = 4; // 4 x N8 = 32 cols/warp = 1 exact block-32!
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int nt = static_cast<int>(blockIdx.x); // 0..(N/96 - 1)
    const int wt = static_cast<int>(blockIdx.y);
    if (wt >= *d_num_tiles) return;
    const int ei = tile_ei[wt];
    const int m_off = tile_moff[wt];
    const int p0 = expert_offs[ei];
    const int p1 = expert_offs[ei + 1];
    const int m_cnt = p1 - p0;
    if (m_off >= m_cnt) return;
    const int m_valid = min(M_TILE, m_cnt - m_off);

    const int e = active_exp[ei];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..11
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id / N_WARPS; // 0..3
    const int nw = warp_id - mw * N_WARPS; // 0..2
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 32;

    const int k_blks  = K >> 5;
    const int k_steps = K / K_STEP;
    const int n_tiles = N / N_TILE;
    const int n_blks  = N >> 5;
    const int col_base = nt * N_TILE;

    const uint8_t* w1_e = w1_ptrs[e];
    const uint8_t* s1_e = s1_ptrs[e];
    const uint32_t* o1_e = s1_offs ? s1_offs[e] : nullptr;
    const uint8_t* w3_e = w3_ptrs[e];
    const uint8_t* s3_e = s3_ptrs[e];
    const uint32_t* o3_e = s3_offs ? s3_offs[e] : nullptr;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();
    const uint64_t x_pol = (nt < n_tiles - 1) ? el : ef;

    extern __shared__ uint8_t dyn_a4[];
    // Layout: smA[2][M_TILE][8] u4 (16/32 KB), smB1[2][96][4] u4 (12 KB), smB3[2][96][4] u4 (12 KB)
    // smOut[M_TILE][96] overlays smA!
    uint4* smA_base  = reinterpret_cast<uint4*>(dyn_a4);
    uint4* smB1_base = smA_base + 2 * M_TILE * 8;
    uint4* smB3_base = smB1_base + 2 * N_TILE * 4;
    uint8_t* smOut   = dyn_a4;
    __shared__ __align__(16) uint32_t smSFA[2][M_TILE];
    __shared__ __align__(16) uint32_t smSFB1[2][N_TILE];
    __shared__ __align__(16) uint32_t smSFB3[2][N_TILE];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];

    auto exact1214_swiglu_rw = [](float ga, float ua, float rw) -> float {
        float g_bf = __bfloat162float(__float2bfloat16(ga));
        float u_bf = __bfloat162float(__float2bfloat16(ua));
        g_bf = fminf(g_bf, kSwiGluLimit);
        u_bf = fmaxf(-kSwiGluLimit, fminf(u_bf, kSwiGluLimit));
        float a = __fmul_rn(g_bf / (1.0f + expf(-g_bf)), u_bf);
        return __bfloat162float(__float2bfloat16(__fmul_rn(rw, a)));
    };

    const int row_u4_stride = K >> 5; // K/2 bytes / 16 bytes = K/32 uint4s per row!
    const int ln_load = tid >> 2;     // 0..95
    const int kb_load = tid & 3;      // 0..3
    const int sw_b_load = kb_load ^ ((ln_load >> 1) & 3);
    const uint4* w1_row_base = reinterpret_cast<const uint4*>(
        w1_e + static_cast<size_t>(col_base + ln_load) * (K >> 1));
    const uint4* w3_row_base = reinterpret_cast<const uint4*>(
        w3_e + static_cast<size_t>(col_base + ln_load) * (K >> 1));

    const bool has_more_m = (m_off + M_TILE < m_cnt);
    const bool warp_active = (wm < m_valid);
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;

    // Pass 6D: Hoist hybrid scale row pointers/mode/base ONCE outside the 40-step K-loop!
    const uint8_t* sp1_row = nullptr;
    const uint8_t* sp3_row = nullptr;
    uint8_t mode1_row = 0u, base1_row = 0u;
    uint8_t mode3_row = 0u, base3_row = 0u;
    if (tid < N_TILE) {
        const int sc_row = col_base + tid;
        if (o1_e == nullptr) {
            sp1_row = s1_e + static_cast<size_t>(sc_row) * k_blks;
            mode1_row = 255u;
        } else {
            sp1_row = s1_e + __ldg(o1_e + sc_row);
            mode1_row = __ldg(sp1_row);
            if (mode1_row == 1u || mode1_row == 2u) base1_row = __ldg(sp1_row + 1);
        }
        if (o3_e == nullptr) {
            sp3_row = s3_e + static_cast<size_t>(sc_row) * k_blks;
            mode3_row = 255u;
        } else {
            sp3_row = s3_e + __ldg(o3_e + sc_row);
            mode3_row = __ldg(sp3_row);
            if (mode3_row == 1u || mode3_row == 2u) base3_row = __ldg(sp3_row + 1);
        }
    }

    auto read_hoisted_4scales = [&](const uint8_t* sp, uint8_t mode, uint8_t base, int kb0) -> uint32_t {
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

    {
        if (tid < M_TILE) {
            const bool v = (tid < m_valid);
            sm_rids[tid] = v ? expert_rows[p0 + m_off + tid] : -1;
            sm_rw[tid]   = v ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
        }
        __syncthreads();

        auto issue_stage = [&](int stage, int ks_step) {
            const int kb0 = ks_step * 4;
            constexpr int A_U4 = M_TILE * 8;
            uint4* smA_st = smA_base + stage * (M_TILE * 8);
            #pragma unroll
            for (int u = tid; u < A_U4; u += 384) {
                const int mr = u >> 3;
                const int c16 = u & 7;
                const int sw = c16 ^ (mr & 7);
                const int rid = sm_rids[mr];
                if (rid >= 0) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, x_pol);
                } else {
                    smA_st[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            // W1 & W3: 96 rows x 4 uint4s = 384 -> EXACTLY 1 cp.async per thread!
            // Pass 6D: On even ks_step (first 64B of 128B cache line), avoid ef so second 64B stays warm for ks_step+1!
            uint4* smB1_st = smB1_base + stage * (N_TILE * 4);
            uint4* smB3_st = smB3_base + stage * (N_TILE * 4);
            if (has_more_m) {
                dev_cp_async_16b_pol(&smB1_st[ln_load * 4 + sw_b_load], w1_row_base + kb0 + kb_load, el);
                dev_cp_async_16b_pol(&smB3_st[ln_load * 4 + sw_b_load], w3_row_base + kb0 + kb_load, el);
            } else if (ks_step & 1) {
                dev_cp_async_16b_pol(&smB1_st[ln_load * 4 + sw_b_load], w1_row_base + kb0 + kb_load, ef);
                dev_cp_async_16b_pol(&smB3_st[ln_load * 4 + sw_b_load], w3_row_base + kb0 + kb_load, ef);
            } else {
                dev_cp_async_16b(&smB1_st[ln_load * 4 + sw_b_load], w1_row_base + kb0 + kb_load);
                dev_cp_async_16b(&smB3_st[ln_load * 4 + sw_b_load], w3_row_base + kb0 + kb_load);
            }
            // Commit cp.async BEFORE scale loads so DRAM fetches fly immediately!
            dev_cp_async_commit();

            if (tid < M_TILE) {
                const int rid = sm_rids[tid];
                smSFA[stage][tid] = (rid >= 0)
                    ? __ldg(reinterpret_cast<const uint32_t*>(x_scale + static_cast<size_t>(rid) * k_blks + kb0))
                    : 0x7F7F7F7Fu;
            }
            if (tid < N_TILE) {
                smSFB1[stage][tid] = read_hoisted_4scales(sp1_row, mode1_row, base1_row, kb0);
                smSFB3[stage][tid] = read_hoisted_4scales(sp3_row, mode3_row, base3_row, kb0);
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

        int cur = 0;
        issue_stage(0, 0);
        dev_cp_async_wait0();
        __syncthreads();

        for (int ks_step = 0; ks_step < k_steps; ++ks_step) {
            const int nxt = cur ^ 1;
            if (ks_step + 1 < k_steps) issue_stage(nxt, ks_step + 1);

            if (warp_active) {
                const uint4* smA_c  = smA_base  + cur * (M_TILE * 8);
                const uint4* smB1_c = smB1_base + cur * (N_TILE * 4);
                const uint4* smB3_c = smB3_base + cur * (N_TILE * 4);

                uint32_t sfa_pk[M_SUB];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int r0 = wm + mi * 16 + g;
                    sfa_pk[mi] = smSFA[cur][(t & 1) ? (r0 + 8) : r0];
                }

                #pragma unroll
                for (int kb_in = 0; kb_in < 4; ++kb_in) {
                    // Hoist ldmatrix.x4 A loads ONCE outside ni=0..3 loop -> 16x fewer smA SMEM loads!
                    uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        const int ar = wm + mi * 16 + a_lane_r;
                        const int ac = kb_in * 2 + a_lane_c;
                        dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                        sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
                    }
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int col = wn + ni * 8 + g;
                        const int swb = kb_in ^ ((col >> 1) & 3);
                        const uint8_t* p1_b = reinterpret_cast<const uint8_t*>(&smB1_c[col * 4 + swb]);
                        const uint8_t* p3_b = reinterpret_cast<const uint8_t*>(&smB3_c[col * 4 + swb]);
                        const uint32_t pk1 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1_b + t * 2))
                                           | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p1_b + 8 + t * 2)) << 16);
                        const uint32_t pk3 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3_b + t * 2))
                                           | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(p3_b + 8 + t * 2)) << 16);
                        uint32_t b1_0, b1_1, b3_0, b3_1;
                        dev_expand_8fp4_to_mxf8f6f4_b(pk1, b1_0, b1_1);
                        dev_expand_8fp4_to_mxf8f6f4_b(pk3, b3_0, b3_1);
                        const uint32_t sfb1_v = (smSFB1[cur][col] >> (kb_in * 8)) & 0xFFu;
                        const uint32_t sfb3_v = (smSFB3[cur][col] >> (kb_in * 8)) & 0xFFu;
                        #pragma unroll
                        for (int mi = 0; mi < M_SUB; ++mi) {
                            dev_mma_m16n8k32_e4m3_e2m1(
                                g0[mi][ni], g1[mi][ni], g2[mi][ni], g3[mi][ni],
                                a0[mi], a1[mi], a2[mi], a3[mi], b1_0, b1_1, sfa_v[mi], sfb1_v);
                            dev_mma_m16n8k32_e4m3_e2m1(
                                u0[mi][ni], u1[mi][ni], u2[mi][ni], u3[mi][ni],
                                a0[mi], a1[mi], a2[mi], a3[mi], b3_0, b3_1, sfa_v[mi], sfb3_v);
                        }
                    }
                }
            }
            if (ks_step + 1 < k_steps) {
                dev_cp_async_wait0();
                __syncthreads();
            }
            cur = nxt;
        }
        __syncthreads();

        // ZERO-SMEM IN-REGISTER Block-32 Epilogue (each warp owns 1 exact 32-col block!)
        const int n_blk_cta = (nt * N_TILE) >> 5;
        auto epilogue_row = [&](int r, int mi, bool is_hi) {
            const float rw = (r < m_valid) ? sm_rw[r] : 0.0f;
            float h[8];
            float amax = 0.0f;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                float ga0 = is_hi ? g2[mi][ni] : g0[mi][ni];
                float ga1 = is_hi ? g3[mi][ni] : g1[mi][ni];
                float ua0 = is_hi ? u2[mi][ni] : u0[mi][ni];
                float ua1 = is_hi ? u3[mi][ni] : u1[mi][ni];
                h[ni * 2 + 0] = exact1214_swiglu_rw(ga0, ua0, rw);
                h[ni * 2 + 1] = exact1214_swiglu_rw(ga1, ua1, rw);
                amax = fmaxf(amax, fabsf(h[ni * 2 + 0]));
                amax = fmaxf(amax, fabsf(h[ni * 2 + 1]));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            const uint8_t s_u8 = dev_ue8m0_from_amax_fp8(amax);
            const float inv_s = dev_ue8m0_to_inv_float(s_u8);
            if (r < m_valid) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int col = wn + ni * 8 + t * 2;
                    smOut[r * N_TILE + col + 0] = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(h[ni * 2 + 0], inv_s))));
                    smOut[r * N_TILE + col + 1] = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, __fmul_rn(h[ni * 2 + 1], inv_s))));
                }
                if (t == 0) {
                    const size_t pid = static_cast<size_t>(p0 + m_off + r);
                    dev_st_u8_pol(act_sc_out + pid * n_blks + n_blk_cta + nw, s_u8, ef);
                }
            }
        };

        if (warp_active) {
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                epilogue_row(wm + mi * 16 + g, mi, false);
                epilogue_row(wm + mi * 16 + g + 8, mi, true);
            }
        }
        __syncthreads();

        // Coalesced 16B stores: m_valid x 6 uint4s (96B/row)
        const int total_out_u4 = m_valid * 6;
        for (int u = tid; u < total_out_u4; u += 384) {
            const int mr = u / 6;
            const int c16 = u - mr * 6;
            const size_t pid = static_cast<size_t>(p0 + m_off + mr);
            uint4 v = reinterpret_cast<const uint4*>(smOut + mr * N_TILE)[c16];
            dev_st_u4_pol(reinterpret_cast<uint4*>(act_fp8_out + pid * N + col_base) + c16, v, ef);
        }
        __syncthreads();
    }
    (void)row_u4_stride;
}

// ============================================================================
// PATH C4 (Row-Major Zero-Copy + Exact FP32 Canonical Ticket-Ordered W2!):
//   - M_TILE(64 or 128) x N_TILE=256 x K_STEP=64, 512 threads (16 warps/SM!)
//   - ZERO pair_out DRAM writes/reads! ZERO separate Combine kernel!
//   - L2-resident out_fp32_band [M, N_BAND <= 1024] (<= 16.8 MB < 24 MB L2!)
//   - Slot 0 initializes directly from shared_out + e0, Slot 5 writes exact FP32
//     directly to d_moe_out -> 0-ULP BIT-EXACT canonical ascending-expert-ID order!
//   - Persistent monotonic ei work queue -> 100% mathematically deadlock-free!
// ============================================================================
template <int M_TILE>
__global__ __launch_bounds__(512, 1) void rt_moe_prefill_w2_c4_ticket_kernel(
    const uint8_t* __restrict__ act_fp8,       // [M*6, 576]
    const uint8_t* __restrict__ act_scale,     // [M*6, 18]
    const int32_t* __restrict__ expert_rows,   // [M*6] -> token m
    const uint8_t* __restrict__ pair_slot,     // [M*6] -> canonical slot 0..5
    const int32_t* __restrict__ expert_offs,   // [385]
    const int32_t* __restrict__ active_exp,    // [384]
    const int32_t* __restrict__ tile_ei,       // [2048] monotonic-ei work queue
    const int32_t* __restrict__ tile_moff,     // [2048]
    const int32_t* __restrict__ d_num_tiles,   // [1]
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const float* __restrict__ shared_out,      // [M, 5120] FP32 (nullable)
    float* __restrict__ out_fp32_band,         // [M, N_BAND] L2-hot FP32 (<= 8.39 MB @ 8K!)
    uint32_t* __restrict__ ticket_band,        // [M, nt256_per_band] self-resetting to 0!
    float* __restrict__ moe_out_f32,           // [M, out_row_stride] exact FP32 output!
    uint32_t* __restrict__ work_ctr,           // [1] monotonic tile counter
    int N, int nt256_start, int nt256_per_band,
    int out_row_stride = 0, int out_col_base = 0
) {
    constexpr int N_TILE = 256;
    constexpr int K = 576;
    constexpr int K_BLKS = 18;
    constexpr int K_STEPS = 9;
    constexpr int M_WARPS = 4;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16); // 1 for M64, 2 for M128
    constexpr int N_SUB = 8; // 64 cols/warp
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..15
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2; // 0..3
    const int nw = warp_id & 3;  // 0..3
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 64;

    const int n_tiles = *d_num_tiles;
    const int N_BAND = nt256_per_band * N_TILE;
    const int total_tiles = n_tiles * nt256_per_band;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    // Dynamic SMEM: 64 KB overlays smOut[64][256] FP32 (2x fewer __threadfence()!) and smA+smB pipe!
    extern __shared__ uint8_t dyn_c4[];
    uint4* smA_base = reinterpret_cast<uint4*>(dyn_c4);                   // 2 * M_TILE * 4 u4 (16 KB / 8 KB)
    uint4* smB_base = smA_base + 2 * M_TILE * 4;                          // 2 * 256 * 2 u4 (16 KB)
    float* smOut    = reinterpret_cast<float*>(dyn_c4);                   // [CHUNK_ROWS, 256] (64 KB / 32 KB)
    __shared__ __align__(16) uint16_t smSFA[2][M_TILE];
    __shared__ __align__(16) uint16_t smSFB[2][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    const int ln_load = tid >> 1; // 0..255
    const int kb_load = tid & 1;  // 0..1
    const int sw_b_load = kb_load ^ ((ln_load >> 2) & 1);
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;

    while (true) {
        if (tid == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tile_id = sm_tile_id;
        if (tile_id >= total_tiles) break;

        const int wt = tile_id / nt256_per_band;
        const int nt_loc = tile_id - wt * nt256_per_band;
        const int nt = nt256_start + nt_loc;

        const int ei = tile_ei[wt];
        const int m_off = tile_moff[wt];
        const int e = active_exp[ei];
        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const int col_global = nt * N_TILE;
        const int col_band = nt_loc * N_TILE;

        if (tid < m_valid) {
            sm_tok[tid]  = __ldg(expert_rows + p0 + m_off + tid);
            sm_slot[tid] = __ldg(pair_slot + p0 + m_off + tid);
        }

        const uint8_t* w2_e = w2_ptrs[e];
        const uint8_t* s2_e = s2_ptrs[e];
        const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;
        const uint4* w2_row_base = reinterpret_cast<const uint4*>(
            w2_e + static_cast<size_t>(col_global + ln_load) * (K >> 1));

        auto issue_stage = [&](int stage, int ks_step) {
            const int kb0 = ks_step * 2;
            constexpr int A_U4 = M_TILE * 4;
            uint4* smA_st = smA_base + stage * (M_TILE * 4);
            uint4* smB_st = smB_base + stage * (N_TILE * 2);
            if (tid < A_U4) {
                const int mr = tid >> 2;
                const int c16 = tid & 3;
                const int sw = c16 ^ (mr & 3);
                if (mr < m_valid) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K + kb0 * 32);
                    dev_cp_async_16b_pol(&smA_st[mr * 4 + sw], src + c16, ef);
                } else {
                    smA_st[mr * 4 + sw] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            // ONLY out_fp32_band gets L2::evict_last -> W2 & act_fp8 ALWAYS stream with ef!
            dev_cp_async_16b_pol(&smB_st[ln_load * 2 + sw_b_load],
                                 w2_row_base + kb0 + kb_load, ef);
            if (tid < M_TILE) {
                smSFA[stage][tid] = (tid < m_valid)
                    ? __ldg(reinterpret_cast<const uint16_t*>(
                        act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS + kb0))
                    : 0x7F7Fu;
            }
            if (tid < N_TILE) {
                smSFB[stage][tid] = dev_read_2scales_u16(s2_e, o2_e, col_global + tid, kb0, K_BLKS);
            }
            dev_cp_async_commit();
        };

        float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        int cur = 0;
        issue_stage(0, 0);
        dev_cp_async_wait0();
        __syncthreads();

        #pragma unroll 1
        for (int ks_step = 0; ks_step < K_STEPS; ++ks_step) {
            const int nxt = cur ^ 1;
            if (ks_step + 1 < K_STEPS) issue_stage(nxt, ks_step + 1);

            const uint4* smA_c = smA_base + cur * (M_TILE * 4);
            const uint4* smB_c = smB_base + cur * (N_TILE * 2);

            uint32_t sfa_pk[M_SUB];
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                const int r0 = wm + mi * 16 + g;
                const int r1 = r0 + 8;
                sfa_pk[mi] = smSFA[cur][(t & 1) ? r1 : r0];
            }

            #pragma unroll
            for (int kb_in = 0; kb_in < 2; ++kb_in) {
                uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int ar = wm + mi * 16 + a_lane_r;
                    const int ac = kb_in * 2 + a_lane_c;
                    dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA_c[ar * 4 + (ac ^ (ar & 3))]);
                    sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
                }
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) {
                    const int col = wn + ni * 8 + g;
                    const int swb = kb_in ^ ((col >> 2) & 1);
                    const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 2 + swb]);
                    const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2))
                                      | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)) << 16);
                    uint32_t b0, b1;
                    dev_expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                    const uint32_t sfb_v = (smSFB[cur][col] >> (kb_in * 8)) & 0xFFu;
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        dev_mma_m16n8k32_e4m3_e2m1(
                            d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                            a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_v[mi], sfb_v);
                    }
                }
            }
            if (ks_step + 1 < K_STEPS) {
                dev_cp_async_wait0();
                __syncthreads();
            }
            cur = nxt;
        }
        __syncthreads();

        // Exact FP32 Batched 16-Warp Ticket-Ordered Canonical Epilogue (chunks of 64 rows for M128 -> 2x fewer fences!)
        constexpr int MW_ROWS = M_SUB * 16; // 32 for M128, 16 for M64
        constexpr int CHUNK_ROWS = (M_TILE >= 128) ? 64 : 32;
        constexpr int MW_PER_CHUNK = 2;
        for (int c_idx = 0; c_idx < M_WARPS / MW_PER_CHUNK; ++c_idx) {
            const int mwg0 = c_idx * MW_PER_CHUNK;
            const int r_base = mwg0 * MW_ROWS;
            const int chunk_valid = min(CHUNK_ROWS, max(0, m_valid - r_base));
            if (chunk_valid <= 0) break;

            if (mw >= mwg0 && mw < mwg0 + MW_PER_CHUNK) {
                const int lr_mw = (mw - mwg0) * MW_ROWS;
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int lr0 = lr_mw + mi * 16 + g;
                    const int lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int lc = wn + ni * 8 + t * 2;
                        if (lr0 < chunk_valid) {
                            smOut[lr0 * N_TILE + lc + 0] = d0[mi][ni];
                            smOut[lr0 * N_TILE + lc + 1] = d1[mi][ni];
                        }
                        if (lr1 < chunk_valid) {
                            smOut[lr1 * N_TILE + lc + 0] = d2[mi][ni];
                            smOut[lr1 * N_TILE + lc + 1] = d3[mi][ni];
                        }
                    }
                }
            }
            __syncthreads();

            bool any_done = false;
            #pragma unroll
            for (int r_step = 0; r_step < CHUNK_ROWS / 16; ++r_step) {
                const int lr = warp_id + r_step * 16;
                if (lr >= chunk_valid) break;
                any_done = true;
                const int tok = sm_tok[r_base + lr];
                const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt256_per_band + nt_loc;

                float4 v0 = reinterpret_cast<const float4*>(smOut + lr * N_TILE)[lane];
                float4 v1 = reinterpret_cast<const float4*>(smOut + lr * N_TILE)[lane + 32];

                if (lane == 0) {
                    while (dev_ld_acquire_gpu_u32(tptr) != slot) {}
                }
                __syncwarp();

                float4* f32_base = reinterpret_cast<float4*>(
                    out_fp32_band + static_cast<size_t>(tok) * N_BAND + col_band);

                if (slot == 0u) {
                    if (shared_out != nullptr) {
                        const float4* sh_base = reinterpret_cast<const float4*>(
                            shared_out + static_cast<size_t>(tok) * N + col_global);
                        const float4 s0 = dev_ld_f4_cg_pol(sh_base + lane, ef);
                        const float4 s1 = dev_ld_f4_cg_pol(sh_base + lane + 32, ef);
                        v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                        v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                        v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                        v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                    }
                    dev_st_f4_cg_pol(f32_base + lane,      v0, el);
                    dev_st_f4_cg_pol(f32_base + lane + 32, v1, el);
                } else if (slot < 5u) {
                    float4 a0 = dev_ld_f4_cg_pol(f32_base + lane,      el);
                    float4 a1 = dev_ld_f4_cg_pol(f32_base + lane + 32, el);
                    a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                    a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                    a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                    a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                    dev_st_f4_cg_pol(f32_base + lane,      a0, el);
                    dev_st_f4_cg_pol(f32_base + lane + 32, a1, el);
                } else {
                    float4 a0 = dev_ld_f4_cg_pol(f32_base + lane,      ef);
                    float4 a1 = dev_ld_f4_cg_pol(f32_base + lane + 32, ef);
                    a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                    a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                    a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                    a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                    const int dst_stride = (out_row_stride > 0) ? out_row_stride : N;
                    float4* dst = reinterpret_cast<float4*>(
                        moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base));
                    dev_st_f4_cg_pol(dst + lane,      a0, ef);
                    dev_st_f4_cg_pol(dst + lane + 32, a1, ef);
                }
            }

            if (any_done) {
                __threadfence();
                __syncwarp();
                if (lane == 0) {
                    #pragma unroll
                    for (int r_step = 0; r_step < CHUNK_ROWS / 16; ++r_step) {
                        const int lr = warp_id + r_step * 16;
                        if (lr >= chunk_valid) break;
                        const int tok = sm_tok[r_base + lr];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                        uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt256_per_band + nt_loc;
                        dev_st_release_gpu_u32(tptr, (slot == 5u) ? 0u : (slot + 1u));
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
    }
}

// ============================================================================
// Pass 6D PATH C4-K128 (K_STEP=128 Coalesced + Register-Hoisted Hybrid s2 Scales +
//   L2-Hot Shared-Band + No-Fence-On-Slot5 + Backoff Ticket-Ordered Canonical W2!):
//   - M_TILE(64 or 128) x N_TILE=256 x K_STEP=128 (4 full + 1 tail=64 -> 5 steps vs 9!)
//   - 128B full cache-line act_fp8 loads + 64B W2 loads, ALL ef -> protects L2 out_fp32_band!
//   - Register-hoisted hybrid s2 scales: 100% of mode1/mode2 scales loaded ONCE per tile!
//   - Optional shared_in_band=true: shared_w2 pre-fills L2-hot out_fp32_band (0 DRAM round-trip!)
//   - No __threadfence() on slot==5 DRAM stores + __nanosleep(256) spin backoff -> 0-ULP bit-exact!
// ============================================================================
template <int M_TILE, int K_DIM = 576>
__global__ __launch_bounds__(512, 1) void rt_moe_prefill_w2_c4_k128_kernel(
    const uint8_t* __restrict__ act_fp8,       // [M*6, 576]
    const uint8_t* __restrict__ act_scale,     // [M*6, 18]
    const int32_t* __restrict__ expert_rows,   // [M*6] -> token m
    const uint8_t* __restrict__ pair_slot,     // [M*6] -> canonical slot 0..5
    const int32_t* __restrict__ expert_offs,   // [385]
    const int32_t* __restrict__ active_exp,    // [384]
    const int32_t* __restrict__ tile_ei,       // [2048] monotonic-ei work queue
    const int32_t* __restrict__ tile_moff,     // [2048]
    const int32_t* __restrict__ d_num_tiles,   // [1]
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const float* __restrict__ shared_out,      // [M, 5120] FP32 (nullable)
    float* __restrict__ out_fp32_band,         // [M, N_BAND] L2-hot FP32 (<= 16.78 MB < 24 MB L2!)
    uint32_t* __restrict__ ticket_band,        // [M, nt256_per_band] self-resetting to 0!
    float* __restrict__ moe_out_f32,           // [M, out_row_stride] exact FP32 output!
    uint32_t* __restrict__ work_ctr,           // [1] monotonic tile counter
    int N, int nt256_start, int nt256_per_band,
    int out_row_stride = 0, int out_col_base = 0,
    bool shared_in_band = false
) {
    constexpr int N_TILE = 256;
    constexpr int K = K_DIM;
    constexpr int K_BLKS = K_DIM >> 5;
    constexpr int K_STEPS = (K_BLKS + 3) / 4; // 3 for 384, 5 for 576
    constexpr bool HAS_HALF_TAIL = (K_BLKS % 4) != 0;
    constexpr int M_WARPS = 4;
    constexpr int M_SUB = M_TILE / (M_WARPS * 16); // 1 for M64, 2 for M128
    constexpr int N_SUB = 8; // 64 cols/warp
    static_assert(M_TILE == 64 || M_TILE == 128);
    static_assert(K_DIM == 384 || K_DIM == 576);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5; // 0..15
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 2; // 0..3
    const int nw = warp_id & 3;  // 0..3
    const int wm = mw * (M_SUB * 16);
    const int wn = nw * 64;

    const int n_tiles = *d_num_tiles;
    const int N_BAND = nt256_per_band * N_TILE;
    const int total_tiles = n_tiles * nt256_per_band;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    // Dynamic SMEM: M128 -> 65,536 B (smA 32KB + smB 32KB overlaid with smOut[64][256] 64KB)
    //               M64  -> 49,152 B (smA 16KB + smB 32KB overlaid with smOut[32][256] 32KB)
    extern __shared__ uint8_t dyn_k128[];
    uint4* smA_base = reinterpret_cast<uint4*>(dyn_k128);
    uint4* smB_base = smA_base + 2 * M_TILE * 8;
    float* smOut    = reinterpret_cast<float*>(dyn_k128);
    __shared__ __align__(16) uint32_t smSFA[2][M_TILE];
    __shared__ __align__(16) uint32_t smSFB[2][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int dst_stride = (out_row_stride > 0) ? out_row_stride : N;

    while (true) {
        if (tid == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tile_id = sm_tile_id;
        if (tile_id >= total_tiles) break;

        const int wt = tile_id / nt256_per_band;
        const int nt_loc = tile_id - wt * nt256_per_band;
        const int nt = nt256_start + nt_loc;

        const int ei = tile_ei[wt];
        const int m_off = tile_moff[wt];
        const int e = active_exp[ei];
        const int p0 = expert_offs[ei];
        const int p1 = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        const int m_valid = min(M_TILE, m_cnt - m_off);
        const int col_global = nt * N_TILE;
        const int col_band = nt_loc * N_TILE;

        if (tid < m_valid) {
            sm_tok[tid]  = __ldg(expert_rows + p0 + m_off + tid);
            sm_slot[tid] = __ldg(pair_slot + p0 + m_off + tid);
        }

        const uint8_t* w2_e = w2_ptrs[e];
        const uint8_t* s2_e = s2_ptrs[e];
        const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;

        // Hoist ALL 18 s2 hybrid scales ONCE per tile into registers (ZERO global loads inside K-loop for mode1/mode2!)
        const uint8_t* sp2_row = nullptr;
        uint8_t mode2_row = 0u, base2_row = 0u;
        uint32_t s2_bits_lo = 0u, s2_bits_hi = 0u;
        if (tid < N_TILE) {
            const int sc_col = col_global + tid;
            if (o2_e == nullptr) {
                sp2_row = s2_e + static_cast<size_t>(sc_col) * K_BLKS;
                mode2_row = 255u;
            } else {
                sp2_row = s2_e + __ldg(o2_e + sc_col);
                mode2_row = __ldg(sp2_row);
                if (mode2_row == 1u) {
                    base2_row = __ldg(sp2_row + 1);
                    s2_bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                               | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8);
                    if constexpr (K_BLKS == 18) {
                        s2_bits_lo |= (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16);
                    }
                } else if (mode2_row == 2u) {
                    base2_row = __ldg(sp2_row + 1);
                    s2_bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                               | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                               | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16);
                    if constexpr (K_BLKS == 18) {
                        s2_bits_lo |= (static_cast<uint32_t>(__ldg(sp2_row + 5)) << 24);
                        s2_bits_hi  = static_cast<uint32_t>(__ldg(sp2_row + 6));
                    }
                }
            }
        }

        auto issue_stage = [&](int stage, int ks_step) {
            const int kb0 = ks_step * 4;
            const bool is_full = !HAS_HALF_TAIL || (ks_step < K_STEPS - 1);
            uint4* smA_st = smA_base + stage * (M_TILE * 8);
            uint4* smB_st = smB_base + stage * (N_TILE * 4);

            // A: M_TILE x 8 u4 (128B full cache lines!) for ks<4, M_TILE x 4 u4 for ks==4
            const int a_tot = is_full ? (M_TILE * 8) : (M_TILE * 4);
            #pragma unroll 1
            for (int u = tid; u < a_tot; u += 512) {
                const int mr = is_full ? (u >> 3) : (u >> 2);
                const int c16 = is_full ? (u & 7) : (u & 3);
                const int sw = c16 ^ (mr & 7);
                if (mr < m_valid) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K + kb0 * 32);
                    dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, ef);
                } else {
                    smA_st[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            // B: 256 x 4 u4 (64B/row) for ks<4, 256 x 2 u4 for ks==4; ALL ef protects out_fp32_band!
            const int b_tot = is_full ? (N_TILE * 4) : (N_TILE * 2);
            #pragma unroll 1
            for (int u = tid; u < b_tot; u += 512) {
                const int ln = is_full ? (u >> 2) : (u >> 1);
                const int c16 = is_full ? (u & 3) : (u & 1);
                const int sw = c16 ^ ((ln >> 1) & 3);
                const uint4* src = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(col_global + ln) * (K >> 1)) + kb0 + c16;
                dev_cp_async_16b_pol(&smB_st[ln * 4 + sw], src, ef);
            }
            dev_cp_async_commit();

            if (tid < M_TILE) {
                if (tid < m_valid) {
                    const uint8_t* p = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS + kb0;
                    uint32_t s0 = __ldg(p + 0);
                    uint32_t s1 = __ldg(p + 1);
                    uint32_t s2 = is_full ? __ldg(p + 2) : 127u;
                    uint32_t s3 = is_full ? __ldg(p + 3) : 127u;
                    smSFA[stage][tid] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                } else {
                    smSFA[stage][tid] = 0x7F7F7F7Fu;
                }
            }
            if (tid < N_TILE) {
                uint32_t packed_sf = 0x7F7F7F7Fu;
                if (mode2_row == 1u) {
                    const uint32_t b = base2_row;
                    const uint32_t bits = (s2_bits_lo >> kb0) & 0x0Fu;
                    uint32_t s0 = b + ((bits >> 0) & 1u);
                    uint32_t s1 = b + ((bits >> 1) & 1u);
                    uint32_t s2 = is_full ? (b + ((bits >> 2) & 1u)) : 127u;
                    uint32_t s3 = is_full ? (b + ((bits >> 3) & 1u)) : 127u;
                    packed_sf = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                } else if (mode2_row == 2u) {
                    const uint32_t b = base2_row;
                    const uint32_t bv = is_full ? ((s2_bits_lo >> (ks_step * 8)) & 0xFFu) : s2_bits_hi;
                    uint32_t s0 = b + ((bv >> 0) & 3u);
                    uint32_t s1 = b + ((bv >> 2) & 3u);
                    uint32_t s2 = is_full ? (b + ((bv >> 4) & 3u)) : 127u;
                    uint32_t s3 = is_full ? (b + ((bv >> 6) & 3u)) : 127u;
                    packed_sf = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                } else {
                    const uint8_t* p = (mode2_row == 255u) ? (sp2_row + kb0) : (sp2_row + 1 + kb0);
                    uint32_t s0 = __ldg(p + 0);
                    uint32_t s1 = __ldg(p + 1);
                    uint32_t s2 = is_full ? __ldg(p + 2) : 127u;
                    uint32_t s3 = is_full ? __ldg(p + 3) : 127u;
                    packed_sf = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
                smSFB[stage][tid] = packed_sf;
            }
        };

        float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        const bool warp_active = (wm < m_valid);
        int cur = 0;
        issue_stage(0, 0);
        dev_cp_async_wait0();
        __syncthreads();

        #pragma unroll 1
        for (int ks_step = 0; ks_step < K_STEPS; ++ks_step) {
            const int nxt = cur ^ 1;
            if (ks_step + 1 < K_STEPS) issue_stage(nxt, ks_step + 1);

            if (warp_active) {
                const uint4* smA_c = smA_base + cur * (M_TILE * 8);
                const uint4* smB_c = smB_base + cur * (N_TILE * 4);

                uint32_t sfa_pk[M_SUB];
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int r0 = wm + mi * 16 + g;
                    const int r1 = r0 + 8;
                    sfa_pk[mi] = smSFA[cur][(t & 1) ? r1 : r0];
                }

                const int nkb = (!HAS_HALF_TAIL || ks_step < K_STEPS - 1) ? 4 : 2;
                for (int kb_in = 0; kb_in < nkb; ++kb_in) {
                    uint32_t a0[M_SUB], a1[M_SUB], a2[M_SUB], a3[M_SUB], sfa_v[M_SUB];
                    #pragma unroll
                    for (int mi = 0; mi < M_SUB; ++mi) {
                        const int ar = wm + mi * 16 + a_lane_r;
                        const int ac = kb_in * 2 + a_lane_c;
                        dev_ldmatrix_x4(a0[mi], a1[mi], a2[mi], a3[mi], &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                        sfa_v[mi] = (sfa_pk[mi] >> (kb_in * 8)) & 0xFFu;
                    }
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int col = wn + ni * 8 + g;
                        const int swb = kb_in ^ ((col >> 1) & 3);
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 4 + swb]);
                        const uint32_t pk = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2))
                                          | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)) << 16);
                        uint32_t b0, b1;
                        dev_expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        const uint32_t sfb_v = (smSFB[cur][col] >> (kb_in * 8)) & 0xFFu;
                        #pragma unroll
                        for (int mi = 0; mi < M_SUB; ++mi) {
                            dev_mma_m16n8k32_e4m3_e2m1(
                                d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                                a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa_v[mi], sfb_v);
                        }
                    }
                }
            }
            if (ks_step + 1 < K_STEPS) {
                dev_cp_async_wait0();
                __syncthreads();
            }
            cur = nxt;
        }
        __syncthreads();

        // Exact FP32 Batched 16-Warp Ticket-Ordered Canonical Epilogue
        // (NO __threadfence() on slot==5 DRAM writes + __nanosleep(256) spin backoff!)
        constexpr int MW_ROWS = M_SUB * 16; // 32 for M128, 16 for M64
        constexpr int CHUNK_ROWS = (M_TILE >= 128) ? 64 : 32;
        constexpr int MW_PER_CHUNK = 2;
        for (int c_idx = 0; c_idx < M_WARPS / MW_PER_CHUNK; ++c_idx) {
            const int mwg0 = c_idx * MW_PER_CHUNK;
            const int r_base = mwg0 * MW_ROWS;
            const int chunk_valid = min(CHUNK_ROWS, max(0, m_valid - r_base));
            if (chunk_valid <= 0) break;

            if (mw >= mwg0 && mw < mwg0 + MW_PER_CHUNK) {
                const int lr_mw = (mw - mwg0) * MW_ROWS;
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int lr0 = lr_mw + mi * 16 + g;
                    const int lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int lc = wn + ni * 8 + t * 2;
                        if (lr0 < chunk_valid) {
                            smOut[lr0 * N_TILE + lc + 0] = d0[mi][ni];
                            smOut[lr0 * N_TILE + lc + 1] = d1[mi][ni];
                        }
                        if (lr1 < chunk_valid) {
                            smOut[lr1 * N_TILE + lc + 0] = d2[mi][ni];
                            smOut[lr1 * N_TILE + lc + 1] = d3[mi][ni];
                        }
                    }
                }
            }
            __syncthreads();

            bool need_fence = false;
            #pragma unroll
            for (int r_step = 0; r_step < CHUNK_ROWS / 16; ++r_step) {
                const int lr = warp_id + r_step * 16;
                if (lr >= chunk_valid) break;
                const int tok = sm_tok[r_base + lr];
                const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt256_per_band + nt_loc;

                float4 v0 = reinterpret_cast<const float4*>(smOut + lr * N_TILE)[lane];
                float4 v1 = reinterpret_cast<const float4*>(smOut + lr * N_TILE)[lane + 32];

                if (lane == 0) {
                    while (dev_ld_acquire_gpu_u32(tptr) != slot) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                        __nanosleep(256u);
#endif
                    }
                }
                __syncwarp();

                float4* f32_base = reinterpret_cast<float4*>(
                    out_fp32_band + static_cast<size_t>(tok) * N_BAND + col_band);

                if (slot == 0u) {
                    need_fence = true;
                    if (shared_in_band) {
                        const float4 s0 = dev_ld_f4_cg_pol(f32_base + lane,      el);
                        const float4 s1 = dev_ld_f4_cg_pol(f32_base + lane + 32, el);
                        v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                        v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                        v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                        v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                    } else if (shared_out != nullptr) {
                        const float4* sh_base = reinterpret_cast<const float4*>(
                            shared_out + static_cast<size_t>(tok) * N + col_global);
                        const float4 s0 = dev_ld_f4_cg_pol(sh_base + lane, ef);
                        const float4 s1 = dev_ld_f4_cg_pol(sh_base + lane + 32, ef);
                        v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                        v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                        v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                        v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                    }
                    dev_st_f4_cg_pol(f32_base + lane,      v0, el);
                    dev_st_f4_cg_pol(f32_base + lane + 32, v1, el);
                } else if (slot < 5u) {
                    need_fence = true;
                    float4 a0 = dev_ld_f4_cg_pol(f32_base + lane,      el);
                    float4 a1 = dev_ld_f4_cg_pol(f32_base + lane + 32, el);
                    a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                    a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                    a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                    a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                    dev_st_f4_cg_pol(f32_base + lane,      a0, el);
                    dev_st_f4_cg_pol(f32_base + lane + 32, a1, el);
                } else {
                    float4 a0 = dev_ld_f4_cg_pol(f32_base + lane,      ef);
                    float4 a1 = dev_ld_f4_cg_pol(f32_base + lane + 32, ef);
                    a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                    a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                    a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                    a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                    float4* dst = reinterpret_cast<float4*>(
                        moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base));
                    dev_st_f4_cg_pol(dst + lane,      a0, ef);
                    dev_st_f4_cg_pol(dst + lane + 32, a1, ef);
                    if (lane == 0) *tptr = 0u;
                }
            }

            if (need_fence) {
                __threadfence();
                __syncwarp();
                if (lane == 0) {
                    #pragma unroll
                    for (int r_step = 0; r_step < CHUNK_ROWS / 16; ++r_step) {
                        const int lr = warp_id + r_step * 16;
                        if (lr >= chunk_valid) break;
                        const int tok = sm_tok[r_base + lr];
                        const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                        if (slot < 5u) {
                            uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * nt256_per_band + nt_loc;
                            dev_st_release_gpu_u32(tptr, slot + 1u);
                        }
                    }
                }
            }
            __syncthreads();
        }
        __syncthreads();
    }
}
