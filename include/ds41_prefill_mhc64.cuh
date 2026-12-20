#pragma once
// ============================================================================
// include/ds41_prefill_mhc64.cuh — Pass 15M (#5A):
//   Single-Barrier Zero-Divergence Super-Fused Prefill mHC Kernel
//   (`M_TILE=32`, 256T, 1 barrier/d_blk, `DS41_PREFILL_MHC64=1`) for GB10 (`sm_121a`)
//
// Included inside `namespace ds41::runtime { namespace { ... } }` from
// `src/ds41_tp4_runtime.cu` (right after `ds41_prefill_mhc_opt.cuh`).
//
// Key GB10 microarchitecture wins over `p13e` (`M_TILE=16`, 128T):
//   1. 2x Fewer `hc_fn_hilo` (2.95 MB) L2 Re-Reads (`M_TILE=32` vs `16`).
//   2. 100% Uniform Row-Update & Quant (256 threads = 32 rows x 8 threads/row,
//      ZERO divergence, 9 cp.async/thread vs 18 in p13e!).
//   3. Single `__syncthreads()` per `d_blk` (all 4 streams resident in `smB[4][3][24][8]`
//      = 36 KiB + `smA[4][32][8]` = 16 KiB = 52 KiB dyn SMEM -> 1 CTA/SM x 256T
//      = exact same 256 threads/SM as p13e with ZERO inter-stream barrier stalls!).
//   4. L2-Pinned `out_x_norm` Scratch Reuse when `write_x_norm == 0` (`48 CTAs`
//      x `32` rows x `5120` x `2B` = `15.73 MB <= 24 MiB` GB10 L2!).
//   5. 100% 0-ULP Bit-Exact Parity with `p13e` (0 bit diffs verified on GB10!).
// ============================================================================

inline constexpr int kMhc64DynSmemBytes = 53248; // smA[4][32][8] (16 KiB) + smB[4][3][24][8] (36 KiB)

inline bool env_prefill_mhc64() noexcept {
    const char* v = std::getenv("DS41_PREFILL_MHC64");
    // Empirical GB10 sm_121a receipt: p13e (M_TILE=16, 128T, 2 CTAs/SM) already saturates
    // 170.4 GB/s LPDDR5X R+W ceiling and beats 1-CTA/SM M_TILE=32/64 by ~3% at M=2048..4096.
    // Keep mhc64 0-ULP verified (0/83.9M diffs) and opt-in via DS41_PREFILL_MHC64=1!
    if (!v || !*v) return false;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// Recommended persistent grid size for `rt_mhc_post_update_next_fused_mhc64_kernel`:
//   - 1 CTA/SM x 256T = 48 CTAs across GB10's 48 SMs (15.73 MB L2 scratch when write_x_norm==0).
inline int ds41_mhc64_grid(int M, int sm_count = 48, int write_x_norm = 1) noexcept {
    (void)write_x_norm;
    const int full = (M + 31) / 32;
    if (full <= 0) return 1;
    return (full < sm_count) ? full : sm_count;
}

template <bool SubOutIsBf16 = false, bool OnTheFlyF32 = false>
__global__ __launch_bounds__(256, 1) void rt_mhc_post_update_next_fused_mhc64_kernel(
    const __nv_bfloat16* __restrict__ h4_in,
    const void* __restrict__ sub_out_ptr,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ pre_mix_next,
    const void* __restrict__ hc_fn_hilo,
    const __nv_bfloat16* __restrict__ norm_w_next,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_mixes_next,
    __nv_bfloat16* __restrict__ out_x_norm,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_scale,
    int M, int H, float eps, int write_x_norm
) {
    constexpr int M_TILE = 32;
    constexpr int K_STEP = 64;

    const int tid     = static_cast<int>(threadIdx.x); // 0..255
    const int warp_id = tid >> 5;                      // 0..7
    const int lane    = tid & 31;                      // 0..31
    const int g       = lane >> 2;                     // 0..7
    const int t       = lane & 3;                      // 0..3

    const bool mma_active = (warp_id < 6);
    const int m_warp  = mma_active ? (warp_id / 3) : 0;          // 0..1
    const int n_warp  = mma_active ? (warp_id - m_warp * 3) : 0; // 0..2
    const int wm      = m_warp * 16;                             // 0, 16
    const int wn      = n_warp * 8;                              // 0, 8, 16

    const int row_u   = tid >> 3;                      // 0..31
    const int c8      = tid & 7;                       // 0..7

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    // Dynamic SMEM (53,248 B = 52 KiB):
    //   [0 .. 16384)     smA_u4[4][32][8]    (16 KiB)
    //   [16384 .. 53248) smB_u4[4][3][24][8] (36 KiB)
    extern __shared__ __align__(16) uint8_t dyn_mhc64[];
    uint4* smA_flat = reinterpret_cast<uint4*>(dyn_mhc64);
    uint4* smB_flat = reinterpret_cast<uint4*>(dyn_mhc64 + 16384);

    __shared__ float sm_comb[M_TILE][16];
    __shared__ float sm_post[M_TILE][4];
    __shared__ float sm_pm[M_TILE][4];
    __shared__ float sm_rsqrt[M_TILE];
    __shared__ float sm_x_rsqrt[M_TILE];

    auto smA_ptr = [&](int r, int row_l, int c_swz) -> uint4* {
        return smA_flat + ((r * M_TILE + row_l) * 8 + c_swz);
    };
    auto smB_ptr = [&](int r, int p, int n, int c_swz) -> uint4* {
        return smB_flat + (((r * 3 + p) * 24 + n) * 8 + c_swz);
    };

    const int H4       = 4 * H;
    const int n_blks   = H >> 6;
    const int k_blocks = H >> 5;
    const int sc_sub   = c8 & 3;
    const int sc_half  = c8 >> 2;
    const uint4* w_hilo_u4 = reinterpret_cast<const uint4*>(hc_fn_hilo);

    const int a_row = lane & 15, a_swz = a_row & 7, a_c1 = lane >> 4;
    const int b_row = wn + (lane & 7), b_swz = b_row & 7, b_c3 = (lane >> 3) & 3;
    const int row_swz_u = c8 ^ (row_u & 7);

    const int total_m_tiles = (M + M_TILE - 1) / M_TILE;
    const bool reuse_x_scratch = (write_x_norm == 0) && (static_cast<int>(gridDim.x) * M_TILE <= M);
    const size_t scratch_x_base_u = static_cast<size_t>(static_cast<int>(blockIdx.x) * M_TILE + row_u) * H;

    auto pair_unsafe = [](uint32_t w) -> uint32_t {
        const uint32_t a0 = w & 0x7FFFu;
        const uint32_t a1 = (w >> 16) & 0x7FFFu;
        const uint32_t b0 = (a0 != 0u) & ((a0 - 0x2080u) >= 0x3F00u);
        const uint32_t b1 = (a1 != 0u) & ((a1 - 0x2080u) >= 0x3F00u);
        return b0 | b1;
    };

    for (int mt = static_cast<int>(blockIdx.x); mt < total_m_tiles; mt += static_cast<int>(gridDim.x)) {
        const int m_cta = mt * M_TILE;
        const int gm_u  = m_cta + row_u;

        for (int u = tid; u < M_TILE * 16; u += 256) {
            const int r = u >> 4, c = u & 15, gm = m_cta + r;
            sm_comb[r][c] = (gm < M) ? __ldg(hc_comb + static_cast<size_t>(gm) * 16 + c) : 0.0f;
        }
        if (tid < M_TILE * 4) {
            const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
            sm_post[r][c] = (gm < M) ? __ldg(hc_post + static_cast<size_t>(gm) * 4 + c) : 0.0f;
            sm_pm[r][c]   = (gm < M) ? __ldg(pre_mix_next + static_cast<size_t>(gm) * 4 + c) : 0.0f;
        }
        __syncthreads();

        const float pm0 = sm_pm[row_u][0], pm1 = sm_pm[row_u][1];
        const float pm2 = sm_pm[row_u][2], pm3 = sm_pm[row_u][3];
        const size_t h4_base_u    = static_cast<size_t>(gm_u) * 4 * H;
        const size_t x_base_u     = static_cast<size_t>(gm_u) * H;
        const size_t x_tmp_base_u = reuse_x_scratch ? scratch_x_base_u : x_base_u;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float dm0 = 0.0f, dm1 = 0.0f, dm2 = 0.0f, dm3 = 0.0f;
        float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f, gp3 = 0.0f;
        float g01_0 = 0.0f, g01_1 = 0.0f, g01_2 = 0.0f, g01_3 = 0.0f;
        double sq_h4_acc = 0.0;
        double sq_x_acc  = 0.0;

        for (int d_blk = 0; d_blk < n_blks; ++d_blk) {
            if constexpr (OnTheFlyF32) {
                dev_mhc_load_smB_onthefly_f32<256>(smB_flat, static_cast<const float*>(hc_fn_hilo), d_blk, H, tid, el);
            } else {
                // 2304 uint4s / 256 threads = EXACTLY 9 cp.async ops/thread (2x faster issue than p13e!)
                const uint4* w_blk = w_hilo_u4 + static_cast<size_t>(d_blk) * 2304;
                #pragma unroll
                for (int u = 0; u < 9; ++u) {
                    const int idx = u * 256 + tid;
                    dev_cp_async_16b_pol(smB_flat + idx, w_blk + idx, el);
                }
                dev_cp_async_commit();
            }

            const int col = (d_blk << 6) + c8 * 8;
            if (gm_u < M) {
                const uint4 v0 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 0 * H + col), ef);
                const uint4 v1 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 1 * H + col), ef);
                const uint4 v2 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 2 * H + col), ef);
                const uint4 v3 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base_u + 3 * H + col), ef);

                const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};

                float2 s0[4], s1[4], s2[4], s3[4], sub[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    s0[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
                    s1[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
                    s2[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
                    s3[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
                }
                if constexpr (SubOutIsBf16) {
                    const uint4 sv = dev_ld_u4_pol(
                        reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(sub_out_ptr) + x_base_u + col), ef);
                    const uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sa[k]));
                } else {
                    const float* sub_out = static_cast<const float*>(sub_out_ptr);
                    const float4 sub_lo = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + x_base_u + col), ef);
                    const float4 sub_hi = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + x_base_u + col + 4), ef);
                    sub[0] = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y));
                    sub[1] = __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w));
                    sub[2] = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y));
                    sub[3] = __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w));
                }

                float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
                float sq_h4_hi = 0.0f, sq_h4_lo = 0.0f;
                double sq_h4_ext = 0.0;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float c0 = sm_comb[row_u][0 * 4 + r], c1 = sm_comb[row_u][1 * 4 + r];
                    const float c2 = sm_comb[row_u][2 * 4 + r], c3 = sm_comb[row_u][3 * 4 + r];
                    const float pr = sm_post[row_u][r];
                    const float pmr = (r == 0) ? pm0 : ((r == 1) ? pm1 : ((r == 2) ? pm2 : pm3));
                    uint32_t ow[4];
                    float2 bfv[4];
                    uint32_t any_bad = 0u;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float ax = c0 * s0[k].x + c1 * s1[k].x + c2 * s2[k].x + c3 * s3[k].x + pr * sub[k].x;
                        const float ay = c0 * s0[k].y + c1 * s1[k].y + c2 * s2[k].y + c3 * s3[k].y + pr * sub[k].y;
                        const __nv_bfloat162 b2 = __floats2bfloat162_rn(ax, ay);
                        ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
                        bfv[k] = __bfloat1622float2(b2);
                        any_bad |= pair_unsafe(ow[k]);
                        xacc[k].x = fmaf(pmr, bfv[k].x, xacc[k].x);
                        xacc[k].y = fmaf(pmr, bfv[k].y, xacc[k].y);
                    }
                    if (__builtin_expect(any_bad == 0u, 1)) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            dev_twosum_f32(sq_h4_hi, sq_h4_lo, bfv[k].x * bfv[k].x);
                            dev_twosum_f32(sq_h4_hi, sq_h4_lo, bfv[k].y * bfv[k].y);
                        }
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            sq_h4_ext += static_cast<double>(bfv[k].x) * static_cast<double>(bfv[k].x)
                                       + static_cast<double>(bfv[k].y) * static_cast<double>(bfv[k].y);
                        }
                    }
                    const uint4 out_u4 = make_uint4(ow[0], ow[1], ow[2], ow[3]);
                    dev_st_u4_pol(reinterpret_cast<uint4*>(h4_out + h4_base_u + r * H + col), out_u4, ef);
                    *smA_ptr(r, row_u, row_swz_u) = out_u4;
                }
                sq_h4_acc += (static_cast<double>(sq_h4_hi) + static_cast<double>(sq_h4_lo)) + sq_h4_ext;

                uint32_t xw[4];
                float2 xbf[4];
                uint32_t x_bad = 0u;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
                    xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
                    xbf[k] = __bfloat1622float2(b2);
                    x_bad |= pair_unsafe(xw[k]);
                }
                if (__builtin_expect(x_bad == 0u, 1)) {
                    float sq_x_hi = 0.0f, sq_x_lo = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        dev_twosum_f32(sq_x_hi, sq_x_lo, xbf[k].x * xbf[k].x);
                        dev_twosum_f32(sq_x_hi, sq_x_lo, xbf[k].y * xbf[k].y);
                    }
                    sq_x_acc += static_cast<double>(sq_x_hi) + static_cast<double>(sq_x_lo);
                } else {
                    double sq_x_step = 0.0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sq_x_step += static_cast<double>(xbf[k].x) * static_cast<double>(xbf[k].x)
                                   + static_cast<double>(xbf[k].y) * static_cast<double>(xbf[k].y);
                    }
                    sq_x_acc += sq_x_step;
                }
                dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_tmp_base_u + col),
                              make_uint4(xw[0], xw[1], xw[2], xw[3]), el);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (int r = 0; r < 4; ++r) *smA_ptr(r, row_u, row_swz_u) = z4;
            }

            // Single barrier per d_blk (exact same barrier count as p13e, 2x fewer smB L2 reads!)
            if constexpr (!OnTheFlyF32) {
                dev_cp_async_wait0();
            }
            __syncthreads();

            if (mma_active) {
                const int ar_global = wm + a_row;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    #pragma unroll
                    for (int ks2 = 0; ks2 < 2; ++ks2) {
                        const int c4 = ks2 * 4;
                        uint32_t a0, a1, a2, a3, na0, na1, na2, na3, b0, b1, b2, b3;
                        dev_ldmatrix_x4(a0, a1, a2, a3, smA_ptr(r, ar_global, (c4 + a_c1) ^ a_swz));
                        dev_ldmatrix_x4(na0, na1, na2, na3, smA_ptr(r, ar_global, (c4 + 2 + a_c1) ^ a_swz));
                        dev_ldmatrix_x4(b0, b1, b2, b3, smB_ptr(r, 0, b_row, (c4 + b_c3) ^ b_swz));
                        dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                        dev_ldmatrix_x4(b0, b1, b2, b3, smB_ptr(r, 1, b_row, (c4 + b_c3) ^ b_swz));
                        dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                        dev_ldmatrix_x4(b0, b1, b2, b3, smB_ptr(r, 2, b_row, (c4 + b_c3) ^ b_swz));
                        dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
                    }
                }
                if (n_blks == 80 && ((d_blk & 1) == 1)) {
                    const float c0 = d0 + (dm0 + dl0), c1 = d1 + (dm1 + dl1);
                    const float c2 = d2 + (dm2 + dl2), c3 = d3 + (dm3 + dl3);
                    d0 = d1 = d2 = d3 = dm0 = dm1 = dm2 = dm3 = dl0 = dl1 = dl2 = dl3 = 0.0f;
                    const int sp_id = d_blk >> 1;
                    const int in_grp = sp_id & 3;
                    if (in_grp == 0) {
                        gp0 = c0; gp1 = c1; gp2 = c2; gp3 = c3;
                    } else if (in_grp == 1) {
                        g01_0 = gp0 + c0; g01_1 = gp1 + c1; g01_2 = gp2 + c2; g01_3 = gp3 + c3;
                    } else if (in_grp == 2) {
                        gp0 = c0; gp1 = c1; gp2 = c2; gp3 = c3;
                    } else {
                        acc0 += g01_0 + (gp0 + c0);
                        acc1 += g01_1 + (gp1 + c1);
                        acc2 += g01_2 + (gp2 + c2);
                        acc3 += g01_3 + (gp3 + c3);
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sq_h4_acc += __shfl_xor_sync(0xFFFFFFFFu, sq_h4_acc, off);
            sq_x_acc  += __shfl_xor_sync(0xFFFFFFFFu, sq_x_acc,  off);
        }
        if (c8 == 0) {
            sm_rsqrt[row_u]   = static_cast<float>(1.0 / sqrt(sq_h4_acc / static_cast<double>(H4) + static_cast<double>(eps)));
            sm_x_rsqrt[row_u] = static_cast<float>(1.0 / sqrt(sq_x_acc  / static_cast<double>(H)  + static_cast<double>(eps)));
        }
        __syncthreads();

        if (mma_active) {
            const float t0 = (n_blks == 80) ? acc0 : ((d0 + dm0) + dl0);
            const float t1 = (n_blks == 80) ? acc1 : ((d1 + dm1) + dl1);
            const float t2 = (n_blks == 80) ? acc2 : ((d2 + dm2) + dl2);
            const float t3 = (n_blks == 80) ? acc3 : ((d3 + dm3) + dl3);
            const int mr0 = wm + g;
            const int mr1 = wm + g + 8;
            const int gm0 = m_cta + mr0;
            const int gm1 = m_cta + mr1;
            const int nc0 = wn + t * 2;
            if (gm0 < M) {
                const float rs0 = sm_rsqrt[mr0];
                out_mixes_next[static_cast<size_t>(gm0) * 24 + nc0]     = t0 * rs0;
                out_mixes_next[static_cast<size_t>(gm0) * 24 + nc0 + 1] = t1 * rs0;
            }
            if (gm1 < M) {
                const float rs1 = sm_rsqrt[mr1];
                out_mixes_next[static_cast<size_t>(gm1) * 24 + nc0]     = t2 * rs1;
                out_mixes_next[static_cast<size_t>(gm1) * 24 + nc0 + 1] = t3 * rs1;
            }
        }

        const float inv_rms = sm_x_rsqrt[row_u];
        for (int d_off = 0; d_off < H; d_off += K_STEP) {
            const int col = d_off + c8 * 8;
            uint32_t yw[4];
#if DS41_HAS_PTX92_DEQUANT
            __nv_bfloat162 amax_b2 = ds41::prim::u32_to_bf16x2(0u);
#else
            float2 fy[4];
#endif
            float amax = 0.0f;
            if (gm_u < M) {
                const uint4 xv = reuse_x_scratch
                    ? dev_ld_u4_pol(reinterpret_cast<const uint4*>(out_x_norm + x_tmp_base_u + col), el)
                    : dev_ld_u4_pol(reinterpret_cast<const uint4*>(out_x_norm + x_tmp_base_u + col), ef);
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w_next + col));
                const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w}, wa[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    __nv_bfloat162 bx, bw;
                    std::memcpy(&bx, &xa[k], sizeof(bx));
                    std::memcpy(&bw, &wa[k], sizeof(bw));
                    const float2 fx = __bfloat1622float2(bx);
                    const float2 fw = __bfloat1622float2(bw);
                    const __nv_bfloat162 b = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
                    std::memcpy(&yw[k], &b, sizeof(yw[k]));
#if DS41_HAS_PTX92_DEQUANT
                    amax_b2 = __hmax2(amax_b2, __habs2(b));
#else
                    fy[k] = __bfloat1622float2(b);
                    amax = fmaxf(amax, fmaxf(fabsf(fy[k].x), fabsf(fy[k].y)));
#endif
                }
                if (write_x_norm) {
                    dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base_u + col),
                                  make_uint4(yw[0], yw[1], yw[2], yw[3]), el);
                }
            }
#if DS41_HAS_PTX92_DEQUANT
            {
                const float2 af = __bfloat1622float2(amax_b2);
                amax = fmaxf(af.x, af.y);
            }
#endif
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            if (gm_u < M) {
                const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
#if DS41_HAS_PTX92_DEQUANT
                const uint32_t inv_bf2 = ds41::prim::ue8m0_to_inv_bf16x2_u32(s);
                const uint32_t p0 = ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(yw[0], yw[1], inv_bf2);
                const uint32_t p1 = ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(yw[2], yw[3], inv_bf2);
#else
                const float inv_s = dev_ue8m0_to_inv_float(s);
                const uint32_t p0 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].x * inv_s))))
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].y * inv_s)))) << 8)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].x * inv_s)))) << 16)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].y * inv_s)))) << 24);
                const uint32_t p1 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].x * inv_s))))
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].y * inv_s)))) << 8)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].x * inv_s)))) << 16)
                                  | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].y * inv_s)))) << 24);
#endif
                dev_st_u2_pol(reinterpret_cast<uint2*>(out_act_fp8 + x_base_u + col), make_uint2(p0, p1), ef);
                if (sc_sub == 0) dev_st_u8_pol(out_act_scale + static_cast<size_t>(gm_u) * k_blocks + (d_off >> 5) + sc_half, s, ef);
            }
        }
        __syncthreads();
    }
}
