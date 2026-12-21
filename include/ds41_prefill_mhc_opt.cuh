#pragma once
// ============================================================================
// include/ds41_prefill_mhc_opt.cuh — Pass 13E 0-ULP Exact Prefill mHC + W2
//                                    Compute & Memory Bandwidth Optimization
//                                    (Blackwell GB10 sm_121a)
//
// Included inside `namespace ds41::runtime { namespace { ... } }` from
// `src/ds41_tp4_runtime.cu` (right after `ds41_prefill_opt.cuh`).
// ============================================================================

__device__ __forceinline__ void dev_twosum_f32(float& hi, float& lo, float x) {
    const float s = __fadd_rn(hi, x);
    const float v = __fsub_rn(s, hi);
    const float e = __fadd_rn(__fsub_rn(hi, __fsub_rn(s, v)), __fsub_rn(x, v));
    hi = s;
    lo = __fadd_rn(lo, e);
}

// Pass 16C: Canonical exact BF16-rounded 4-stream mHC combine pair helper.
// Shared identically by attn_post_mhc and ffn_post_mhc (h4_b-skip recompute)
// to guarantee 0-ULP bit-identical FMA/RNE instruction sequence.
__device__ __forceinline__ __nv_bfloat162 dev_mhc_mix_pair(
    float c0, float c1, float c2, float c3, float pr,
    float2 s0, float2 s1, float2 s2, float2 s3, float2 sub
) {
    const float ax = c0 * s0.x + c1 * s1.x + c2 * s2.x + c3 * s3.x + pr * sub.x;
    const float ay = c0 * s0.y + c1 * s1.y + c2 * s2.y + c3 * s3.y + pr * sub.y;
    return __floats2bfloat162_rn(ax, ay);
}

// Pass 17B: Exact 0-ULP FP32 -> 3-term BF16 (hi, mid, lo) register splitter.
// Bit-identical to `rt_split_pack_hc_fn_f32_kernel` across all IEEE-754 floats.
__device__ __forceinline__ void dev_mhc_split_pair3_f32(
    float x, float y, uint32_t& hi_out, uint32_t& mid_out, uint32_t& lo_out
) {
    const __nv_bfloat162 hi = __floats2bfloat162_rn(x, y);
    const float2 hf = __bfloat1622float2(hi);
    const float rx1 = x - hf.x;
    const float ry1 = y - hf.y;
    const __nv_bfloat162 mid = __floats2bfloat162_rn(rx1, ry1);
    const float2 mf = __bfloat1622float2(mid);
    const __nv_bfloat162 lo = __floats2bfloat162_rn(rx1 - mf.x, ry1 - mf.y);
    hi_out  = *reinterpret_cast<const uint32_t*>(&hi);
    mid_out = *reinterpret_cast<const uint32_t*>(&mid);
    lo_out  = *reinterpret_cast<const uint32_t*>(&lo);
}

// Pass 17B: On-the-fly raw FP32 `hc_fn[24, 4*H]` loader & 3xBF16 XOR-swizzle splitter
// into `smB_u4[4][3][24][8]` (`smB_flat`), 0-ULP identical to pre-packed `hc_fn_hilo`
// while cutting weight bandwidth by 33.3% (24 KiB vs 36 KiB per d_blk).
template <int THREADS>
__device__ __forceinline__ void dev_mhc_load_smB_onthefly_f32(
    uint4* __restrict__ smB_flat,
    const float* __restrict__ hc_fn,
    int d_blk, int H, int tid, uint64_t pol
) {
    static_assert(1536 % THREADS == 0, "THREADS must divide 1536");
    constexpr int ITERS = 1536 / THREADS;
    const int H4 = 4 * H;
    const int col_blk = d_blk << 6;
    #pragma unroll
    for (int u = 0; u < ITERS; ++u) {
        const int idx   = u * THREADS + tid; // 0..1535
        const int nr    = idx >> 6;          // 0..23
        const int r     = (idx >> 4) & 3;    // 0..3
        const int idx4  = idx & 15;          // 0..15 (16 float4s = 64 floats)
        const int c8    = idx4 >> 1;         // 0..7
        const int half  = idx4 & 1;          // 0..1
        const int swz_c = c8 ^ (nr & 7);
        const float* src = hc_fn + static_cast<size_t>(nr) * H4 + r * H + col_blk + (idx4 << 2);
        const float4 f = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(src), pol);
        uint32_t hi0, mid0, lo0, hi1, mid1, lo1;
        dev_mhc_split_pair3_f32(f.x, f.y, hi0, mid0, lo0);
        dev_mhc_split_pair3_f32(f.z, f.w, hi1, mid1, lo1);
        const int base_r = r * (3 * 24 * 8) + nr * 8 + swz_c;
        reinterpret_cast<uint2*>(smB_flat + base_r + 0 * 192)[half] = make_uint2(hi0, hi1);
        reinterpret_cast<uint2*>(smB_flat + base_r + 1 * 192)[half] = make_uint2(mid0, mid1);
        reinterpret_cast<uint2*>(smB_flat + base_r + 2 * 192)[half] = make_uint2(lo0, lo1);
    }
}

// Recommended persistent grid size for rt_mhc_post_update_next_fused_p13e_kernel:
//   - write_x_norm == 0 && M >= 3072: sm_count (48 CTAs) -> keeps out_x_norm scratch
//     at 48 * 16 * 5120 * 2B = 7.86 MB (100% L2-resident inside GB10's 24 MiB L2!).
//   - Pass 16M GB10 receipt: when full > cap (e.g. M_sp=2048 -> full=128 vs cap=96),
//     balance across `waves = ceil(full / cap)` so every CTA runs equal tiles with ZERO
//     tail-wave idle SMs (128/64 = 2.00 exact, 10.5 MB L2 scratch vs 15.7 MB -> -0.28 ms/L!).
inline int ds41_mhc_p13e_grid(int M, int sm_count = 48, int write_x_norm = 1) {
    const int full = (M + 15) / 16;
    if (full <= 0) return 1;
    const int cap = (write_x_norm == 0 && M >= 3072) ? sm_count : (sm_count * 2);
    if (full <= cap) return full;
    const int waves = (full + cap - 1) / cap;
    return (full + waves - 1) / waves;
}

// ============================================================================
// 1. Pass 13E Super-Fused Prefill mHC Kernel (`M_TILE=16`, 128T, 2 CTAs/SM):
//    - FP32 Knuth TwoSum `(hi, lo)` flushed ONCE per d_blk -> eliminates GB10's
//      1/64-rate FP64 pipe bottleneck (40x fewer FP64 ops!) while preserving
//      0-ULP exact parity (including audit P0-6 high-dynamic-range witness).
//    - Vectorized range check across 4 pairs per stream (4 checks/d_blk instead
//      of 40!) with exact FP64 fallback for extreme BF16 exponents (<2^-62 or >=2^64).
//    - Persistent grid support + L2-pinned `out_x_norm` scratch reuse when
//      `write_x_norm == 0` -> eliminates 21-42 MB wasted DRAM writebacks!
// ============================================================================
template <bool SubOutIsBf16 = false, bool OnTheFlyF32 = false>
__global__ __launch_bounds__(128, 2) void rt_mhc_post_update_next_fused_p13e_kernel(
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
    int M, int H, float eps, int write_x_norm,
    int sub_band_cols = 0,
    uint8_t* __restrict__ out_moe_ag_packed = nullptr,
    int ag_row_bytes_in = 5328
) {
    constexpr int M_TILE = 16;
    constexpr int K_STEP = 64;

    const int tid = static_cast<int>(threadIdx.x);
    const int role = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = role * 8;
    const int row_u = tid >> 3;
    const int c8    = tid & 7;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) uint4 smA_u4[4][M_TILE][8];
    __shared__ __align__(16) uint4 smB_u4[4][3][24][8];
    __shared__ float sm_comb[M_TILE][16];
    __shared__ float sm_post[M_TILE][4];
    __shared__ float sm_pm[M_TILE][4];
    __shared__ float sm_rsqrt[M_TILE];
    __shared__ float sm_x_rsqrt[M_TILE];

    const int H4 = 4 * H;
    const int n_blks = H >> 6;
    const int k_blocks = H >> 5;
    const int sc_sub = c8 & 3;
    const int sc_half = c8 >> 2;
    const uint4* w_hilo_u4 = reinterpret_cast<const uint4*>(hc_fn_hilo);
    uint4* smB_flat = &smB_u4[0][0][0][0];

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

        for (int u = tid; u < M_TILE * 16; u += 128) {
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
        const size_t h4_base_u = static_cast<size_t>(gm_u) * 4 * H;
        const size_t x_base_u  = static_cast<size_t>(gm_u) * H;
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
                dev_mhc_load_smB_onthefly_f32<128>(smB_flat, static_cast<const float*>(hc_fn_hilo), d_blk, H, tid, el);
            } else {
                const uint4* w_blk = w_hilo_u4 + static_cast<size_t>(d_blk) * 2304;
                #pragma unroll
                for (int u = 0; u < 18; ++u) {
                    const int idx = u * 128 + tid;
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
                    size_t sub_off;
                    if (sub_band_cols > 0) {
                        const int b = (sub_band_cols == (H >> 1))
                            ? ((col >= sub_band_cols) ? 1 : 0)
                            : (col / sub_band_cols);
                        const int lb = col - b * sub_band_cols;
                        sub_off = (static_cast<size_t>(b) * static_cast<size_t>(M) + static_cast<size_t>(gm_u))
                                * static_cast<size_t>(sub_band_cols) + static_cast<size_t>(lb);
                    } else {
                        sub_off = x_base_u + col;
                    }
                    const uint4 sv = dev_ld_u4_pol(
                        reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(sub_out_ptr) + sub_off), ef);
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
                        const __nv_bfloat162 b2 = dev_mhc_mix_pair(
                            c0, c1, c2, c3, pr, s0[k], s1[k], s2[k], s3[k], sub[k]);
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
                    if (h4_out != nullptr) {
                        dev_st_u4_pol(reinterpret_cast<uint4*>(h4_out + h4_base_u + r * H + col), out_u4, ef);
                    }
                    smA_u4[r][row_u][row_swz_u] = out_u4;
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
                #pragma unroll
                for (int r = 0; r < 4; ++r) smA_u4[r][row_u][row_swz_u] = make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (!OnTheFlyF32) {
                dev_cp_async_wait0();
            }
            __syncthreads();

            if (role < 3) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    #pragma unroll
                    for (int ks2 = 0; ks2 < 2; ++ks2) {
                        const int c4 = ks2 * 4;
                        uint32_t a0, a1, a2, a3, na0, na1, na2, na3, b0, b1, b2, b3;
                        dev_ldmatrix_x4(a0, a1, a2, a3, &smA_u4[r][a_row][(c4 + a_c1) ^ a_swz]);
                        dev_ldmatrix_x4(na0, na1, na2, na3, &smA_u4[r][a_row][(c4 + 2 + a_c1) ^ a_swz]);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][0][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][1][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][2][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
                    }
                }
                if (n_blks == 80 && (d_blk & 1) == 1) {
                    const float v0 = d0 + (dm0 + dl0), v1 = d1 + (dm1 + dl1);
                    const float v2 = d2 + (dm2 + dl2), v3 = d3 + (dm3 + dl3);
                    d0 = d1 = d2 = d3 = dm0 = dm1 = dm2 = dm3 = dl0 = dl1 = dl2 = dl3 = 0.0f;
                    const int sk_mod4 = (d_blk >> 1) & 3;
                    if (sk_mod4 == 0) { gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3; }
                    else if (sk_mod4 == 1) { g01_0 = gp0 + v0; g01_1 = gp1 + v1; g01_2 = gp2 + v2; g01_3 = gp3 + v3; }
                    else if (sk_mod4 == 2) { gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3; }
                    else { acc0 += g01_0 + (gp0 + v0); acc1 += g01_1 + (gp1 + v1); acc2 += g01_2 + (gp2 + v2); acc3 += g01_3 + (gp3 + v3); }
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

        if (role < 3) {
            const float t0 = (n_blks == 80) ? acc0 : ((d0 + dm0) + dl0);
            const float t1 = (n_blks == 80) ? acc1 : ((d1 + dm1) + dl1);
            const float t2 = (n_blks == 80) ? acc2 : ((d2 + dm2) + dl2);
            const float t3 = (n_blks == 80) ? acc3 : ((d3 + dm3) + dl3);
            const int r0 = g, r1 = g + 8, gm0 = m_cta + r0, gm1 = m_cta + r1, c0 = wn + t * 2;
            if (gm0 < M) { const float rs = sm_rsqrt[r0]; out_mixes_next[static_cast<size_t>(gm0)*24+c0] = t0*rs; out_mixes_next[static_cast<size_t>(gm0)*24+c0+1] = t1*rs; }
            if (gm1 < M) { const float rs = sm_rsqrt[r1]; out_mixes_next[static_cast<size_t>(gm1)*24+c0] = t2*rs; out_mixes_next[static_cast<size_t>(gm1)*24+c0+1] = t3*rs; }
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
                                  make_uint4(yw[0], yw[1], yw[2], yw[3]), ef);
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
                if (out_act_fp8 != nullptr) {
                    dev_st_u2_pol(reinterpret_cast<uint2*>(out_act_fp8 + x_base_u + col), make_uint2(p0, p1), ef);
                }
                if (sc_sub == 0 && out_act_scale != nullptr) {
                    dev_st_u8_pol(out_act_scale + static_cast<size_t>(gm_u) * k_blocks + (d_off >> 5) + sc_half, s, ef);
                }
                if (out_moe_ag_packed != nullptr) {
                    const size_t ag_row_bytes = (ag_row_bytes_in > 0)
                        ? static_cast<size_t>(ag_row_bytes_in)
                        : (static_cast<size_t>(H) + static_cast<size_t>(k_blocks) + 48u);
                    uint8_t* dst_row = out_moe_ag_packed + static_cast<size_t>(gm_u) * ag_row_bytes;
                    dev_st_u2_pol(reinterpret_cast<uint2*>(dst_row + col), make_uint2(p0, p1), ef);
                    if (sc_sub == 0) {
                        dev_st_u8_pol(dst_row + H + (d_off >> 5) + sc_half, s, ef);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 1b. Pass 16C (h4_b-Skip): 0-ULP Exact Fused FFN Post-Update + Next
//     Attn Pre-mHC with On-The-Fly BF16-Rounded h4_b Recompute!
//     - Eliminates the 167.8 MB intermediate h4_b DRAM write after attention
//       (recomputes bit-exact BF16-rounded h4_b from h4_a + 41.9 MB attn_sub_bf16).
//     - Updates h4_inout (h4_a) in-place per thread (strictly load-before-store
//       with non-__restrict__ h4_inout -> zero race, zero aliasing UB).
//     - Fuses Mode-1 N-band BF16 sub_out load (ffn_band_cols > 0 -> -84 MB/L!).
//     - SMEM = 48,000 B <= 50,176 B -> maintains TRUE 2 CTAs/SM on GB10!
// ============================================================================
template <bool OnTheFlyF32 = false>
__global__ __launch_bounds__(128, 2) void rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel(
    __nv_bfloat16* h4_inout,                         // [M, 4, H] IN: prev h4_a, OUT: next h4_a
    const __nv_bfloat16* __restrict__ attn_sub_bf16, // [M, H] saved attn_out_bf16
    const float* __restrict__ attn_hc_post,          // [M, 4] saved attn post
    const float* __restrict__ attn_hc_comb,          // [M, 16] saved attn comb
    const __nv_bfloat16* __restrict__ ffn_sub_bf16,  // [M, H] or [nb, M, ffn_band_cols]
    const float* __restrict__ ffn_hc_post,           // [M, 4] FFN post
    const float* __restrict__ ffn_hc_comb,           // [M, 16] FFN comb
    const float* __restrict__ pre_mix_next,          // [M, 4] next attn pre_mix
    const void* __restrict__ hc_fn_hilo,
    const __nv_bfloat16* __restrict__ norm_w_next,
    float* __restrict__ out_mixes_next,
    __nv_bfloat16* __restrict__ out_x_norm,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_scale,
    int M, int H, float eps, int write_x_norm,
    int ffn_band_cols = 0,
    int ffn_band_row_stride = 0
) {
    constexpr int M_TILE = 16;
    constexpr int K_STEP = 64;

    const int tid = static_cast<int>(threadIdx.x);
    const int role = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wn = role * 8;
    const int row_u = tid >> 3;
    const int c8    = tid & 7;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    __shared__ __align__(16) uint4 smA_u4[4][M_TILE][8];
    __shared__ __align__(16) uint4 smB_u4[4][3][24][8];
    __shared__ float sm_attn_comb[M_TILE][16];
    __shared__ float sm_attn_post[M_TILE][4];
    __shared__ float sm_comb[M_TILE][16];
    __shared__ float sm_post[M_TILE][4];
    __shared__ float sm_pm[M_TILE][4];
    __shared__ float sm_rsqrt[M_TILE];
    __shared__ float sm_x_rsqrt[M_TILE];

    const int H4 = 4 * H;
    const int n_blks = H >> 6;
    const int k_blocks = H >> 5;
    const int sc_sub = c8 & 3;
    const int sc_half = c8 >> 2;
    const uint4* w_hilo_u4 = reinterpret_cast<const uint4*>(hc_fn_hilo);
    uint4* smB_flat = &smB_u4[0][0][0][0];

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

        for (int u = tid; u < M_TILE * 16; u += 128) {
            const int r = u >> 4, c = u & 15, gm = m_cta + r;
            sm_attn_comb[r][c] = (gm < M) ? __ldg(attn_hc_comb + static_cast<size_t>(gm) * 16 + c) : 0.0f;
            sm_comb[r][c]      = (gm < M) ? __ldg(ffn_hc_comb  + static_cast<size_t>(gm) * 16 + c) : 0.0f;
        }
        if (tid < M_TILE * 4) {
            const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
            sm_attn_post[r][c] = (gm < M) ? __ldg(attn_hc_post + static_cast<size_t>(gm) * 4 + c) : 0.0f;
            sm_post[r][c]      = (gm < M) ? __ldg(ffn_hc_post  + static_cast<size_t>(gm) * 4 + c) : 0.0f;
            sm_pm[r][c]        = (gm < M) ? __ldg(pre_mix_next + static_cast<size_t>(gm) * 4 + c) : 0.0f;
        }
        __syncthreads();

        const float pm0 = sm_pm[row_u][0], pm1 = sm_pm[row_u][1];
        const float pm2 = sm_pm[row_u][2], pm3 = sm_pm[row_u][3];
        const size_t h4_base_u = static_cast<size_t>(gm_u) * 4 * H;
        const size_t x_base_u  = static_cast<size_t>(gm_u) * H;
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
                dev_mhc_load_smB_onthefly_f32<128>(smB_flat, static_cast<const float*>(hc_fn_hilo), d_blk, H, tid, el);
            } else {
                const uint4* w_blk = w_hilo_u4 + static_cast<size_t>(d_blk) * 2304;
                #pragma unroll
                for (int u = 0; u < 18; ++u) {
                    const int idx = u * 128 + tid;
                    dev_cp_async_16b_pol(smB_flat + idx, w_blk + idx, el);
                }
                dev_cp_async_commit();
            }

            const int col = (d_blk << 6) + c8 * 8;
            if (gm_u < M) {
                // 1. Load prev h4_a (4 streams) + attn_sub_bf16 (1 stream)
                const uint4 v0 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_inout + h4_base_u + 0 * H + col), ef);
                const uint4 v1 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_inout + h4_base_u + 1 * H + col), ef);
                const uint4 v2 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_inout + h4_base_u + 2 * H + col), ef);
                const uint4 v3 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_inout + h4_base_u + 3 * H + col), ef);
                const uint4 av = dev_ld_u4_pol(reinterpret_cast<const uint4*>(attn_sub_bf16 + x_base_u + col), ef);

                const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
                const uint32_t aa[4] = {av.x, av.y, av.z, av.w};

                float2 ha0[4], ha1[4], ha2[4], ha3[4], asub[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    ha0[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
                    ha1[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
                    ha2[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
                    ha3[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
                    asub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aa[k]));
                }

                // 2. Recompute exact BF16-rounded h4_b in registers (0-ULP identical to attn_post_mhc!)
                float2 s0[4], s1[4], s2[4], s3[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float ac0 = sm_attn_comb[row_u][0 * 4 + r];
                    const float ac1 = sm_attn_comb[row_u][1 * 4 + r];
                    const float ac2 = sm_attn_comb[row_u][2 * 4 + r];
                    const float ac3 = sm_attn_comb[row_u][3 * 4 + r];
                    const float apr = sm_attn_post[row_u][r];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 bfv = __bfloat1622float2(dev_mhc_mix_pair(
                            ac0, ac1, ac2, ac3, apr, ha0[k], ha1[k], ha2[k], ha3[k], asub[k]));
                        if (r == 0)      s0[k] = bfv;
                        else if (r == 1) s1[k] = bfv;
                        else if (r == 2) s2[k] = bfv;
                        else             s3[k] = bfv;
                    }
                }

                // 3. Load FFN sub_out_bf16 (contiguous or Mode-1 N-band layout!)
                size_t sub_off;
                if (ffn_band_cols > 0) {
                    const int b = (ffn_band_cols == (H >> 1))
                        ? ((col >= ffn_band_cols) ? 1 : 0)
                        : (col / ffn_band_cols);
                    const int lb = col - b * ffn_band_cols;
                    const int ffn_band_m = (ffn_band_row_stride > 0) ? ffn_band_row_stride : M;
                    sub_off = (static_cast<size_t>(b) * static_cast<size_t>(ffn_band_m) + static_cast<size_t>(gm_u))
                            * static_cast<size_t>(ffn_band_cols) + static_cast<size_t>(lb);
                } else {
                    sub_off = x_base_u + col;
                }
                const uint4 sv = dev_ld_u4_pol(
                    reinterpret_cast<const uint4*>(ffn_sub_bf16 + sub_off), ef);
                const uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
                float2 sub[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sa[k]));
                }

                // 4. Exact FFN post-update -> store next h4_a in-place into h4_inout!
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
                        const __nv_bfloat162 b2 = dev_mhc_mix_pair(
                            c0, c1, c2, c3, pr, s0[k], s1[k], s2[k], s3[k], sub[k]);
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
                    dev_st_u4_pol(reinterpret_cast<uint4*>(h4_inout + h4_base_u + r * H + col), out_u4, ef);
                    smA_u4[r][row_u][row_swz_u] = out_u4;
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
                #pragma unroll
                for (int r = 0; r < 4; ++r) smA_u4[r][row_u][row_swz_u] = make_uint4(0u, 0u, 0u, 0u);
            }
            if constexpr (!OnTheFlyF32) {
                dev_cp_async_wait0();
            }
            __syncthreads();

            if (role < 3) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    #pragma unroll
                    for (int ks2 = 0; ks2 < 2; ++ks2) {
                        const int c4 = ks2 * 4;
                        uint32_t a0, a1, a2, a3, na0, na1, na2, na3, b0, b1, b2, b3;
                        dev_ldmatrix_x4(a0, a1, a2, a3, &smA_u4[r][a_row][(c4 + a_c1) ^ a_swz]);
                        dev_ldmatrix_x4(na0, na1, na2, na3, &smA_u4[r][a_row][(c4 + 2 + a_c1) ^ a_swz]);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][0][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(d0, d1, d2, d3, na0, na1, na2, na3, b2, b3);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][1][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(dm0, dm1, dm2, dm3, na0, na1, na2, na3, b2, b3);
                        dev_ldmatrix_x4(b0, b1, b2, b3, &smB_u4[r][2][b_row][(c4 + b_c3) ^ b_swz]);
                        dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, a0, a1, a2, a3, b0, b1);
                        dev_mma_m16n8k16_bf16(dl0, dl1, dl2, dl3, na0, na1, na2, na3, b2, b3);
                    }
                }
                if (n_blks == 80 && (d_blk & 1) == 1) {
                    const float v0 = d0 + (dm0 + dl0), v1 = d1 + (dm1 + dl1);
                    const float v2 = d2 + (dm2 + dl2), v3 = d3 + (dm3 + dl3);
                    d0 = d1 = d2 = d3 = dm0 = dm1 = dm2 = dm3 = dl0 = dl1 = dl2 = dl3 = 0.0f;
                    const int sk_mod4 = (d_blk >> 1) & 3;
                    if (sk_mod4 == 0) { gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3; }
                    else if (sk_mod4 == 1) { g01_0 = gp0 + v0; g01_1 = gp1 + v1; g01_2 = gp2 + v2; g01_3 = gp3 + v3; }
                    else if (sk_mod4 == 2) { gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3; }
                    else { acc0 += g01_0 + (gp0 + v0); acc1 += g01_1 + (gp1 + v1); acc2 += g01_2 + (gp2 + v2); acc3 += g01_3 + (gp3 + v3); }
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

        if (role < 3) {
            const float t0 = (n_blks == 80) ? acc0 : ((d0 + dm0) + dl0);
            const float t1 = (n_blks == 80) ? acc1 : ((d1 + dm1) + dl1);
            const float t2 = (n_blks == 80) ? acc2 : ((d2 + dm2) + dl2);
            const float t3 = (n_blks == 80) ? acc3 : ((d3 + dm3) + dl3);
            const int r0 = g, r1 = g + 8, gm0 = m_cta + r0, gm1 = m_cta + r1, c0 = wn + t * 2;
            if (gm0 < M) { const float rs = sm_rsqrt[r0]; out_mixes_next[static_cast<size_t>(gm0)*24+c0] = t0*rs; out_mixes_next[static_cast<size_t>(gm0)*24+c0+1] = t1*rs; }
            if (gm1 < M) { const float rs = sm_rsqrt[r1]; out_mixes_next[static_cast<size_t>(gm1)*24+c0] = t2*rs; out_mixes_next[static_cast<size_t>(gm1)*24+c0+1] = t3*rs; }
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
                                  make_uint4(yw[0], yw[1], yw[2], yw[3]), ef);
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

// Standalone FFN Post-Update with On-The-Fly BF16-Rounded h4_b Recompute
// (used before Engram layers L1/L14 and at the final ping-pong layer boundary).
__global__ void rt_mhc_post_update_skip_h4b_kernel(
    __nv_bfloat16* h4_inout,                         // [M, 4, H] IN: prev h4_a, OUT: next h4_a
    const __nv_bfloat16* __restrict__ attn_sub_bf16, // [M, H]
    const float* __restrict__ attn_hc_post,          // [M, 4]
    const float* __restrict__ attn_hc_comb,          // [M, 16]
    const __nv_bfloat16* __restrict__ ffn_sub_bf16,  // [M, H] or [nb, M, ffn_band_cols]
    const float* __restrict__ ffn_hc_post,           // [M, 4]
    const float* __restrict__ ffn_hc_comb,           // [M, 16]
    int M, int H,
    int ffn_band_cols = 0,
    int ffn_band_row_stride = 0
) {
    const int m = static_cast<int>(blockIdx.y);
    const int d8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int d = d8 * 8;
    if (m >= M || d >= H) return;

    const uint64_t ef = dev_evict_first_pol();
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const uint4 v0 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_inout + base + 0 * H + d), ef);
    const uint4 v1 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_inout + base + 1 * H + d), ef);
    const uint4 v2 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_inout + base + 2 * H + d), ef);
    const uint4 v3 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_inout + base + 3 * H + d), ef);
    const uint4 av = dev_ld_u4_pol(reinterpret_cast<const uint4*>(attn_sub_bf16 + static_cast<size_t>(m) * H + d), ef);

    const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
    const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
    const uint32_t aa[4] = {av.x, av.y, av.z, av.w};

    float2 ha0[4], ha1[4], ha2[4], ha3[4], asub[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        ha0[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
        ha1[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
        ha2[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
        ha3[k]  = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
        asub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aa[k]));
    }

    const float* ads = attn_hc_comb + static_cast<size_t>(m) * 16;
    const float* ahp = attn_hc_post + static_cast<size_t>(m) * 4;
    float2 s0[4], s1[4], s2[4], s3[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float ac0 = ads[0 * 4 + r], ac1 = ads[1 * 4 + r], ac2 = ads[2 * 4 + r], ac3 = ads[3 * 4 + r];
        const float apr = ahp[r];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 bfv = __bfloat1622float2(dev_mhc_mix_pair(
                ac0, ac1, ac2, ac3, apr, ha0[k], ha1[k], ha2[k], ha3[k], asub[k]));
            if (r == 0)      s0[k] = bfv;
            else if (r == 1) s1[k] = bfv;
            else if (r == 2) s2[k] = bfv;
            else             s3[k] = bfv;
        }
    }

    size_t sub_off;
    if (ffn_band_cols > 0) {
        const int b = (ffn_band_cols == (H >> 1))
            ? ((d >= ffn_band_cols) ? 1 : 0)
            : (d / ffn_band_cols);
        const int lb = d - b * ffn_band_cols;
        const int ffn_band_m = (ffn_band_row_stride > 0) ? ffn_band_row_stride : M;
        sub_off = (static_cast<size_t>(b) * static_cast<size_t>(ffn_band_m) + static_cast<size_t>(m))
                * static_cast<size_t>(ffn_band_cols) + static_cast<size_t>(lb);
    } else {
        sub_off = static_cast<size_t>(m) * H + d;
    }
    const uint4 sv = dev_ld_u4_pol(reinterpret_cast<const uint4*>(ffn_sub_bf16 + sub_off), ef);
    const uint32_t sa[4] = {sv.x, sv.y, sv.z, sv.w};
    float2 sub[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        sub[k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sa[k]));
    }

    const float* ds = ffn_hc_comb + static_cast<size_t>(m) * 16;
    const float* hp = ffn_hc_post + static_cast<size_t>(m) * 4;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float c0 = ds[0 * 4 + r], c1 = ds[1 * 4 + r], c2 = ds[2 * 4 + r], c3 = ds[3 * 4 + r];
        const float pr = hp[r];
        uint32_t ow[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __nv_bfloat162 b2 = dev_mhc_mix_pair(
                c0, c1, c2, c3, pr, s0[k], s1[k], s2[k], s3[k], sub[k]);
            ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        dev_st_u4_pol(reinterpret_cast<uint4*>(h4_inout + base + r * H + d),
                      make_uint4(ow[0], ow[1], ow[2], ow[3]), ef);
    }
}

// ============================================================================
// 2. Pass 13E 0-ULP Compact Cyclic-L2 Prefill MoE W2 Kernel
//    - Drop-in ABI compatible with rt_prefill_moe_w2_c4_opt_kernel<M_TILE, INPLACE_DST>!
//    - Keeps c4_opt's 93-TFLOPS 0-spill 2x8 128x256 K_STEP=128 MXFP8xMXFP4 MMA engine!
//    - Eliminates redundant 3+2 double-launch per band (1 launch per band or 1 single
//      20-tile launch across H=5120) while bounding L2 accumulation working set <= 16 MiB:
//        * M <= 2048: nt_group <= 5 (<= 10.0 MiB)
//        * M <= 4096: nt_group <= 3 (<= 12.0 MiB)
//        * M <= 8192: nt_group <= 2 (<= 16.0 MiB)
//        * M >  8192: nt_group == 1 (<= 16.0 MiB @ 16K)
//    - When INPLACE_DST == false (reuses existing d_moe_out_band_):
//        * Compacts intermediate FP32 accumulation into a <=16 MiB cyclic buffer
//          out_fp32_band[tok * (nt_group * 256) + loc_in_grp * 256] and monotonic
//          per-(tok, loc_in_grp) tickets (g_idx * 6 + slot) -> works for 1-launch
//          all-20-tile W2 inside the existing [M, 10] ticket buffer with ZERO
//          inter-group barriers!
//    - Supports arbitrary SM grid (e.g. sm_count - 4 = 44 SMs leaving 4 dedicated
//      SMs free for comm_stream_ GPU-ring ReduceScatter overlap!).
// ============================================================================
inline int ds41_w2_p13e_nt_group(int M, int nt256_per_band, int forced_nt_group = 0) {
    if (forced_nt_group > 0) return (forced_nt_group < nt256_per_band) ? forced_nt_group : nt256_per_band;
    const int g = (M <= 2048) ? 5 : ((M <= 4096) ? 3 : ((M <= 8192) ? 2 : 1));
    return (g < nt256_per_band) ? g : nt256_per_band;
}

template <int M_TILE, bool INPLACE_DST>
__global__ __maxnreg__(112) void rt_prefill_moe_w2_p13e_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ tile_ei,
    const int32_t* __restrict__ tile_moff,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const float* __restrict__ shared_out,
    float* __restrict__ out_fp32_band,
    uint32_t* __restrict__ ticket_band,
    float* __restrict__ moe_out_f32,
    uint32_t* __restrict__ work_ctr,
    int N, int nt256_start, int nt256_per_band,
    int out_row_stride = 0, int out_col_base = 0,
    bool shared_in_band = false,
    int forced_nt_group = 0,
    const int32_t* __restrict__ expert_ends = nullptr,
    int tok_sub_offset = 0,
    int m_est_override = 0
) {
    constexpr int N_TILE  = 256;
    constexpr int K       = 576;
    constexpr int K_BLKS  = 18;
    constexpr int M_WARPS = 2;
    constexpr int M_SUB   = M_TILE / (M_WARPS * 16);
    constexpr int N_SUB   = 4;
    static_assert(M_TILE == 64 || M_TILE == 128);

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int g       = lane >> 2;
    const int t       = lane & 3;
    const int mw      = warp_id >> 3;
    const int nw      = warp_id & 7;
    const int wm      = mw * (M_SUB * 16);
    const int wn      = nw * 32;

    const int n_tiles = *d_num_tiles;
    const int total_tiles = n_tiles * nt256_per_band;

    const int m_est = (m_est_override > 0) ? m_est_override : max(1, __ldg(expert_offs + kNumRoutedExperts) / kTopK);
    const int nt_group = (forced_nt_group > 0)
        ? min(nt256_per_band, forced_nt_group)
        : min(nt256_per_band, (m_est <= 2048) ? 5 : ((m_est <= 4608) ? 3 : ((m_est <= 8192) ? 2 : 1)));
    const int grp_tiles = n_tiles * nt_group;

    const uint64_t ef = dev_evict_first_pol();
    const uint64_t el = dev_evict_last_pol();

    extern __shared__ uint8_t dyn_p13e_w2[];
    uint4* smA_base = reinterpret_cast<uint4*>(dyn_p13e_w2);
    uint4* smB_base = smA_base + 2 * M_TILE * 8;
    float* smOut    = reinterpret_cast<float*>(dyn_p13e_w2);
    __shared__ __align__(16) uint32_t smSFA[5][M_TILE];
    __shared__ __align__(16) uint32_t smSFB[5][N_TILE];
    __shared__ int32_t sm_tok[M_TILE];
    __shared__ uint8_t sm_slot[M_TILE];
    __shared__ int sm_tile_id;

    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;

    while (true) {
        if (tid == 0) sm_tile_id = static_cast<int>(atomicAdd(work_ctr, 1u));
        __syncthreads();
        const int tile_id = sm_tile_id;
        if (tile_id >= total_tiles) break;

        const int g_idx      = tile_id / grp_tiles;
        const int rem        = tile_id - g_idx * grp_tiles;
        const int nt_base    = g_idx * nt_group;
        const int cur_grp    = min(nt_group, nt256_per_band - nt_base);
        const int wt         = rem / cur_grp;
        const int loc_in_grp = rem - wt * cur_grp;
        const int nt_loc     = nt_base + loc_in_grp;
        const int col_global = (nt256_start + nt_loc) * N_TILE;

        const int ei      = tile_ei[wt];
        const int m_off   = tile_moff[wt];
        const int e       = active_exp[ei];
        const int p0      = expert_offs[ei];
        const int m_cnt   = (expert_ends ? expert_ends[ei] : expert_offs[ei + 1]) - p0;
        const int m_valid = min(M_TILE, m_cnt - m_off);

        const uint8_t* w2_e = w2_ptrs[e];
        const int base_row  = p0 + m_off;

        auto issue_cp = [&](int stage, int ks_step) {
            const int kb0 = ks_step * 4;
            const bool is_full = (ks_step < 4);
            uint4* smA_st = smA_base + stage * (M_TILE * 8);
            uint4* smB_st = smB_base + stage * (N_TILE * 4);

            const int a_tot = is_full ? (m_valid * 8) : (m_valid * 4);
            #pragma unroll 1
            for (int u = tid; u < a_tot; u += 512) {
                const int mr  = is_full ? (u >> 3) : (u >> 2);
                const int c16 = is_full ? (u & 7)  : (u & 3);
                const int sw  = c16 ^ (mr & 7);
                const uint4* src = reinterpret_cast<const uint4*>(
                    act_fp8 + static_cast<size_t>(base_row + mr) * K + kb0 * 32);
                dev_cp_async_16b_pol(&smA_st[mr * 8 + sw], src + c16, ef);
            }
            const int b_tot = is_full ? (N_TILE * 4) : (N_TILE * 2);
            #pragma unroll 1
            for (int u = tid; u < b_tot; u += 512) {
                const int ln  = is_full ? (u >> 2) : (u >> 1);
                const int c16 = is_full ? (u & 3)  : (u & 1);
                const int sw  = c16 ^ ((ln >> 1) & 3);
                const uint4* src = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(col_global + ln) * (K >> 1)) + kb0 + c16;
                dev_cp_async_16b_pol(&smB_st[ln * 4 + sw], src, ef);
            }
            dev_cp_async_commit();
        };

        const int r_end = min(M_TILE, (m_valid + 15) & ~15);
        for (int u = tid + m_valid * 8; u < r_end * 8; u += 512) {
            const int mr = u >> 3, c16 = u & 7, sw = c16 ^ (mr & 7);
            smA_base[mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
            smA_base[M_TILE * 8 + mr * 8 + sw] = make_uint4(0u, 0u, 0u, 0u);
        }
        issue_cp(0, 0);

        if (tid < m_valid) {
            sm_tok[tid]  = __ldg(expert_rows + base_row + tid) - tok_sub_offset;
            sm_slot[tid] = __ldg(pair_slot + base_row + tid);
        }
        if (tid < N_TILE) {
            const uint8_t* s2_e = s2_ptrs[e];
            const uint32_t* o2_e = s2_offs ? s2_offs[e] : nullptr;
            const int sc_col = col_global + tid;
            const uint8_t* sp2_row;
            uint8_t mode2_row;
            if (o2_e == nullptr) {
                sp2_row = s2_e + static_cast<size_t>(sc_col) * K_BLKS;
                mode2_row = 255u;
            } else {
                sp2_row = s2_e + __ldg(o2_e + sc_col);
                mode2_row = __ldg(sp2_row);
            }
            if (mode2_row == 1u) {
                const uint32_t b = __ldg(sp2_row + 1);
                const uint32_t bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16);
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint32_t bits = (bits_lo >> (ks * 4)) & 0x0Fu;
                    smSFB[ks][tid] = (b + ((bits >> 0) & 1u))
                                   | ((b + ((bits >> 1) & 1u)) << 8)
                                   | (((ks < 4) ? (b + ((bits >> 2) & 1u)) : 127u) << 16)
                                   | (((ks < 4) ? (b + ((bits >> 3) & 1u)) : 127u) << 24);
                }
            } else if (mode2_row == 2u) {
                const uint32_t b = __ldg(sp2_row + 1);
                const uint32_t bits_lo = static_cast<uint32_t>(__ldg(sp2_row + 2))
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 3)) << 8)
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 4)) << 16)
                                       | (static_cast<uint32_t>(__ldg(sp2_row + 5)) << 24);
                const uint32_t bits_hi = static_cast<uint32_t>(__ldg(sp2_row + 6));
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint32_t bv = (ks < 4) ? ((bits_lo >> (ks * 8)) & 0xFFu) : bits_hi;
                    smSFB[ks][tid] = (b + ((bv >> 0) & 3u))
                                   | ((b + ((bv >> 2) & 3u)) << 8)
                                   | (((ks < 4) ? (b + ((bv >> 4) & 3u)) : 127u) << 16)
                                   | (((ks < 4) ? (b + ((bv >> 6) & 3u)) : 127u) << 24);
                }
            } else {
                const uint8_t* p0_s = (mode2_row == 255u) ? sp2_row : (sp2_row + 1);
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint8_t* p = p0_s + ks * 4;
                    smSFB[ks][tid] = static_cast<uint32_t>(__ldg(p + 0))
                                   | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
                                   | (((ks < 4) ? static_cast<uint32_t>(__ldg(p + 2)) : 127u) << 16)
                                   | (((ks < 4) ? static_cast<uint32_t>(__ldg(p + 3)) : 127u) << 24);
                }
            }
        } else if (tid >= 256 && tid < 256 + M_TILE) {
            const int r = tid - 256;
            if (r < m_valid) {
                const uint8_t* p0_a = act_scale + static_cast<size_t>(base_row + r) * K_BLKS;
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) {
                    const uint8_t* p = p0_a + ks * 4;
                    uint32_t lo16 = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p)));
                    uint32_t hi16 = (ks < 4) ? static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(p + 2))) : 0x7F7Fu;
                    smSFA[ks][r] = lo16 | (hi16 << 16);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 5; ++ks) smSFA[ks][r] = 0x7F7F7F7Fu;
            }
        }

        float d0[M_SUB][N_SUB], d1[M_SUB][N_SUB], d2[M_SUB][N_SUB], d3[M_SUB][N_SUB];
        #pragma unroll
        for (int mi = 0; mi < M_SUB; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni)
                d0[mi][ni] = d1[mi][ni] = d2[mi][ni] = d3[mi][ni] = 0.0f;

        const int m_sub_act = min(M_SUB, max(0, (m_valid - wm + 15) >> 4));
        const bool warp_active = (m_sub_act > 0);

        auto compute_kb = [&](auto kb_tag, const uint4* smA_c, const uint4* smB_c,
                              int ks_idx, const uint32_t* sfb_pk) {
            constexpr int kb_in = decltype(kb_tag)::value;
            uint32_t b0[N_SUB], b1[N_SUB];
            #pragma unroll
            for (int ni = 0; ni < N_SUB; ++ni) {
                const int col = wn + ni * 8 + g;
                const int swb = kb_in ^ ((col >> 1) & 3);
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smB_c[col * 4 + swb]);
                const uint32_t pk = __byte_perm(
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                    static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)),
                    0x5410u);
                dev_expand_8fp4_to_mxf8f6f4_b(pk, b0[ni], b1[ni]);
            }
            #pragma unroll
            for (int mi = 0; mi < M_SUB; ++mi) {
                if (mi < m_sub_act) {
                    uint32_t a0, a1, a2, a3;
                    const int ar = wm + mi * 16 + a_lane_r;
                    const int ac = kb_in * 2 + a_lane_c;
                    dev_ldmatrix_x4(a0, a1, a2, a3, &smA_c[ar * 8 + (ac ^ (ar & 7))]);
                    const int r0 = wm + mi * 16 + g;
                    const uint32_t sfa_pk = smSFA[ks_idx][(t & 1) ? (r0 + 8) : r0];
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        dev_mma_m16n8k32_e4m3_e2m1_bid<kb_in>(
                            d0[mi][ni], d1[mi][ni], d2[mi][ni], d3[mi][ni],
                            a0, a1, a2, a3, b0[ni], b1[ni], sfa_pk, sfb_pk[ni]);
                    }
                }
            }
        };

        dev_cp_async_wait0();
        __syncthreads();

        int cur = 0;
        #pragma unroll 1
        for (int ks_step = 0; ks_step < 5; ++ks_step) {
            const int nxt = cur ^ 1;
            if (ks_step + 1 < 5) issue_cp(nxt, ks_step + 1);

            if (warp_active) {
                const uint4* smA_c = smA_base + cur * (M_TILE * 8);
                const uint4* smB_c = smB_base + cur * (N_TILE * 4);
                uint32_t sfb_pk[N_SUB];
                #pragma unroll
                for (int ni = 0; ni < N_SUB; ++ni) sfb_pk[ni] = smSFB[ks_step][wn + ni * 8 + g];
                compute_kb(std::integral_constant<int, 0>{}, smA_c, smB_c, ks_step, sfb_pk);
                compute_kb(std::integral_constant<int, 1>{}, smA_c, smB_c, ks_step, sfb_pk);
                if (ks_step < 4) {
                    compute_kb(std::integral_constant<int, 2>{}, smA_c, smB_c, ks_step, sfb_pk);
                    compute_kb(std::integral_constant<int, 3>{}, smA_c, smB_c, ks_step, sfb_pk);
                }
            }
            if (ks_step + 1 < 5) {
                dev_cp_async_wait0();
                __syncthreads();
            }
            cur = nxt;
        }
        __syncthreads();

        const int dst_stride     = (out_row_stride > 0) ? out_row_stride : N;
        const int cyc_stride     = nt_group * N_TILE;
        const int cyc_col        = loc_in_grp * N_TILE;
        const uint32_t tk_base   = INPLACE_DST ? 0u : static_cast<uint32_t>(g_idx * 6);
        const bool is_last_g_loc = INPLACE_DST ? true : ((nt_loc + nt_group) >= nt256_per_band);
        const int tk_stride      = INPLACE_DST ? nt256_per_band : nt_group;
        const int tk_col         = INPLACE_DST ? nt_loc : loc_in_grp;

        constexpr int CHUNK_ROWS = M_SUB * 16;
        constexpr int R_STEPS    = CHUNK_ROWS / 16;
        for (int c_idx = 0; c_idx < M_WARPS; ++c_idx) {
            const int r_base = c_idx * CHUNK_ROWS;
            const int chunk_valid = min(CHUNK_ROWS, max(0, m_valid - r_base));
            if (chunk_valid <= 0) break;

            if (mw == c_idx) {
                #pragma unroll
                for (int mi = 0; mi < M_SUB; ++mi) {
                    const int lr0 = mi * 16 + g, lr1 = lr0 + 8;
                    #pragma unroll
                    for (int ni = 0; ni < N_SUB; ++ni) {
                        const int lc = wn + ni * 8 + t * 2, c4 = lc >> 2, sub = lc & 3;
                        if (lr0 < chunk_valid) {
                            *reinterpret_cast<float2*>(&smOut[lr0 * N_TILE + (c4 ^ (lr0 & 7)) * 4 + sub]) = make_float2(d0[mi][ni], d1[mi][ni]);
                        }
                        if (lr1 < chunk_valid) {
                            *reinterpret_cast<float2*>(&smOut[lr1 * N_TILE + (c4 ^ (lr1 & 7)) * 4 + sub]) = make_float2(d2[mi][ni], d3[mi][ni]);
                        }
                    }
                }
            }
            __syncthreads();

            uint32_t rem_mask = 0u;
            #pragma unroll
            for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                if (warp_id + r_step * 16 < chunk_valid) rem_mask |= (1u << r_step);
            }
            while (rem_mask != 0u) {
                uint32_t rel_mask = 0u;
                uint32_t s5_rel_mask = 0u;
                bool did_any = false;
                #pragma unroll
                for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                    if ((rem_mask & (1u << r_step)) == 0u) continue;
                    const int lr = warp_id + r_step * 16;
                    const int tok = sm_tok[r_base + lr];
                    const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                    const uint32_t expected = tk_base + slot;
                    uint32_t* tptr = ticket_band + static_cast<size_t>(tok) * tk_stride + tk_col;

                    int ready = 0;
                    if (lane == 0) ready = (dev_ld_acquire_gpu_u32(tptr) == expected) ? 1 : 0;
                    ready = __shfl_sync(0xFFFFFFFFu, ready, 0);
                    if (!ready) continue;
                    __syncwarp();

                    did_any = true;
                    rem_mask &= ~(1u << r_step);

                    const float4* row_f4 = reinterpret_cast<const float4*>(smOut + lr * N_TILE);
                    float4 v0 = row_f4[lane ^ (lr & 7)];
                    float4 v1 = row_f4[(lane + 32) ^ (lr & 7)];

                    float4* dst_f32 = reinterpret_cast<float4*>(
                        moe_out_f32 + static_cast<size_t>(tok) * dst_stride + (col_global - out_col_base));
                    float4* acc_f32 = INPLACE_DST
                        ? dst_f32
                        : reinterpret_cast<float4*>(out_fp32_band + static_cast<size_t>(tok) * cyc_stride + cyc_col);

                    if (slot == 0u) {
                        rel_mask |= (1u << r_step);
                        if (shared_in_band) {
                            const float4 s0 = dev_ld_f4_cg_pol(dst_f32 + lane,      INPLACE_DST ? el : ef);
                            const float4 s1 = dev_ld_f4_cg_pol(dst_f32 + lane + 32, INPLACE_DST ? el : ef);
                            v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                            v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                            v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                            v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                        } else if (shared_out != nullptr) {
                            const float4* sh_base = reinterpret_cast<const float4*>(
                                shared_out + static_cast<size_t>(tok) * N + col_global);
                            const float4 s0 = dev_ld_f4_cg_pol(sh_base + lane,      ef);
                            const float4 s1 = dev_ld_f4_cg_pol(sh_base + lane + 32, ef);
                            v0.x = __fadd_rn(s0.x, v0.x); v0.y = __fadd_rn(s0.y, v0.y);
                            v0.z = __fadd_rn(s0.z, v0.z); v0.w = __fadd_rn(s0.w, v0.w);
                            v1.x = __fadd_rn(s1.x, v1.x); v1.y = __fadd_rn(s1.y, v1.y);
                            v1.z = __fadd_rn(s1.z, v1.z); v1.w = __fadd_rn(s1.w, v1.w);
                        }
                        dev_st_f4_cg_pol(acc_f32 + lane,      v0, el);
                        dev_st_f4_cg_pol(acc_f32 + lane + 32, v1, el);
                    } else if (slot < 5u) {
                        rel_mask |= (1u << r_step);
                        float4 a0 = dev_ld_f4_cg_pol(acc_f32 + lane,      el);
                        float4 a1 = dev_ld_f4_cg_pol(acc_f32 + lane + 32, el);
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                        dev_st_f4_cg_pol(acc_f32 + lane,      a0, el);
                        dev_st_f4_cg_pol(acc_f32 + lane + 32, a1, el);
                    } else {
                        float4 a0 = dev_ld_f4_cg_pol(acc_f32 + lane,      is_last_g_loc ? ef : el);
                        float4 a1 = dev_ld_f4_cg_pol(acc_f32 + lane + 32, is_last_g_loc ? ef : el);
                        a0.x = __fadd_rn(a0.x, v0.x); a0.y = __fadd_rn(a0.y, v0.y);
                        a0.z = __fadd_rn(a0.z, v0.z); a0.w = __fadd_rn(a0.w, v0.w);
                        a1.x = __fadd_rn(a1.x, v1.x); a1.y = __fadd_rn(a1.y, v1.y);
                        a1.z = __fadd_rn(a1.z, v1.z); a1.w = __fadd_rn(a1.w, v1.w);
                        dev_st_f4_cg_pol(dst_f32 + lane,      a0, ef);
                        dev_st_f4_cg_pol(dst_f32 + lane + 32, a1, ef);
                        if (is_last_g_loc) {
                            if (lane == 0) *tptr = 0u;
                        } else {
                            s5_rel_mask |= (1u << r_step);
                        }
                    }
                }
                if (rel_mask != 0u) {
                    __threadfence();
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                            if (rel_mask & (1u << r_step)) {
                                const int lr = warp_id + r_step * 16;
                                const uint32_t slot = static_cast<uint32_t>(sm_slot[r_base + lr]);
                                uint32_t* tptr = ticket_band + static_cast<size_t>(sm_tok[r_base + lr]) * tk_stride + tk_col;
                                dev_st_release_gpu_u32(tptr, tk_base + slot + 1u);
                            }
                        }
                    }
                }
                if (s5_rel_mask != 0u) {
                    __syncwarp();
                    if (lane == 0) {
                        #pragma unroll
                        for (int r_step = 0; r_step < R_STEPS; ++r_step) {
                            if (s5_rel_mask & (1u << r_step)) {
                                const int lr = warp_id + r_step * 16;
                                uint32_t* tptr = ticket_band + static_cast<size_t>(sm_tok[r_base + lr]) * tk_stride + tk_col;
                                dev_st_release_gpu_u32(tptr, tk_base + 6u);
                            }
                        }
                    }
                }
                if (!did_any) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(64u);
#endif
                }
            }
            __syncthreads();
        }
    }
}
