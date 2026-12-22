#pragma once
// ============================================================================
// include/ds41_mhc_prefill_premix.cuh: mHC input of the next sublayer for small prefill chunks
//
// The prefill kernel for this step (rt_mhc_post_update_next_fused_p13e_kernel) handles 16 rows per
// block and reads the whole projection weight in every block. A turn of 64 rows runs it on 4 blocks
// and the AllReduce result waits for all of it. Here the step is split: this kernel does what the
// next sublayer needs at once (post-update, pre-mix, RMSNorm, FP8 input, one row per block), and
// the projection with its Sinkhorn step (rt_mhc_project_hilo_tc_split40_kernel, then
// rt_mhc_split_sinkhorn_kernel) can run while the next AllReduce waits for the network.
//
// The bits must not change, so every sum keeps the order of the kernel it replaces:
//   PostUpdate=true:  rt_mhc_post_update_next_fused_p13e_kernel<false, *>
//   PostUpdate=false: rt_mhc_project_and_pre_mix_fused_hilo_kernel, for a layer that starts from h4
// Both keep one FP64 sum per eighth of a 64-column block and row, add the 80 blocks in ascending
// order and join the eighths over lane distances 4, 2 and 1. Checked on the GPU by
// tests/test_micro_ttft_fast_gpu.cu (make test-micro-ttft-fast-gpu).
//
// Included inside `namespace ds41::runtime { namespace { ... } }` after ds41_prefill_mhc_opt.cuh.
// ============================================================================

// FP8 codes of 8 columns. Ptx92 picks the packed instructions the p13e kernel uses where they exist.
template <bool Ptx92>
__device__ __forceinline__ uint2 dev_mhc_premix_fp8(const uint32_t (&yw)[4], uint8_t s) {
#if DS41_HAS_PTX92_DEQUANT
    if constexpr (Ptx92) {
        const uint32_t inv_bf2 = ds41::prim::ue8m0_to_inv_bf16x2_u32(s);
        return make_uint2(ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(yw[0], yw[1], inv_bf2),
                          ds41::prim::bf16x4_scale_to_fp8_e4m3x4_clamped(yw[2], yw[3], inv_bf2));
    }
#endif
    const float inv_s = dev_ue8m0_to_inv_float(s);
    uint32_t p[2] = {0u, 0u};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yw[k]));
        const uint32_t lo = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f.x * inv_s))));
        const uint32_t hi = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, f.y * inv_s))));
        p[k >> 1] |= (lo | (hi << 8)) << ((k & 1) * 16);
    }
    return make_uint2(p[0], p[1]);
}

template <bool PostUpdate>
__global__ __launch_bounds__(256, 2) void rt_mhc_prefill_premix_kernel(
    const __nv_bfloat16* __restrict__ h4_in,   // [M, 4, H]
    const float* __restrict__ sub_out,         // [M, H] after the AllReduce, PostUpdate only
    const float* __restrict__ hc_post,         // [M, 4], PostUpdate only
    const float* __restrict__ hc_comb,         // [M, 16], PostUpdate only
    const float* __restrict__ pre_mix,         // [M, 4] of the next sublayer
    const __nv_bfloat16* __restrict__ norm_w,  // [H]
    __nv_bfloat16* __restrict__ h4_out,        // [M, 4, H], PostUpdate only
    float* __restrict__ out_h4_rsqrt,          // [M], input of the split projection
    __nv_bfloat16* __restrict__ out_x_norm,    // [M, H], written if write_x_norm
    uint8_t* __restrict__ out_act_fp8,         // [M, H]
    uint8_t* __restrict__ out_act_scale,       // [M, H / 32]
    int M, float eps, int write_x_norm
) {
    constexpr int H = kHiddenSize;
    constexpr int THREADS = 256;
    constexpr int BLKS  = H / 64;
    constexpr int UNITS = BLKS * 8; // 8 columns each
    static_assert(H % 64 == 0 && UNITS % 128 == 0, "whole warps in the last pass");
    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M) return;

    const uint64_t ef = dev_evict_first_pol();
    __shared__ __align__(16) uint4 sm_x[UNITS]; // pre-mixed row, BF16
    __shared__ double sm_sq[2][UNITS];          // sums of squares: h4, x
    __shared__ float sm_co[6][4];               // comb rows 0..3, post, pre_mix
    __shared__ float sm_x_rsqrt;

    if (tid < 24) {
        const int g = tid >> 2, c = tid & 3;
        float v = 0.0f;
        if (g == 5) v = __ldg(pre_mix + static_cast<size_t>(m) * 4 + c);
        else if constexpr (PostUpdate) {
            v = (g == 4) ? __ldg(hc_post + static_cast<size_t>(m) * 4 + c)
                         : __ldg(hc_comb + static_cast<size_t>(m) * 16 + g * 4 + c);
        }
        sm_co[g][c] = v;
    }
    __syncthreads();

    auto pair_unsafe = [](uint32_t w) -> uint32_t {
        const uint32_t a0 = w & 0x7FFFu;
        const uint32_t a1 = (w >> 16) & 0x7FFFu;
        const uint32_t b0 = (a0 != 0u) & ((a0 - 0x2080u) >= 0x3F00u);
        const uint32_t b1 = (a1 != 0u) & ((a1 - 0x2080u) >= 0x3F00u);
        return b0 | b1;
    };
    const size_t h4_base = static_cast<size_t>(m) * 4 * H;
    const size_t x_base  = static_cast<size_t>(m) * H;

    for (int u = tid; u < UNITS; u += THREADS) {
        const int col = u * 8;
        const uint4 v0 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base + 0 * H + col), ef);
        const uint4 v1 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base + 1 * H + col), ef);
        const uint4 v2 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base + 2 * H + col), ef);
        const uint4 v3 = dev_ld_u4_pol(reinterpret_cast<const uint4*>(h4_in + h4_base + 3 * H + col), ef);
        const uint32_t a[4][4] = {{v0.x, v0.y, v0.z, v0.w}, {v1.x, v1.y, v1.z, v1.w},
                                  {v2.x, v2.y, v2.z, v2.w}, {v3.x, v3.y, v3.z, v3.w}};
        float2 s[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) s[r][k] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a[r][k]));
        }
        float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        double sq_h4 = 0.0, sq_x = 0.0;

        if constexpr (PostUpdate) {
            const float4 sub_lo = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + x_base + col), ef);
            const float4 sub_hi = dev_ld_f4_cg_pol(reinterpret_cast<const float4*>(sub_out + x_base + col + 4), ef);
            const float2 sub[4] = {
                __bfloat1622float2(__floats2bfloat162_rn(sub_lo.x, sub_lo.y)),
                __bfloat1622float2(__floats2bfloat162_rn(sub_lo.z, sub_lo.w)),
                __bfloat1622float2(__floats2bfloat162_rn(sub_hi.x, sub_hi.y)),
                __bfloat1622float2(__floats2bfloat162_rn(sub_hi.z, sub_hi.w))};
            float hi = 0.0f, lo = 0.0f;
            double ext = 0.0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float c0 = sm_co[0][r], c1 = sm_co[1][r], c2 = sm_co[2][r], c3 = sm_co[3][r];
                const float pr = sm_co[4][r], pmr = sm_co[5][r];
                uint32_t ow[4];
                float2 bfv[4];
                uint32_t any_bad = 0u;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const __nv_bfloat162 b2 = dev_mhc_mix_pair(
                        c0, c1, c2, c3, pr, s[0][k], s[1][k], s[2][k], s[3][k], sub[k]);
                    ow[k] = *reinterpret_cast<const uint32_t*>(&b2);
                    bfv[k] = __bfloat1622float2(b2);
                    any_bad |= pair_unsafe(ow[k]);
                    xacc[k].x = fmaf(pmr, bfv[k].x, xacc[k].x);
                    xacc[k].y = fmaf(pmr, bfv[k].y, xacc[k].y);
                }
                if (__builtin_expect(any_bad == 0u, 1)) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        dev_twosum_f32(hi, lo, bfv[k].x * bfv[k].x);
                        dev_twosum_f32(hi, lo, bfv[k].y * bfv[k].y);
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        ext += static_cast<double>(bfv[k].x) * static_cast<double>(bfv[k].x)
                             + static_cast<double>(bfv[k].y) * static_cast<double>(bfv[k].y);
                    }
                }
                *reinterpret_cast<uint4*>(h4_out + h4_base + r * H + col) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
            sq_h4 = (static_cast<double>(hi) + static_cast<double>(lo)) + ext;
        } else {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float pmr = sm_co[5][r];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 bf = s[r][k];
                    sq_h4 += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                           + static_cast<double>(bf.y) * static_cast<double>(bf.y);
                    xacc[k].x = fmaf(pmr, bf.x, xacc[k].x);
                    xacc[k].y = fmaf(pmr, bf.y, xacc[k].y);
                }
            }
        }

        uint32_t xw[4];
        float2 xbf[4];
        uint32_t x_bad = PostUpdate ? 0u : 1u; // the cold-path kernel always sums in FP64
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
            xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
            xbf[k] = __bfloat1622float2(b2);
            if constexpr (PostUpdate) x_bad |= pair_unsafe(xw[k]);
        }
        if (PostUpdate && __builtin_expect(x_bad == 0u, 1)) {
            float hi = 0.0f, lo = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                dev_twosum_f32(hi, lo, xbf[k].x * xbf[k].x);
                dev_twosum_f32(hi, lo, xbf[k].y * xbf[k].y);
            }
            sq_x = static_cast<double>(hi) + static_cast<double>(lo);
        } else {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                sq_x += static_cast<double>(xbf[k].x) * static_cast<double>(xbf[k].x)
                      + static_cast<double>(xbf[k].y) * static_cast<double>(xbf[k].y);
            }
        }
        sm_sq[0][u] = sq_h4;
        sm_sq[1][u] = sq_x;
        sm_x[u] = make_uint4(xw[0], xw[1], xw[2], xw[3]);
    }
    __syncthreads();

    if (tid < 16) {
        const int c8 = tid & 7, which = tid >> 3;
        double acc = 0.0;
        for (int d = 0; d < BLKS; ++d) acc += sm_sq[which][d * 8 + c8];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) acc += __shfl_xor_sync(0x0000FFFFu, acc, off);
        if (c8 == 0) {
            const double n = static_cast<double>(which == 0 ? 4 * H : H);
            const float r = static_cast<float>(1.0 / sqrt(acc / n + static_cast<double>(eps)));
            if (which == 0) out_h4_rsqrt[m] = r;
            else            sm_x_rsqrt = r;
        }
    }
    __syncthreads();

    const float inv_rms = sm_x_rsqrt;
    for (int u = tid; u < UNITS; u += THREADS) {
        const int col = u * 8;
        const uint4 xv = sm_x[u];
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w + col));
        const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w}, wa[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t yw[4];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
            const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
            const __nv_bfloat162 b = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
            yw[k] = *reinterpret_cast<const uint32_t*>(&b);
            const float2 fy = __bfloat1622float2(b);
            amax = fmaxf(amax, fmaxf(fabsf(fy.x), fabsf(fy.y)));
        }
        if (write_x_norm) {
            dev_st_u4_pol(reinterpret_cast<uint4*>(out_x_norm + x_base + col), make_uint4(yw[0], yw[1], yw[2], yw[3]), ef);
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        dev_st_u2_pol(reinterpret_cast<uint2*>(out_act_fp8 + x_base + col), dev_mhc_premix_fp8<PostUpdate>(yw, s), ef);
        if ((u & 3) == 0) {
            dev_st_u8_pol(out_act_scale + static_cast<size_t>(m) * (H / 32) + (u >> 2), s, ef);
        }
    }
}
