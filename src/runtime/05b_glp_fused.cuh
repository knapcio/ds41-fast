// src/runtime/05b_glp_fused.cuh — Opt-in fused GLP `hc_fold_pre_engram` boundary kernel
#ifndef DS41_TP4_RUNTIME_TU
#error "src/runtime/05b_glp_fused.cuh must only be included from src/ds41_tp4_runtime.cu"
#endif
// ============================================================================
// DS41_GLP_FUSED (default OFF): FFN post-update of layer L + GLP fold of direction L
// + Layer L+1 Attention pre-mix/RMSNorm/MXFP8 in ONE launch (one 256-thread CTA per row).
//
// Replaces the unfused GLP-on sequence
//   rt_mhc_post_update_kernel<false>          (end of layer L)
//   ds41_glp_fold_cached<kHiddenSize>         (entry of layer L+1)
//   rt_mhc_pre_mix_rmsnorm_kernel (BF16 norm + MXFP8 quant, entry of layer L+1)
// with the same floating-point operations in the same order:
//   * Phase 1 (post-update) is element-wise: each element uses the exact expression of
//     `rt_mhc_post_update_kernel<false>` (BF16-RN of the FP32 sub-layer output, then
//     `c0*s0 + c1*s1 + c2*s2 + c3*s3 + pr*sub`, BF16-RN). It is evaluated directly in the
//     fold's thread layout (thread t owns columns t + 256*i) and kept in registers.
//   * Phase 2 copies `ds41_glp_fold_cached` (256 threads, same column order, same
//     `__fmaf_rn` chain, same `ds41_glp_block_reduce_f32` tree, same `scale == 0` skip).
//   * Phase 3 copies the BF16+MXFP8 branch of `rt_mhc_pre_mix_rmsnorm_kernel` (256 threads,
//     same per-thread FP64 accumulation order, warp tree and 8-warp sum). It re-reads the
//     folded rows written by this CTA after `__syncthreads()` with `ld.global.cg`, never
//     through the non-coherent path.
// `d_mhc_rsqrt_` is NOT produced here: the caller keeps Layer L+1's existing deferred
// `rt_mhc_rsqrt_kernel`. Requires H == kHiddenSize, blockDim.x == 256, grid == M.
// ============================================================================
__global__ __launch_bounds__(256) void rt_glp_ffn_post_fold_premix_kernel(
    const __nv_bfloat16* __restrict__ h4_in,   // [M, 4, H] (d_h4_b_)
    const float* __restrict__ sub_out,         // [M, H] FP32 (FFN AllReduce output)
    const float* __restrict__ hc_post,         // [M, 4]
    const float* __restrict__ hc_comb,         // [M, 16]
    __nv_bfloat16* h4_out,                     // [M, 4, H] (d_h4, written then re-read)
    const float* __restrict__ glp_dir,         // [H] unit direction of layer L
    float glp_alpha,
    const float* __restrict__ pre_mix,         // [M, 4] Layer L+1 Attention pre-mix
    const __nv_bfloat16* __restrict__ norm_w,  // [H] Layer L+1 attn_norm (BF16)
    __nv_bfloat16* __restrict__ x_out,         // [M, H]
    uint8_t* __restrict__ act_fp8_out,         // [M, H]
    uint8_t* __restrict__ act_sc_out,          // [M, H/32]
    int M, float eps
) {
    constexpr int H = kHiddenSize;
    constexpr int stride = 256;
    static_assert(H % stride == 0, "GLP fold stride");
    constexpr int n = H / stride;
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(m) * 4 * H;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    constexpr int n_blks = H >> 5;
    constexpr int kNormIt = n_blks / 8;
    static_assert(n_blks % 8 == 0, "norm loop");

    // Weights and the GLP direction do not depend on this kernel's inputs: issue their loads
    // first so they overlap phase 1 (values only, no change to any arithmetic).
    float nwv[kNormIt];
    #pragma unroll
    for (int j = 0; j < kNormIt; ++j) nwv[j] = __bfloat162float(__ldg(norm_w + (warp_id + 8 * j) * 32 + lane));
    float dv[n];
    #pragma unroll
    for (int i = 0; i < n; ++i) dv[i] = __ldg(glp_dir + tid + i * stride);

    // ---- Phase 1: post-update (per-element arithmetic of rt_mhc_post_update_kernel<false>) ----
    const float* ds = hc_comb + static_cast<size_t>(m) * 16;
    const float* hp = hc_post + static_cast<size_t>(m) * 4;
    float c[4][4], pr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        c[0][r] = ds[0 * 4 + r]; c[1][r] = ds[1 * 4 + r]; c[2][r] = ds[2 * 4 + r]; c[3][r] = ds[3 * 4 + r];
        pr[r] = hp[r];
    }
    const __nv_bfloat16* in_row = h4_in + base + tid;
    const float* sub_row = sub_out + static_cast<size_t>(m) * H + tid;
    float x[4][n];
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        const float s0 = __bfloat162float(in_row[0 * H + i * stride]);
        const float s1 = __bfloat162float(in_row[1 * H + i * stride]);
        const float s2 = __bfloat162float(in_row[2 * H + i * stride]);
        const float s3 = __bfloat162float(in_row[3 * H + i * stride]);
        const float sub = __bfloat162float(__float2bfloat16_rn(sub_row[i * stride]));
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float a = c[0][r] * s0 + c[1][r] * s1 + c[2][r] * s2 + c[3][r] * s3 + pr[r] * sub;
            x[r][i] = __bfloat162float(__float2bfloat16_rn(a));
        }
    }

    // ---- Phase 2: ds41_glp_fold_cached<kHiddenSize> (4-stream mean projection) ----
    __nv_bfloat16* row = h4_out + base + tid;
    bool folded = false;
    if (glp_alpha != 0.0f) {
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < n; ++i) {
            const float mean = 0.25f * (x[0][i] + x[1][i] + x[2][i] + x[3][i]);
            sum = __fmaf_rn(mean, dv[i], sum);
        }
        const float scale = -glp_alpha * ds41::cuda::ds41_glp_block_reduce_f32(sum);
        if (scale != 0.0f) {
            folded = true;
            #pragma unroll
            for (int i = 0; i < n; ++i) {
                #pragma unroll
                for (int s = 0; s < 4; ++s)
                    row[s * H + i * stride] = __float2bfloat16_rn(__fmaf_rn(scale, dv[i], x[s][i]));
            }
        }
    }
    if (!folded) {
        // Unfolded post-update values (x is BF16-representable, so the conversion is exact).
        #pragma unroll
        for (int i = 0; i < n; ++i) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) row[s * H + i * stride] = __float2bfloat16_rn(x[s][i]);
        }
    }
    __syncthreads();

    // ---- Phase 3: rt_mhc_pre_mix_rmsnorm_kernel (BF16 norm + block-32 MXFP8 branch) ----
    const float w0 = pre_mix[m * 4 + 0];
    const float w1 = pre_mix[m * 4 + 1];
    const float w2 = pre_mix[m * 4 + 2];
    const float w3 = pre_mix[m * 4 + 3];

    __shared__ __align__(16) __nv_bfloat16 sm_x[kHiddenSize];
    __shared__ double sm_w[8];
    __shared__ float sm_inv_rms;

    const uint4* s0 = reinterpret_cast<const uint4*>(h4_out + base + 0 * H);
    const uint4* s1 = reinterpret_cast<const uint4*>(h4_out + base + 1 * H);
    const uint4* s2 = reinterpret_cast<const uint4*>(h4_out + base + 2 * H);
    const uint4* s3 = reinterpret_cast<const uint4*>(h4_out + base + 3 * H);
    uint4* sm4 = reinterpret_cast<uint4*>(sm_x);
    constexpr int n8 = H >> 3;
    constexpr int kIt = (n8 + 255) / 256;

    // Issue every load of this thread first (values only, order of arithmetic unchanged).
    uint4 pv[kIt][4];
    #pragma unroll
    for (int it = 0; it < kIt; ++it) {
        const int i = tid + it * 256;
        if (i < n8) {
            pv[it][0] = __ldcg(s0 + i); pv[it][1] = __ldcg(s1 + i);
            pv[it][2] = __ldcg(s2 + i); pv[it][3] = __ldcg(s3 + i);
        }
    }
    double d_sq = 0.0;
    #pragma unroll
    for (int it = 0; it < kIt; ++it) {
        const int i = tid + it * 256;
        if (i < n8) {
            const uint4 v0 = pv[it][0];
            const uint4 v1 = pv[it][1];
            const uint4 v2 = pv[it][2];
            const uint4 v3 = pv[it][3];
            const uint32_t a0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t a1[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t a2[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t a3[4] = {v3.x, v3.y, v3.z, v3.w};
            uint32_t out_w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a0[k]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a1[k]));
                float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a2[k]));
                float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a3[k]));
                float rx = w0 * f0.x + w1 * f1.x + w2 * f2.x + w3 * f3.x;
                float ry = w0 * f0.y + w1 * f1.y + w2 * f2.y + w3 * f3.y;
                __nv_bfloat162 b2 = __floats2bfloat162_rn(rx, ry);
                out_w[k] = *reinterpret_cast<const uint32_t*>(&b2);
                float2 bf = __bfloat1622float2(b2);
                d_sq += static_cast<double>(bf.x) * static_cast<double>(bf.x)
                      + static_cast<double>(bf.y) * static_cast<double>(bf.y);
            }
            sm4[i] = make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) d_sq += __shfl_down_sync(0xFFFFFFFFu, d_sq, off);
    if ((tid & 31) == 0) sm_w[tid >> 5] = d_sq;
    __syncthreads();
    if (tid == 0) {
        const double tot = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3] + sm_w[4] + sm_w[5] + sm_w[6] + sm_w[7];
        sm_inv_rms = static_cast<float>(
            1.0 / sqrt(tot / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    __nv_bfloat16* dst = x_out + static_cast<size_t>(m) * H;
    uint8_t* fp8_row = act_fp8_out + static_cast<size_t>(m) * H;
    uint8_t* sc_row  = act_sc_out  + static_cast<size_t>(m) * n_blks;
    #pragma unroll 4
    for (int j = 0; j < kNormIt; ++j) {
        const int b = warp_id + 8 * j;
        const int d = b * 32 + lane;
        const float fx = __bfloat162float(sm_x[d]);
        const float fw = nwv[j];
        const __nv_bfloat16 bv = __float2bfloat16_rn(fw * (fx * inv_rms));
        dst[d] = bv;
        const float fv = __bfloat162float(bv);
        float amax = fabsf(fv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        const float inv_s = dev_ue8m0_to_inv_float(s);
        fp8_row[d] = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv * inv_s)));
        if (lane == 0) sc_row[b] = s;
    }
}

// ============================================================================
// DS41_GLP_FUSED: exact multi-CTA twin of `rt_mhc_rsqrt_kernel` (which runs as ONE
// 256-thread CTA per row and is FP64-throughput bound on a single SM on GB10).
// CTA (w, m) executes warp w of the original CTA m: lane l is original thread
// tid = 32*w + l with the same FP64 chain over vectors tid + 256*k and the same
// `__shfl_down_sync` tree. The final kernel adds the 8 warp partials in the original
// order `((w0 + w1) + w2) + ... + w7` and applies the same `1.0 / sqrt(...)`.
// Requires H4 == 4 * kHiddenSize.
// ============================================================================
__global__ __launch_bounds__(32) void rt_glp_rsqrt_part_kernel(
    const __nv_bfloat16* __restrict__ h4, // [M, H4]
    double* __restrict__ part,            // [M, 8]
    int M
) {
    constexpr int H4 = kHcMult * kHiddenSize;
    const int w = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || w >= 8) return;
    const int tid = w * 32 + static_cast<int>(threadIdx.x);
    const uint4* hm4 = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * H4);
    constexpr int n8 = H4 >> 3;

    double d_sq = 0.0;
    for (int i = tid; i < n8; i += 256) {
        const uint4 v = __ldg(hm4 + i);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        d_sq += static_cast<double>(f0.x) * static_cast<double>(f0.x) + static_cast<double>(f0.y) * static_cast<double>(f0.y);
        d_sq += static_cast<double>(f1.x) * static_cast<double>(f1.x) + static_cast<double>(f1.y) * static_cast<double>(f1.y);
        d_sq += static_cast<double>(f2.x) * static_cast<double>(f2.x) + static_cast<double>(f2.y) * static_cast<double>(f2.y);
        d_sq += static_cast<double>(f3.x) * static_cast<double>(f3.x) + static_cast<double>(f3.y) * static_cast<double>(f3.y);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) d_sq += __shfl_down_sync(0xFFFFFFFFu, d_sq, off);
    if (threadIdx.x == 0) part[static_cast<size_t>(m) * 8 + w] = d_sq;
}

__global__ void rt_glp_rsqrt_final_kernel(
    const double* __restrict__ part, // [M, 8]
    float* __restrict__ out_rsqrt,   // [M]
    int M, float eps
) {
    constexpr int H4 = kHcMult * kHiddenSize;
    const int m = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (m >= M) return;
    const double* sm_w = part + static_cast<size_t>(m) * 8;
    double tot = sm_w[0] + sm_w[1] + sm_w[2] + sm_w[3] + sm_w[4] + sm_w[5] + sm_w[6] + sm_w[7];
    out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot / static_cast<double>(H4) + static_cast<double>(eps)));
}

// ============================================================================
// Ping-pong prefill boundary with a GLP fold: one launch for
//   rt_mhc_post_update_skip_h4b_kernel            (FFN post-update of layer L, h4_b recomputed)
//   launch_ds41_glp_project_mhc4_mean_bf16        (fold of direction L)
// Same operations in the same order:
//   * the post-update is element-wise (two `dev_mhc_mix_pair` with a BF16-RN after each), so it can
//     run in the fold's column layout (thread t owns columns t + 256*i) and stay in registers;
//   * the fold is `ds41_glp_fold_cached`: same column order, `__fmaf_rn` chain, reduction tree and
//     `scale == 0` skip (a skipped row keeps its exact post-update bits, including -0.0).
// Saves one 40 KiB/row write and read of h4. Reads only row m of each input, so a row's result does
// not depend on the microbatch size, its index or the rank that owns it.
// Requires H == kHiddenSize, blockDim.x == 256, grid == M, ffn_band_cols a multiple of 256 (or 0).
// ============================================================================
__global__ __launch_bounds__(256) void rt_glp_pp_post_update_fold_kernel(
    __nv_bfloat16* h4_inout,                         // [M, 4, H] IN: h4 before the Attention update, OUT: folded
    const __nv_bfloat16* __restrict__ attn_sub_bf16, // [M, H]
    const float* __restrict__ attn_hc_post,          // [M, 4]
    const float* __restrict__ attn_hc_comb,          // [M, 16]
    const __nv_bfloat16* __restrict__ ffn_sub_bf16,  // [M, H] or [nb, stride, ffn_band_cols]
    const float* __restrict__ ffn_hc_post,           // [M, 4]
    const float* __restrict__ ffn_hc_comb,           // [M, 16]
    const float* __restrict__ glp_dir,               // [H]
    float glp_alpha,
    int M, int ffn_band_cols, int ffn_band_row_stride,
    const float* __restrict__ attn_scale = nullptr   // [M] o_proj coefficients when attn_sub_bf16 is unprojected
) {
    constexpr int H = kHiddenSize;
    constexpr int stride = 256;
    constexpr int n = H / stride;
    static_assert(H % stride == 0 && n % 2 == 0, "GLP fold stride");
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const size_t row_h = static_cast<size_t>(m) * H;
    __nv_bfloat16* row = h4_inout + row_h * 4 + tid;
    const __nv_bfloat16* attn_row = attn_sub_bf16 + row_h + tid;

    const float* ads = attn_hc_comb + static_cast<size_t>(m) * 16;
    const float* ahp = attn_hc_post + static_cast<size_t>(m) * 4;
    const float* ds  = ffn_hc_comb + static_cast<size_t>(m) * 16;
    const float* hp  = ffn_hc_post + static_cast<size_t>(m) * 4;
    float ac[16], ap[4], fc[16], fp[4];
    #pragma unroll
    for (int k = 0; k < 16; ++k) { ac[k] = ads[k]; fc[k] = ds[k]; }
    #pragma unroll
    for (int k = 0; k < 4; ++k) { ap[k] = ahp[k]; fp[k] = hp[k]; }

    const float oproj_scale = attn_scale ? attn_scale[m] : 0.0f;

    const int band_tiles = (ffn_band_cols > 0) ? ffn_band_cols / stride : n;
    const size_t band_rows = static_cast<size_t>((ffn_band_row_stride > 0) ? ffn_band_row_stride : M);
    auto ffn_at = [&](int i) -> float {
        if (ffn_band_cols <= 0) return __bfloat162float(ffn_sub_bf16[row_h + i * stride + tid]);
        const int b = i / band_tiles;
        return __bfloat162float(ffn_sub_bf16[(static_cast<size_t>(b) * band_rows + static_cast<size_t>(m)) *
                                             static_cast<size_t>(ffn_band_cols) +
                                             static_cast<size_t>((i - b * band_tiles) * stride + tid)]);
    };

    float x[4][n], dv[n], sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < n; i += 2) {
        float2 ha[4], hb[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            ha[s] = make_float2(__bfloat162float(row[s * H + i * stride]),
                                __bfloat162float(row[s * H + (i + 1) * stride]));
        }
        dv[i] = __ldg(glp_dir + tid + i * stride);
        dv[i + 1] = __ldg(glp_dir + tid + (i + 1) * stride);
        float2 asub = make_float2(__bfloat162float(attn_row[i * stride]),
                                  __bfloat162float(attn_row[(i + 1) * stride]));
        if (oproj_scale != 0.0f) {
            asub = __bfloat1622float2(__floats2bfloat162_rn(
                __fmaf_rn(oproj_scale, dv[i], asub.x), __fmaf_rn(oproj_scale, dv[i + 1], asub.y)));
        }
        const float2 fsub = make_float2(ffn_at(i), ffn_at(i + 1));
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            hb[r] = __bfloat1622float2(dev_mhc_mix_pair(
                ac[r], ac[4 + r], ac[8 + r], ac[12 + r], ap[r], ha[0], ha[1], ha[2], ha[3], asub));
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float2 v = __bfloat1622float2(dev_mhc_mix_pair(
                fc[r], fc[4 + r], fc[8 + r], fc[12 + r], fp[r], hb[0], hb[1], hb[2], hb[3], fsub));
            x[r][i] = v.x;
            x[r][i + 1] = v.y;
        }
        #pragma unroll
        for (int j = i; j < i + 2; ++j) {
            const float mean = 0.25f * (x[0][j] + x[1][j] + x[2][j] + x[3][j]);
            sum = __fmaf_rn(mean, dv[j], sum);
        }
    }
    const float scale = (glp_alpha != 0.0f) ? -glp_alpha * ds41::cuda::ds41_glp_block_reduce_f32(sum) : 0.0f;
    #pragma unroll
    for (int i = 0; i < n; ++i) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            row[s * H + i * stride] = __float2bfloat16_rn(
                scale == 0.0f ? x[s][i] : __fmaf_rn(scale, dv[i], x[s][i]));
        }
    }
}
