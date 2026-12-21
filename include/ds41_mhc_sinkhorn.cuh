#pragma once
// Included inside the runtime kernel namespace.
template <bool Paired, typename LoadMxFn>
__device__ __forceinline__ void dev_mhc_sinkhorn_from_loader(
    int m, int lane, // lane in [0..15]
    LoadMxFn&& load_mx,
    const float* __restrict__ rsqrt_vals,  // [M]
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb
) {
    // Width 16 makes source lanes relative to the owning half warp.
    // An odd final row never names the inactive half in its mask.
    constexpr int width = Paired ? 16 : 32;
    const unsigned mask = (Paired && (threadIdx.x & 16)) ? 0xFFFF0000u : 0xFFFFu;
    const float sc0 = dev_load_dense_elem(hc_scale, scale_dtype, 0);
    const float sc1 = dev_load_dense_elem(hc_scale, scale_dtype, 1);
    const float sc2 = dev_load_dense_elem(hc_scale, scale_dtype, 2);
    const float rsq = rsqrt_vals[m];

    if (lane < 4) {
        const float b_pre  = dev_load_dense_elem(hc_base, base_dtype, lane);
        const float b_post = dev_load_dense_elem(hc_base, base_dtype, 4 + lane);
        const float z_pre  = (load_mx(lane) * rsq) * sc0 + b_pre;
        const float z_post = (load_mx(4 + lane) * rsq) * sc1 + b_post;
        out_pre[m * 4 + lane]  = (1.0f / (1.0f + expf(-z_pre))) + kHcEps;
        out_post[m * 4 + lane] = 2.0f / (1.0f + expf(-z_post));
    }

    const int r = lane >> 2;
    const int c = lane & 3;
    const int r_base = r << 2;
    const float b_comb = dev_load_dense_elem(hc_base, base_dtype, 8 + lane);
    float v = (load_mx(8 + lane) * rsq) * sc2 + b_comb;

    {
        const float r0 = __shfl_sync(mask, v, r_base + 0, width);
        const float r1 = __shfl_sync(mask, v, r_base + 1, width);
        const float r2 = __shfl_sync(mask, v, r_base + 2, width);
        const float r3 = __shfl_sync(mask, v, r_base + 3, width);
        const float rmax = fmaxf(fmaxf(r0, r1), fmaxf(r2, r3));
        const float ev = expf(v - rmax);
        const float e0 = __shfl_sync(mask, ev, r_base + 0, width);
        const float e1 = __shfl_sync(mask, ev, r_base + 1, width);
        const float e2 = __shfl_sync(mask, ev, r_base + 2, width);
        const float e3 = __shfl_sync(mask, ev, r_base + 3, width);
        v = ev / (e0 + e1 + e2 + e3) + kHcEps;
    }
    {
        const float c0 = __shfl_sync(mask, v, 0 + c, width);
        const float c1 = __shfl_sync(mask, v, 4 + c, width);
        const float c2 = __shfl_sync(mask, v, 8 + c, width);
        const float c3 = __shfl_sync(mask, v, 12 + c, width);
        v /= (c0 + c1 + c2 + c3 + kHcEps);
    }
    #pragma unroll 4
    for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
        const float r0 = __shfl_sync(mask, v, r_base + 0, width);
        const float r1 = __shfl_sync(mask, v, r_base + 1, width);
        const float r2 = __shfl_sync(mask, v, r_base + 2, width);
        const float r3 = __shfl_sync(mask, v, r_base + 3, width);
        v /= (r0 + r1 + r2 + r3 + kHcEps);

        const float c0 = __shfl_sync(mask, v, 0 + c, width);
        const float c1 = __shfl_sync(mask, v, 4 + c, width);
        const float c2 = __shfl_sync(mask, v, 8 + c, width);
        const float c3 = __shfl_sync(mask, v, 12 + c, width);
        v /= (c0 + c1 + c2 + c3 + kHcEps);
    }
    out_comb[static_cast<size_t>(m) * 16 + lane] = v;
}

template <int SPLIT_K, bool Paired = false>
__device__ __forceinline__ void dev_mhc_split_sinkhorn_warp16(
    int m, int lane, // lane in [0..15]
    const float* __restrict__ mixes_split, // [M, 24, SPLIT_K]
    const float* __restrict__ rsqrt_vals,  // [M]
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb
) {
    auto load_mx = [&](int j) -> float {
        const float4* sp4 = reinterpret_cast<const float4*>(
            mixes_split + (static_cast<size_t>(m) * 24 + j) * SPLIT_K);
        if constexpr (SPLIT_K == 40) {
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                const float4 p = dev_ld_cg_f32x4(sp4 + k);
                acc += (p.x + p.y) + (p.z + p.w);
            }
            return acc;
        } else if constexpr (SPLIT_K == 8) {
            const float4 p0 = dev_ld_cg_f32x4(sp4 + 0);
            const float4 p1 = dev_ld_cg_f32x4(sp4 + 1);
            return ((p0.x + p0.y) + (p0.z + p0.w)) + ((p1.x + p1.y) + (p1.z + p1.w));
        } else {
            const float4 p = dev_ld_cg_f32x4(sp4 + 0);
            return (p.x + p.y) + (p.z + p.w);
        }
    };
    dev_mhc_sinkhorn_from_loader<Paired>(
        m, lane, load_mx, rsqrt_vals, hc_scale, scale_dtype, hc_base, base_dtype,
        out_pre, out_post, out_comb);
}
