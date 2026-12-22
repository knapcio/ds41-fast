#pragma once
#include "w2_gpu_fixture.cuh"

namespace ds41::runtime {
// Exact reference shared_w2 band kernel matching rt_prefill_linear_mxfp8_64x128 (K = kI, block-32 W_scale)
static __global__ void ref_shared_w2_band_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ A_sc,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_sc,
    float* __restrict__ C,
    int M, int N_band, int w_row_off, int c_stride
) {
    constexpr int K = kI;
    constexpr int K_BLKS = kKBlks;
    const int n_cta = blockIdx.x * 128;
    const int m_cta = blockIdx.y * 64;
    if (n_cta >= N_band || m_cta >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mw = warp_id >> 1;
    const int nw = warp_id & 1;
    const int wm = mw * 16;
    const int wn = nw * 64;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int b_lane_r = ((lane >> 4) * 8) + (lane & 7);
    const int b_lane_c = (lane >> 3) & 1;

    __shared__ __align__(16) uint4 smA[64][4];
    __shared__ __align__(16) uint4 smB[128][4];
    __shared__ uint16_t smSFA[64];
    __shared__ uint16_t smSFB[4];

    float d0[8], d1[8], d2[8], d3[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) d0[i] = d1[i] = d2[i] = d3[i] = 0.0f;

    for (int step = 0; step < K / 64; ++step) {
        const int kb0 = step * 2;
        const int mr = tid >> 2, c = tid & 3;
        if (m_cta + mr < M) {
            smA[mr][c ^ (mr & 3)] = reinterpret_cast<const uint4*>(
                A + static_cast<size_t>(m_cta + mr) * K + kb0 * 32)[c];
        } else {
            smA[mr][c ^ (mr & 3)] = make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int u = it * 256 + tid;
            const int r = u >> 2, bc = u & 3;
            if (n_cta + r < N_band) {
                smB[r][bc ^ (r & 3)] = reinterpret_cast<const uint4*>(
                    W + static_cast<size_t>(w_row_off + n_cta + r) * K + kb0 * 32)[bc];
            } else {
                smB[r][bc ^ (r & 3)] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64) {
            if (m_cta + tid < M) {
                const uint8_t* p = A_sc + static_cast<size_t>(m_cta + tid) * K_BLKS + kb0;
                smSFA[tid] = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
            } else {
                smSFA[tid] = 0x7F7Fu;
            }
        }
        if (tid < 4) {
            const int gn = n_cta + tid * 32;
            if (gn < N_band) {
                const uint8_t* p = W_sc + static_cast<size_t>((w_row_off + gn) >> 5) * K_BLKS + kb0;
                smSFB[tid] = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
            } else {
                smSFB[tid] = 0x7F7Fu;
            }
        }
        __syncthreads();

        const int r0 = wm + g;
        const uint32_t sfa_pk = smSFA[(t & 1) ? (r0 + 8) : r0];
        const uint32_t sfb_pk0 = smSFB[nw * 2];
        const uint32_t sfb_pk1 = smSFB[nw * 2 + 1];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t sfa_v = (sfa_pk >> (ks * 8)) & 0xFFu;
            const uint32_t sfb_lo = (sfb_pk0 >> (ks * 8)) & 0xFFu;
            const uint32_t sfb_hi = (sfb_pk1 >> (ks * 8)) & 0xFFu;
            uint32_t a0, a1, a2, a3;
            const int ar = wm + a_lane_r, ac = ks * 2 + a_lane_c;
            dev_ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 3)]);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                uint32_t b0, b1, b2, b3;
                const int br = wn + nb * 16 + b_lane_r, bc = ks * 2 + b_lane_c;
                dev_ldmatrix_x4(b0, b1, b2, b3, &smB[br][bc ^ (br & 3)]);
                const uint32_t sfb_v = (nb < 2) ? sfb_lo : sfb_hi;
                dev_mma_m16n8k32_e4m3_e4m3(d0[nb * 2],     d1[nb * 2],     d2[nb * 2],     d3[nb * 2],     a0, a1, a2, a3, b0, b1, sfa_v, sfb_v);
                dev_mma_m16n8k32_e4m3_e4m3(d0[nb * 2 + 1], d1[nb * 2 + 1], d2[nb * 2 + 1], d3[nb * 2 + 1], a0, a1, a2, a3, b2, b3, sfa_v, sfb_v);
            }
        }
        __syncthreads();
    }
    const int gm0 = m_cta + wm + g;
    const int gm1 = gm0 + 8;
    #pragma unroll
    for (int ns = 0; ns < 8; ++ns) {
        const int gn = n_cta + wn + ns * 8 + t * 2;
        if (gn + 1 < N_band) {
            if (gm0 < M) *reinterpret_cast<float2*>(&C[static_cast<size_t>(gm0) * c_stride + gn]) = make_float2(d0[ns], d1[ns]);
            if (gm1 < M) *reinterpret_cast<float2*>(&C[static_cast<size_t>(gm1) * c_stride + gn]) = make_float2(d2[ns], d3[ns]);
        }
    }
}

} // namespace ds41::runtime
