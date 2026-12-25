// ============================================================================
// tests/test_p21b_prefill_mhc_gpu.cu — Pass 21B GB10 (sm_121a) 0-ULP Exactness,
//   BINV=1, & Cold-L2 (64 MiB Flush) Silicon Verification & Benchmark
//
// Tests the EXACT production headers:
//   - include/ds41_prefill_mhc_direct_ag.cuh   (rt_mhc_presplit_hc_fn_f32_p21b_kernel,
//                                          rt_mhc_p21b_128t_kernel<0,1,2>)
//   - include/ds41_prefill_mhc_opt.cuh    (baseline p13e / skip_h4b)
//   - include/ds41_prefill_attn_opt.cuh   (strided shared_w1w3, Router BF16)
//   - include/ds41_prefill_tma.cuh        (strided TMA shared_w1w3)
//   - include/ds41_prefill_w1w3_warp_tma.cuh  (packed [A|B] CSR hist/scan/scatter)
//   - include/ds41_prefill_moe_tma.cuh    (Zero-Unpack direct moe_ag_buf W1W3 TMA)
// ============================================================================

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_tma.cuh"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_tp2_prefill_wave_lm.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

#define CHECK_CUDA(expr)                                                            \
    do {                                                                            \
        cudaError_t _e = (expr);                                                    \
        if (_e != cudaSuccess) {                                                    \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__, \
                         cudaGetErrorString(_e), static_cast<int>(_e));             \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace ds41::runtime {
namespace {

__device__ __forceinline__ float dev_load_dense_elem(const void* data, uint32_t dtype, size_t idx) {
    if (dtype == ds41::pack::DTYPE_F32) return __ldg(static_cast<const float*>(data) + idx);
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(data) + idx));
}
__device__ __forceinline__ uint64_t dev_evict_first_pol() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint64_t dev_evict_last_pol() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ void dev_cp_async_16b_pol(void* smem_ptr, const void* gmem_ptr, uint64_t pol) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "l"(pol) : "memory");
}
__device__ __forceinline__ void dev_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void dev_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}
template <int N_WAIT>
__device__ __forceinline__ void dev_cp_async_wait_n() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}
[[maybe_unused]] __device__ __forceinline__ void dev_st_f4_cg_pol(float4* ptr, float4 v, uint64_t pol) {
    asm volatile("st.global.cg.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
}
[[maybe_unused]] __device__ __forceinline__ uint32_t dev_ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}
[[maybe_unused]] __device__ __forceinline__ void dev_expand_8fp4_to_mxf8f6f4_b(uint32_t packed8, uint32_t& b0, uint32_t& b1) {
    const uint32_t lo = (packed8 & 0x0F0F0F0Fu) << 2;
    const uint32_t hi = (packed8 & 0xF0F0F0F0u) >> 2;
    b0 = __byte_perm(lo, hi, 0x5140u);
    b1 = __byte_perm(lo, hi, 0x7362u);
}
template <int BID>
__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_pk, uint32_t sfb_pk
) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa_pk), "h"(static_cast<uint16_t>(BID)), "h"(static_cast<uint16_t>(0)),
          "r"(sfb_pk), "h"(static_cast<uint16_t>(BID)), "h"(static_cast<uint16_t>(0)));
}
__device__ __forceinline__ uint4 dev_ld_u4_pol(const uint4* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
    return v;
}
__device__ __forceinline__ float4 dev_ld_f4_cg_pol(const float4* ptr, uint64_t pol) {
    float4 v;
    asm volatile("ld.global.cg.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr), "l"(pol) : "memory");
    return v;
}
__device__ __forceinline__ void dev_st_u4_pol(uint4* ptr, uint4 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
}
__device__ __forceinline__ void dev_st_u2_pol(uint2* ptr, uint2 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol));
}
__device__ __forceinline__ void dev_st_u8_pol(uint8_t* ptr, uint8_t v, uint64_t pol) {
    uint16_t v16 = v;
    asm volatile("st.global.L2::cache_hint.u8 [%0], %1, %2;" :: "l"(ptr), "h"(v16), "l"(pol));
}
__device__ __forceinline__ void dev_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void dev_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float dev_ue8m0_to_inv_float(uint8_t s) {
    const uint32_t inv_exp = (s >= 254u) ? 1u : (254u - static_cast<uint32_t>(s));
    return __uint_as_float(inv_exp << 23);
}
__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp8(float amax) {
    const float raw = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(raw);
    uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (mant != 0u && exp < 254u) exp += 1u;
    if (exp == 0u) exp = 1u;
    return static_cast<uint8_t>(exp);
}
__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f8(v);
    return *reinterpret_cast<uint8_t*>(&f8);
}

// Include production Pass 13E baseline mHC kernels + Pass 21B kernels + Pass 16A CSR kernels!
#include "ds41_prefill_mhc_opt.cuh"
#define DS41_PREFILL_MHC_P21B_DEFINE_KERNELS
#include "ds41_prefill_mhc_direct_ag.cuh"

// Baseline standalone FP64 pre-mix kernel (exact copy of runtime's `rt_mhc_project_and_pre_mix_fused_hilo_kernel`)
template <bool OnTheFlyF32 = false>
__global__ void ref_mhc_standalone_fp64_kernel(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ pre_mix,
    const void* __restrict__ hc_fn_src,
    const __nv_bfloat16* __restrict__ norm_w,
    float* __restrict__ out_mixes,
    __nv_bfloat16* __restrict__ out_x_norm,
    uint8_t* __restrict__ out_act_fp8,
    uint8_t* __restrict__ out_act_scale,
    int M, int H, float eps, int write_x_norm
) {
    constexpr int M_TILE = 16;
    const int m_cta = static_cast<int>(blockIdx.x) * M_TILE;
    const int tid = static_cast<int>(threadIdx.x);
    const int role = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, wn = role * 8;
    const int row_u = tid >> 3, c8 = tid & 7, row_swz_u = c8 ^ (row_u & 7), gm_u = m_cta + row_u;
    const int a_row = lane & 15, a_swz = a_row & 7, a_c1 = lane >> 4;
    const int b_row = wn + (lane & 7), b_swz = b_row & 7, b_c3 = (lane >> 3) & 3;

    __shared__ __align__(16) uint4 smA_u4[4][M_TILE][8];
    __shared__ __align__(16) uint4 smB_u4[4][3][24][8];
    __shared__ float sm_pm[M_TILE][4];
    __shared__ float sm_rsqrt[M_TILE];
    __shared__ float sm_x_rsqrt[M_TILE];

    if (tid < M_TILE * 4) {
        const int r = tid >> 2, c = tid & 3, gm = m_cta + r;
        sm_pm[r][c] = (gm < M) ? __ldg(pre_mix + static_cast<size_t>(gm) * 4 + c) : 0.0f;
    }
    __syncthreads();

    const float pm0 = sm_pm[row_u][0], pm1 = sm_pm[row_u][1];
    const float pm2 = sm_pm[row_u][2], pm3 = sm_pm[row_u][3];
    const size_t h4_base_u = static_cast<size_t>(gm_u) * 4 * H;
    const size_t x_base_u = static_cast<size_t>(gm_u) * H;
    const int H4 = 4 * H, n_blks = H >> 6, k_blocks = H >> 5;
    const uint4* hc_fn_hilo = OnTheFlyF32 ? nullptr : static_cast<const uint4*>(hc_fn_src);
    const float* hc_fn_f32  = OnTheFlyF32 ? static_cast<const float*>(hc_fn_src) : nullptr;
    const uint64_t ef = dev_evict_first_pol();
    uint4* smB_flat = &smB_u4[0][0][0][0];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float dm0 = 0.0f, dm1 = 0.0f, dm2 = 0.0f, dm3 = 0.0f;
    float dl0 = 0.0f, dl1 = 0.0f, dl2 = 0.0f, dl3 = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float gp0 = 0.0f, gp1 = 0.0f, gp2 = 0.0f, gp3 = 0.0f;
    float g01_0 = 0.0f, g01_1 = 0.0f, g01_2 = 0.0f, g01_3 = 0.0f;
    double sq_h4_acc = 0.0, sq_x_acc = 0.0;

    for (int d_blk = 0; d_blk < n_blks; ++d_blk) {
        const int col = (d_blk << 6) + c8 * 8;
        if constexpr (OnTheFlyF32) {
            dev_mhc_load_smB_onthefly_f32<128>(smB_flat, hc_fn_f32, d_blk, H, tid, ef);
        } else {
            const uint4* w_blk = hc_fn_hilo + static_cast<size_t>(d_blk) * 2304u;
            for (int u = 0; u < 18; ++u) smB_flat[u * 128 + tid] = __ldg(w_blk + u * 128 + tid);
        }
        if (gm_u < M) {
            float2 xacc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(h4 + h4_base_u + r * H + col));
                smA_u4[r][row_u][row_swz_u] = v;
                const float pmr = (r == 0) ? pm0 : ((r == 1) ? pm1 : ((r == 2) ? pm2 : pm3));
                const uint32_t aw[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 bfv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&aw[k]));
                    sq_h4_acc += static_cast<double>(bfv.x) * static_cast<double>(bfv.x)
                               + static_cast<double>(bfv.y) * static_cast<double>(bfv.y);
                    xacc[k].x = fmaf(pmr, bfv.x, xacc[k].x);
                    xacc[k].y = fmaf(pmr, bfv.y, xacc[k].y);
                }
            }
            uint32_t xw[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(xacc[k].x, xacc[k].y);
                xw[k] = *reinterpret_cast<const uint32_t*>(&b2);
                const float2 xbf = __bfloat1622float2(b2);
                sq_x_acc += static_cast<double>(xbf.x) * static_cast<double>(xbf.x)
                          + static_cast<double>(xbf.y) * static_cast<double>(xbf.y);
            }
            *reinterpret_cast<uint4*>(out_x_norm + x_base_u + col) = make_uint4(xw[0], xw[1], xw[2], xw[3]);
        } else {
            for (int r = 0; r < 4; ++r) smA_u4[r][row_u][row_swz_u] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        if (role < 3) {
            for (int r = 0; r < 4; ++r) {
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
                const int sk = (d_blk >> 1) & 3;
                if (sk == 0) { gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3; }
                else if (sk == 1) { g01_0 = gp0 + v0; g01_1 = gp1 + v1; g01_2 = gp2 + v2; g01_3 = gp3 + v3; }
                else if (sk == 2) { gp0 = v0; gp1 = v1; gp2 = v2; gp3 = v3; }
                else { acc0 += g01_0 + (gp0 + v0); acc1 += g01_1 + (gp1 + v1); acc2 += g01_2 + (gp2 + v2); acc3 += g01_3 + (gp3 + v3); }
            }
        }
        __syncthreads();
    }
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
        const int r0 = m_cta + g, r1 = m_cta + g + 8, c0 = wn + t * 2;
        if (r0 < M) { out_mixes[static_cast<size_t>(r0) * 24 + c0] = t0 * sm_rsqrt[g]; out_mixes[static_cast<size_t>(r0) * 24 + c0 + 1] = t1 * sm_rsqrt[g]; }
        if (r1 < M) { out_mixes[static_cast<size_t>(r1) * 24 + c0] = t2 * sm_rsqrt[g + 8]; out_mixes[static_cast<size_t>(r1) * 24 + c0 + 1] = t3 * sm_rsqrt[g + 8]; }
    }
    const float inv_rms = sm_x_rsqrt[row_u];
    const int sc_sub = c8 & 3, sc_half = c8 >> 2;
    for (int d_off = 0; d_off < H; d_off += 64) {
        const int col = d_off + c8 * 8;
        float2 fy[4]; uint32_t yw[4]; float amax = 0.0f;
        if (gm_u < M) {
            const uint4 xv = *reinterpret_cast<const uint4*>(out_x_norm + x_base_u + col);
            const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w + col));
            const uint32_t xa[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
            for (int k = 0; k < 4; ++k) {
                const float2 fx = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xa[k]));
                const float2 fw = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wa[k]));
                const __nv_bfloat162 b = __floats2bfloat162_rn(fw.x * (fx.x * inv_rms), fw.y * (fx.y * inv_rms));
                yw[k] = *reinterpret_cast<const uint32_t*>(&b);
                fy[k] = __bfloat1622float2(b);
                amax = fmaxf(amax, fmaxf(fabsf(fy[k].x), fabsf(fy[k].y)));
            }
            if (write_x_norm) *reinterpret_cast<uint4*>(out_x_norm + x_base_u + col) = make_uint4(yw[0], yw[1], yw[2], yw[3]);
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        if (gm_u < M) {
            const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
            const float is = dev_ue8m0_to_inv_float(s);
            const uint32_t p0 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].x * is))))
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[0].y * is)))) << 8)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].x * is)))) << 16)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[1].y * is)))) << 24);
            const uint32_t p1 = static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].x * is))))
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[2].y * is)))) << 8)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].x * is)))) << 16)
                              | (static_cast<uint32_t>(dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy[3].y * is)))) << 24);
            *reinterpret_cast<uint2*>(out_act_fp8 + x_base_u + col) = make_uint2(p0, p1);
            if (sc_sub == 0) out_act_scale[static_cast<size_t>(gm_u) * k_blocks + (d_off >> 5) + sc_half] = s;
        }
    }
}

// Independent Sinkhorn-20 reference matching rt_mhc_split_sinkhorn_kernel (explicit fmaf,
// never delegating to dev_p21b_sinkhorn_hw16 so FMA-contraction mismatches cannot hide).
__global__ void ref_mhc_split_sinkhorn_kernel(
    const float* __restrict__ mixes,
    const void* __restrict__ hc_scale, uint32_t scale_dtype,
    const void* __restrict__ hc_base,  uint32_t base_dtype,
    float* __restrict__ out_pre, float* __restrict__ out_post, float* __restrict__ out_comb,
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (m >= M || tid >= 16) return;

    const float sc0 = dev_load_dense_elem(hc_scale, scale_dtype, 0);
    const float sc1 = dev_load_dense_elem(hc_scale, scale_dtype, 1);
    const float sc2 = dev_load_dense_elem(hc_scale, scale_dtype, 2);
    const float* mx = mixes + static_cast<size_t>(m) * 24;

    if (tid < 4) {
        const float b_pre  = dev_load_dense_elem(hc_base, base_dtype, tid);
        const float b_post = dev_load_dense_elem(hc_base, base_dtype, 4 + tid);
        const float z_pre  = fmaf(mx[tid], sc0, b_pre);
        const float z_post = fmaf(mx[4 + tid], sc1, b_post);
        out_pre[static_cast<size_t>(m) * 4 + tid]  = (1.0f / (1.0f + expf(-z_pre))) + ds41::kHcEps;
        out_post[static_cast<size_t>(m) * 4 + tid] = 2.0f / (1.0f + expf(-z_post));
    }

    const int r = tid >> 2;
    const int c = tid & 3;
    const int r_base = r << 2;
    const float b_comb = dev_load_dense_elem(hc_base, base_dtype, 8 + tid);
    float v = fmaf(mx[8 + tid], sc2, b_comb);
    {
        const float r0 = __shfl_sync(0xFFFFu, v, r_base + 0);
        const float r1 = __shfl_sync(0xFFFFu, v, r_base + 1);
        const float r2 = __shfl_sync(0xFFFFu, v, r_base + 2);
        const float r3 = __shfl_sync(0xFFFFu, v, r_base + 3);
        const float ev = expf(v - fmaxf(fmaxf(r0, r1), fmaxf(r2, r3)));
        const float e0 = __shfl_sync(0xFFFFu, ev, r_base + 0);
        const float e1 = __shfl_sync(0xFFFFu, ev, r_base + 1);
        const float e2 = __shfl_sync(0xFFFFu, ev, r_base + 2);
        const float e3 = __shfl_sync(0xFFFFu, ev, r_base + 3);
        v = ev / (e0 + e1 + e2 + e3) + ds41::kHcEps;
    }
    {
        const float c0 = __shfl_sync(0xFFFFu, v, 0 + c);
        const float c1 = __shfl_sync(0xFFFFu, v, 4 + c);
        const float c2 = __shfl_sync(0xFFFFu, v, 8 + c);
        const float c3 = __shfl_sync(0xFFFFu, v, 12 + c);
        v /= (c0 + c1 + c2 + c3 + ds41::kHcEps);
    }
    #pragma unroll 4
    for (int it = 0; it < ds41::kHcSinkhornIters - 1; ++it) {
        const float r0 = __shfl_sync(0xFFFFu, v, r_base + 0);
        const float r1 = __shfl_sync(0xFFFFu, v, r_base + 1);
        const float r2 = __shfl_sync(0xFFFFu, v, r_base + 2);
        const float r3 = __shfl_sync(0xFFFFu, v, r_base + 3);
        v /= (r0 + r1 + r2 + r3 + ds41::kHcEps);
        const float c0 = __shfl_sync(0xFFFFu, v, 0 + c);
        const float c1 = __shfl_sync(0xFFFFu, v, 4 + c);
        const float c2 = __shfl_sync(0xFFFFu, v, 8 + c);
        const float c3 = __shfl_sync(0xFFFFu, v, 12 + c);
        v /= (c0 + c1 + c2 + c3 + ds41::kHcEps);
    }
    out_comb[static_cast<size_t>(m) * 16 + tid] = v;
}

__global__ void ref_router_topk6_kernel(
    const float* __restrict__ raw_scores,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_eids,
    float* __restrict__ out_rw,
    int M,
    uint8_t* __restrict__ direct_ag_packed
) {
    const int m = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (m >= M) return;
    const float* rs = raw_scores + static_cast<size_t>(m) * ds41::kNumRoutedExperts;
    int32_t sel_e[6];
    float sel_r[6];
    for (int k = 0; k < 6; ++k) {
        float bv = -1e30f, br = 0.0f;
        int bi = ds41::kNumRoutedExperts;
        for (int e = lane; e < ds41::kNumRoutedExperts; e += 32) {
            bool used = false;
            for (int p = 0; p < k; ++p) if (sel_e[p] == e) used = true;
            if (!used) {
                const float r = rs[e];
                const float s = r + bias[e];
                if (s > bv || (s == bv && e < bi)) { bv = s; br = r; bi = e; }
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const float orv = __shfl_xor_sync(0xFFFFFFFFu, br, off);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; br = orv; bi = oi; }
        }
        sel_e[k] = bi;
        sel_r[k] = br;
    }
    if (lane == 0) {
        float sum = 0.0f;
        for (int k = 0; k < 6; ++k) sum += sel_r[k];
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        int32_t* ep = out_eids + static_cast<size_t>(m) * 6;
        float*   rp = out_rw   + static_cast<size_t>(m) * 6;
        for (int k = 0; k < 6; ++k) { ep[k] = sel_e[k]; rp[k] = sel_r[k] * inv; }
        if (direct_ag_packed) {
            uint8_t* dst = direct_ag_packed + static_cast<size_t>(m) * ds41::prefill_p21b::kMoeAgRowBytes;
            for (int k = 0; k < 6; ++k) {
                reinterpret_cast<int32_t*>(dst + ds41::prefill_p21b::kMoeAgEidsOffset)[k] = sel_e[k];
                reinterpret_cast<float*>(dst + ds41::prefill_p21b::kMoeAgRwOffset)[k] = sel_r[k] * inv;
            }
        }
    }
}

__global__ void ref_sp_unpack_moe_ag_kernel(
    const uint8_t* __restrict__ packed_all,
    uint8_t* __restrict__ fp8_full,
    uint8_t* __restrict__ sc_full,
    int32_t* __restrict__ eids_full,
    float* __restrict__ rw_full,
    int M, int M_sp_stride, int self_rank
) {
    constexpr size_t kRowU4 = ds41::prefill_p21b::kMoeAgRowBytes / 16u; // 333
    const size_t tot_u4 = static_cast<size_t>(M) * kRowU4;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint4* src_4 = reinterpret_cast<const uint4*>(packed_all);
    uint4* fp8_4 = reinterpret_cast<uint4*>(fp8_full);
    uint4* sc_4  = reinterpret_cast<uint4*>(sc_full);
    for (size_t idx = tid; idx < tot_u4; idx += stride) {
        const size_t m = idx / kRowU4;
        const int owner = static_cast<int>(m) / M_sp_stride;
        if (owner == self_rank) continue;
        const size_t col = idx - m * kRowU4;
        if (col >= 333u) continue;
        const uint4 v = src_4[idx];
        if (col < 320u) {
            fp8_4[m * 320u + col] = v;
        } else if (col < 330u) {
            sc_4[m * 10u + (col - 320u)] = v;
        } else {
            uint32_t* ep = reinterpret_cast<uint32_t*>(eids_full + m * 6u);
            uint32_t* rp = reinterpret_cast<uint32_t*>(rw_full + m * 6u);
            if (col == 330u) { ep[0] = v.x; ep[1] = v.y; ep[2] = v.z; ep[3] = v.w; }
            else if (col == 331u) { ep[4] = v.x; ep[5] = v.y; rp[0] = v.z; rp[1] = v.w; }
            else { rp[2] = v.x; rp[3] = v.y; rp[4] = v.z; rp[5] = v.w; }
        }
    }
}

// Include production Pass 16A CSR kernels (both unpacked and new packed Zero-Unpack kernels!)
#include "ds41_prefill_w1w3_warp_tma.cuh"

__global__ void l2_flush_kernel(uint4* buf, size_t n_u4, uint32_t seed) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n_u4; i += stride) {
        uint4 v = buf[i];
        v.x ^= seed;
        buf[i] = v;
    }
}

} // namespace
} // namespace ds41::runtime

using namespace ds41::runtime;

static size_t count_byte_diffs(const void* d_a, const void* d_b, size_t bytes) {
    std::vector<uint8_t> ha(bytes), hb(bytes);
    CHECK_CUDA(cudaMemcpy(ha.data(), d_a, bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hb.data(), d_b, bytes, cudaMemcpyDeviceToHost));
    size_t diffs = 0;
    for (size_t i = 0; i < bytes; ++i) if (ha[i] != hb[i]) ++diffs;
    return diffs;
}

template <typename Fn>
static double bench_cold_ms(uint4* d_flush, size_t flush_u4, Fn&& fn, int warm = 3, int iters = 12) {
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    for (int i = 0; i < warm; ++i) {
        l2_flush_kernel<<<192, 256>>>(d_flush, flush_u4, static_cast<uint32_t>(i + 1));
        fn();
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        l2_flush_kernel<<<192, 256>>>(d_flush, flush_u4, static_cast<uint32_t>(i + 100));
        CHECK_CUDA(cudaEventRecord(e0));
        fn();
        CHECK_CUDA(cudaEventRecord(e1));
        CHECK_CUDA(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
        ts.push_back(ms);
    }
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    std::sort(ts.begin(), ts.end());
    return static_cast<double>(ts[ts.size() / 2]);
}

static bool create_mxfp4_tmap(CUtensorMap& tmap, const uint8_t* ptr, int I_dim, int H_dim) {
    uint64_t gdim[2] = {static_cast<uint64_t>(H_dim / 2), static_cast<uint64_t>(I_dim)};
    uint64_t gstr[1] = {static_cast<uint64_t>(H_dim / 2)};
    uint32_t bdim[2] = {64u, 96u};
    uint32_t estr[2] = {1u, 1u};
    return cuTensorMapEncodeTiled(
               &tmap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
               const_cast<uint8_t*>(ptr), gdim, gstr, bdim, estr,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

int main() {
    CHECK_CUDA(cudaSetDevice(0));
    CUresult cu_rc = cuInit(0);
    if (cu_rc != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuInit failed (%d)\n", static_cast<int>(cu_rc));
        return 1;
    }

    constexpr int H = 5120;
    constexpr int M_sp = 2048;
    constexpr int Ma = 8192;
    constexpr int Mb = 8192;
    constexpr int M_tot = Ma + Mb;
    constexpr int E = ds41::kNumRoutedExperts; // 384
    constexpr int K_top = ds41::kTopK;         // 6
    constexpr int I_rank = 576;
    constexpr int I_sh_small = 576;
    constexpr int I_sh_tma = 2304;
    constexpr int kAgRB = ds41::prefill_p21b::kMoeAgRowBytes; // 5328
    constexpr float eps = 1e-6f;
    constexpr int sm_count = 48;

    // 64 MiB L2 flush buffer
    constexpr size_t flush_bytes = 64u << 20;
    constexpr size_t flush_u4 = flush_bytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
    CHECK_CUDA(cudaMemset(d_flush, 0x5A, flush_bytes));

    std::mt19937 rng(21021);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::uniform_real_distribution<float> ud(0.1f, 0.9f);

    // =========================================================================
    // PART 1: Pass 21B mHC Kernels (MODE 0, MODE 1, MODE 2) — 0-ULP & BINV=1
    // =========================================================================
    std::printf("=== PART 1: Pass 21B mHC 0-ULP Exactness & BINV=1 ===\n");
    std::vector<__nv_bfloat16> h_h4(static_cast<size_t>(M_sp) * 4 * H);
    std::vector<__nv_bfloat16> h_asub(static_cast<size_t>(M_sp) * H);
    std::vector<__nv_bfloat16> h_fsub(static_cast<size_t>(M_sp) * H);
    std::vector<__nv_bfloat16> h_normw(H);
    std::vector<float> h_apost(M_sp * 4), h_acomb(M_sp * 16);
    std::vector<float> h_fpost(M_sp * 4), h_fcomb(M_sp * 16);
    std::vector<float> h_pm(M_sp * 4);
    std::vector<float> h_hcfn(24u * 4u * H);
    std::vector<float> h_hcsc(3), h_hcbase(24);
    std::vector<__nv_bfloat16> h_wgate(static_cast<size_t>(E) * H);
    std::vector<float> h_gbias(E);

    for (auto& x : h_h4) x = __float2bfloat16(nd(rng));
    for (auto& x : h_asub) x = __float2bfloat16(nd(rng));
    for (auto& x : h_fsub) x = __float2bfloat16(nd(rng));
    for (auto& x : h_normw) x = __float2bfloat16(0.5f + ud(rng));
    for (auto& x : h_apost) x = ud(rng);
    for (auto& x : h_acomb) x = ud(rng) * 0.25f;
    for (auto& x : h_fpost) x = ud(rng);
    for (auto& x : h_fcomb) x = ud(rng) * 0.25f;
    for (auto& x : h_pm) x = ud(rng) * 0.25f;
    for (auto& x : h_hcfn) x = nd(rng) * 0.1f;
    for (int i = 0; i < 3; ++i) h_hcsc[i] = 0.05f + 0.02f * i;
    for (int i = 0; i < 24; ++i) h_hcbase[i] = nd(rng) * 0.2f;
    for (auto& x : h_wgate) x = __float2bfloat16(nd(rng) * 0.05f);
    for (auto& x : h_gbias) x = nd(rng) * 0.05f;
    // Inject extreme exponent values into row 13 for standalone TwoSum fallback coverage!
    h_h4[static_cast<size_t>(13) * 4 * H + 0] = __float2bfloat16(1e18f);
    h_h4[static_cast<size_t>(13) * 4 * H + 7] = __float2bfloat16(1e-22f);

    __nv_bfloat16 *d_h4_orig, *d_h4_ref, *d_h4_new, *d_h4o_ref, *d_h4o_new;
    __nv_bfloat16 *d_asub, *d_fsub, *d_fsub_band, *d_normw, *d_wgate;
    __nv_bfloat16 *d_xn_ref, *d_xn_new, *d_xscr;
    float *d_apost, *d_acomb, *d_fpost, *d_fcomb, *d_pm, *d_hcfn, *d_hcsc, *d_hcbase, *d_gbias;
    float *d_mix_ref, *d_pre_ref, *d_post_ref, *d_comb_ref;
    float *d_pre_new, *d_post_new, *d_comb_new;
    float *d_rraw_ref, *d_rraw_new, *d_rw_ref, *d_rw_new;
    int32_t *d_eids_ref, *d_eids_new;
    uint8_t *d_fp8_ref, *d_sc_ref, *d_ag_ref, *d_fp8_new, *d_sc_new, *d_ag_new;
    uint4 *d_hilo;

    CHECK_CUDA(cudaMalloc(&d_h4_orig, h_h4.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_ref,  h_h4.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_h4_new,  h_h4.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_h4o_ref, h_h4.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_h4o_new, h_h4.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_asub,    h_asub.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_fsub,    h_fsub.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_fsub_band, h_fsub.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_normw,   h_normw.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_wgate,   h_wgate.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_xn_ref,  static_cast<size_t>(M_sp) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_xn_new,  static_cast<size_t>(M_sp) * H * 2));
    CHECK_CUDA(cudaMalloc(&d_xscr,    ds41::prefill_p21b::mhc_p21b_x_scratch_bytes(96, H)));
    CHECK_CUDA(cudaMalloc(&d_apost,   h_apost.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_acomb,   h_acomb.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_fpost,   h_fpost.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_fcomb,   h_fcomb.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_pm,      h_pm.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_hcfn,    h_hcfn.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_hcsc,    h_hcsc.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_hcbase,  h_hcbase.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_gbias,   h_gbias.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_mix_ref, static_cast<size_t>(M_sp) * 24 * 4));
    CHECK_CUDA(cudaMalloc(&d_pre_ref, static_cast<size_t>(M_sp) * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_post_ref,static_cast<size_t>(M_sp) * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_comb_ref,static_cast<size_t>(M_sp) * 16 * 4));
    CHECK_CUDA(cudaMalloc(&d_pre_new, static_cast<size_t>(M_sp) * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_post_new,static_cast<size_t>(M_sp) * 4 * 4));
    CHECK_CUDA(cudaMalloc(&d_comb_new,static_cast<size_t>(M_sp) * 16 * 4));
    CHECK_CUDA(cudaMalloc(&d_rraw_ref,static_cast<size_t>(M_sp) * E * 4));
    CHECK_CUDA(cudaMalloc(&d_rraw_new,static_cast<size_t>(M_sp) * E * 4));
    CHECK_CUDA(cudaMalloc(&d_eids_ref,static_cast<size_t>(M_sp) * K_top * 4));
    CHECK_CUDA(cudaMalloc(&d_eids_new,static_cast<size_t>(M_sp) * K_top * 4));
    CHECK_CUDA(cudaMalloc(&d_rw_ref,  static_cast<size_t>(M_sp) * K_top * 4));
    CHECK_CUDA(cudaMalloc(&d_rw_new,  static_cast<size_t>(M_sp) * K_top * 4));
    CHECK_CUDA(cudaMalloc(&d_fp8_ref, static_cast<size_t>(M_sp) * H));
    CHECK_CUDA(cudaMalloc(&d_sc_ref,  static_cast<size_t>(M_sp) * (H / 32)));
    CHECK_CUDA(cudaMalloc(&d_ag_ref,  static_cast<size_t>(M_sp) * kAgRB));
    CHECK_CUDA(cudaMalloc(&d_fp8_new, static_cast<size_t>(M_sp) * H));
    CHECK_CUDA(cudaMalloc(&d_sc_new,  static_cast<size_t>(M_sp) * (H / 32)));
    CHECK_CUDA(cudaMalloc(&d_ag_new,  static_cast<size_t>(M_sp) * kAgRB));
    CHECK_CUDA(cudaMalloc(&d_hilo,    ds41::prefill_p21b::kHcFnHiloScratchBytes));

    CHECK_CUDA(cudaMemcpy(d_h4_orig, h_h4.data(), h_h4.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_asub,    h_asub.data(), h_asub.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fsub,    h_fsub.data(), h_fsub.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_normw,   h_normw.data(), h_normw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wgate,   h_wgate.data(), h_wgate.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_apost,   h_apost.data(), h_apost.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_acomb,   h_acomb.data(), h_acomb.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fpost,   h_fpost.data(), h_fpost.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fcomb,   h_fcomb.data(), h_fcomb.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pm,      h_pm.data(), h_pm.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hcfn,    h_hcfn.data(), h_hcfn.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hcsc,    h_hcsc.data(), h_hcsc.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hcbase,  h_hcbase.data(), h_hcbase.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gbias,   h_gbias.data(), h_gbias.size() * 4, cudaMemcpyHostToDevice));

    // Build Mode-1 4-band layout of fsub (`[4, M_sp, 1280]`)
    {
        std::vector<__nv_bfloat16> h_fb(static_cast<size_t>(M_sp) * H);
        constexpr int bc = 1280;
        for (int b = 0; b < 4; ++b) {
            for (int r = 0; r < M_sp; ++r) {
                std::memcpy(&h_fb[(static_cast<size_t>(b) * M_sp + r) * bc],
                            &h_fsub[static_cast<size_t>(r) * H + b * bc], bc * 2);
            }
        }
        CHECK_CUDA(cudaMemcpy(d_fsub_band, h_fb.data(), h_fb.size() * 2, cudaMemcpyHostToDevice));
    }

    // Pre-split hc_fn ONCE via Pass 21B kernel
    rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256>>>(d_hcfn, d_hilo, H);
    CHECK_CUDA(cudaDeviceSynchronize());

    int failures = 0;
    auto check0 = [&](const char* name, size_t diffs) {
        std::printf("  [0-ULP] %-44s : %zu byte diffs %s\n", name, diffs, diffs == 0 ? "PASS" : "FAIL");
        if (diffs != 0) ++failures;
    };

    // 1A. MODE 0 (`mhc_router`, with h4_out + fp8_sp + moe_ag + Router BF16 + TopK6)
    {
        const int g = ds41_mhc_p13e_grid(M_sp, sm_count, 1);
        CHECK_CUDA(cudaMemset(d_ag_ref, 0, static_cast<size_t>(M_sp) * kAgRB));
        CHECK_CUDA(cudaMemset(d_ag_new, 0, static_cast<size_t>(M_sp) * kAgRB));
        rt_mhc_post_update_next_fused_p13e_kernel<true, true><<<g, 128>>>(
            d_h4_orig, d_asub, d_apost, d_acomb, d_pm, d_hcfn, d_normw,
            d_h4o_ref, d_mix_ref, d_xn_ref, d_fp8_ref, d_sc_ref, M_sp, H, eps, 1, 0, d_ag_ref, kAgRB);
        ref_mhc_split_sinkhorn_kernel<<<M_sp, 16>>>(
            d_mix_ref, d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_pre_ref, d_post_ref, d_comb_ref, M_sp);
        ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
            d_xn_ref, d_wgate, d_rraw_ref, M_sp, E, H, 1.0f, nullptr, 0);
        ref_router_topk6_kernel<<<M_sp, 32>>>(d_rraw_ref, d_gbias, d_eids_ref, d_rw_ref, M_sp, d_ag_ref);

        rt_mhc_p21b_128t_kernel<0><<<g, 128>>>(
            d_h4_orig, d_asub, d_apost, d_acomb, nullptr, nullptr, nullptr,
            d_pm, d_hilo, d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, d_h4o_new, d_pre_new, d_post_new, d_comb_new,
            d_xscr, d_xn_new, d_fp8_new, d_sc_new, d_ag_new, M_sp, H, eps, 1, true);
        ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
            d_xn_new, d_wgate, d_rraw_new, M_sp, E, H, 1.0f, nullptr, 0);
        ref_router_topk6_kernel<<<M_sp, 32>>>(d_rraw_new, d_gbias, d_eids_new, d_rw_new, M_sp, d_ag_new);
        CHECK_CUDA(cudaDeviceSynchronize());

        check0("MODE0 mhc_router pre",   count_byte_diffs(d_pre_ref,  d_pre_new,  M_sp * 4 * 4));
        check0("MODE0 mhc_router post",  count_byte_diffs(d_post_ref, d_post_new, M_sp * 4 * 4));
        check0("MODE0 mhc_router comb",  count_byte_diffs(d_comb_ref, d_comb_new, M_sp * 16 * 4));
        check0("MODE0 mhc_router h4o",   count_byte_diffs(d_h4o_ref,  d_h4o_new,  h_h4.size() * 2));
        check0("MODE0 mhc_router xnorm", count_byte_diffs(d_xn_ref,   d_xn_new,   static_cast<size_t>(M_sp) * H * 2));
        check0("MODE0 mhc_router fp8",   count_byte_diffs(d_fp8_ref,  d_fp8_new,  static_cast<size_t>(M_sp) * H));
        check0("MODE0 mhc_router sc",    count_byte_diffs(d_sc_ref,   d_sc_new,   static_cast<size_t>(M_sp) * (H / 32)));
        check0("MODE0 mhc_router moeag", count_byte_diffs(d_ag_ref,   d_ag_new,   static_cast<size_t>(M_sp) * kAgRB));
        check0("MODE0 router eids",      count_byte_diffs(d_eids_ref, d_eids_new, static_cast<size_t>(M_sp) * K_top * 4));
        check0("MODE0 router rw",        count_byte_diffs(d_rw_ref,   d_rw_new,   static_cast<size_t>(M_sp) * K_top * 4));

        // Also cover PIPE=true against the same independent reference (sentinel-fill outputs first
        // so a missing write cannot silently inherit PIPE=false results).
        CHECK_CUDA(cudaMemset(d_pre_new,  0xA5, static_cast<size_t>(M_sp) * 4 * 4));
        CHECK_CUDA(cudaMemset(d_post_new, 0xA5, static_cast<size_t>(M_sp) * 4 * 4));
        CHECK_CUDA(cudaMemset(d_comb_new, 0xA5, static_cast<size_t>(M_sp) * 16 * 4));
        CHECK_CUDA(cudaMemset(d_h4o_new,  0xA5, h_h4.size() * 2));
        CHECK_CUDA(cudaMemset(d_xn_new,   0xA5, static_cast<size_t>(M_sp) * H * 2));
        CHECK_CUDA(cudaMemset(d_fp8_new,  0xA5, static_cast<size_t>(M_sp) * H));
        CHECK_CUDA(cudaMemset(d_sc_new,   0xA5, static_cast<size_t>(M_sp) * (H / 32)));
        CHECK_CUDA(cudaMemset(d_rraw_new, 0xA5, static_cast<size_t>(M_sp) * E * 4));
        CHECK_CUDA(cudaMemset(d_eids_new, 0xA5, static_cast<size_t>(M_sp) * K_top * 4));
        CHECK_CUDA(cudaMemset(d_rw_new,   0xA5, static_cast<size_t>(M_sp) * K_top * 4));
        CHECK_CUDA(cudaMemset(d_ag_new,   0,    static_cast<size_t>(M_sp) * kAgRB));
        rt_mhc_p21b_128t_kernel<0, false, true><<<g, 128>>>(
            d_h4_orig, d_asub, d_apost, d_acomb, nullptr, nullptr, nullptr,
            d_pm, d_hilo, d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, d_h4o_new, d_pre_new, d_post_new, d_comb_new,
            d_xscr, d_xn_new, d_fp8_new, d_sc_new, d_ag_new, M_sp, H, eps, 1, true);
        ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
            d_xn_new, d_wgate, d_rraw_new, M_sp, E, H, 1.0f, nullptr, 0);
        ref_router_topk6_kernel<<<M_sp, 32>>>(d_rraw_new, d_gbias, d_eids_new, d_rw_new, M_sp, d_ag_new);
        CHECK_CUDA(cudaDeviceSynchronize());
        check0("MODE0 PIPE=1 full parity",
               count_byte_diffs(d_pre_ref, d_pre_new, M_sp * 4 * 4)
             + count_byte_diffs(d_post_ref, d_post_new, M_sp * 4 * 4)
             + count_byte_diffs(d_comb_ref, d_comb_new, M_sp * 16 * 4)
             + count_byte_diffs(d_h4o_ref, d_h4o_new, h_h4.size() * 2)
             + count_byte_diffs(d_xn_ref, d_xn_new, static_cast<size_t>(M_sp) * H * 2)
             + count_byte_diffs(d_fp8_ref, d_fp8_new, static_cast<size_t>(M_sp) * H)
             + count_byte_diffs(d_sc_ref, d_sc_new, static_cast<size_t>(M_sp) * (H / 32))
             + count_byte_diffs(d_ag_ref, d_ag_new, static_cast<size_t>(M_sp) * kAgRB)
             + count_byte_diffs(d_eids_ref, d_eids_new, static_cast<size_t>(M_sp) * K_top * 4)
             + count_byte_diffs(d_rw_ref, d_rw_new, static_cast<size_t>(M_sp) * K_top * 4));
    }

    // 1B. MODE 1 (`mhc_pre skip_h4b`, wxn=0, wxn=1, AND Mode-1 4-band + odd M=2045!)
    for (int cfg = 0; cfg < 3; ++cfg) {
        const int mc = (cfg == 2) ? 2045 : M_sp;
        const int wxn = (cfg == 1) ? 1 : 0;
        const int bcols = (cfg == 2) ? 1280 : 0;
        const int bstr  = (cfg == 2) ? M_sp : 0;
        const __nv_bfloat16* fsrc = (cfg == 2) ? d_fsub_band : d_fsub;
        const int g = ds41_mhc_p13e_grid(mc, sm_count, wxn);

        CHECK_CUDA(cudaMemcpy(d_h4_ref, d_h4_orig, h_h4.size() * 2, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_h4_new, d_h4_orig, h_h4.size() * 2, cudaMemcpyDeviceToDevice));

        rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<true><<<g, 128>>>(
            d_h4_ref, d_asub, d_apost, d_acomb, fsrc, d_fpost, d_fcomb, d_pm, d_hcfn,
            d_normw, d_mix_ref, d_xn_ref, d_fp8_ref, d_sc_ref, mc, H, eps, wxn, bcols, bstr);
        ref_mhc_split_sinkhorn_kernel<<<mc, 16>>>(
            d_mix_ref, d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_pre_ref, d_post_ref, d_comb_ref, mc);

        rt_mhc_p21b_128t_kernel<1><<<g, 128>>>(
            d_h4_new, d_asub, d_apost, d_acomb, fsrc, d_fpost, d_fcomb, d_pm, d_hilo,
            d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, nullptr, d_pre_new, d_post_new, d_comb_new,
            d_xscr, d_xn_new, d_fp8_new, d_sc_new, nullptr, mc, H, eps, wxn, false, bcols, bstr);
        CHECK_CUDA(cudaDeviceSynchronize());

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "MODE1 skip_h4b cfg=%d h4+pre+post+comb", cfg);
        size_t d = count_byte_diffs(d_h4_ref, d_h4_new, static_cast<size_t>(mc) * 4 * H * 2)
                 + count_byte_diffs(d_pre_ref, d_pre_new, mc * 4 * 4)
                 + count_byte_diffs(d_post_ref, d_post_new, mc * 4 * 4)
                 + count_byte_diffs(d_comb_ref, d_comb_new, mc * 16 * 4)
                 + count_byte_diffs(d_fp8_ref, d_fp8_new, static_cast<size_t>(mc) * H)
                 + count_byte_diffs(d_sc_ref, d_sc_new, static_cast<size_t>(mc) * (H / 32));
        if (wxn) d += count_byte_diffs(d_xn_ref, d_xn_new, static_cast<size_t>(mc) * H * 2);
        check0(lbl, d);

        CHECK_CUDA(cudaMemcpy(d_h4_new, d_h4_orig, h_h4.size() * 2, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemset(d_pre_new,  0xA5, static_cast<size_t>(mc) * 4 * 4));
        CHECK_CUDA(cudaMemset(d_post_new, 0xA5, static_cast<size_t>(mc) * 4 * 4));
        CHECK_CUDA(cudaMemset(d_comb_new, 0xA5, static_cast<size_t>(mc) * 16 * 4));
        CHECK_CUDA(cudaMemset(d_fp8_new,  0xA5, static_cast<size_t>(mc) * H));
        CHECK_CUDA(cudaMemset(d_sc_new,   0xA5, static_cast<size_t>(mc) * (H / 32)));
        if (wxn) CHECK_CUDA(cudaMemset(d_xn_new, 0xA5, static_cast<size_t>(mc) * H * 2));
        rt_mhc_p21b_128t_kernel<1, false, true><<<g, 128>>>(
            d_h4_new, d_asub, d_apost, d_acomb, fsrc, d_fpost, d_fcomb, d_pm, d_hilo,
            d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, nullptr, d_pre_new, d_post_new, d_comb_new,
            d_xscr, d_xn_new, d_fp8_new, d_sc_new, nullptr, mc, H, eps, wxn, false, bcols, bstr);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::snprintf(lbl, sizeof(lbl), "MODE1 PIPE=1 cfg=%d h4+pre+post+comb", cfg);
        size_t dp = count_byte_diffs(d_h4_ref, d_h4_new, static_cast<size_t>(mc) * 4 * H * 2)
                  + count_byte_diffs(d_pre_ref, d_pre_new, mc * 4 * 4)
                  + count_byte_diffs(d_post_ref, d_post_new, mc * 4 * 4)
                  + count_byte_diffs(d_comb_ref, d_comb_new, mc * 16 * 4)
                  + count_byte_diffs(d_fp8_ref, d_fp8_new, static_cast<size_t>(mc) * H)
                  + count_byte_diffs(d_sc_ref, d_sc_new, static_cast<size_t>(mc) * (H / 32));
        if (wxn) dp += count_byte_diffs(d_xn_ref, d_xn_new, static_cast<size_t>(mc) * H * 2);
        check0(lbl, dp);
    }

    // 1B'. MODE 1 in the parts of DS41_PREFILL_MHC_BEHIND_RS: rounds of 12 MiB of the reduce-scatter, 8,192 rows and fewer.
    // post and comb are written in place, as in the engine.
    {
        constexpr int kBig = 4 * M_sp;
        const auto big = [&](const auto* src, size_t per_row) {
            using T = std::remove_const_t<std::remove_pointer_t<decltype(src)>>;
            T* d = nullptr;
            CHECK_CUDA(cudaMalloc(&d, static_cast<size_t>(kBig) * per_row * sizeof(T)));
            for (int i = 0; src && i < 4; ++i)
                CHECK_CUDA(cudaMemcpy(d + static_cast<size_t>(i) * M_sp * per_row, src, static_cast<size_t>(M_sp) * per_row * sizeof(T),
                                      cudaMemcpyDeviceToDevice));
            return d;
        };
        const size_t h4n = static_cast<size_t>(4) * H;
        __nv_bfloat16* const b_h4 = big(d_h4_orig, h4n), *const b_asub = big(d_asub, H), *const b_fsub = big(d_fsub, H);
        float* const b_apost = big(d_apost, 4), *const b_acomb = big(d_acomb, 16), *const b_fpost = big(d_fpost, 4),
             *const b_fcomb = big(d_fcomb, 16), *const b_pm = big(d_pm, 4);
        struct Out { __nv_bfloat16 *h4, *xn; float *pre, *post, *comb; uint8_t *fp8, *sc; } o[2];
        for (Out& x : o) {
            x.h4 = big(static_cast<const __nv_bfloat16*>(nullptr), h4n); x.xn = big(static_cast<const __nv_bfloat16*>(nullptr), H);
            x.pre = big(static_cast<const float*>(nullptr), 4); x.post = big(static_cast<const float*>(nullptr), 4);
            x.comb = big(static_cast<const float*>(nullptr), 16); x.fp8 = big(static_cast<const uint8_t*>(nullptr), H);
            x.sc = big(static_cast<const uint8_t*>(nullptr), H / 32);
        }
        __nv_bfloat16* b_xscr = nullptr;
        CHECK_CUDA(cudaMalloc(&b_xscr, ds41::prefill_p21b::mhc_p21b_x_scratch_bytes(2 * sm_count, H)));
        cudaEvent_t e0, e1;
        CHECK_CUDA(cudaEventCreate(&e0));
        CHECK_CUDA(cudaEventCreate(&e1));
        const auto run = [&](const Out& x, int first, int rows, int wxn) {
            const size_t r = static_cast<size_t>(first);
            launch_mhc_p21b<1>(ds41::prefill_p21b::mhc_p21b_grid(rows, sm_count, wxn), nullptr,
                x.h4 + r * h4n, b_asub + r * H, x.post + r * 4, x.comb + r * 16, b_fsub + r * H, b_fpost + r * 4, b_fcomb + r * 16,
                b_pm + r * 4, static_cast<const uint4*>(d_hilo), static_cast<const void*>(d_hcsc), ds41::pack::DTYPE_F32,
                static_cast<const void*>(d_hcbase), ds41::pack::DTYPE_F32, static_cast<const __nv_bfloat16*>(d_normw),
                static_cast<__nv_bfloat16*>(nullptr), x.pre + r * 4, x.post + r * 4, x.comb + r * 16, b_xscr, x.xn + r * H, x.fp8 + r * H,
                x.sc + r * (H / 32), static_cast<uint8_t*>(nullptr), rows, H, eps, wxn, false, 0, 0);
        };
        for (const int rows : {kBig, kBig - 3, 5120, 2048}) for (int wxn = 0; wxn < 2; ++wxn) {
            float ms[2] = {0.0f, 0.0f};
            int parts = 0;
            for (int split = 0; split < 2; ++split) {
                const Out& x = o[split];
                for (int rep = 0; rep < 5; ++rep) {
                    CHECK_CUDA(cudaMemcpy(x.h4, b_h4, static_cast<size_t>(kBig) * h4n * 2, cudaMemcpyDeviceToDevice));
                    CHECK_CUDA(cudaMemcpy(x.post, b_apost, static_cast<size_t>(kBig) * 16, cudaMemcpyDeviceToDevice));
                    CHECK_CUDA(cudaMemcpy(x.comb, b_acomb, static_cast<size_t>(kBig) * 64, cudaMemcpyDeviceToDevice));
                    CHECK_CUDA(cudaMemset(x.pre, 0xA5, static_cast<size_t>(kBig) * 16));
                    CHECK_CUDA(cudaMemset(x.fp8, 0xA5, static_cast<size_t>(kBig) * H));
                    CHECK_CUDA(cudaMemset(x.sc, 0xA5, static_cast<size_t>(kBig) * (H / 32)));
                    CHECK_CUDA(cudaMemset(x.xn, 0xA5, static_cast<size_t>(kBig) * H * 2));
                    CHECK_CUDA(cudaEventRecord(e0));
                    int taken = 0;
                    parts = 0;
                    constexpr size_t kRound = size_t(12) * 1024 * 1024 / sizeof(float);
                    const size_t elems = static_cast<size_t>((rows + 3) / 4 * 4) * H;
                    for (size_t done = kRound; split && done < elems; done += kRound) {
                        const auto part = ds41::tp2_wave_lm::rows_arrived(done, H, taken, rows);
                        if (part.rows > 0) { run(x, part.first, part.rows, wxn); ++parts; }
                        taken += part.rows;
                    }
                    if (taken < rows) { run(x, taken, rows - taken, wxn); ++parts; }
                    CHECK_CUDA(cudaEventRecord(e1));
                    CHECK_CUDA(cudaEventSynchronize(e1));
                    float t = 0.0f;
                    CHECK_CUDA(cudaEventElapsedTime(&t, e0, e1));
                    ms[split] = rep == 0 ? t : std::min(ms[split], t);
                }
            }
            const size_t n = static_cast<size_t>(kBig); // the rows behind `rows` have to keep their pattern as well
            size_t d = count_byte_diffs(o[0].h4, o[1].h4, n * h4n * 2) + count_byte_diffs(o[0].pre, o[1].pre, n * 16)
                     + count_byte_diffs(o[0].post, o[1].post, n * 16) + count_byte_diffs(o[0].comb, o[1].comb, n * 64)
                     + count_byte_diffs(o[0].fp8, o[1].fp8, n * H) + count_byte_diffs(o[0].sc, o[1].sc, n * (H / 32));
            if (wxn) d += count_byte_diffs(o[0].xn, o[1].xn, n * H * 2);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "MODE1 rows=%d wxn=%d in %d parts", rows, wxn, parts);
            check0(lbl, d);
            std::printf("           one launch %.3f ms, in parts %.3f ms\n", ms[0], ms[1]);
        }
        for (void* q : {static_cast<void*>(b_h4), static_cast<void*>(b_asub), static_cast<void*>(b_fsub), static_cast<void*>(b_apost),
                        static_cast<void*>(b_acomb), static_cast<void*>(b_fpost), static_cast<void*>(b_fcomb), static_cast<void*>(b_pm),
                        static_cast<void*>(b_xscr)}) CHECK_CUDA(cudaFree(q));
        for (Out& x : o) for (void* q : {static_cast<void*>(x.h4), static_cast<void*>(x.xn), static_cast<void*>(x.pre), static_cast<void*>(x.post),
                                         static_cast<void*>(x.comb), static_cast<void*>(x.fp8), static_cast<void*>(x.sc)}) CHECK_CUDA(cudaFree(q));
    }

    // 1C. MODE 2 (`mhc_pre standalone`, wxn=0, wxn=1, odd M=2045 + extreme row 13!)
    for (int cfg = 0; cfg < 2; ++cfg) {
        const int mc = (cfg == 1) ? 2045 : M_sp;
        const int wxn = cfg;
        const int g = ds41_mhc_p13e_grid(mc, sm_count, wxn);

        ref_mhc_standalone_fp64_kernel<true><<<(mc + 15) / 16, 128>>>(
            d_h4_orig, d_pm, d_hcfn, d_normw, d_mix_ref, d_xn_ref, d_fp8_ref, d_sc_ref, mc, H, eps, wxn);
        ref_mhc_split_sinkhorn_kernel<<<mc, 16>>>(
            d_mix_ref, d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_pre_ref, d_post_ref, d_comb_ref, mc);

        rt_mhc_p21b_128t_kernel<2><<<g, 128>>>(
            d_h4_orig, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_pm, d_hilo,
            d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, nullptr, d_pre_new, d_post_new, d_comb_new,
            d_xscr, d_xn_new, d_fp8_new, d_sc_new, nullptr, mc, H, eps, wxn, false);
        CHECK_CUDA(cudaDeviceSynchronize());

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "MODE2 standalone cfg=%d (vs FP64)", cfg);
        size_t d = count_byte_diffs(d_pre_ref, d_pre_new, mc * 4 * 4)
                 + count_byte_diffs(d_post_ref, d_post_new, mc * 4 * 4)
                 + count_byte_diffs(d_comb_ref, d_comb_new, mc * 16 * 4)
                 + count_byte_diffs(d_fp8_ref, d_fp8_new, static_cast<size_t>(mc) * H)
                 + count_byte_diffs(d_sc_ref, d_sc_new, static_cast<size_t>(mc) * (H / 32));
        if (wxn) d += count_byte_diffs(d_xn_ref, d_xn_new, static_cast<size_t>(mc) * H * 2);
        check0(lbl, d);

        CHECK_CUDA(cudaMemset(d_pre_new,  0xA5, static_cast<size_t>(mc) * 4 * 4));
        CHECK_CUDA(cudaMemset(d_post_new, 0xA5, static_cast<size_t>(mc) * 4 * 4));
        CHECK_CUDA(cudaMemset(d_comb_new, 0xA5, static_cast<size_t>(mc) * 16 * 4));
        CHECK_CUDA(cudaMemset(d_fp8_new,  0xA5, static_cast<size_t>(mc) * H));
        CHECK_CUDA(cudaMemset(d_sc_new,   0xA5, static_cast<size_t>(mc) * (H / 32)));
        if (wxn) CHECK_CUDA(cudaMemset(d_xn_new, 0xA5, static_cast<size_t>(mc) * H * 2));
        rt_mhc_p21b_128t_kernel<2, false, true><<<g, 128>>>(
            d_h4_orig, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_pm, d_hilo,
            d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, nullptr, d_pre_new, d_post_new, d_comb_new,
            d_xscr, d_xn_new, d_fp8_new, d_sc_new, nullptr, mc, H, eps, wxn, false);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::snprintf(lbl, sizeof(lbl), "MODE2 PIPE=1 cfg=%d (vs FP64)", cfg);
        size_t dp = count_byte_diffs(d_pre_ref, d_pre_new, mc * 4 * 4)
                  + count_byte_diffs(d_post_ref, d_post_new, mc * 4 * 4)
                  + count_byte_diffs(d_comb_ref, d_comb_new, mc * 16 * 4)
                  + count_byte_diffs(d_fp8_ref, d_fp8_new, static_cast<size_t>(mc) * H)
                  + count_byte_diffs(d_sc_ref, d_sc_new, static_cast<size_t>(mc) * (H / 32));
        if (wxn) dp += count_byte_diffs(d_xn_ref, d_xn_new, static_cast<size_t>(mc) * H * 2);
        check0(lbl, dp);
    }

    // 1D. Strict BINV=1 check: row 0 of M=1 == row 0 of M=2048 on MODE 0, 1, 2
    {
        const int g2048 = ds41_mhc_p13e_grid(M_sp, sm_count, 1);
        // MODE 0
        rt_mhc_p21b_128t_kernel<0><<<1, 128>>>(
            d_h4_orig, d_asub, d_apost, d_acomb, nullptr, nullptr, nullptr, d_pm, d_hilo,
            d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, nullptr, d_pre_ref, d_post_ref, d_comb_ref,
            d_xscr, d_xn_ref, d_fp8_ref, d_sc_ref, d_ag_ref, 1, H, eps, 1, true);
        rt_mhc_p21b_128t_kernel<0><<<g2048, 128>>>(
            d_h4_orig, d_asub, d_apost, d_acomb, nullptr, nullptr, nullptr, d_pm, d_hilo,
            d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, nullptr, d_pre_new, d_post_new, d_comb_new,
            d_xscr, d_xn_new, d_fp8_new, d_sc_new, d_ag_new, M_sp, H, eps, 1, true);
        CHECK_CUDA(cudaDeviceSynchronize());
        check0("BINV=1 MODE0 row0 (M=1 vs M=2048)",
               count_byte_diffs(d_pre_ref, d_pre_new, 16) + count_byte_diffs(d_comb_ref, d_comb_new, 64)
             + count_byte_diffs(d_xn_ref, d_xn_new, H * 2) + count_byte_diffs(d_fp8_ref, d_fp8_new, H)
             + count_byte_diffs(d_sc_ref, d_sc_new, H / 32));

        // MODE 1
        CHECK_CUDA(cudaMemcpy(d_h4_ref, d_h4_orig, h_h4.size() * 2, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy(d_h4_new, d_h4_orig, h_h4.size() * 2, cudaMemcpyDeviceToDevice));
        rt_mhc_p21b_128t_kernel<1><<<1, 128>>>(
            d_h4_ref, d_asub, d_apost, d_acomb, d_fsub, d_fpost, d_fcomb, d_pm, d_hilo,
            d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, nullptr, d_pre_ref, d_post_ref, d_comb_ref,
            d_xscr, d_xn_ref, d_fp8_ref, d_sc_ref, nullptr, 1, H, eps, 0, false);
        rt_mhc_p21b_128t_kernel<1><<<g2048, 128>>>(
            d_h4_new, d_asub, d_apost, d_acomb, d_fsub, d_fpost, d_fcomb, d_pm, d_hilo,
            d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, nullptr, d_pre_new, d_post_new, d_comb_new,
            d_xscr, d_xn_new, d_fp8_new, d_sc_new, nullptr, M_sp, H, eps, 0, false);
        CHECK_CUDA(cudaDeviceSynchronize());
        check0("BINV=1 MODE1 row0 (M=1 vs M=2048)",
               count_byte_diffs(d_h4_ref, d_h4_new, 4 * H * 2) + count_byte_diffs(d_pre_ref, d_pre_new, 16)
             + count_byte_diffs(d_comb_ref, d_comb_new, 64) + count_byte_diffs(d_fp8_ref, d_fp8_new, H));

        // MODE 2
        rt_mhc_p21b_128t_kernel<2><<<1, 128>>>(
            d_h4_orig, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_pm, d_hilo,
            d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, nullptr, d_pre_ref, d_post_ref, d_comb_ref,
            d_xscr, d_xn_ref, d_fp8_ref, d_sc_ref, nullptr, 1, H, eps, 1, false);
        rt_mhc_p21b_128t_kernel<2><<<g2048, 128>>>(
            d_h4_orig, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_pm, d_hilo,
            d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_normw, nullptr, d_pre_new, d_post_new, d_comb_new,
            d_xscr, d_xn_new, d_fp8_new, d_sc_new, nullptr, M_sp, H, eps, 1, false);
        CHECK_CUDA(cudaDeviceSynchronize());
        check0("BINV=1 MODE2 row0 (M=1 vs M=2048)",
               count_byte_diffs(d_pre_ref, d_pre_new, 16) + count_byte_diffs(d_comb_ref, d_comb_new, 64)
             + count_byte_diffs(d_xn_ref, d_xn_new, H * 2) + count_byte_diffs(d_fp8_ref, d_fp8_new, H));
    }

    // =========================================================================
    // PART 2: Zero-Unpack Direct `moe_ag_buf` End-to-End 0-ULP Verification
    // =========================================================================
    std::printf("\n=== PART 2: Zero-Unpack Direct moe_ag_buf 0-ULP Exactness ===\n");
    std::vector<uint8_t> h_ag_a(static_cast<size_t>(Ma) * kAgRB);
    std::vector<uint8_t> h_ag_b(static_cast<size_t>(Mb) * kAgRB);
    std::uniform_int_distribution<int> exp_dist(0, E - 1);
    auto fill_ag = [&](std::vector<uint8_t>& ag, int m_rows) {
        for (int r = 0; r < m_rows; ++r) {
            uint8_t* row = ag.data() + static_cast<size_t>(r) * kAgRB;
            for (int c = 0; c < H; ++c) {
                __nv_fp8_e4m3 f8(nd(rng));
                row[c] = *reinterpret_cast<uint8_t*>(&f8);
            }
            for (int c = 0; c < H / 32; ++c) row[5120 + c] = static_cast<uint8_t>(124 + (r + c) % 7);
            int32_t eids[6];
            float rw[6];
            for (int k = 0; k < 6; ++k) {
                int e = exp_dist(rng);
                bool dup = true;
                while (dup) {
                    dup = false;
                    for (int p = 0; p < k; ++p) if (eids[p] == e) { dup = true; e = (e + 1) % E; break; }
                }
                eids[k] = e;
                rw[k] = 0.1f + 0.03f * k;
            }
            std::memcpy(row + ds41::prefill_p21b::kMoeAgEidsOffset, eids, 24);
            std::memcpy(row + ds41::prefill_p21b::kMoeAgRwOffset, rw, 24);
        }
    };
    fill_ag(h_ag_a, Ma);
    fill_ag(h_ag_b, Mb);

    uint8_t *d_ag_a, *d_ag_b, *d_act_fp8, *d_act_sc;
    int32_t *d_eids_a, *d_eids_b;
    float *d_rw_a, *d_rw_b;
    CHECK_CUDA(cudaMalloc(&d_ag_a, h_ag_a.size()));
    CHECK_CUDA(cudaMalloc(&d_ag_b, h_ag_b.size()));
    CHECK_CUDA(cudaMalloc(&d_act_fp8, static_cast<size_t>(M_tot) * H));
    CHECK_CUDA(cudaMalloc(&d_act_sc,  static_cast<size_t>(M_tot) * (H / 32)));
    CHECK_CUDA(cudaMalloc(&d_eids_a, static_cast<size_t>(Ma) * K_top * 4));
    CHECK_CUDA(cudaMalloc(&d_eids_b, static_cast<size_t>(Mb) * K_top * 4));
    CHECK_CUDA(cudaMalloc(&d_rw_a,   static_cast<size_t>(Ma) * K_top * 4));
    CHECK_CUDA(cudaMalloc(&d_rw_b,   static_cast<size_t>(Mb) * K_top * 4));
    CHECK_CUDA(cudaMemcpy(d_ag_a, h_ag_a.data(), h_ag_a.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ag_b, h_ag_b.data(), h_ag_b.size(), cudaMemcpyHostToDevice));

    // Unpack A and B into contiguous reference buffers (`self_rank = -1` -> unpack all rows)
    ref_sp_unpack_moe_ag_kernel<<<96, 256>>>(d_ag_a, d_act_fp8, d_act_sc, d_eids_a, d_rw_a, Ma, Ma / 4, -1);
    ref_sp_unpack_moe_ag_kernel<<<96, 256>>>(
        d_ag_b, d_act_fp8 + static_cast<size_t>(Ma) * H, d_act_sc + static_cast<size_t>(Ma) * (H / 32),
        d_eids_b, d_rw_b, Mb, Mb / 4, -1);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 2A. Shared W1W3 strided vs contiguous (BOTH N=576 cp.async AND N=2304 TMA-2D!)
    uint8_t *d_sw1, *d_sw1s, *d_sw3, *d_sw3s, *d_sho_ref, *d_shs_ref, *d_sho_new, *d_shs_new;
    CHECK_CUDA(cudaMalloc(&d_sw1,     static_cast<size_t>(I_sh_tma) * H));
    CHECK_CUDA(cudaMalloc(&d_sw1s,    static_cast<size_t>(I_sh_tma) * (H / 32)));
    CHECK_CUDA(cudaMalloc(&d_sw3,     static_cast<size_t>(I_sh_tma) * H));
    CHECK_CUDA(cudaMalloc(&d_sw3s,    static_cast<size_t>(I_sh_tma) * (H / 32)));
    CHECK_CUDA(cudaMalloc(&d_sho_ref, static_cast<size_t>(Ma) * I_sh_tma));
    CHECK_CUDA(cudaMalloc(&d_shs_ref, static_cast<size_t>(Ma) * (I_sh_tma / 32)));
    CHECK_CUDA(cudaMalloc(&d_sho_new, static_cast<size_t>(Ma) * I_sh_tma));
    CHECK_CUDA(cudaMalloc(&d_shs_new, static_cast<size_t>(Ma) * (I_sh_tma / 32)));
    {
        std::vector<uint8_t> hw(static_cast<size_t>(I_sh_tma) * H), hs(static_cast<size_t>(I_sh_tma) * (H / 32));
        for (size_t i = 0; i < hw.size(); ++i) { __nv_fp8_e4m3 f(nd(rng) * 0.5f); hw[i] = *reinterpret_cast<uint8_t*>(&f); }
        for (size_t i = 0; i < hs.size(); ++i) hs[i] = static_cast<uint8_t>(125 + (i % 5));
        CHECK_CUDA(cudaMemcpy(d_sw1, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sw1s, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        for (size_t i = 0; i < hw.size(); ++i) { __nv_fp8_e4m3 f(nd(rng) * 0.5f); hw[i] = *reinterpret_cast<uint8_t*>(&f); }
        CHECK_CUDA(cudaMemcpy(d_sw3, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sw3s, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    }
    for (int n_cur : {I_sh_small, I_sh_tma}) {
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            d_act_fp8, d_act_sc, d_sw1, d_sw1s, d_sw3, d_sw3s, d_sho_ref, d_shs_ref, Ma, n_cur, H, 0, true, 0, 0);
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            d_ag_a, d_ag_a + 5120, d_sw1, d_sw1s, d_sw3, d_sw3s, d_sho_new, d_shs_new, Ma, n_cur, H, 0, true, kAgRB, kAgRB);
        CHECK_CUDA(cudaDeviceSynchronize());
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "Zero-Unpack shared_w1w3 N=%d (%s)", n_cur, n_cur == 576 ? "cp.async" : "TMA-2D");
        check0(lbl, count_byte_diffs(d_sho_ref, d_sho_new, static_cast<size_t>(Ma) * n_cur)
                  + count_byte_diffs(d_shs_ref, d_shs_new, static_cast<size_t>(Ma) * (n_cur / 32)));
    }

    // 2B. Packed [A|B] CSR vs Unpacked [A|B] CSR (both even 8192+8192 AND odd 8192+8189!)
    int32_t *d_blka_ref, *d_blkb_ref, *d_blka_new, *d_blkb_new;
    int32_t *d_act_e_ref, *d_offs_ref, *d_mid_ref, *d_nact_ref, *d_tei_ref, *d_tmo_ref, *d_nt_ref;
    int32_t *d_act_e_new, *d_offs_new, *d_mid_new, *d_nact_new, *d_tei_new, *d_tmo_new, *d_nt_new;
    int32_t *d_erows_ref, *d_erows_new, *d_t2p_ref, *d_t2p_new;
    float *d_prw_ref, *d_prw_new;
    uint8_t *d_pslot_ref, *d_pslot_new;
    const size_t blk_elems = static_cast<size_t>(kP16aCsrBlocks) * E;
    const size_t tot_pairs = static_cast<size_t>(M_tot) * K_top;
    CHECK_CUDA(cudaMalloc(&d_blka_ref, blk_elems * 4));
    CHECK_CUDA(cudaMalloc(&d_blkb_ref, blk_elems * 4));
    CHECK_CUDA(cudaMalloc(&d_blka_new, blk_elems * 4));
    CHECK_CUDA(cudaMalloc(&d_blkb_new, blk_elems * 4));
    CHECK_CUDA(cudaMalloc(&d_act_e_ref, E * 4));
    CHECK_CUDA(cudaMalloc(&d_offs_ref, (E + 1) * 4));
    CHECK_CUDA(cudaMalloc(&d_mid_ref, E * 4));
    CHECK_CUDA(cudaMalloc(&d_nact_ref, 4));
    CHECK_CUDA(cudaMalloc(&d_tei_ref, 4096 * 4));
    CHECK_CUDA(cudaMalloc(&d_tmo_ref, 4096 * 4));
    CHECK_CUDA(cudaMalloc(&d_nt_ref, 4));
    CHECK_CUDA(cudaMalloc(&d_act_e_new, E * 4));
    CHECK_CUDA(cudaMalloc(&d_offs_new, (E + 1) * 4));
    CHECK_CUDA(cudaMalloc(&d_mid_new, E * 4));
    CHECK_CUDA(cudaMalloc(&d_nact_new, 4));
    CHECK_CUDA(cudaMalloc(&d_tei_new, 4096 * 4));
    CHECK_CUDA(cudaMalloc(&d_tmo_new, 4096 * 4));
    CHECK_CUDA(cudaMalloc(&d_nt_new, 4));
    CHECK_CUDA(cudaMalloc(&d_erows_ref, tot_pairs * 4));
    CHECK_CUDA(cudaMalloc(&d_erows_new, tot_pairs * 4));
    CHECK_CUDA(cudaMalloc(&d_prw_ref,   tot_pairs * 4));
    CHECK_CUDA(cudaMalloc(&d_prw_new,   tot_pairs * 4));
    CHECK_CUDA(cudaMalloc(&d_t2p_ref,   tot_pairs * 4));
    CHECK_CUDA(cudaMalloc(&d_t2p_new,   tot_pairs * 4));
    CHECK_CUDA(cudaMalloc(&d_pslot_ref, tot_pairs));
    CHECK_CUDA(cudaMalloc(&d_pslot_new, tot_pairs));

    for (int mb_test : {Mb, Mb - 3}) {
        const int npa = Ma * K_top, npb = mb_test * K_top;
        rt_moe_pack_csr_hist_ab_kernel<<<kP16aCsrBlocks, 256>>>(d_eids_a, npa, d_eids_b, npb, d_blka_ref, d_blkb_ref);
        rt_moe_pack_csr_scan_ab_kernel<<<1, E>>>(d_blka_ref, d_blkb_ref, d_act_e_ref, d_offs_ref, d_mid_ref, d_nact_ref, 128, 4096, d_tei_ref, d_tmo_ref, d_nt_ref);
        rt_moe_pack_csr_scatter_ab_kernel<<<kP16aCsrBlocks, 256>>>(d_eids_a, d_rw_a, npa, d_eids_b, d_rw_b, npb, Ma, d_blka_ref, d_blkb_ref, d_erows_ref, d_prw_ref, d_t2p_ref, d_pslot_ref);

        rt_moe_pack_csr_hist_ab_packed_kernel<<<kP16aCsrBlocks, 256>>>(d_ag_a, npa, d_ag_b, npb, kAgRB, ds41::prefill_p21b::kMoeAgEidsOffset, d_blka_new, d_blkb_new);
        rt_moe_pack_csr_scan_ab_kernel<<<1, E>>>(d_blka_new, d_blkb_new, d_act_e_new, d_offs_new, d_mid_new, d_nact_new, 128, 4096, d_tei_new, d_tmo_new, d_nt_new);
        rt_moe_pack_csr_scatter_ab_packed_kernel<<<kP16aCsrBlocks, 256>>>(d_ag_a, npa, d_ag_b, npb, Ma, kAgRB, ds41::prefill_p21b::kMoeAgEidsOffset, ds41::prefill_p21b::kMoeAgRwOffset, d_blka_new, d_blkb_new, d_erows_new, d_prw_new, d_t2p_new, d_pslot_new);
        CHECK_CUDA(cudaDeviceSynchronize());

        int32_t nt_h = 0;
        CHECK_CUDA(cudaMemcpy(&nt_h, d_nt_ref, 4, cudaMemcpyDeviceToHost));
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "Zero-Unpack CSR_ab meta (Mb=%d)", mb_test);
        check0(lbl, count_byte_diffs(d_offs_ref, d_offs_new, (E + 1) * 4)
                  + count_byte_diffs(d_mid_ref, d_mid_new, E * 4)
                  + count_byte_diffs(d_act_e_ref, d_act_e_new, E * 4)
                  + count_byte_diffs(d_nact_ref, d_nact_new, 4)
                  + count_byte_diffs(d_nt_ref, d_nt_new, 4)
                  + count_byte_diffs(d_tei_ref, d_tei_new, static_cast<size_t>(nt_h) * 4)
                  + count_byte_diffs(d_tmo_ref, d_tmo_new, static_cast<size_t>(nt_h) * 4));
    }

    // 2C. Zero-Unpack Direct `launch_prefill_moe_w1w3_tma` vs Unpacked Contiguous W1W3 TMA!
    // Use 384 experts with compact shared weight slab + distinct per-expert CUtensorMaps for exact 16K test!
    const size_t w_exp_bytes = static_cast<size_t>(I_rank) * (H / 2); // 1.47456 MB
    const size_t s_exp_bytes = static_cast<size_t>(I_rank) * (H / 32); // 92,160 B
    // Allocate 64 distinct experts (188 MB for W1+W3) and alias E=384 mod 64 so memory stays light & fast!
    constexpr int kUniqExp = 64;
    uint8_t *d_w1_pool, *d_w3_pool, *d_s1_pool, *d_s3_pool;
    CHECK_CUDA(cudaMalloc(&d_w1_pool, kUniqExp * w_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_w3_pool, kUniqExp * w_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_s1_pool, kUniqExp * s_exp_bytes));
    CHECK_CUDA(cudaMalloc(&d_s3_pool, kUniqExp * s_exp_bytes));
    {
        std::vector<uint8_t> h1(w_exp_bytes), h3(w_exp_bytes), hs(s_exp_bytes);
        for (size_t i = 0; i < h1.size(); ++i) { h1[i] = static_cast<uint8_t>(rng() & 0xFFu); h3[i] = static_cast<uint8_t>(rng() & 0xFFu); }
        for (size_t i = 0; i < hs.size(); ++i) hs[i] = static_cast<uint8_t>(125 + (i % 5));
        for (int e = 0; e < kUniqExp; ++e) {
            CHECK_CUDA(cudaMemcpy(d_w1_pool + e * w_exp_bytes, h1.data(), w_exp_bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_w3_pool + e * w_exp_bytes, h3.data(), w_exp_bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_s1_pool + e * s_exp_bytes, hs.data(), s_exp_bytes, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_s3_pool + e * s_exp_bytes, hs.data(), s_exp_bytes, cudaMemcpyHostToDevice));
        }
    }
    std::vector<CUtensorMap> h_w1_tmaps(E), h_w3_tmaps(E);
    std::vector<const uint8_t*> h_s1_ptrs(E), h_s3_ptrs(E);
    std::vector<const uint32_t*> h_s1_offs(E, nullptr), h_s3_offs(E, nullptr);
    for (int e = 0; e < E; ++e) {
        const int u = e % kUniqExp;
        if (!create_mxfp4_tmap(h_w1_tmaps[e], d_w1_pool + u * w_exp_bytes, I_rank, H) ||
            !create_mxfp4_tmap(h_w3_tmaps[e], d_w3_pool + u * w_exp_bytes, I_rank, H)) {
            std::fprintf(stderr, "create_mxfp4_tmap failed\n");
            return 1;
        }
        h_s1_ptrs[e] = d_s1_pool + u * s_exp_bytes;
        h_s3_ptrs[e] = d_s3_pool + u * s_exp_bytes;
    }
    CUtensorMap *d_w1_tmaps, *d_w3_tmaps;
    const uint8_t **d_s1_ptrs, **d_s3_ptrs;
    const uint32_t **d_s1_offs, **d_s3_offs;
    uint8_t *d_mact_ref, *d_msc_ref, *d_mact_new, *d_msc_new;
    CHECK_CUDA(cudaMalloc(&d_w1_tmaps, E * sizeof(CUtensorMap)));
    CHECK_CUDA(cudaMalloc(&d_w3_tmaps, E * sizeof(CUtensorMap)));
    CHECK_CUDA(cudaMalloc(&d_s1_ptrs,  E * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_s3_ptrs,  E * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_s1_offs,  E * sizeof(uint32_t*)));
    CHECK_CUDA(cudaMalloc(&d_s3_offs,  E * sizeof(uint32_t*)));
    CHECK_CUDA(cudaMalloc(&d_mact_ref, tot_pairs * I_rank));
    CHECK_CUDA(cudaMalloc(&d_msc_ref,  tot_pairs * (I_rank / 32)));
    CHECK_CUDA(cudaMalloc(&d_mact_new, tot_pairs * I_rank));
    CHECK_CUDA(cudaMalloc(&d_msc_new,  tot_pairs * (I_rank / 32)));
    CHECK_CUDA(cudaMemcpy(d_w1_tmaps, h_w1_tmaps.data(), E * sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w3_tmaps, h_w3_tmaps.data(), E * sizeof(CUtensorMap), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s1_ptrs,  h_s1_ptrs.data(),  E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s3_ptrs,  h_s3_ptrs.data(),  E * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s1_offs,  h_s1_offs.data(),  E * sizeof(uint32_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s3_offs,  h_s3_offs.data(),  E * sizeof(uint32_t*), cudaMemcpyHostToDevice));

    // Re-build CSR for full M=16384 (Ma=8192, Mb=8192) and test SAME CSR rows on both unpacked and direct!
    {
        const int npa = Ma * K_top, npb = Mb * K_top;
        rt_moe_pack_csr_hist_ab_kernel<<<kP16aCsrBlocks, 256>>>(d_eids_a, npa, d_eids_b, npb, d_blka_ref, d_blkb_ref);
        rt_moe_pack_csr_scan_ab_kernel<<<1, E>>>(d_blka_ref, d_blkb_ref, d_act_e_ref, d_offs_ref, d_mid_ref, d_nact_ref, 128, 4096, d_tei_ref, d_tmo_ref, d_nt_ref);
        rt_moe_pack_csr_scatter_ab_kernel<<<kP16aCsrBlocks, 256>>>(d_eids_a, d_rw_a, npa, d_eids_b, d_rw_b, npb, Ma, d_blka_ref, d_blkb_ref, d_erows_ref, d_prw_ref, d_t2p_ref, d_pslot_ref);
        const int max_tiles = std::min(4096, (M_tot * K_top + 127) / 128 + E);
        uint8_t dummy_tmap[128] = {};
        ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
            d_act_fp8, d_act_sc, d_erows_ref, d_prw_ref, d_offs_ref, d_act_e_ref,
            d_tei_ref, d_tmo_ref, d_nt_ref, max_tiles, 128,
            d_w1_tmaps, d_s1_ptrs, d_s1_offs, d_w3_tmaps, d_s3_ptrs, d_s3_offs,
            dummy_tmap, dummy_tmap, false, d_mact_ref, d_msc_ref, H, I_rank, 0);
        ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
            d_ag_a, d_ag_a + 5120, d_erows_ref, d_prw_ref, d_offs_ref, d_act_e_ref,
            d_tei_ref, d_tmo_ref, d_nt_ref, max_tiles, 128,
            d_w1_tmaps, d_s1_ptrs, d_s1_offs, d_w3_tmaps, d_s3_ptrs, d_s3_offs,
            dummy_tmap, dummy_tmap, false, d_mact_new, d_msc_new, H, I_rank, 0,
            d_ag_b, Ma, kAgRB);
        CHECK_CUDA(cudaDeviceSynchronize());
        check0("Zero-Unpack Routed W1W3 TMA 16K fp8", count_byte_diffs(d_mact_ref, d_mact_new, tot_pairs * I_rank));
        check0("Zero-Unpack Routed W1W3 TMA 16K sc",  count_byte_diffs(d_msc_ref,  d_msc_new,  tot_pairs * (I_rank / 32)));
    }

    if (failures > 0) {
        std::fprintf(stderr, "FAILED %d 0-ULP checks!\n", failures);
        return 1;
    }

    // =========================================================================
    // PART 3: Cold-L2 (64 MiB Flush) Before vs After Benchmark (16K Mode 4 H16)
    // =========================================================================
    std::printf("\n=== PART 3: Cold-L2 (64 MiB Flush) Silicon Benchmark (M=16384, Ma=Mb=8192, M_sp=2048) ===\n");
    const int g1 = ds41_mhc_p13e_grid(M_sp, sm_count, 1);
    const int g0 = ds41_mhc_p13e_grid(M_sp, sm_count, 0);

    const double t_presplit = bench_cold_ms(d_flush, flush_u4, [&]() {
        rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256>>>(d_hcfn, d_hilo, H);
    });

    // mhc_router back-to-back (mHC + Sinkhorn + Router BF16 + TopK6)
    const double t_rtr_base = bench_cold_ms(d_flush, flush_u4, [&]() {
        rt_mhc_post_update_next_fused_p13e_kernel<true, true><<<g1, 128>>>(
            d_h4_orig, d_asub, d_apost, d_acomb, d_pm, d_hcfn, d_normw,
            nullptr, d_mix_ref, d_xn_ref, d_fp8_ref, d_sc_ref, M_sp, H, eps, 1, 0, d_ag_ref);
        ref_mhc_split_sinkhorn_kernel<<<M_sp, 16>>>(
            d_mix_ref, d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_pre_ref, d_post_ref, d_comb_ref, M_sp);
        ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
            d_xn_ref, d_wgate, d_rraw_ref, M_sp, E, H, 1.0f, nullptr, 0);
        ref_router_topk6_kernel<<<M_sp, 32>>>(d_rraw_ref, d_gbias, d_eids_ref, d_rw_ref, M_sp, d_ag_ref);
    });
    const double t_rtr_p21b_pair = bench_cold_ms(d_flush, flush_u4, [&]() {
        // Pair A+B sharing 1 presplit (exact production pattern per layer!)
        rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256>>>(d_hcfn, d_hilo, H);
        for (int mb = 0; mb < 2; ++mb) {
            rt_mhc_p21b_128t_kernel<0><<<g1, 128>>>(
                d_h4_orig, d_asub, d_apost, d_acomb, nullptr, nullptr, nullptr,
                d_pm, d_hilo, d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
                d_normw, nullptr, d_pre_new, d_post_new, d_comb_new,
                d_xscr, d_xn_new, nullptr, nullptr, d_ag_new, M_sp, H, eps, 1, true);
            ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(
                d_xn_new, d_wgate, d_rraw_new, M_sp, E, H, 1.0f, nullptr, 0);
            ref_router_topk6_kernel<<<M_sp, 32>>>(d_rraw_new, d_gbias, d_eids_new, d_rw_new, M_sp, d_ag_new);
        }
    });
    const double t_rtr_p21b_call = t_rtr_p21b_pair * 0.5;

    // mhc_pre fused skip_h4b (wxn=0)
    const double t_pre_f_base = bench_cold_ms(d_flush, flush_u4, [&]() {
        rt_mhc_post_update_next_fused_p13e_skip_h4b_kernel<true><<<g0, 128>>>(
            d_h4_ref, d_asub, d_apost, d_acomb, d_fsub, d_fpost, d_fcomb, d_pm, d_hcfn,
            d_normw, d_mix_ref, d_xn_ref, d_fp8_ref, d_sc_ref, M_sp, H, eps, 0, 0, 0);
        ref_mhc_split_sinkhorn_kernel<<<M_sp, 16>>>(
            d_mix_ref, d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_pre_ref, d_post_ref, d_comb_ref, M_sp);
    });
    const double t_pre_f_p21b_pair = bench_cold_ms(d_flush, flush_u4, [&]() {
        rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256>>>(d_hcfn, d_hilo, H);
        for (int mb = 0; mb < 2; ++mb) {
            rt_mhc_p21b_128t_kernel<1><<<g0, 128>>>(
                d_h4_new, d_asub, d_apost, d_acomb, d_fsub, d_fpost, d_fcomb, d_pm, d_hilo,
                d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
                d_normw, nullptr, d_pre_new, d_post_new, d_comb_new,
                d_xscr, d_xn_new, d_fp8_new, d_sc_new, nullptr, M_sp, H, eps, 0, false);
        }
    });
    const double t_pre_f_p21b_call = t_pre_f_p21b_pair * 0.5;

    // mhc_pre standalone (L0/L1/L14, wxn=1)
    const double t_pre_s_base = bench_cold_ms(d_flush, flush_u4, [&]() {
        ref_mhc_standalone_fp64_kernel<true><<<(M_sp + 15) / 16, 128>>>(
            d_h4_orig, d_pm, d_hcfn, d_normw, d_mix_ref, d_xn_ref, d_fp8_ref, d_sc_ref, M_sp, H, eps, 1);
        ref_mhc_split_sinkhorn_kernel<<<M_sp, 16>>>(
            d_mix_ref, d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
            d_pre_ref, d_post_ref, d_comb_ref, M_sp);
    });
    const double t_pre_s_p21b_pair = bench_cold_ms(d_flush, flush_u4, [&]() {
        rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256>>>(d_hcfn, d_hilo, H);
        for (int mb = 0; mb < 2; ++mb) {
            rt_mhc_p21b_128t_kernel<2><<<g1, 128>>>(
                d_h4_orig, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, d_pm, d_hilo,
                d_hcsc, ds41::pack::DTYPE_F32, d_hcbase, ds41::pack::DTYPE_F32,
                d_normw, nullptr, d_pre_new, d_post_new, d_comb_new,
                d_xscr, d_xn_new, d_fp8_new, d_sc_new, nullptr, M_sp, H, eps, 1, false);
        }
    });
    const double t_pre_s_p21b_call = t_pre_s_p21b_pair * 0.5;

    // Zero-Unpack: unpack_sh_A + unpack_csr_B + shared_w1w3 + CSR_ab
    const double t_unp_sh_a_base = bench_cold_ms(d_flush, flush_u4, [&]() {
        ref_sp_unpack_moe_ag_kernel<<<96, 256>>>(d_ag_a, d_act_fp8, d_act_sc, d_eids_a, d_rw_a, Ma, Ma / 4, 0);
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            d_act_fp8, d_act_sc, d_sw1, d_sw1s, d_sw3, d_sw3s, d_sho_ref, d_shs_ref, Ma, I_sh_small, H, 0, true, 0, 0);
    });
    const double t_unp_sh_a_p21b = bench_cold_ms(d_flush, flush_u4, [&]() {
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            d_ag_a, d_ag_a + 5120, d_sw1, d_sw1s, d_sw3, d_sw3s, d_sho_new, d_shs_new, Ma, I_sh_small, H, 0, true, kAgRB, kAgRB);
    });

    const int npa = Ma * K_top, npb = Mb * K_top;
    const double t_unp_csr_b_base = bench_cold_ms(d_flush, flush_u4, [&]() {
        ref_sp_unpack_moe_ag_kernel<<<96, 256>>>(
            d_ag_b, d_act_fp8 + static_cast<size_t>(Ma) * H, d_act_sc + static_cast<size_t>(Ma) * (H / 32),
            d_eids_b, d_rw_b, Mb, Mb / 4, -1);
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            d_act_fp8 + static_cast<size_t>(Ma) * H, d_act_sc + static_cast<size_t>(Ma) * (H / 32),
            d_sw1, d_sw1s, d_sw3, d_sw3s, d_sho_ref, d_shs_ref, Mb, I_sh_small, H, 0, true, 0, 0);
        rt_moe_pack_csr_hist_ab_kernel<<<kP16aCsrBlocks, 256>>>(d_eids_a, npa, d_eids_b, npb, d_blka_ref, d_blkb_ref);
        rt_moe_pack_csr_scan_ab_kernel<<<1, E>>>(d_blka_ref, d_blkb_ref, d_act_e_ref, d_offs_ref, d_mid_ref, d_nact_ref, 128, 4096, d_tei_ref, d_tmo_ref, d_nt_ref);
        rt_moe_pack_csr_scatter_ab_kernel<<<kP16aCsrBlocks, 256>>>(d_eids_a, d_rw_a, npa, d_eids_b, d_rw_b, npb, Ma, d_blka_ref, d_blkb_ref, d_erows_ref, d_prw_ref, d_t2p_ref, d_pslot_ref);
    });
    const double t_unp_csr_b_p21b = bench_cold_ms(d_flush, flush_u4, [&]() {
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            d_ag_b, d_ag_b + 5120, d_sw1, d_sw1s, d_sw3, d_sw3s, d_sho_new, d_shs_new, Mb, I_sh_small, H, 0, true, kAgRB, kAgRB);
        rt_moe_pack_csr_hist_ab_packed_kernel<<<kP16aCsrBlocks, 256>>>(d_ag_a, npa, d_ag_b, npb, kAgRB, ds41::prefill_p21b::kMoeAgEidsOffset, d_blka_new, d_blkb_new);
        rt_moe_pack_csr_scan_ab_kernel<<<1, E>>>(d_blka_new, d_blkb_new, d_act_e_new, d_offs_new, d_mid_new, d_nact_new, 128, 4096, d_tei_new, d_tmo_new, d_nt_new);
        rt_moe_pack_csr_scatter_ab_packed_kernel<<<kP16aCsrBlocks, 256>>>(d_ag_a, npa, d_ag_b, npb, Ma, kAgRB, ds41::prefill_p21b::kMoeAgEidsOffset, ds41::prefill_p21b::kMoeAgRwOffset, d_blka_new, d_blkb_new, d_erows_new, d_prw_new, d_t2p_new, d_pslot_new);
    });

    // Routed W1W3 TMA 16K direct vs contiguous delta
    const int max_tiles = std::min(4096, (M_tot * K_top + 127) / 128 + E);
    uint8_t dummy_tmap[128] = {};
    const double t_w1w3_base = bench_cold_ms(d_flush, flush_u4, [&]() {
        ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
            d_act_fp8, d_act_sc, d_erows_ref, d_prw_ref, d_offs_ref, d_act_e_ref,
            d_tei_ref, d_tmo_ref, d_nt_ref, max_tiles, 128,
            d_w1_tmaps, d_s1_ptrs, d_s1_offs, d_w3_tmaps, d_s3_ptrs, d_s3_offs,
            dummy_tmap, dummy_tmap, false, d_mact_ref, d_msc_ref, H, I_rank, 0);
    }, 2, 6);
    const double t_w1w3_p21b = bench_cold_ms(d_flush, flush_u4, [&]() {
        ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
            d_ag_a, d_ag_a + 5120, d_erows_ref, d_prw_ref, d_offs_ref, d_act_e_ref,
            d_tei_ref, d_tmo_ref, d_nt_ref, max_tiles, 128,
            d_w1_tmaps, d_s1_ptrs, d_s1_offs, d_w3_tmaps, d_s3_ptrs, d_s3_offs,
            dummy_tmap, dummy_tmap, false, d_mact_new, d_msc_new, H, I_rank, 0,
            d_ag_b, Ma, kAgRB);
    }, 2, 6);

    const double d_rtr_20L   = 40.0 * (t_rtr_p21b_call - t_rtr_base);
    const double d_pref_20L  = 34.0 * (t_pre_f_p21b_call - t_pre_f_base);
    const double d_pres_20L  =  6.0 * (t_pre_s_p21b_call - t_pre_s_base);
    const double d_unpa_20L  = 20.0 * (t_unp_sh_a_p21b - t_unp_sh_a_base);
    const double d_unpb_20L  = 20.0 * (t_unp_csr_b_p21b - t_unp_csr_b_base);
    const double d_w1w3_20L  = 20.0 * (t_w1w3_p21b - t_w1w3_base);
    const double tot_20L     = d_rtr_20L + d_pref_20L + d_pres_20L + d_unpa_20L + d_unpb_20L + d_w1w3_20L;

    std::printf("  presplit_hc_fn (once/layer, amort/2) : %.3f ms\n", t_presplit);
    std::printf("  mhc_router (40x/20L)                 : %.3f -> %.3f ms/call  (%+.2f ms/20L)\n", t_rtr_base, t_rtr_p21b_call, d_rtr_20L);
    std::printf("  mhc_pre fused skip_h4b (34x/20L)     : %.3f -> %.3f ms/call  (%+.2f ms/20L)\n", t_pre_f_base, t_pre_f_p21b_call, d_pref_20L);
    std::printf("  mhc_pre standalone L0/L1/L14 (6x/20L): %.3f -> %.3f ms/call  (%+.2f ms/20L)\n", t_pre_s_base, t_pre_s_p21b_call, d_pres_20L);
    std::printf("  unpack_sh_A (20x/20L)                : %.3f -> %.3f ms/call  (%+.2f ms/20L)\n", t_unp_sh_a_base, t_unp_sh_a_p21b, d_unpa_20L);
    std::printf("  unpack_csr_B (20x/20L)               : %.3f -> %.3f ms/call  (%+.2f ms/20L)\n", t_unp_csr_b_base, t_unp_csr_b_p21b, d_unpb_20L);
    std::printf("  routed W1W3 TMA 16K delta (20x/20L)  : %.3f -> %.3f ms/call  (%+.2f ms/20L)\n", t_w1w3_base, t_w1w3_p21b, d_w1w3_20L);
    std::printf("  -------------------------------------------------------------------------\n");
    std::printf("  TOTAL NET MEASURED DELTA (20L Enc)   : %+.2f ms/20L (%+.3f ms/L)\n", tot_20L, tot_20L / 20.0);
    std::printf("ALL PASS 21B GPU 0-ULP & BINV=1 CHECKS PASSED!\n");
    return 0;
}
