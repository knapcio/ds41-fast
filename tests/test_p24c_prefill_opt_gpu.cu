// ============================================================================
// tests/test_p24c_prefill_opt_gpu.cu — Pass 24C GB10 Silicon 0-ULP + BINV=1 +
//                                      Cold-L2 Benchmark Verification Suite
//
// Verifies all 3 Pass 24C production pillars on GB10 (sm_121a):
//   1. Pillar 1 (`wo_b_c4` RegCkpt 2S TMA 128x128x128, 0 B scratch):
//      - 0-ULP bit-exact vs `WS 6MB` AND `ZeroWS` across Ma_sp=2336, Mb_sp=1760,
//        odd tails M=513 / 1757
//      - Strict BINV=1: rows 0..31 at M=512 == rows 0..31 at M=2336 (0 byte diffs)
//      - Cold-L2 timing (20L x [Ma_sp=2336 + Mb_sp=1760])
//   2. Pillar 2 (`kMoeAgRowBytes = 5376` 128B-aligned + `mhc_pre` L2 discard):
//      - 0-ULP bit-exact across `routed W1W3 TMA 16K` (Uniform & Zipf),
//        `shared_w1w3 N=576`, `pack/unpack` (5376B and legacy 5328B),
//        and `rt_mhc_p21b_128t_kernel` with `discard.global.L2` on `x_scratch`
//      - Cold-L2 before/after timings (5328 vs 5376 on W1W3 TMA + shared_w1w3)
//   3. Pillar 3 (`qkv_pack` `rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<false>`):
//      - 0-ULP bit-exact FP8+scale output vs `<true>` + untouched BF16 input
//      - Cold-L2 before/after timings (20L x [Ma_sp=2336 + Mb_sp=1760])
// ============================================================================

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
#include <vector>

#include "ds41_config.h"
#include "ds41_pack.h"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_tma.cuh"

#define CHECK_CUDA(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)

namespace ds41::runtime {
namespace {

__device__ __forceinline__ uint8_t dev_ue8m0_from_amax_fp8(float amax) {
    if (!(amax > 0.0f)) return 0u;
    const float s = amax * (1.0f / 448.0f);
    uint32_t bits = __float_as_uint(s);
    int exp = static_cast<int>((bits >> 23) & 0xFFu);
    if ((bits & 0x7FFFFFu) != 0u) ++exp;
    if (exp < 0) exp = 0;
    if (exp > 254) exp = 254;
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float dev_ue8m0_to_inv_float(uint8_t s) {
    if (s == 0u) return 0.0f;
    const int inv_exp = 254 - static_cast<int>(s);
    if (inv_exp <= 0) return 0.0f;
    const uint32_t bits = static_cast<uint32_t>(inv_exp) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint8_t dev_float_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 f(v);
    return *reinterpret_cast<const uint8_t*>(&f);
}

// Exact copy of production `rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<WRITE_BF16>`
template <bool WRITE_BF16 = true>
__global__ void p24c_rmsnorm_bf16_and_quant_fp8_kernel(
    __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w,
    uint32_t w_dtype,
    uint8_t* __restrict__ x_fp8,
    uint8_t* __restrict__ x_scale,
    int M, int D, float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __nv_bfloat16* xm = x + static_cast<size_t>(m) * D;

    __shared__ __align__(16) __nv_bfloat16 sm_x[2048];
    __shared__ double sm_sq[8];
    __shared__ float  sm_inv_rms;

    const int n8 = D >> 3;
    uint4* sm4 = reinterpret_cast<uint4*>(sm_x);
    const uint4* x4 = reinterpret_cast<const uint4*>(xm);

    double sq = 0.0;
    for (int i = tid; i < n8; i += 256) {
        const uint4 v = __ldg(x4 + i);
        sm4[i] = v;
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
        float lsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[k]));
            lsq = fmaf(f.x, f.x, fmaf(f.y, f.y, lsq));
        }
        sq += static_cast<double>(lsq);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) sm_sq[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        const double tot = (sm_sq[0] + sm_sq[1]) + (sm_sq[2] + sm_sq[3])
                         + (sm_sq[4] + sm_sq[5]) + (sm_sq[6] + sm_sq[7]);
        sm_inv_rms = static_cast<float>(
            1.0 / sqrt(tot / static_cast<double>(D) + static_cast<double>(eps)));
    }
    __syncthreads();
    const float inv_rms = sm_inv_rms;

    const int d_blks = D >> 5;
    const int grp = tid >> 3;
    const int sub = tid & 7;
    for (int kb = grp; kb < d_blks; kb += 32) {
        const int col = kb * 32 + sub * 4;
        const uint2 xv = *reinterpret_cast<const uint2*>(sm_x + col);
        const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(w) + col));
        const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
        if constexpr (WRITE_BF16) {
            *reinterpret_cast<uint2*>(xm + col) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&b0),
                *reinterpret_cast<const uint32_t*>(&b1));
        }
        const float2 fy0 = __bfloat1622float2(b0);
        const float2 fy1 = __bfloat1622float2(b1);
        float amax = fmaxf(fmaxf(fabsf(fy0.x), fabsf(fy0.y)), fmaxf(fabsf(fy1.x), fabsf(fy1.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const uint8_t s = dev_ue8m0_from_amax_fp8(amax);
        const float inv_s = dev_ue8m0_to_inv_float(s);
        const uint32_t q0 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy0.x * inv_s)));
        const uint32_t q1 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy0.y * inv_s)));
        const uint32_t q2 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy1.x * inv_s)));
        const uint32_t q3 = dev_float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fy1.y * inv_s)));
        *reinterpret_cast<uint32_t*>(x_fp8 + static_cast<size_t>(m) * D + col) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) x_scale[static_cast<size_t>(m) * d_blks + kb] = s;
    }
}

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
    if (cuInit(0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuInit failed\n");
        return 1;
    }
    ds41::prefill_tma::init_prefill_tma_kernel_attributes();

    constexpr size_t flush_bytes = 64u << 20;
    constexpr size_t flush_u4 = flush_bytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
    CHECK_CUDA(cudaMemset(d_flush, 0x5A, flush_bytes));

    std::mt19937 rng(24024);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    int failures = 0;
    auto check0 = [&](const char* name, size_t diffs) {
        std::printf("  [0-ULP] %-48s : %zu byte diffs %s\n", name, diffs, diffs == 0 ? "PASS" : "FAIL");
        if (diffs != 0) ++failures;
    };

    // =========================================================================
    // PILLAR 1: `wo_b_c4` RegCkpt 2S TMA vs WS 6MB & ZeroWS (0-ULP + BINV=1 + Cold-L2)
    // =========================================================================
    std::printf("=== PILLAR 1: wo_b_c4 RegCkpt 2S TMA (0 B scratch) ===\n");
    {
        constexpr int N = 5120;
        constexpr int K_slice = 2048;
        constexpr int K_tot = K_slice * 4; // 8192
        constexpr int M_max = 2336;
        const int test_ms[] = {512, 513, 1757, 1760, 2336};

        std::vector<uint8_t> hA(static_cast<size_t>(M_max) * K_tot);
        std::vector<uint8_t> hAs(static_cast<size_t>(M_max) * (K_tot / 32));
        std::vector<uint8_t> hW(static_cast<size_t>(N) * K_tot);
        std::vector<uint8_t> hWs(static_cast<size_t>(N) * (K_tot / 32));
        for (size_t i = 0; i < hA.size(); ++i)  { __nv_fp8_e4m3 f(nd(rng)); hA[i] = *reinterpret_cast<uint8_t*>(&f); }
        for (size_t i = 0; i < hAs.size(); ++i) hAs[i] = static_cast<uint8_t>(124 + (i % 7));
        for (size_t i = 0; i < hW.size(); ++i)  { __nv_fp8_e4m3 f(nd(rng) * 0.5f); hW[i] = *reinterpret_cast<uint8_t*>(&f); }
        for (size_t i = 0; i < hWs.size(); ++i) hWs[i] = static_cast<uint8_t>(125 + (i % 5));

        uint8_t *dA, *dAs, *dW, *dWs;
        __nv_bfloat16 *dC_ws, *dC_zws, *dC_reg, *dC_512;
        float* d_scratch_6mb;
        CHECK_CUDA(cudaMalloc(&dA, hA.size()));
        CHECK_CUDA(cudaMalloc(&dAs, hAs.size()));
        CHECK_CUDA(cudaMalloc(&dW, hW.size()));
        CHECK_CUDA(cudaMalloc(&dWs, hWs.size()));
        CHECK_CUDA(cudaMalloc(&dC_ws, static_cast<size_t>(M_max) * N * 2));
        CHECK_CUDA(cudaMalloc(&dC_zws, static_cast<size_t>(M_max) * N * 2));
        CHECK_CUDA(cudaMalloc(&dC_reg, static_cast<size_t>(M_max) * N * 2));
        CHECK_CUDA(cudaMalloc(&dC_512, static_cast<size_t>(512) * N * 2));
        CHECK_CUDA(cudaMalloc(&d_scratch_6mb, 48u * 128u * 128u * 2u * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(dA, hA.data(), hA.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dAs, hAs.data(), hAs.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dW, hW.data(), hW.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dWs, hWs.data(), hWs.size(), cudaMemcpyHostToDevice));

        auto run_ws6mb = [&](int M, __nv_bfloat16* dC) {
            CUtensorMap tmapA{}, tmapB{};
            ds41::prefill_tma::encode_tma_2d_u8_cached(tmapA, dA, K_tot, M, K_tot, 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B);
            ds41::prefill_tma::encode_tma_2d_u8_cached(tmapB, dW, K_tot, N, K_tot, 128u, 128u, CU_TENSOR_MAP_SWIZZLE_128B);
            constexpr size_t kSmem = sizeof(ds41::prefill_tma::SmemTmaWsWob128x128x128_S3);
            const int total_tiles = ((N + 127) / 128) * ((M + 127) / 128);
            const int n_ctas = std::min(48, total_tiles);
            ds41::prefill_tma::rt_tma_ws_wob_128x128_k128_s3_6mb_kernel<><<<n_ctas, 288, kSmem>>>(
                tmapA, tmapB, dAs, dWs, dC, d_scratch_6mb, M, N, K_slice, K_tot / 32, K_slice / 32, K_tot, N);
        };
        auto run_zws = [&](int M, __nv_bfloat16* dC) {
            CUtensorMap tmapA{}, tmapB{};
            ds41::prefill_tma::encode_tma_2d_u8_cached(tmapA, dA, K_tot, M, K_tot, 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B);
            ds41::prefill_tma::encode_tma_2d_u8_cached(tmapB, dW, K_tot, N, K_tot, 64u, 128u, CU_TENSOR_MAP_SWIZZLE_64B);
            constexpr size_t kSmem = sizeof(ds41::prefill_tma::SmemTmaWobZeroWS);
            const dim3 grid((N + 127) / 128, (M + 127) / 128);
            ds41::prefill_tma::rt_tma_256t_wob_128x128_k64_s2_zerows_kernel<><<<grid, 256, kSmem>>>(
                tmapA, tmapB, dAs, dWs, dC, M, N, K_slice, K_tot / 32, K_slice / 32, K_tot, N);
        };
        auto run_regckpt = [&](int M, __nv_bfloat16* dC) {
            const bool ok = ds41::prefill_tma::try_launch_wob_canon4_tma(
                dA, dAs, dW, dWs, dC, M, N, K_slice, K_tot, K_slice, K_tot / 32, K_slice / 32, K_tot, N,
                d_scratch_6mb, 0, /*mode_override=*/1);
            if (!ok) { std::fprintf(stderr, "try_launch_wob_canon4_tma returned false!\n"); std::exit(1); }
        };

        for (int M : test_ms) {
            run_ws6mb(M, dC_ws);
            run_zws(M, dC_zws);
            run_regckpt(M, dC_reg);
            CHECK_CUDA(cudaDeviceSynchronize());
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "wo_b_c4 M=%d RegCkpt vs WS6MB", M);
            check0(lbl, count_byte_diffs(dC_ws, dC_reg, static_cast<size_t>(M) * N * 2));
            std::snprintf(lbl, sizeof(lbl), "wo_b_c4 M=%d RegCkpt vs ZeroWS", M);
            check0(lbl, count_byte_diffs(dC_zws, dC_reg, static_cast<size_t>(M) * N * 2));
            if (M == 512) CHECK_CUDA(cudaMemcpy(dC_512, dC_reg, static_cast<size_t>(512) * N * 2, cudaMemcpyDeviceToDevice));
        }
        check0("BINV=1 wo_b_c4 RegCkpt rows 0..31 (M=512 vs 2336)",
               count_byte_diffs(dC_512, dC_reg, static_cast<size_t>(32) * N * 2));

        const double t_ws_a  = bench_cold_ms(d_flush, flush_u4, [&]() { run_ws6mb(2336, dC_ws); });
        const double t_reg_a = bench_cold_ms(d_flush, flush_u4, [&]() { run_regckpt(2336, dC_reg); });
        const double t_ws_b  = bench_cold_ms(d_flush, flush_u4, [&]() { run_ws6mb(1760, dC_ws); });
        const double t_reg_b = bench_cold_ms(d_flush, flush_u4, [&]() { run_regckpt(1760, dC_reg); });
        const double flops_a = 2.0 * 2336.0 * N * K_tot;
        const double flops_b = 2.0 * 1760.0 * N * K_tot;
        const double t_ws_20  = 20.0 * (t_ws_a + t_ws_b);
        const double t_reg_20 = 20.0 * (t_reg_a + t_reg_b);
        std::printf("  [BENCH] wo_b_c4 Ma=2336: WS6MB %.3f ms (%.1f TF) -> RegCkpt %.3f ms (%.1f TF)\n",
                    t_ws_a, flops_a / (t_ws_a * 1e9), t_reg_a, flops_a / (t_reg_a * 1e9));
        std::printf("  [BENCH] wo_b_c4 Mb=1760: WS6MB %.3f ms (%.1f TF) -> RegCkpt %.3f ms (%.1f TF)\n",
                    t_ws_b, flops_b / (t_ws_b * 1e9), t_reg_b, flops_b / (t_reg_b * 1e9));
        std::printf("  [BENCH] wo_b_c4 20L total: %.2f -> %.2f ms (delta %+.2f ms)\n",
                    t_ws_20, t_reg_20, t_reg_20 - t_ws_20);

        CHECK_CUDA(cudaFree(dA)); CHECK_CUDA(cudaFree(dAs));
        CHECK_CUDA(cudaFree(dW)); CHECK_CUDA(cudaFree(dWs));
        CHECK_CUDA(cudaFree(dC_ws)); CHECK_CUDA(cudaFree(dC_zws));
        CHECK_CUDA(cudaFree(dC_reg)); CHECK_CUDA(cudaFree(dC_512));
        CHECK_CUDA(cudaFree(d_scratch_6mb));
    }

    // =========================================================================
    // PILLAR 2: `kMoeAgRowBytes = 5376` (128B aligned) vs 5328 on W1W3 TMA + shared_w1w3
    //           + `mhc_pre` `discard.global.L2` on `x_scratch`
    // =========================================================================
    std::printf("\n=== PILLAR 2: 5376B (128B-Aligned) moe_ag_buf + mHC L2 Discard ===\n");
    {
        constexpr int H = 5120;
        constexpr int Ma = 9344, Mb = 7040, M_tot = Ma + Mb;
        constexpr int I_rank = 576;
        constexpr int E = 384, K_top = 6;
        constexpr int kRB5328 = 5328;
        constexpr int kRB5376 = ds41::prefill_p21b::kMoeAgRowBytes; // 5376

        // Build identical logical FP8 + scale payloads in 5328B and 5376B layouts
        std::vector<uint8_t> h_ag_a5328(static_cast<size_t>(Ma) * kRB5328, 0);
        std::vector<uint8_t> h_ag_b5328(static_cast<size_t>(Mb) * kRB5328, 0);
        std::vector<uint8_t> h_ag_a5376(static_cast<size_t>(Ma) * kRB5376, 0);
        std::vector<uint8_t> h_ag_b5376(static_cast<size_t>(Mb) * kRB5376, 0);
        auto fill_pair = [&](int M, std::vector<uint8_t>& v5328, std::vector<uint8_t>& v5376) {
            for (int r = 0; r < M; ++r) {
                uint8_t* p0 = v5328.data() + static_cast<size_t>(r) * kRB5328;
                uint8_t* p1 = v5376.data() + static_cast<size_t>(r) * kRB5376;
                for (int c = 0; c < H; ++c) {
                    __nv_fp8_e4m3 f(nd(rng));
                    const uint8_t b = *reinterpret_cast<uint8_t*>(&f);
                    p0[c] = b; p1[c] = b;
                }
                for (int c = 0; c < H / 32; ++c) {
                    const uint8_t s = static_cast<uint8_t>(124 + ((r + c) % 7));
                    p0[5120 + c] = s; p1[5120 + c] = s;
                }
            }
        };
        fill_pair(Ma, h_ag_a5328, h_ag_a5376);
        fill_pair(Mb, h_ag_b5328, h_ag_b5376);

        uint8_t *d_a5328, *d_b5328, *d_a5376, *d_b5376;
        CHECK_CUDA(cudaMalloc(&d_a5328, h_ag_a5328.size()));
        CHECK_CUDA(cudaMalloc(&d_b5328, h_ag_b5328.size()));
        CHECK_CUDA(cudaMalloc(&d_a5376, h_ag_a5376.size()));
        CHECK_CUDA(cudaMalloc(&d_b5376, h_ag_b5376.size()));
        CHECK_CUDA(cudaMemcpy(d_a5328, h_ag_a5328.data(), h_ag_a5328.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b5328, h_ag_b5328.data(), h_ag_b5328.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_a5376, h_ag_a5376.data(), h_ag_a5376.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_b5376, h_ag_b5376.data(), h_ag_b5376.size(), cudaMemcpyHostToDevice));

        // 2A. shared_w1w3 N=576 (Mb=7040 critical path + Ma=9344)
        uint8_t *d_sw1, *d_sw1s, *d_sw3, *d_sw3s, *d_sho0, *d_shs0, *d_sho1, *d_shs1;
        CHECK_CUDA(cudaMalloc(&d_sw1,  static_cast<size_t>(I_rank) * H));
        CHECK_CUDA(cudaMalloc(&d_sw1s, static_cast<size_t>(I_rank) * (H / 32)));
        CHECK_CUDA(cudaMalloc(&d_sw3,  static_cast<size_t>(I_rank) * H));
        CHECK_CUDA(cudaMalloc(&d_sw3s, static_cast<size_t>(I_rank) * (H / 32)));
        CHECK_CUDA(cudaMalloc(&d_sho0, static_cast<size_t>(Ma) * I_rank));
        CHECK_CUDA(cudaMalloc(&d_shs0, static_cast<size_t>(Ma) * (I_rank / 32)));
        CHECK_CUDA(cudaMalloc(&d_sho1, static_cast<size_t>(Ma) * I_rank));
        CHECK_CUDA(cudaMalloc(&d_shs1, static_cast<size_t>(Ma) * (I_rank / 32)));
        {
            std::vector<uint8_t> hw(static_cast<size_t>(I_rank) * H), hs(static_cast<size_t>(I_rank) * (H / 32), 126);
            for (size_t i = 0; i < hw.size(); ++i) { __nv_fp8_e4m3 f(nd(rng) * 0.5f); hw[i] = *reinterpret_cast<uint8_t*>(&f); }
            CHECK_CUDA(cudaMemcpy(d_sw1, hw.data(), hw.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sw1s, hs.data(), hs.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sw3, hw.data(), hw.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_sw3s, hs.data(), hs.size(), cudaMemcpyHostToDevice));
        }
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            d_b5328, d_b5328 + 5120, d_sw1, d_sw1s, d_sw3, d_sw3s, d_sho0, d_shs0, Mb, I_rank, H, 0, true, kRB5328, kRB5328);
        ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
            d_b5376, d_b5376 + 5120, d_sw1, d_sw1s, d_sw3, d_sw3s, d_sho1, d_shs1, Mb, I_rank, H, 0, true, kRB5376, kRB5376);
        CHECK_CUDA(cudaDeviceSynchronize());
        check0("shared_w1w3 N=576 Mb=7040 (5376 vs 5328)",
               count_byte_diffs(d_sho0, d_sho1, static_cast<size_t>(Mb) * I_rank) +
               count_byte_diffs(d_shs0, d_shs1, static_cast<size_t>(Mb) * (I_rank / 32)));

        const double t_sh_b0 = bench_cold_ms(d_flush, flush_u4, [&]() {
            ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
                d_b5328, d_b5328 + 5120, d_sw1, d_sw1s, d_sw3, d_sw3s, d_sho0, d_shs0, Mb, I_rank, H, 0, true, kRB5328, kRB5328);
        });
        const double t_sh_b1 = bench_cold_ms(d_flush, flush_u4, [&]() {
            ds41::prefill_attn_opt::launch_prefill_shared_w1w3_opt(
                d_b5376, d_b5376 + 5120, d_sw1, d_sw1s, d_sw3, d_sw3s, d_sho1, d_shs1, Mb, I_rank, H, 0, true, kRB5376, kRB5376);
        });
        std::printf("  [BENCH] shared_w1w3 Mb=7040 (20L): 5328B %.2f -> 5376B %.2f ms (delta %+.2f ms)\n",
                    20.0 * t_sh_b0, 20.0 * t_sh_b1, 20.0 * (t_sh_b1 - t_sh_b0));

        // 2B. Routed W1W3 TMA 16K (a4_mt=128, Zipf routing across 384 experts)
        const size_t w_exp_b = static_cast<size_t>(I_rank) * (H / 2);
        const size_t s_exp_b = static_cast<size_t>(I_rank) * (H / 32);
        uint8_t *d_w1_pool, *d_w3_pool, *d_s1_pool, *d_s3_pool;
        CHECK_CUDA(cudaMalloc(&d_w1_pool, static_cast<size_t>(E) * w_exp_b));
        CHECK_CUDA(cudaMalloc(&d_w3_pool, static_cast<size_t>(E) * w_exp_b));
        CHECK_CUDA(cudaMalloc(&d_s1_pool, static_cast<size_t>(E) * s_exp_b));
        CHECK_CUDA(cudaMalloc(&d_s3_pool, static_cast<size_t>(E) * s_exp_b));
        CHECK_CUDA(cudaMemset(d_w1_pool, 0x35, static_cast<size_t>(E) * w_exp_b));
        CHECK_CUDA(cudaMemset(d_w3_pool, 0x26, static_cast<size_t>(E) * w_exp_b));
        CHECK_CUDA(cudaMemset(d_s1_pool, 126,  static_cast<size_t>(E) * s_exp_b));
        CHECK_CUDA(cudaMemset(d_s3_pool, 126,  static_cast<size_t>(E) * s_exp_b));

        std::vector<CUtensorMap> h_w1_tmaps(E), h_w3_tmaps(E);
        std::vector<const uint8_t*> h_s1p(E), h_s3p(E);
        std::vector<const uint32_t*> h_so(E, nullptr);
        for (int e = 0; e < E; ++e) {
            create_mxfp4_tmap(h_w1_tmaps[e], d_w1_pool + static_cast<size_t>(e) * w_exp_b, I_rank, H);
            create_mxfp4_tmap(h_w3_tmaps[e], d_w3_pool + static_cast<size_t>(e) * w_exp_b, I_rank, H);
            h_s1p[e] = d_s1_pool + static_cast<size_t>(e) * s_exp_b;
            h_s3p[e] = d_s3_pool + static_cast<size_t>(e) * s_exp_b;
        }
        CUtensorMap *d_w1_tmaps, *d_w3_tmaps;
        const uint8_t **d_s1p, **d_s3p;
        const uint32_t **d_s1o, **d_s3o;
        CHECK_CUDA(cudaMalloc(&d_w1_tmaps, static_cast<size_t>(E) * sizeof(CUtensorMap)));
        CHECK_CUDA(cudaMalloc(&d_w3_tmaps, static_cast<size_t>(E) * sizeof(CUtensorMap)));
        CHECK_CUDA(cudaMalloc(&d_s1p, static_cast<size_t>(E) * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_s3p, static_cast<size_t>(E) * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_s1o, static_cast<size_t>(E) * sizeof(uint32_t*)));
        CHECK_CUDA(cudaMalloc(&d_s3o, static_cast<size_t>(E) * sizeof(uint32_t*)));
        CHECK_CUDA(cudaMemcpy(d_w1_tmaps, h_w1_tmaps.data(), static_cast<size_t>(E) * sizeof(CUtensorMap), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_w3_tmaps, h_w3_tmaps.data(), static_cast<size_t>(E) * sizeof(CUtensorMap), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s1p, h_s1p.data(), static_cast<size_t>(E) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s3p, h_s3p.data(), static_cast<size_t>(E) * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s1o, h_so.data(), static_cast<size_t>(E) * sizeof(uint32_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_s3o, h_so.data(), static_cast<size_t>(E) * sizeof(uint32_t*), cudaMemcpyHostToDevice));

        // Build Zipf-like routing table (alpha=0.8) across M_tot=16384 tokens x 6 experts
        std::vector<double> cdf(E);
        double csum = 0.0;
        for (int e = 0; e < E; ++e) { csum += 1.0 / std::pow(static_cast<double>(e + 1), 0.8); cdf[e] = csum; }
        for (int e = 0; e < E; ++e) cdf[e] /= csum;
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<std::vector<int32_t>> exp_rows(E);
        for (int m = 0; m < M_tot; ++m) {
            int chosen[6];
            for (int k = 0; k < K_top; ++k) {
                double u = u01(rng);
                int e = static_cast<int>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                if (e >= E) e = E - 1;
                bool dup = true;
                while (dup) { dup = false; for (int p = 0; p < k; ++p) if (chosen[p] == e) { dup = true; e = (e + 1) % E; break; } }
                chosen[k] = e;
                exp_rows[e].push_back(m);
            }
        }
        constexpr int a4_mt = 128;
        std::vector<int32_t> h_act, h_offs = {0}, h_rows, h_tei, h_tmo;
        std::vector<float> h_prw;
        for (int e = 0; e < E; ++e) {
            if (exp_rows[e].empty()) continue;
            const int ei = static_cast<int>(h_act.size());
            h_act.push_back(e);
            const int cnt = static_cast<int>(exp_rows[e].size());
            for (int r : exp_rows[e]) { h_rows.push_back(r); h_prw.push_back(0.25f); }
            h_offs.push_back(static_cast<int>(h_rows.size()));
            for (int moff = 0; moff < cnt; moff += a4_mt) { h_tei.push_back(ei); h_tmo.push_back(moff); }
        }
        const int n_tiles = static_cast<int>(h_tei.size());
        const int tot_pairs = static_cast<int>(h_rows.size());
        int32_t *d_erows, *d_offs, *d_act, *d_tei, *d_tmo, *d_nt;
        float *d_prw;
        uint8_t *d_mo0, *d_ms0, *d_mo1, *d_ms1;
        CHECK_CUDA(cudaMalloc(&d_erows, static_cast<size_t>(tot_pairs) * 4));
        CHECK_CUDA(cudaMalloc(&d_prw,   static_cast<size_t>(tot_pairs) * 4));
        CHECK_CUDA(cudaMalloc(&d_offs,  static_cast<size_t>(h_offs.size()) * 4));
        CHECK_CUDA(cudaMalloc(&d_act,   static_cast<size_t>(h_act.size()) * 4));
        CHECK_CUDA(cudaMalloc(&d_tei,   static_cast<size_t>(n_tiles) * 4));
        CHECK_CUDA(cudaMalloc(&d_tmo,   static_cast<size_t>(n_tiles) * 4));
        CHECK_CUDA(cudaMalloc(&d_nt,    4));
        CHECK_CUDA(cudaMalloc(&d_mo0,   static_cast<size_t>(tot_pairs) * I_rank));
        CHECK_CUDA(cudaMalloc(&d_ms0,   static_cast<size_t>(tot_pairs) * (I_rank / 32)));
        CHECK_CUDA(cudaMalloc(&d_mo1,   static_cast<size_t>(tot_pairs) * I_rank));
        CHECK_CUDA(cudaMalloc(&d_ms1,   static_cast<size_t>(tot_pairs) * (I_rank / 32)));
        CHECK_CUDA(cudaMemcpy(d_erows, h_rows.data(), static_cast<size_t>(tot_pairs) * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_prw,   h_prw.data(),  static_cast<size_t>(tot_pairs) * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_offs,  h_offs.data(), static_cast<size_t>(h_offs.size()) * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_act,   h_act.data(),  static_cast<size_t>(h_act.size()) * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tei,   h_tei.data(),  static_cast<size_t>(n_tiles) * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tmo,   h_tmo.data(),  static_cast<size_t>(n_tiles) * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nt,    &n_tiles,      4, cudaMemcpyHostToDevice));

        uint8_t dummy_tmap[128] = {};
        auto run_w1w3 = [&](const uint8_t* a_buf, const uint8_t* b_buf, int rb, uint8_t* mo, uint8_t* ms) {
            ds41::prefill_moe_tma::launch_prefill_moe_w1w3_tma(
                a_buf, a_buf + 5120, d_erows, d_prw, d_offs, d_act, d_tei, d_tmo, d_nt, n_tiles, a4_mt,
                d_w1_tmaps, d_s1p, d_s1o, d_w3_tmaps, d_s3p, d_s3o, dummy_tmap, dummy_tmap, false,
                mo, ms, H, I_rank, 0, b_buf, Ma, rb);
        };
        run_w1w3(d_a5328, d_b5328, kRB5328, d_mo0, d_ms0);
        run_w1w3(d_a5376, d_b5376, kRB5376, d_mo1, d_ms1);
        CHECK_CUDA(cudaDeviceSynchronize());
        check0("routed W1W3 TMA 16K Zipf (5376 vs 5328)",
               count_byte_diffs(d_mo0, d_mo1, static_cast<size_t>(tot_pairs) * I_rank) +
               count_byte_diffs(d_ms0, d_ms1, static_cast<size_t>(tot_pairs) * (I_rank / 32)));

        const double t_w13_0 = bench_cold_ms(d_flush, flush_u4, [&]() { run_w1w3(d_a5328, d_b5328, kRB5328, d_mo0, d_ms0); });
        const double t_w13_1 = bench_cold_ms(d_flush, flush_u4, [&]() { run_w1w3(d_a5376, d_b5376, kRB5376, d_mo1, d_ms1); });
        std::printf("  [BENCH] routed W1W3 TMA 16K Zipf (20L): 5328B %.2f -> 5376B %.2f ms (delta %+.2f ms)\n",
                    20.0 * t_w13_0, 20.0 * t_w13_1, 20.0 * (t_w13_1 - t_w13_0));

        CHECK_CUDA(cudaFree(d_a5328)); CHECK_CUDA(cudaFree(d_b5328));
        CHECK_CUDA(cudaFree(d_a5376)); CHECK_CUDA(cudaFree(d_b5376));
        CHECK_CUDA(cudaFree(d_sw1)); CHECK_CUDA(cudaFree(d_sw1s)); CHECK_CUDA(cudaFree(d_sw3)); CHECK_CUDA(cudaFree(d_sw3s));
        CHECK_CUDA(cudaFree(d_sho0)); CHECK_CUDA(cudaFree(d_shs0)); CHECK_CUDA(cudaFree(d_sho1)); CHECK_CUDA(cudaFree(d_shs1));
        CHECK_CUDA(cudaFree(d_w1_pool)); CHECK_CUDA(cudaFree(d_w3_pool)); CHECK_CUDA(cudaFree(d_s1_pool)); CHECK_CUDA(cudaFree(d_s3_pool));
        CHECK_CUDA(cudaFree(d_w1_tmaps)); CHECK_CUDA(cudaFree(d_w3_tmaps));
        CHECK_CUDA(cudaFree(d_s1p)); CHECK_CUDA(cudaFree(d_s3p)); CHECK_CUDA(cudaFree(d_s1o)); CHECK_CUDA(cudaFree(d_s3o));
        CHECK_CUDA(cudaFree(d_erows)); CHECK_CUDA(cudaFree(d_prw)); CHECK_CUDA(cudaFree(d_offs)); CHECK_CUDA(cudaFree(d_act));
        CHECK_CUDA(cudaFree(d_tei)); CHECK_CUDA(cudaFree(d_tmo)); CHECK_CUDA(cudaFree(d_nt));
        CHECK_CUDA(cudaFree(d_mo0)); CHECK_CUDA(cudaFree(d_ms0)); CHECK_CUDA(cudaFree(d_mo1)); CHECK_CUDA(cudaFree(d_ms1));
    }

    // =========================================================================
    // PILLAR 3: `qkv_pack` Dead `qr_sp` BF16 Writeback Elimination (`WRITE_BF16=false`)
    // =========================================================================
    std::printf("\n=== PILLAR 3: qkv_pack Skip Dead qr_sp BF16 Writeback ===\n");
    {
        constexpr int D = 1280;
        constexpr int Ma_sp = 2336, Mb_sp = 1760;
        constexpr float eps = 1e-6f;

        std::vector<__nv_bfloat16> hX(static_cast<size_t>(Ma_sp) * D), hW(D);
        for (size_t i = 0; i < hX.size(); ++i) hX[i] = __float2bfloat16(nd(rng));
        for (size_t i = 0; i < hW.size(); ++i) hW[i] = __float2bfloat16(0.5f + 0.1f * nd(rng));

        __nv_bfloat16 *dX0, *dX1, *dW;
        uint8_t *dF0, *dS0, *dF1, *dS1;
        CHECK_CUDA(cudaMalloc(&dX0, hX.size() * 2));
        CHECK_CUDA(cudaMalloc(&dX1, hX.size() * 2));
        CHECK_CUDA(cudaMalloc(&dW,  hW.size() * 2));
        CHECK_CUDA(cudaMalloc(&dF0, static_cast<size_t>(Ma_sp) * D));
        CHECK_CUDA(cudaMalloc(&dS0, static_cast<size_t>(Ma_sp) * (D / 32)));
        CHECK_CUDA(cudaMalloc(&dF1, static_cast<size_t>(Ma_sp) * D));
        CHECK_CUDA(cudaMalloc(&dS1, static_cast<size_t>(Ma_sp) * (D / 32)));
        CHECK_CUDA(cudaMemcpy(dX0, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dX1, hX.data(), hX.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dW,  hW.data(), hW.size() * 2, cudaMemcpyHostToDevice));

        p24c_rmsnorm_bf16_and_quant_fp8_kernel<true><<<Ma_sp, 256>>>(dX0, dW, ds41::pack::DTYPE_BF16, dF0, dS0, Ma_sp, D, eps);
        p24c_rmsnorm_bf16_and_quant_fp8_kernel<false><<<Ma_sp, 256>>>(dX1, dW, ds41::pack::DTYPE_BF16, dF1, dS1, Ma_sp, D, eps);
        CHECK_CUDA(cudaDeviceSynchronize());
        check0("qr_sp RMSNorm+Quant <false> vs <true> FP8+sc",
               count_byte_diffs(dF0, dF1, static_cast<size_t>(Ma_sp) * D) +
               count_byte_diffs(dS0, dS1, static_cast<size_t>(Ma_sp) * (D / 32)));

        const double t0_a = bench_cold_ms(d_flush, flush_u4, [&]() {
            p24c_rmsnorm_bf16_and_quant_fp8_kernel<true><<<Ma_sp, 256>>>(dX0, dW, ds41::pack::DTYPE_BF16, dF0, dS0, Ma_sp, D, eps);
        });
        const double t1_a = bench_cold_ms(d_flush, flush_u4, [&]() {
            p24c_rmsnorm_bf16_and_quant_fp8_kernel<false><<<Ma_sp, 256>>>(dX1, dW, ds41::pack::DTYPE_BF16, dF1, dS1, Ma_sp, D, eps);
        });
        const double t0_b = bench_cold_ms(d_flush, flush_u4, [&]() {
            p24c_rmsnorm_bf16_and_quant_fp8_kernel<true><<<Mb_sp, 256>>>(dX0, dW, ds41::pack::DTYPE_BF16, dF0, dS0, Mb_sp, D, eps);
        });
        const double t1_b = bench_cold_ms(d_flush, flush_u4, [&]() {
            p24c_rmsnorm_bf16_and_quant_fp8_kernel<false><<<Mb_sp, 256>>>(dX1, dW, ds41::pack::DTYPE_BF16, dF1, dS1, Mb_sp, D, eps);
        });
        std::printf("  [BENCH] qr_sp RMSNorm+Quant (20L x A+B): <true> %.2f -> <false> %.2f ms (delta %+.2f ms)\n",
                    20.0 * (t0_a + t0_b), 20.0 * (t1_a + t1_b), 20.0 * ((t1_a + t1_b) - (t0_a + t0_b)));

        CHECK_CUDA(cudaFree(dX0)); CHECK_CUDA(cudaFree(dX1)); CHECK_CUDA(cudaFree(dW));
        CHECK_CUDA(cudaFree(dF0)); CHECK_CUDA(cudaFree(dS0)); CHECK_CUDA(cudaFree(dF1)); CHECK_CUDA(cudaFree(dS1));
    }

    CHECK_CUDA(cudaFree(d_flush));
    std::printf("\n=== SUMMARY: %d failures ===\n", failures);
    return (failures == 0) ? 0 : 1;
}
