// ============================================================================
// tests/test_sincosf_nostack_gpu.cu — Exhaustive 2^32 Bitwise Parity Test for
//   `ds41::prim::sincosf_exact_nostack` vs CUDA `sincosf` + Unfused BF16 RoPE
//
// Verifies:
//   1. All 4,294,967,296 IEEE-754 float bit patterns (including +/-0, subnormals,
//      0x47CE4780 Cody-Waite/Payne-Hanek boundary, FLT_MAX, +/-Inf, all NaNs)
//      have ZERO bit mismatches vs native CUDA `sincosf()`.
//   2. Independent unfused BF16 RoPE rotation using `sincosf_exact_nostack`
//      matches native `sincosf()` with 0 bit diffs across positions spanning
//      0..200000 (crossing 105615.0f Payne-Hanek threshold).
// ============================================================================

#include "ds41_cuda_primitives.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CU_CHECK(call) do {                                                     \
    cudaError_t _e = (call);                                                    \
    if (_e != cudaSuccess) {                                                    \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                     __FILE__, __LINE__, cudaGetErrorString(_e));               \
        std::exit(1);                                                           \
    }                                                                           \
} while (0)

__global__ void test_sincosf_nostack_only_kernel(
    const float* __restrict__ in_x,
    float* __restrict__ out_s,
    float* __restrict__ out_c,
    int n
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        float s = 0.0f, c = 0.0f;
        ds41::prim::sincosf_exact_nostack(in_x[i], &s, &c);
        out_s[i] = s;
        out_c[i] = c;
    }
}

__global__ void test_sincosf_all_u32_kernel(
    uint64_t* __restrict__ err_cnt,
    uint32_t* __restrict__ first_bad_x,
    uint32_t* __restrict__ first_bad_got_s,
    uint32_t* __restrict__ first_bad_ref_s,
    uint32_t* __restrict__ first_bad_got_c,
    uint32_t* __restrict__ first_bad_ref_c
) {
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    for (; idx < 0x100000000ULL; idx += stride) {
        const uint32_t xb = static_cast<uint32_t>(idx);
        const float x = __uint_as_float(xb);
        float gs = 0.0f, gc = 0.0f;
        float rs = 0.0f, rc = 0.0f;
        ds41::prim::sincosf_exact_nostack(x, &gs, &gc);
        sincosf(x, &rs, &rc);
        const uint32_t gsb = __float_as_uint(gs);
        const uint32_t rsb = __float_as_uint(rs);
        const uint32_t gcb = __float_as_uint(gc);
        const uint32_t rcb = __float_as_uint(rc);
        if (gsb != rsb || gcb != rcb) {
            const uint64_t prev = atomicAdd(reinterpret_cast<unsigned long long*>(err_cnt), 1ULL);
            if (prev == 0ULL) {
                *first_bad_x     = xb;
                *first_bad_got_s = gsb;
                *first_bad_ref_s = rsb;
                *first_bad_got_c = gcb;
                *first_bad_ref_c = rcb;
            }
        }
    }
}

__global__ void test_rope_bf16_parity_kernel(
    const float* __restrict__ freqs32,
    int num_pos,
    uint64_t* __restrict__ err_cnt
) {
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int total = num_pos * 32;
    if (tid >= total) return;
    const int row = tid >> 5;
    const int pair = tid & 31;
    // Span positions 0..32768 and >105615 (Payne-Hanek domain)
    const int32_t pos_i = (row < num_pos / 2) ? row : (105500 + (row - num_pos / 2) * 7);
    const float pos = static_cast<float>(pos_i);
    const float freq = freqs32[pair];
    const uint16_t raw0 = static_cast<uint16_t>(0x3C00u + ((tid * 131u) & 0x03FFu));
    const uint16_t raw1 = static_cast<uint16_t>(0xBC00u + ((tid * 257u) & 0x03FFu));
    __nv_bfloat162 inp;
    uint32_t packed = static_cast<uint32_t>(raw0) | (static_cast<uint32_t>(raw1) << 16);
    std::memcpy(&inp, &packed, sizeof(inp));
    const float2 v = __bfloat1622float2(inp);

    float gs, gc, rs, rc;
    ds41::prim::sincosf_exact_nostack(pos * freq, &gs, &gc);
    sincosf(pos * freq, &rs, &rc);

    const __nv_bfloat162 out_g = __floats2bfloat162_rn(
        __fmaf_rn(gc, v.x, -__fmul_rn(gs, v.y)),
        __fmaf_rn(gc, v.y,  __fmul_rn(gs, v.x)));
    const __nv_bfloat162 out_r = __floats2bfloat162_rn(
        __fmaf_rn(rc, v.x, -__fmul_rn(rs, v.y)),
        __fmaf_rn(rc, v.y,  __fmul_rn(rs, v.x)));
    uint32_t gb = 0u, rb = 0u;
    std::memcpy(&gb, &out_g, sizeof(gb));
    std::memcpy(&rb, &out_r, sizeof(rb));
    if (gb != rb) {
        atomicAdd(reinterpret_cast<unsigned long long*>(err_cnt), 1ULL);
    }
}

int main() {
    uint64_t* d_err = nullptr;
    uint32_t *d_bx = nullptr, *d_bgs = nullptr, *d_brs = nullptr, *d_bgc = nullptr, *d_brc = nullptr;
    CU_CHECK(cudaMalloc(&d_err, sizeof(uint64_t)));
    CU_CHECK(cudaMalloc(&d_bx,  sizeof(uint32_t)));
    CU_CHECK(cudaMalloc(&d_bgs, sizeof(uint32_t)));
    CU_CHECK(cudaMalloc(&d_brs, sizeof(uint32_t)));
    CU_CHECK(cudaMalloc(&d_bgc, sizeof(uint32_t)));
    CU_CHECK(cudaMalloc(&d_brc, sizeof(uint32_t)));
    CU_CHECK(cudaMemset(d_err, 0, sizeof(uint64_t)));

    test_sincosf_all_u32_kernel<<<4096, 256>>>(d_err, d_bx, d_bgs, d_brs, d_bgc, d_brc);
    CU_CHECK(cudaGetLastError());
    CU_CHECK(cudaDeviceSynchronize());

    uint64_t h_err = 0;
    CU_CHECK(cudaMemcpy(&h_err, d_err, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (h_err != 0ULL) {
        uint32_t bx = 0, bgs = 0, brs = 0, bgc = 0, brc = 0;
        CU_CHECK(cudaMemcpy(&bx,  d_bx,  sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(&bgs, d_bgs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(&brs, d_brs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(&bgc, d_bgc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CU_CHECK(cudaMemcpy(&brc, d_brc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        std::fprintf(stderr,
                     "FAIL: sincosf_exact_nostack mismatched %llu / 4294967296 inputs! "
                     "first x=0x%08X got=(0x%08X,0x%08X) ref=(0x%08X,0x%08X)\n",
                     static_cast<unsigned long long>(h_err), bx, bgs, bgc, brs, brc);
        return 1;
    }

    // Independent unfused BF16 RoPE test (positions across 0..200000)
    float h_freqs[32];
    for (int i = 0; i < 32; ++i) {
        h_freqs[i] = std::pow(10000.0f, -static_cast<float>(2 * i) / 64.0f);
    }
    float* d_freqs = nullptr;
    CU_CHECK(cudaMalloc(&d_freqs, sizeof(h_freqs)));
    CU_CHECK(cudaMemcpy(d_freqs, h_freqs, sizeof(h_freqs), cudaMemcpyHostToDevice));
    CU_CHECK(cudaMemset(d_err, 0, sizeof(uint64_t)));

    constexpr int kNumPos = 65536;
    test_rope_bf16_parity_kernel<<<(kNumPos * 32 + 255) / 256, 256>>>(d_freqs, kNumPos, d_err);
    CU_CHECK(cudaGetLastError());
    CU_CHECK(cudaDeviceSynchronize());
    CU_CHECK(cudaMemcpy(&h_err, d_err, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    if (h_err != 0ULL) {
        std::fprintf(stderr, "FAIL: RoPE BF16 parity mismatched %llu pairs\n",
                     static_cast<unsigned long long>(h_err));
        return 1;
    }

    cudaFree(d_freqs);
    cudaFree(d_err); cudaFree(d_bx); cudaFree(d_bgs); cudaFree(d_brs); cudaFree(d_bgc); cudaFree(d_brc);
    std::printf("PASS: test_sincosf_nostack_gpu (0 / 4294967296 bit mismatches + %d RoPE BF16 pairs exact)\n",
                kNumPos * 32);
    return 0;
}
