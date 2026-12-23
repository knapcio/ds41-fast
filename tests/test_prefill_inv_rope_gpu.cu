// ============================================================================
// tests/test_prefill_inv_rope_gpu.cu — inverse tail-64 RoPE of the FlashAttention epilogues (GB10)
//
//   make test-prefill-inv-rope-gpu
//
//   1. Angle error of the epilogues' sincos for every position below 1,048,576, all 32 pairs and both
//      frequency sets, against FP64 sincos of the same FP32 angle: below 1e-6 rad. The angle itself stays
//      the FP32 product `pos * freq`, as in the forward RoPE and in the official code.
//   2. Every FlashAttention kernel with a fused epilogue, at 32K, 128K, 256K and 1M positions:
//        - FP8 values and scales are identical in all kernels, with and without CSA2 keys;
//        - against an FP64 rotation of the kernel's own unrotated output, the BF16 output differs only
//          where FP32 arithmetic rounds the other way, and far less often than with __sincosf.
//   3. Time of each kernel with and without the rotation. In the default kernel (cqsp64 HalfRegQ with CSA2 keys)
//      the whole rotation must cost less than 0.5%.
//
// Exit code 0 = pass, 1 = a check failed, 3 = exact, but above the time limit.
// ============================================================================

#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_pingpong.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
#include "src/runtime/03_device_mem_mma.cuh"
#include "src/runtime/11_csa2_flash_attn.cuh"
#undef DS41_TP4_RUNTIME_TU
} // namespace
} // namespace ds41::runtime

#define CU(call) do {                                                                          \
    const cudaError_t e_ = (call);                                                             \
    if (e_ != cudaSuccess) {                                                                   \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
        std::exit(1);                                                                          \
    }                                                                                          \
} while (0)

namespace {

using ull = unsigned long long;
constexpr int kHeads = 64, kDim = ds41::kHeadDim, kTopK = ds41::kIndexTopK, kPages = 512, kLayers = 1;
constexpr float kScale = 0.04419417382f; // 1 / sqrt(512)

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("  FAIL: %s\n", what); g_fail = 1; }
}

__device__ uint32_t mix32(uint64_t i, uint32_t seed) {
    uint32_t x = static_cast<uint32_t>(i) * 2654435761u ^ (static_cast<uint32_t>(i >> 32) + seed) * 1013904223u;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    return x;
}

__global__ void fill_bf16_kernel(__nv_bfloat16* p, size_t n, uint32_t seed, float amp) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        p[i] = __float2bfloat16((static_cast<float>(mix32(i, seed) & 0xFFFFu) / 32768.0f - 1.0f) * amp);
}
// `width` value bytes and `scales` scale bytes per row; values never hold the E4M3 NaN.
__global__ void fill_rows_kernel(uint8_t* p, size_t rows, int width, int scales, uint8_t sc_lo, uint8_t sc_n, uint32_t seed) {
    const size_t n = rows * (width + scales), stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t r = mix32(i, seed);
        const int c = static_cast<int>(i % (width + scales));
        uint8_t v = static_cast<uint8_t>(r >> 8);
        if ((v & 0x7Fu) == 0x7Fu) v ^= 1u;
        p[i] = (c < width) ? v : static_cast<uint8_t>(sc_lo + (r >> 8) % sc_n);
    }
}
__global__ void fill_topk_kernel(int32_t* p, size_t n, uint32_t seed) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
        p[i] = static_cast<int32_t>(mix32(i, seed) % (kPages * 64u));
}

// ---------------------------------------------------------------------------
// 1. Angle error
// ---------------------------------------------------------------------------
// max[0]: sincosf_exact_nostack against FP64 sincos of the FP32 angle. max[1]: __sincosf, same reference.
// max[2]: distance of the FP32 angle from the FP64 product, which forward and inverse RoPE share.
__global__ void angle_error_kernel(const float* freqs, int first, int count, double* max_out) {
    double e0 = 0.0, e1 = 0.0, e2 = 0.0;
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < count; i += stride) {
        const int pos = first + i;
        for (int p = 0; p < 32; ++p) {
            const float x = static_cast<float>(pos) * freqs[p];
            double s, c;
            sincos(static_cast<double>(x), &s, &c);
            auto err = [&](float sn, float cs) {
                return fabs(atan2(static_cast<double>(sn) * c - static_cast<double>(cs) * s,
                                  static_cast<double>(cs) * c + static_cast<double>(sn) * s));
            };
            float sn, cs;
            ds41::prim::sincosf_exact_nostack(x, &sn, &cs);
            e0 = fmax(e0, err(sn, cs));
            __sincosf(x, &sn, &cs);
            e1 = fmax(e1, err(sn, cs));
            e2 = fmax(e2, fabs(static_cast<double>(x) - static_cast<double>(pos) * static_cast<double>(freqs[p])));
        }
    }
    // Non-negative doubles order like their bit patterns.
    atomicMax(reinterpret_cast<ull*>(max_out + 0), static_cast<ull>(__double_as_longlong(e0)));
    atomicMax(reinterpret_cast<ull*>(max_out + 1), static_cast<ull>(__double_as_longlong(e1)));
    atomicMax(reinterpret_cast<ull*>(max_out + 2), static_cast<ull>(__double_as_longlong(e2)));
}

// ---------------------------------------------------------------------------
// 2. FP64 reference of the rotation, from the output of the same kernel without inverse RoPE
// ---------------------------------------------------------------------------
__device__ __nv_bfloat16 bf16_from_double(double v) {
    float f = __double2float_rz(v);
    if (static_cast<double>(f) != v) f = __uint_as_float(__float_as_uint(f) | 1u); // round to odd, then once to BF16
    return __float2bfloat16_rn(f);
}

struct Diffs { ull bf16, bf16_fast, fp8, scale; };

// One block per head row, 128 threads: 16 blocks of 32 columns, only the last two are rotated.
__global__ void reference_diffs_kernel(
    const __nv_bfloat16* plain, const __nv_bfloat16* rotated, const uint8_t* fp8, const uint8_t* sc,
    const int32_t* positions, const float* freqs, int rows, Diffs* out
) {
    __shared__ __nv_bfloat16 ref[512];
    const int row = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    if (row >= rows) return;
    const float pos = static_cast<float>(positions[row / kHeads]);
    const __nv_bfloat16* u = plain + static_cast<size_t>(row) * kDim;
    ull d_bf = 0, d_fast = 0, d_fp8 = 0, d_sc = 0;
    for (int d = tid; d < 448; d += 128) ref[d] = u[d];
    if (tid < 32) {
        const int d = 448 + 2 * tid;
        const double x = __bfloat162float(u[d]), y = __bfloat162float(u[d + 1]);
        const float angle = pos * freqs[tid];
        double s, c;
        sincos(static_cast<double>(angle), &s, &c);
        ref[d]     = bf16_from_double(x * c + y * s);
        ref[d + 1] = bf16_from_double(y * c - x * s);
        float fs, fc;
        __sincosf(angle, &fs, &fc);
        const float a = static_cast<float>(x), b = static_cast<float>(y);
        const float ra = __fmaf_rn(fc, a, __fmul_rn(fs, b)), rb = __fmaf_rn(fc, b, -__fmul_rn(fs, a));
        d_fast += __bfloat16_as_ushort(__float2bfloat16_rn(ra)) != __bfloat16_as_ushort(ref[d]);
        d_fast += __bfloat16_as_ushort(__float2bfloat16_rn(rb)) != __bfloat16_as_ushort(ref[d + 1]);
    }
    __syncthreads();
    for (int d = tid; d < 512; d += 128)
        d_bf += __bfloat16_as_ushort(rotated[static_cast<size_t>(row) * kDim + d]) != __bfloat16_as_ushort(ref[d]);
    if (tid < 16) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(__bfloat162float(ref[tid * 32 + i])));
        const uint8_t s = ds41::prim::ue8m0_from_amax_fp8_stock(amax);
        const float inv = ds41::prim::ue8m0_to_inv_float(s);
        d_sc += s != sc[static_cast<size_t>(row) * 16 + tid];
        for (int i = 0; i < 32; ++i) {
            const float v = __bfloat162float(ref[tid * 32 + i]) * inv;
            d_fp8 += ds41::prim::float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v))) !=
                     fp8[static_cast<size_t>(row) * kDim + tid * 32 + i];
        }
    }
    if (d_bf)   atomicAdd(&out->bf16, d_bf);
    if (d_fast) atomicAdd(&out->bf16_fast, d_fast);
    if (d_fp8)  atomicAdd(&out->fp8, d_fp8);
    if (d_sc)   atomicAdd(&out->scale, d_sc);
}

__global__ void count_u8_diffs_kernel(const uint8_t* a, const uint8_t* b, size_t n, ull* out) {
    ull c = 0;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) c += a[i] != b[i];
    if (c) atomicAdd(out, c);
}

// ---------------------------------------------------------------------------
// Kernels under test
// ---------------------------------------------------------------------------
enum Kernel { kOpt, kP15k, kCqspV2, kCqsp64, kCqsp64Half, kSplitK16, kSplitK8, kSplitK4, kNumKernels };
const char* const kNames[kNumKernels] = {
    "prefill_attn_opt", "prefill_p15k", "runtime cqsp_v2", "cqsp64 V0", "cqsp64 HalfRegQ",
    "longctx split-K, 16 heads", "longctx split-K, 8 heads", "longctx split-K, 4 heads"};

template <typename T> T* dev(size_t n) {
    void* p = nullptr;
    CU(cudaMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}

struct Bench {
    int cap;
    cudaStream_t s = nullptr;
    __nv_bfloat16 *q, *kv_bf16, *ring, *plain, *rotated;
    uint8_t *kv_fp8, *pool, *fp8, *sc, *fp8_ref, *sc_ref;
    int32_t *pages, *topk, *topk_n, *slots, *pos;
    float *sink, *freqs;
    ull* counter;
    Diffs* diffs;

    explicit Bench(int max_rows) : cap(max_rows) {
        const size_t out = static_cast<size_t>(cap) * kHeads * kDim, kv_rows = cap, pool_rows = kPages * 64u;
        CU(cudaStreamCreate(&s));
        q = dev<__nv_bfloat16>(out); kv_bf16 = dev<__nv_bfloat16>(kv_rows * kDim);
        ring = dev<__nv_bfloat16>(static_cast<size_t>(kLayers) * 128 * kDim);
        plain = dev<__nv_bfloat16>(out); rotated = dev<__nv_bfloat16>(out);
        kv_fp8 = dev<uint8_t>(kv_rows * 528); pool = dev<uint8_t>(pool_rows * ds41::kKvEntryBytes);
        fp8 = dev<uint8_t>(out); fp8_ref = dev<uint8_t>(out);
        sc = dev<uint8_t>(out / 32); sc_ref = dev<uint8_t>(out / 32);
        pages = dev<int32_t>(ds41::kNumKvSources * kPages); topk = dev<int32_t>(static_cast<size_t>(cap) * kTopK);
        topk_n = dev<int32_t>(cap); slots = dev<int32_t>(cap); pos = dev<int32_t>(cap);
        sink = dev<float>(kHeads); freqs = dev<float>(64);
        counter = dev<ull>(1); diffs = dev<Diffs>(1);

        fill_bf16_kernel<<<4096, 256, 0, s>>>(q, out, 11u, 2.0f);
        fill_bf16_kernel<<<256, 256, 0, s>>>(ring, static_cast<size_t>(kLayers) * 128 * kDim, 33u, 0.8f);
        fill_rows_kernel<<<4096, 256, 0, s>>>(kv_fp8, kv_rows, 512, 16, 118u, 4u, 22u);
        fill_rows_kernel<<<4096, 256, 0, s>>>(pool, pool_rows, 256, 32, 0x20u, 16u, 44u);
        fill_topk_kernel<<<4096, 256, 0, s>>>(topk, static_cast<size_t>(cap) * kTopK, 55u);
        ds41::prefill_cqsp64::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(cap + 7) / 8, 256, 0, s>>>(kv_fp8, kv_bf16, cap);
        std::vector<int32_t> h(static_cast<size_t>(ds41::kNumKvSources) * kPages);
        for (size_t i = 0; i < h.size(); ++i) h[i] = static_cast<int32_t>(i % kPages);
        CU(cudaMemcpy(pages, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemset(slots, 0, static_cast<size_t>(cap) * 4));
        float hs[kHeads], hf[64];
        for (int i = 0; i < kHeads; ++i) hs[i] = 0.02f * static_cast<float>(i) - 0.5f;
        host_freqs(hf);
        CU(cudaMemcpy(sink, hs, sizeof(hs), cudaMemcpyHostToDevice));
        CU(cudaMemcpy(freqs, hf, sizeof(hf), cudaMemcpyHostToDevice));
        CU(cudaFuncSetAttribute(ds41::runtime::rt_csa2_swa_flash_attn_cqsp_v2_kernel<16>,
                                cudaFuncAttributeMaxDynamicSharedMemorySize, 50176));
        ds41::longctx::init_longctx_kernel_attributes();
        CU(cudaStreamSynchronize(s));
    }

    // Set 0: theta 10000 (layers 0 and 1). Set 1: YaRN, theta 160000, factor 16 (all other layers).
    static void host_freqs(float* f) {
        for (int i = 0; i < 32; ++i) {
            f[i] = static_cast<float>(1.0 / std::pow(10000.0, i / 32.0));
            const double f1 = 1.0 / std::pow(160000.0, i / 32.0), lb = 2.0 * std::log(160000.0);
            auto corr = [&](double rot) { return 64.0 * std::log(65536.0 / (rot * 2.0 * M_PI)) / lb; };
            const double low = std::max(std::floor(corr(32.0)), 0.0), high = std::min(std::ceil(corr(1.0)), 63.0);
            const double ramp = std::min(1.0, std::max(0.0, (i - low) / std::max(high - low, 1e-3)));
            f[32 + i] = static_cast<float>(f1 / 16.0 * ramp + f1 * (1.0 - ramp));
        }
    }

    void set_rows(int rows, int first_pos) {
        std::vector<int32_t> p(rows), n(rows, kTopK);
        for (int m = 0; m < rows; ++m) p[m] = first_pos + m;
        CU(cudaMemcpy(pos, p.data(), p.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(topk_n, n.data(), n.size() * 4, cudaMemcpyHostToDevice));
    }

    // Production epilogue (FP8) into fp8/sc. With `bf16` also the BF16 output, which selects other
    // instantiations of the cqsp64 kernels.
    void run(Kernel k, int rows, int first_pos, bool csa2, bool rope, __nv_bfloat16* bf16) {
        const int ratio = csa2 ? 1 : 0, src = csa2 ? 0 : -1;
        const float* f = rope ? freqs + (csa2 ? 32 : 0) : nullptr;
        const uint8_t* kv4 = csa2 ? pool : nullptr;
        const uint32_t f32 = ds41::pack::DTYPE_F32;
        switch (k) {
        case kOpt:
            CU(ds41::prefill_attn_opt::launch_prefill_csa2_flash_attn_opt(
                q, kv_bf16, ring, nullptr, kv4, pages, topk, topk_n, slots, pos, sink, f32, f, bf16, fp8, sc,
                kScale, rows, kHeads, 0, 0, kLayers, src, ratio, kPages, s, first_pos));
            break;
        case kP15k:
            CU(ds41::prefill_p15k::launch_p15k_csa2_flash_attn_opt(
                q, kv_bf16, ring, nullptr, kv4, pages, topk, topk_n, slots, pos, sink, f32, f, bf16, fp8, sc,
                kScale, rows, kHeads, 0, 0, kLayers, src, ratio, kPages, s, first_pos));
            break;
        case kCqspV2:
            ds41::runtime::rt_csa2_swa_flash_attn_cqsp_v2_kernel<16><<<dim3(kHeads / 16, rows), 128, 50176, s>>>(
                q, kv_bf16, ring, nullptr, kv4, pages, topk, topk_n, slots, pos, sink, f32, f, bf16, fp8, sc,
                kScale, rows, kHeads, 0, 0, kLayers, src, ratio, kPages, first_pos);
            CU(cudaGetLastError());
            break;
        case kCqsp64: case kCqsp64Half:
            CU(ds41::prefill_cqsp64::launch_prefill_csa2_flash_attn_cqsp64(
                q, kv_fp8, nullptr, ring, nullptr, kv4, pages, topk, topk_n, slots, pos, sink, f32, f, bf16, fp8, sc,
                kScale, rows, 0, kLayers, src, ratio, kPages, s, 0, first_pos, csa2 ? topk : nullptr,
                k == kCqsp64 ? 0 : 2));
            break;
        default:
            ds41::longctx::launch_flash_decode_cqsp_splitk<false>(
                q, kv_bf16, ring, nullptr, kv4, nullptr, pages, topk, topk_n, nullptr, slots, pos, sink, f32, f,
                bf16, fp8, sc, nullptr, nullptr, kScale, rows, kHeads, 0, 0, kLayers, src, ratio, kPages,
                first_pos + rows - 1, /*num_splits_override=*/1, s, first_pos, nullptr,
                k == kSplitK16 ? 16 : k == kSplitK8 ? 8 : 4);
            CU(cudaGetLastError());
        }
    }

    ull count(const uint8_t* a, const uint8_t* b, size_t n) {
        CU(cudaMemsetAsync(counter, 0, sizeof(ull), s));
        count_u8_diffs_kernel<<<2048, 256, 0, s>>>(a, b, n, counter);
        ull h = 0;
        CU(cudaMemcpyAsync(&h, counter, sizeof(h), cudaMemcpyDeviceToHost, s));
        CU(cudaStreamSynchronize(s));
        return h;
    }

    double time_ms(Kernel k, int rows, int first_pos, bool csa2, bool rope) {
        cudaEvent_t a, b;
        CU(cudaEventCreate(&a)); CU(cudaEventCreate(&b));
        CU(cudaEventRecord(a, s));
        run(k, rows, first_pos, csa2, rope, nullptr);
        CU(cudaEventRecord(b, s));
        CU(cudaEventSynchronize(b));
        float ms = 0.0f;
        CU(cudaEventElapsedTime(&ms, a, b));
        CU(cudaEventDestroy(a)); CU(cudaEventDestroy(b));
        return ms;
    }
};

void test_angles(Bench& b) {
    std::printf("1. angle error over positions [0, end), 32 pairs x 2 frequency sets (rad)\n");
    std::printf("   %9s  %12s  %12s  %22s\n", "end", "epilogues", "__sincosf", "FP32 - FP64 product");
    double* d = dev<double>(3);
    for (int end : {550, 32768, 131072, 262144, 1048576}) {
        double e[3] = {0.0, 0.0, 0.0};
        for (int set = 0; set < 2; ++set) {
            CU(cudaMemset(d, 0, 3 * sizeof(double)));
            angle_error_kernel<<<1024, 256, 0, b.s>>>(b.freqs + 32 * set, 0, end, d);
            double h[3];
            CU(cudaMemcpyAsync(h, d, sizeof(h), cudaMemcpyDeviceToHost, b.s));
            CU(cudaStreamSynchronize(b.s));
            for (int i = 0; i < 3; ++i) e[i] = std::max(e[i], h[i]);
        }
        std::printf("   %9d  %12.3e  %12.3e  %22.3e\n", end, e[0], e[1], e[2]);
        check(e[0] < 1e-6, "the angle error of the epilogues must stay below 1e-6 rad");
        if (end >= 32768) check(e[1] > 1e-3, "control: __sincosf must show its error");
    }
    CU(cudaFree(d));
}

void test_outputs(Bench& b) {
    constexpr int rows = 512;
    const size_t vals = static_cast<size_t>(rows) * kHeads * kDim, rot = static_cast<size_t>(rows) * kHeads * 64;
    std::printf("\n2. outputs of %d rows x %d heads; reference = FP64 rotation of the unrotated output\n", rows, kHeads);
    for (bool csa2 : {false, true}) for (int first : {32768, 131072, 262144, 1048576 - rows}) {
        b.set_rows(rows, first);
        std::printf("   %s, positions %d..%d (%zu rotated values)\n", csa2 ? "SWA + CSA2" : "SWA only", first, first + rows - 1, rot);
        for (int ki = 0; ki < kNumKernels; ++ki) {
            const Kernel k = static_cast<Kernel>(ki);
            b.run(k, rows, first, csa2, false, b.plain);
            b.run(k, rows, first, csa2, true, b.rotated);
            CU(cudaMemsetAsync(b.diffs, 0, sizeof(Diffs), b.s));
            // The FP8 output that serving uses comes from the launch without a BF16 output.
            CU(cudaMemsetAsync(b.fp8, 0, vals, b.s));
            b.run(k, rows, first, csa2, true, nullptr);
            reference_diffs_kernel<<<rows * kHeads, 128, 0, b.s>>>(
                b.plain, b.rotated, b.fp8, b.sc, b.pos, b.freqs + (csa2 ? 32 : 0), rows * kHeads, b.diffs);
            Diffs d{};
            CU(cudaMemcpyAsync(&d, b.diffs, sizeof(d), cudaMemcpyDeviceToHost, b.s));
            CU(cudaStreamSynchronize(b.s));
            if (k == kOpt) {
                CU(cudaMemcpy(b.fp8_ref, b.fp8, vals, cudaMemcpyDeviceToDevice));
                CU(cudaMemcpy(b.sc_ref, b.sc, vals / 32, cudaMemcpyDeviceToDevice));
            }
            const ull cross = b.count(b.fp8, b.fp8_ref, vals) + b.count(b.sc, b.sc_ref, vals / 32);
            std::printf("     %-26s vs FP64: bf16 %6llu (__sincosf %8llu)  fp8 %5llu  scale %3llu | vs %s: %llu\n",
                        kNames[k], d.bf16, d.bf16_fast, d.fp8, d.scale, kNames[kOpt], cross);
            check(d.bf16_fast > 0 && d.bf16 * 100 < d.bf16_fast, "BF16 differences must be under 1% of those of __sincosf");
            check(d.bf16 * 2000 < rot, "BF16 differences must be rounding cases only");
            check(d.fp8 <= d.bf16 + 32 * d.scale, "FP8 differences must come from BF16 differences");
            check(cross == 0, "all kernels must give the same bytes");
        }
    }
}

// Returns false if the whole rotation, table included, takes 0.5% or more of the kernel that default prefill runs
// with CSA2 keys. That bounds the cost of any change to the rotation, whatever it was before.
bool bench(Bench& b) {
    constexpr int kRuns = 41;
    bool fast = true;
    std::printf("\n3. ms per launch, median of %d alternating runs, with the rotation and without\n", kRuns);
    for (bool csa2 : {false, true}) for (int rows : {4096, 8192}) {
        const int first = 114688;
        b.set_rows(rows, first);
        for (Kernel k : {kP15k, kCqsp64, kCqsp64Half}) {
            std::vector<double> on, off;
            for (int i = -2; i < kRuns; ++i) {
                double ms[2]{};
                for (int j : {i & 1, (i & 1) ^ 1}) ms[j] = b.time_ms(k, rows, first, csa2, j == 0);
                if (i >= 0) { on.push_back(ms[0]); off.push_back(ms[1]); }
            }
            std::nth_element(on.begin(), on.begin() + kRuns / 2, on.end());
            std::nth_element(off.begin(), off.begin() + kRuns / 2, off.end());
            const double pct = 100.0 * (on[kRuns / 2] / off[kRuns / 2] - 1.0);
            const bool gated = csa2 && k == kCqsp64Half;
            if (gated && pct >= 0.5) fast = false;
            std::printf("   %-10s %5d rows  %-16s %8.3f  %8.3f  (%+.2f%%)%s\n", csa2 ? "SWA + CSA2" : "SWA only", rows,
                        kNames[k], on[kRuns / 2], off[kRuns / 2], pct, gated ? "  gate: below +0.5%" : "");
        }
    }
    return fast;
}

} // namespace

int main() {
    Bench b(8192);
    test_angles(b);
    test_outputs(b);
    const bool fast = bench(b);
    std::printf("\n%s: test_prefill_inv_rope_gpu\n", g_fail ? "FAIL" : fast ? "PASS" : "EXACT, BUT TOO SLOW");
    return g_fail ? 1 : fast ? 0 : 3;
}
