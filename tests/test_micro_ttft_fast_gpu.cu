// tests/test_micro_ttft_fast_gpu.cu: GB10 bit check and timing of the split mHC step for small
// prefill chunks (DS41_FORCE_PREFILL_FAST bit 8). Kernels come from the production sources.
//
//   1. after an AllReduce   rt_mhc_prefill_premix_kernel<true> + split-40 projection + Sinkhorn
//                           == rt_mhc_post_update_next_fused_p13e_kernel + Sinkhorn
//   2. start from h4        rt_mhc_prefill_premix_kernel<false> + the same
//                           == rt_mhc_project_and_pre_mix_fused_hilo_kernel + Sinkhorn
//   3. row by row           every row alone has the bits it has in a batch of 128
//   4. cropped carry        full front, Sinkhorn for the last 128, 255 or 382 rows
// Compared: h4, RMSNorm output, FP8 codes and scales, pre, post and comb, with the projection weight
// as FP32 and pre-split. Rows with zeros, negative zeros and very large or small values are included.
//
// Prints ms per sublayer: the fused step, the part that stays in front of the next sublayer, and the
// projection that can run while the AllReduce waits. Exit code 1: a bit differs.
// Run: make test-prefill-mhc-rows-gpu
#include "ds41_tp4_runtime.hpp"
#include "ds41_fork_slot_reserve.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_glp.hpp"
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_mhc_sharded.hpp"
#include "ds41_pack.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_wormhole_roce.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <vector>
#if defined(__linux__)
#include <dlfcn.h>
#endif

// Only the parts of the runtime that hold these kernels: the whole prelude takes many minutes to compile.
namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
#include "src/runtime/03_device_mem_mma.cuh"
#include "ds41_prefill_opt.cuh"
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_mhc_prefill_premix.cuh"
#include "src/runtime/05_embed_mhc.cuh"
#undef DS41_TP4_RUNTIME_TU
} // namespace
} // namespace ds41::runtime

#define MT_CHECK(expr)                                                                     \
    do {                                                                                   \
        cudaError_t err__ = (expr);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, #expr, \
                         cudaGetErrorString(err__));                                       \
            std::exit(2);                                                                  \
        }                                                                                  \
    } while (0)

// Named, not anonymous: kernels in two visible anonymous namespaces make the nvcc stubs ambiguous.
namespace micro_ttft_test {

using namespace ds41::runtime;

constexpr int kH = ds41::kHiddenSize;
constexpr int kRows = 500;
constexpr int kWindow = 128;
int first_crop(int rows) { return rows - (rows > 382 ? 382 : rows > 255 ? 255 : 128); }

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1ull) {}
    uint32_t u32() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return static_cast<uint32_t>(s >> 11); }
    float uni() { return static_cast<float>(u32() & 0xFFFFFFu) / 16777216.0f; }
    float gauss() { float a = 0.f; for (int i = 0; i < 4; ++i) a += 2.0f * uni() - 1.0f; return a; }
};

uint16_t f2bf(float f) { return ds41::glp::f32_to_bf16_rn_cpu(f); }

template <class T>
T* dalloc(size_t n) { T* p = nullptr; MT_CHECK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <class T>
T* upload(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    MT_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
__nv_bfloat16* upload_bf(const std::vector<uint16_t>& v) { return reinterpret_cast<__nv_bfloat16*>(upload(v)); }

struct Inputs {
    __nv_bfloat16 *h4, *hilo, *norm;
    float *sub, *post, *comb, *pm, *fn, *scale, *base;
};

// Values of row m: ordinary activations with outliers, and a few rows at the edges of the number range.
float row_value(Rng& r, int m, float scale) {
    const float g = r.gauss() * scale;
    switch (m % 16) {
        case 5:  return (r.u32() & 1u) ? 0.0f : -0.0f;
        case 6:  return g * 1.0e-22f;                                  // squares below the FP32 range
        case 7:  return g * ((r.u32() % 97 == 0) ? 1.0e20f : 1.0f);    // squares above it
        case 8:  return g * ((r.u32() % 13 == 0) ? 1.0e-25f : 1.0f);
        default: return g * ((r.u32() % 211 == 0) ? 64.0f : 1.0f);
    }
}

Inputs make_inputs(uint64_t seed) {
    Rng r(seed);
    Inputs in{};
    std::vector<uint16_t> h4(static_cast<size_t>(kRows) * 4 * kH), nw(kH);
    std::vector<float> sub(static_cast<size_t>(kRows) * kH), post(kRows * 4), comb(kRows * 16), pm(kRows * 4);
    std::vector<float> fn(static_cast<size_t>(24) * 4 * kH), sc(3), base(24);
    for (int m = 0; m < kRows; ++m) {
        for (int k = 0; k < 4 * kH; ++k) h4[static_cast<size_t>(m) * 4 * kH + k] = f2bf(row_value(r, m, 1.0f));
        for (int k = 0; k < kH; ++k) sub[static_cast<size_t>(m) * kH + k] = row_value(r, m, 0.5f);
    }
    for (auto& v : post) v = 2.0f * r.uni();
    for (auto& v : comb) v = 0.5f * r.uni();
    for (auto& v : pm) v = 0.5f * r.uni();
    for (auto& v : fn) v = r.gauss() * 0.02f;
    for (auto& v : sc) v = 0.5f + 0.25f * r.uni();
    for (auto& v : base) v = r.gauss() * 0.2f;
    for (auto& v : nw) v = f2bf(0.5f + r.uni());
    in.h4 = upload_bf(h4); in.norm = upload_bf(nw); in.sub = upload(sub); in.post = upload(post); in.comb = upload(comb);
    in.pm = upload(pm); in.fn = upload(fn); in.scale = upload(sc); in.base = upload(base);
    in.hilo = dalloc<__nv_bfloat16>(static_cast<size_t>(24) * 4 * kH * 3);
    rt_split_pack_hc_fn_f32_kernel<<<dim3(kH / 64, 4), 192>>>(in.fn, in.hilo, kH);
    MT_CHECK(cudaDeviceSynchronize());
    return in;
}

struct Outputs {
    __nv_bfloat16 *h4, *x;
    uint8_t *q, *s;
    float *pre, *post, *comb, *mixes, *split, *rsqrt;
    Outputs() {
        const size_t n = kRows;
        h4 = dalloc<__nv_bfloat16>(n * 4 * kH); x = dalloc<__nv_bfloat16>(n * kH);
        q = dalloc<uint8_t>(n * kH); s = dalloc<uint8_t>(n * kH / 32);
        pre = dalloc<float>(n * 4); post = dalloc<float>(n * 4); comb = dalloc<float>(n * 16);
        mixes = dalloc<float>(n * 24); split = dalloc<float>(kWindow * 24 * 40); rsqrt = dalloc<float>(n);
    }
    struct Field { const char* name; const void* p; size_t row_bytes; bool coeff = false; };
    std::vector<Field> fields(bool h4_written, bool x_written) const {
        std::vector<Field> f = {{"fp8", q, kH}, {"scale", s, kH / 32}, {"pre", pre, 16, true},
                                {"post", post, 16, true}, {"comb", comb, 64, true}};
        if (h4_written) f.push_back({"h4", h4, 8u * kH});
        if (x_written) f.push_back({"x_norm", x, 2u * kH});
        return f;
    }
    void clear(int pattern) {
        for (const Field& f : fields(true, true)) MT_CHECK(cudaMemset(const_cast<void*>(f.p), pattern, f.row_bytes * kRows));
    }
};

// Rows [from, from + M) of the inputs, always written to rows [0, M).
template <bool Post, bool Otf>
void run_fused(const Inputs& in, Outputs& o, int from, int M, int write_x, int drop = 0, cudaStream_t st = nullptr) {
    const size_t f = static_cast<size_t>(from);
    const void* w = Otf ? static_cast<const void*>(in.fn) : static_cast<const void*>(in.hilo);
    if constexpr (Post) {
        rt_mhc_post_update_next_fused_p13e_kernel<false, Otf><<<ds41_mhc_p13e_grid(M, 48, write_x), 128, 0, st>>>(
            in.h4 + f * 4 * kH, in.sub + f * kH, in.post + f * 4, in.comb + f * 16, in.pm + f * 4, w, in.norm,
            o.h4, o.mixes, o.x, o.q, o.s, M, kH, ds41::kRmsNormEps, write_x);
    } else {
        rt_mhc_project_and_pre_mix_fused_hilo_kernel<Otf><<<(M + 15) / 16, 128, 0, st>>>(
            in.h4 + f * 4 * kH, in.pm + f * 4, w, in.norm, o.mixes, o.x, o.q, o.s, M, kH, ds41::kRmsNormEps, write_x);
    }
    rt_mhc_split_sinkhorn_kernel<<<M - drop, 16, 0, st>>>(o.mixes + drop * 24, in.scale, ds41::pack::DTYPE_F32,
        in.base, ds41::pack::DTYPE_F32, o.pre, o.post, o.comb, M - drop);
}

template <bool Post>
void run_premix(const Inputs& in, Outputs& o, int from, int M, int write_x, cudaStream_t st = nullptr) {
    const size_t f = static_cast<size_t>(from);
    rt_mhc_prefill_premix_kernel<Post><<<M, 256, 0, st>>>(
        in.h4 + f * 4 * kH, Post ? in.sub + f * kH : nullptr, Post ? in.post + f * 4 : nullptr,
        Post ? in.comb + f * 16 : nullptr, in.pm + f * 4, in.norm, Post ? o.h4 : nullptr, o.rsqrt, o.x, o.q, o.s, M,
        ds41::kRmsNormEps, write_x);
}

// The launches of launch_prefill_mhc_proj in 27_layer_forward.cuh.
template <bool Post, bool Otf>
void run_projection(const Inputs& in, Outputs& o, int from, int rows, int drop = 0, cudaStream_t st = nullptr) {
    const void* w = Otf ? static_cast<const void*>(in.fn) : static_cast<const void*>(in.hilo);
    const auto* src = Post ? o.h4 : in.h4 + static_cast<size_t>(from) * 4 * kH;
    launch_prefill_mhc_windows(src + drop * 4 * kH, o.rsqrt + drop, rows - drop, st,
        in.scale, ds41::pack::DTYPE_F32, in.base, ds41::pack::DTYPE_F32, o.pre, o.post, o.comb, o.split,
        [&](const __nv_bfloat16* h4, int M) {
            const dim3 g(3, 1, 40);
            if (M <= 16)      rt_mhc_project_hilo_tc_split40_kernel<1, Otf><<<g, 128, 0, st>>>(h4, w, o.split, M, kH);
            else if (M <= 32) rt_mhc_project_hilo_tc_split40_kernel<2, Otf><<<g, 128, 0, st>>>(h4, w, o.split, M, kH);
            else if (M <= 64) rt_mhc_project_hilo_tc_split40_kernel<4, Otf><<<g, 128, 0, st>>>(h4, w, o.split, M, kH);
            else if (M <= 96) rt_mhc_project_hilo_tc_split40_kernel<6, Otf><<<g, 192, 0, st>>>(h4, w, o.split, M, kH);
            else              rt_mhc_project_hilo_tc_split40_kernel<8, Otf><<<g, 256, 0, st>>>(h4, w, o.split, M, kH);
            return 40;
        });
}

int g_failures = 0;

// Rows [0, M) of `got` against rows [ref_from, ref_from + M) of `ref`.
void compare(const char* what, const Outputs& ref, int ref_from, const Outputs& got, int M, bool h4, bool x, int drop = 0) {
    MT_CHECK(cudaGetLastError());
    MT_CHECK(cudaDeviceSynchronize());
    const auto fr = ref.fields(h4, x), fg = got.fields(h4, x);
    std::vector<uint8_t> a, b;
    for (size_t i = 0; i < fr.size(); ++i) {
        const size_t bytes = fr[i].row_bytes * static_cast<size_t>(fr[i].coeff ? M - drop : M);
        a.resize(bytes); b.resize(bytes);
        MT_CHECK(cudaMemcpy(a.data(), static_cast<const uint8_t*>(fr[i].p) + fr[i].row_bytes * ref_from, bytes, cudaMemcpyDeviceToHost));
        MT_CHECK(cudaMemcpy(b.data(), fg[i].p, bytes, cudaMemcpyDeviceToHost));
        size_t bad = 0, first = 0;
        for (size_t k = 0; k < bytes; ++k) {
            if (a[k] == b[k]) continue;
            if (bad++ == 0) first = k;
        }
        if (bad == 0) continue;
        ++g_failures;
        std::printf("  FAIL %s, M=%d: %zu bytes of %s differ, first in row %zu at byte %zu\n", what, M, bad, fr[i].name,
                    first / fr[i].row_bytes, first % fr[i].row_bytes);
    }
}

template <bool Post, bool Otf>
void check_batches(const Inputs& in, Outputs& a, Outputs& b, const char* what) {
    int n = 0;
    for (int M : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 48, 62, 63, 64, 65, 95, 96, 97, 127, 128,
                  129, 144, 145, 150, 160, 161, 192, 193, 200, 224, 225, 255, 256, 257, 300, 382, 383, 384, 385,
                  449, 450, 451, 499, 500}) {
        for (int write_x : {0, 1}) {
            a.clear(0x5A); b.clear(0xA5); // an output that is not written never matches
            const int from = (M * 7) % (kRows - M + 1);
            run_fused<Post, Otf>(in, a, from, M, write_x);
            run_premix<Post>(in, b, from, M, write_x);
            run_projection<Post, Otf>(in, b, from, M);
            compare(what, a, 0, b, M, Post, write_x != 0);
            ++n;
            if (Post && M > kWindow) {
                const int drop = first_crop(M);
                a.clear(0x5A); b.clear(0xA5);
                run_fused<Post, Otf>(in, a, from, M, write_x, drop);
                run_premix<Post>(in, b, from, M, write_x);
                run_projection<Post, Otf>(in, b, from, M, drop);
                compare("cropped carry", a, 0, b, M, Post, write_x != 0, drop);
                ++n;
            }
        }
    }
    a.clear(0x5A);
    run_fused<Post, Otf>(in, a, 0, kWindow, 1);
    for (int m = 0; m < kWindow; ++m) {
        b.clear(0xA5);
        run_premix<Post>(in, b, m, 1, 1);
        run_projection<Post, Otf>(in, b, m, 1);
        compare("one row alone", a, m, b, 1, Post, true);
    }
    std::printf("  %-52s %d batches, %d single rows\n", what, n, kWindow);
}

template <class F>
double median_us(F&& f) {
    cudaEvent_t e0, e1;
    MT_CHECK(cudaEventCreate(&e0)); MT_CHECK(cudaEventCreate(&e1));
    constexpr int kInner = 8;
    std::vector<double> t;
    for (int i = 0; i < 12; ++i) {
        MT_CHECK(cudaEventRecord(e0));
        for (int k = 0; k < kInner; ++k) f();
        MT_CHECK(cudaEventRecord(e1));
        MT_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        MT_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        if (i > 0) t.push_back(1000.0 * ms / kInner);
    }
    MT_CHECK(cudaEventDestroy(e0)); MT_CHECK(cudaEventDestroy(e1));
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void timing(const Inputs& in, Outputs& a, Outputs& b) {
    std::printf("\n  Median GPU us per sublayer, FP32 projection weight. 'in front' delays the next sublayer, 'behind' can\n"
                "  run while the AllReduce waits. One forward has about 80 of these steps.\n");
    for (int M : {1, 4, 8, 16, 32, 48, 64, 96, 128, 150, 200, 300, 450, 500}) {
        const double fused = median_us([&] { run_fused<true, true>(in, a, 0, M, 1); });
        const double front = median_us([&] { run_premix<true>(in, b, 0, M, 1); });
        const double behind = median_us([&] { run_projection<true, true>(in, b, 0, M); });
        std::printf("  M=%-3d fused %7.1f | in front %7.1f + behind %7.1f = %7.1f | saved per 80 steps: %.2f ms if hidden, "
                    "%.2f ms if not\n", M, fused, front, behind, front + behind, 0.08 * (fused - front),
                    0.08 * (fused - front - behind));
        if (M > kWindow) {
            const int drop = first_crop(M);
            const int x = M > 382;
            const double old_us = median_us([&] { run_fused<true, true>(in, a, 0, M, x, drop); });
            const double new_us = median_us([&] {
                run_premix<true>(in, b, 0, M, x);
                run_projection<true, true>(in, b, 0, M, drop);
            });
            std::printf("  carry %d -> %d fused %.1f split %.1f saved %.1f us\n", M, M - drop, old_us, new_us, old_us - new_us);
        }
    }
}

} // namespace micro_ttft_test

int main() {
    using namespace micro_ttft_test;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::printf("=== DS41_FORCE_PREFILL_FAST bit 8: split mHC step against the fused prefill kernels ===\n");
    Outputs a, b;
    for (uint64_t seed : {1ull, 2ull}) {
        const Inputs in = make_inputs(seed);
        check_batches<true, true>(in, a, b, "after an AllReduce, FP32 weight");
        check_batches<true, false>(in, a, b, "after an AllReduce, pre-split weight");
        check_batches<false, true>(in, a, b, "start from h4, FP32 weight");
        check_batches<false, false>(in, a, b, "start from h4, pre-split weight");
        if (seed == 2ull) timing(in, a, b);
    }
    if (g_failures) {
        std::printf("\n%d comparisons FAILED\n", g_failures);
        return 1;
    }
    std::printf("\nALL COMPARISONS BIT-IDENTICAL\nPASS\n");
    return 0;
}
