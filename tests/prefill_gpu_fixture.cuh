#pragma once
#include "w2_gpu_fixture.cuh"
#include "ds41_prefill_w2_cdfp16_cuda.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_ced_w2_tiled.cuh"
#include <cuda.h>
#include <type_traits>

namespace {
namespace w = ds41::prefill_w1w3_p24d;
namespace c = ds41::prefill_p16l;
namespace cq = ds41::prefill_cqsp64;

void stack_map(uint8_t (&dst)[128], uint8_t* data) {
    CUtensorMap t{};
    cuuint64_t dims[] = {kH / 2, kE * kI}, stride[] = {kH / 2};
    cuuint32_t box[] = {64, 96}, steps[] = {1, 1};
    CHECK_TRUE(cuTensorMapEncodeTiled(&t, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, data, dims, stride,
        box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "TMA");
    std::memcpy(dst, &t, sizeof(t));
}

enum class W1W3Variant {
    DefaultSized, // M96 vs sized, waves from the environment
    PlainSized,   // M96 vs sized, waves off
    MixedSized,   // Sized queue, waves off vs on
    MixedM96,     // Unsized queue, waves off vs on
    Prime         // Normal vs primed TMA, waves from the environment
};

void w1w3(int m, bool skew, bool ced, bool packed, int split = 0,
          W1W3Variant variant = W1W3Variant::DefaultSized) {
    const bool prime = variant == W1W3Variant::Prime;
    const bool mixed = variant == W1W3Variant::MixedSized || variant == W1W3Variant::MixedM96;
    const bool default_waves = variant == W1W3Variant::DefaultSized || prime;
    if (!split) split = m / 2;
    auto h = build_routing(m, skew, 37);
    DevRouting d;
    d.upload(h);
    Slab w1(kI * kH / 2, 13), w3(kI * kH / 2, 57), s1(kI * kH / 32, -122), s3(kI * kH / 32, -123);
    uint8_t tm1[128], tm3[128];
    stack_map(tm1, w1.data.p);
    stack_map(tm3, w3.data.p);
    const int pairs = m * kTopK, cap = 4096 * 6;
    Buf<uint8_t> x(m * kH), xs(m * kH / 32), out(pairs * kI), sc(pairs * kI / 32);
    Buf<float> rw(pairs);
    Buf<int> count(1), jobs(1), sparse(kE), ns(1);
    Buf<uint32_t> ctr(1);
    Buf<w::P24dWorkItem> items(cap);
    count.put(&kE);
    pattern<<<512, 256>>>(x.p, x.n, 81, 0xbf);
    xs.fill(124);
    std::vector<float> r(pairs);
    for (int i = 0; i < pairs; ++i) r[i] = (1 + i % 53) / 64.0f;
    rw.put(r.data());
    constexpr int stride = 5376; // Pass 24C packed MoE AG row
    Buf<uint8_t> ag(packed ? m * stride : 1);
    if (packed) {
        CHECK_CUDA(cudaMemcpy2D(ag.p, stride, x.p, kH, kH, m, cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpy2D(ag.p + kH, stride, xs.p, kH/32, kH/32, m, cudaMemcpyDeviceToDevice));
    }
    auto run = [&](bool candidate) {
        bool sized = candidate && !prime;
        bool p43a = default_waves && w::env_w1w3_p43a();
        if (mixed) {
            sized = variant == W1W3Variant::MixedSized;
            p43a = candidate;
        }
        if (ced && sized) {
            w::rt_p24d_build_work_96_kernel<<<1, kE>>>(d.d_offs, count.p, 3, cap, false,
                items.p, jobs.p, true, 32, sparse.p, ns.p, ctr.p);
            decode_moe_opt::launch_decode_w1w3_p13c(x.p, xs.p, d.d_rows, rw.p, d.d_offs, d.d_act,
                w1.ptrs.p, s1.ptrs.p, nullptr, w3.ptrs.p, s3.ptrs.p, nullptr,
                out.p, sc.p, m, kH, kI, 48, ns.p, ctr.p, nullptr, -1, sparse.p);
        }
        w::launch_prefill_moe_w1w3_p24d(packed ? ag.p : x.p, packed ? ag.p + kH : xs.p,
            d.d_rows, rw.p, d.d_offs, d.d_act, count.p, items.p, jobs.p, cap, m,
            nullptr, s1.ptrs.p, nullptr, nullptr, s3.ptrs.p, nullptr, tm1, tm3, true,
            out.p, sc.p, kH, kI, nullptr, packed ? ag.p + split * stride : nullptr,
            split, packed ? stride : 0, -2, ced && sized, sized, ced && sized ? 32 : -1,
            candidate && prime, p43a);
    };
    out.fill(0x55); sc.fill(0x55);
    const float ref = time_ms([&]{ run(false); });
    const auto a = out.get(), b = sc.get();
    auto main_queue = [&] {
        const int n = jobs.get()[0];
        CHECK_TRUE(n > 0 && n <= cap, "invalid W1W3 queue length");
        std::vector<w::P24dWorkItem> queue(n);
        CHECK_CUDA(cudaMemcpy(queue.data(), items.p, n * sizeof(queue[0]), cudaMemcpyDeviceToHost));
        return queue;
    };
    std::vector<w::P24dWorkItem> plain;
    if (mixed && skew) plain = main_queue();
    out.fill(0xaa); sc.fill(0xaa);
    const float fast = time_ms([&]{ run(true); });
    out.compare(a, "W1W3 FP8"); sc.compare(b, "W1W3 UE8M0");
    // Uniform routing can produce the same order. Skew must exercise a different queue.
    if (mixed && skew) {
        const auto waves = main_queue();
        CHECK_TRUE(waves.size() != plain.size() ||
                   std::memcmp(waves.data(), plain.data(), plain.size() * sizeof(plain[0])) != 0,
                   "mixed waves left the skewed queue unchanged");
    }
    const char* baseline = variant == W1W3Variant::MixedSized ? "sized" : "M96";
    const char* candidate = prime ? "primed M96" : "sized";
    if (mixed) candidate = "mixed waves";
    std::printf("W1W3 M=%d skew=%d packed=%d CED=%d %s %.3f ms %s %.3f ms 0 ULP\n",
                m, int(skew), int(packed), int(ced), baseline, ref, candidate, fast);
    d.destroy();
}

void retile(DevRouting& d, RoutingData h, int rows) {
    h.tile_ei.clear(); h.tile_moff.clear();
    for (int e = 0; e < kE; ++e) {
        for (int j = 0; j < h.expert_offs[e+1] - h.expert_offs[e]; j += rows) {
            h.tile_ei.push_back(e);
            h.tile_moff.push_back(j);
        }
    }
    h.n_tiles = int(h.tile_ei.size());
    d.upload(h);
}

} // namespace
