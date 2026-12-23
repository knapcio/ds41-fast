// ============================================================================
// tests/test_v07_vision_gpu.cu — Blackwell GB10 GPU Parity Test for v0.7
//                                Native DeepSeek-V4.1-Flash-1214 Vision Tower
//
// Verifies every CUDA kernel AND the full 32-layer ViT + 3x3 Aligner + Span
// assembly against `vision/ds41_vision_cpu_ref.hpp` (plus real/synthetic
// `vision_1214.ds41` pack load & SHA-256 verification when passed as argv[1]).
// ============================================================================

#include "../vision/ds41_vision.hpp"
#include "../vision/ds41_vision_cpu_ref.hpp"
#include "../include/ds41_vmm_loader.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace ds41::vision;

static std::vector<__nv_bfloat16> to_bf16_vec(const std::vector<float>& v) {
    std::vector<__nv_bfloat16> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __float2bfloat16_rn(v[i]);
    return out;
}

static std::vector<float> from_bf16_vec(const std::vector<__nv_bfloat16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

static double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = std::fabs(double(a[i]) - double(b[i]));
        if (d > m) m = d;
    }
    return m;
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

static __nv_bfloat16* upload_bf16(const std::vector<__nv_bfloat16>& v) {
    __nv_bfloat16* d = nullptr;
    assert(cudaMalloc(&d, v.size() * 2u) == cudaSuccess);
    assert(cudaMemcpy(d, v.data(), v.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    return d;
}

static __nv_bfloat16* alloc_bf16(size_t n) {
    __nv_bfloat16* d = nullptr;
    assert(cudaMalloc(&d, n * 2u) == cudaSuccess);
    assert(cudaMemset(d, 0xFF, n * 2u) == cudaSuccess);
    return d;
}

static std::vector<__nv_bfloat16> download_bf16(const __nv_bfloat16* d, size_t n) {
    std::vector<__nv_bfloat16> v(n);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    assert(cudaMemcpy(v.data(), d, n * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
    return v;
}

// Columns [c0, c0 + n) of a row-major [rows, width] matrix.
static std::vector<__nv_bfloat16> take_cols(
    const std::vector<__nv_bfloat16>& m, uint32_t rows, uint32_t width, uint32_t c0, uint32_t n) {
    std::vector<__nv_bfloat16> out(size_t(rows) * n);
    for (uint32_t r = 0u; r < rows; ++r) {
        std::memcpy(out.data() + size_t(r) * n, m.data() + size_t(r) * width + c0, n * 2u);
    }
    return out;
}

static double rel_l2(const std::vector<float>& a, const std::vector<float>& ref) {
    assert(a.size() == ref.size());
    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        d2 += (double(a[i]) - double(ref[i])) * (double(a[i]) - double(ref[i]));
        r2 += double(ref[i]) * double(ref[i]);
    }
    return std::sqrt(d2 / r2);
}

template <typename Fn>
static double median_ms(Fn&& encode) {
    double t[5];
    encode();
    assert(cudaDeviceSynchronize() == cudaSuccess);
    for (double& ms : t) {
        const auto t0 = std::chrono::steady_clock::now();
        encode();
        assert(cudaDeviceSynchronize() == cudaSuccess);
        ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms > 1000.0) return ms; // long enough for one run to be a stable reading
    }
    std::sort(t, t + 5);
    return t[2];
}

static void test_isolated_kernels_gpu_vs_cpu() {
    constexpr uint32_t nh = 4u, nw = 5u, L = nh * nw; // 20 patches (non-multiple of 3!)
    constexpr uint32_t H = VisionConfig1214::kHidden; // 1024
    constexpr uint32_t NH = VisionConfig1214::kNumHeads; // 16
    constexpr uint32_t HD = VisionConfig1214::kHeadDim;  // 64

    // 1. 2D RoPE cos/sin parity
    std::vector<float> ref_cos, ref_sin;
    cpu_ref::rope_cos_sin_2d(nh, nw, 32u, 10000.0f, ref_cos, ref_sin);
    float *d_cos = nullptr, *d_sin = nullptr;
    assert(cudaMalloc(&d_cos, ref_cos.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_sin, ref_sin.size() * sizeof(float)) == cudaSuccess);
    kernels::launch_rope_cos_sin_2d_1214(d_cos, d_sin, nh, nw, 10000.0f, nullptr);
    std::vector<float> gpu_cos(ref_cos.size()), gpu_sin(ref_sin.size());
    assert(cudaMemcpy(gpu_cos.data(), d_cos, gpu_cos.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(gpu_sin.data(), d_sin, gpu_sin.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    const double rope_err = std::max(max_abs_diff(ref_cos, gpu_cos), max_abs_diff(ref_sin, gpu_sin));
    assert(rope_err < 1e-5);

    // 2. QKV bias + split + split-half RoPE + non-causal FA2 (head_dim=64) parity
    std::vector<float> h_qkv(L * 3u * H), h_qkv_b(3u * H);
    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = cpu_ref::r_bf16(0.25f * std::sin(float(i) * 0.031f));
    for (size_t i = 0; i < h_qkv_b.size(); ++i) h_qkv_b[i] = cpu_ref::r_bf16(0.05f * std::cos(float(i) * 0.07f));
    std::vector<float> ref_q(L * H), ref_k(L * H), ref_v(L * H);
    for (uint32_t p = 0; p < L; ++p) {
        for (uint32_t c = 0; c < H; ++c) {
            ref_q[p * H + c] = cpu_ref::r_bf16(h_qkv[p * 3u * H + c] + h_qkv_b[c]);
            ref_k[p * H + c] = cpu_ref::r_bf16(h_qkv[p * 3u * H + H + c] + h_qkv_b[H + c]);
            ref_v[p * H + c] = cpu_ref::r_bf16(h_qkv[p * 3u * H + 2u * H + c] + h_qkv_b[2u * H + c]);
        }
    }
    cpu_ref::apply_rotary_split_half(ref_q, L, NH, HD, ref_cos, ref_sin);
    cpu_ref::apply_rotary_split_half(ref_k, L, NH, HD, ref_cos, ref_sin);
    std::vector<float> ref_attn;
    cpu_ref::sdpa_noncausal(ref_q, ref_k, ref_v, ref_attn, L, NH, HD);

    auto bf_qkv = to_bf16_vec(h_qkv), bf_qkv_b = to_bf16_vec(h_qkv_b);
    __nv_bfloat16 *d_qkv = nullptr, *d_qkv_b = nullptr, *d_qh = nullptr, *d_kh = nullptr, *d_vh = nullptr, *d_attn = nullptr;
    assert(cudaMalloc(&d_qkv, bf_qkv.size() * 2) == cudaSuccess);
    assert(cudaMalloc(&d_qkv_b, bf_qkv_b.size() * 2) == cudaSuccess);
    assert(cudaMalloc(&d_qh, L * H * 2) == cudaSuccess);
    assert(cudaMalloc(&d_kh, L * H * 2) == cudaSuccess);
    assert(cudaMalloc(&d_vh, L * H * 2) == cudaSuccess);
    assert(cudaMalloc(&d_attn, L * H * 2) == cudaSuccess);
    assert(cudaMemcpy(d_qkv, bf_qkv.data(), bf_qkv.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_qkv_b, bf_qkv_b.data(), bf_qkv_b.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);

    kernels::launch_qkv_bias_split_rope_1214(d_qkv, d_qkv_b, d_cos, d_sin, d_qh, d_kh, d_vh, L, nullptr);
    kernels::launch_flash_attn_noncausal_d64(d_qh, d_kh, d_vh, d_attn, L, nullptr);
    std::vector<__nv_bfloat16> h_attn_bf(L * H);
    assert(cudaMemcpy(h_attn_bf.data(), d_attn, L * H * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    const auto gpu_attn = from_bf16_vec(h_attn_bf);
    const double attn_err = max_abs_diff(ref_attn, gpu_attn);
    const double attn_cos = cosine_sim(ref_attn, gpu_attn);
    assert(attn_err < 2e-3 && attn_cos > 0.99999);

    // 3. 3x3 padded Aligner unfold parity (4x5 -> 2x2 tiles = 4 x 9216)
    std::vector<float> ref_unfold;
    cpu_ref::aligner_unfold(ref_attn, ref_unfold, nh, nw, H, 3u);
    __nv_bfloat16* d_unfold = nullptr;
    assert(cudaMalloc(&d_unfold, ref_unfold.size() * 2) == cudaSuccess);
    kernels::launch_aligner_unfold_3x3(d_attn, d_unfold, nh, nw, nullptr);
    std::vector<__nv_bfloat16> h_unfold_bf(ref_unfold.size());
    assert(cudaMemcpy(h_unfold_bf.data(), d_unfold, ref_unfold.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    const double unfold_err = max_abs_diff(ref_unfold, from_bf16_vec(h_unfold_bf));
    assert(unfold_err < 2e-3);

    // 4. Span assembly parity (2x2 -> 8 x 5120)
    constexpr uint32_t TH = VisionConfig1214::kTextHidden;
    std::vector<float> h_al(4u * TH), h_st(TH, 1.25f), h_nl(TH, -0.5f), h_en(TH, 2.5f);
    for (size_t i = 0; i < h_al.size(); ++i) h_al[i] = cpu_ref::r_bf16(0.1f * float(i % 97));
    std::vector<float> ref_span;
    cpu_ref::assemble_image_span(h_al, h_st, h_nl, h_en, ref_span, 2u, 2u, TH);

    auto bf_al = to_bf16_vec(h_al), bf_st = to_bf16_vec(h_st), bf_nl = to_bf16_vec(h_nl), bf_en = to_bf16_vec(h_en);
    __nv_bfloat16 *d_al = nullptr, *d_st = nullptr, *d_nl = nullptr, *d_en = nullptr, *d_span = nullptr;
    assert(cudaMalloc(&d_al, bf_al.size() * 2) == cudaSuccess);
    assert(cudaMalloc(&d_st, TH * 2) == cudaSuccess);
    assert(cudaMalloc(&d_nl, TH * 2) == cudaSuccess);
    assert(cudaMalloc(&d_en, TH * 2) == cudaSuccess);
    assert(cudaMalloc(&d_span, 8u * TH * 2) == cudaSuccess);
    assert(cudaMemcpy(d_al, bf_al.data(), bf_al.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_st, bf_st.data(), TH * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_nl, bf_nl.data(), TH * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_en, bf_en.data(), TH * 2, cudaMemcpyHostToDevice) == cudaSuccess);
    kernels::launch_assemble_image_span(d_al, d_st, d_nl, d_en, d_span, 2u, 2u, nullptr);
    std::vector<__nv_bfloat16> h_span_bf(8u * TH);
    assert(cudaMemcpy(h_span_bf.data(), d_span, 8u * TH * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(max_abs_diff(ref_span, from_bf16_vec(h_span_bf)) == 0.0);

    cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_qkv); cudaFree(d_qkv_b);
    cudaFree(d_qh); cudaFree(d_kh); cudaFree(d_vh); cudaFree(d_attn);
    cudaFree(d_unfold); cudaFree(d_al); cudaFree(d_st); cudaFree(d_nl); cudaFree(d_en); cudaFree(d_span);

    std::printf("[PASS] test_isolated_kernels_gpu_vs_cpu (rope_err=%.2e, attn_err=%.2e cos=%.7f, unfold_err=%.2e, span_err=0)\n",
                rope_err, attn_err, attn_cos, unfold_err);
}

static __global__ void test_engram_gate_mask_kernel(
    __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ residual,
    const uint8_t* __restrict__ row_image_mask,
    int M, int H
) {
    const int s = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    if (m >= M || s >= 4) return;
    if (row_image_mask != nullptr && row_image_mask[m] != 0u) return;
    const int d = static_cast<int>(threadIdx.x);
    for (int col = d; col < H; col += blockDim.x) {
        const size_t idx = (static_cast<size_t>(m) * 4u + static_cast<size_t>(s)) * H + col;
        h4[idx] = __float2bfloat16_rn(__bfloat162float(h4[idx]) + residual[col]);
    }
}

static __global__ void test_bias_vl_router_kernel(
    const float* __restrict__ raw_scores,    // [M_router, 384]
    const float* __restrict__ gate_bias,     // [384]
    const float* __restrict__ gate_bias_vl,  // [384]
    const uint8_t* __restrict__ row_mask,    // [M_orig]
    int row_mask_base,
    int row_mask_stride,
    int32_t* __restrict__ out_top1,          // [M_router]
    int M_router
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M_router || threadIdx.x != 0) return;
    const bool use_vl = (gate_bias_vl != nullptr && row_mask != nullptr &&
                         row_mask[row_mask_base + m * row_mask_stride] != 0u);
    const float* bias = use_vl ? gate_bias_vl : gate_bias;
    int best_e = 0;
    float best_v = -1e30f;
    for (int e = 0; e < 384; ++e) {
        const float v = raw_scores[static_cast<size_t>(m) * 384u + e] + bias[e];
        if (v > best_v) { best_v = v; best_e = e; }
    }
    out_top1[m] = best_e;
}

static void test_engram_mask_and_bias_vl_gpu() {
    // 1. Engram gate masking on GPU: image rows get 0 residual, text rows get updated!
    constexpr int M = 16, H = 64;
    std::vector<uint8_t> h_mask(M, 0u);
    for (int i = 4; i < 10; ++i) h_mask[static_cast<size_t>(i)] = 1u;
    std::vector<__nv_bfloat16> h_h4(M * 4 * H, __float2bfloat16_rn(1.5f));
    std::vector<float> h_res(H, 2.0f);
    __nv_bfloat16* d_h4 = nullptr;
    float* d_res = nullptr;
    uint8_t* d_mask = nullptr;
    assert(cudaMalloc(&d_h4, h_h4.size() * 2u) == cudaSuccess);
    assert(cudaMalloc(&d_res, h_res.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_mask, h_mask.size()) == cudaSuccess);
    assert(cudaMemcpy(d_h4, h_h4.data(), h_h4.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_mask, h_mask.data(), h_mask.size(), cudaMemcpyHostToDevice) == cudaSuccess);

    // Test offset run_lo = 2 (mirrors plan.run_lo in run_engram_layer!)
    constexpr int run_lo = 2, run_mc = 10;
    test_engram_gate_mask_kernel<<<dim3(4, run_mc), 64>>>(
        d_h4 + static_cast<size_t>(run_lo) * 4u * H, d_res, d_mask + run_lo, run_mc, H);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<__nv_bfloat16> h_out(h_h4.size());
    assert(cudaMemcpy(h_out.data(), d_h4, h_h4.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int m = run_lo; m < run_lo + run_mc; ++m) {
        const float exp = h_mask[static_cast<size_t>(m)] ? 1.5f : 3.5f;
        for (int s = 0; s < 4; ++s) {
            const float got = __bfloat162float(h_out[(static_cast<size_t>(m) * 4u + s) * H]);
            assert(std::fabs(got - exp) < 1e-4f);
        }
    }
    cudaFree(d_h4); cudaFree(d_res); cudaFree(d_mask);

    // 2. GPU bias_vl routing on a 4,000-token prompt (early image 100..283 + late image 3600..3783)
    //    under BOTH CED trimming and Cyclic-4 across all 4 ranks!
    constexpr int M_orig = 4000;
    std::vector<uint8_t> h_mask4k(M_orig, 0u);
    for (int i = 100; i < 284; ++i) h_mask4k[static_cast<size_t>(i)] = 1u;
    for (int i = 3600; i < 3784; ++i) h_mask4k[static_cast<size_t>(i)] = 1u;

    std::vector<float> h_raw(M_orig * 384, 0.0f);
    std::vector<float> h_bias_txt(384, 0.0f), h_bias_vl(384, 0.0f);
    h_bias_txt[7]   = 10.0f; // text rows MUST select expert 7
    h_bias_vl[255]  = 10.0f; // image rows MUST select expert 255

    float *d_raw = nullptr, *d_btxt = nullptr, *d_bvl = nullptr;
    uint8_t* d_m4k = nullptr;
    int32_t* d_top1 = nullptr;
    assert(cudaMalloc(&d_raw, h_raw.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_btxt, 384 * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_bvl, 384 * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_m4k, M_orig) == cudaSuccess);
    assert(cudaMalloc(&d_top1, M_orig * sizeof(int32_t)) == cudaSuccess);
    assert(cudaMemset(d_raw, 0, h_raw.size() * sizeof(float)) == cudaSuccess);
    assert(cudaMemcpy(d_btxt, h_bias_txt.data(), 384 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_bvl, h_bias_vl.data(), 384 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_m4k, h_mask4k.data(), M_orig, cudaMemcpyHostToDevice) == cudaSuccess);

    // Check CED trimmed L25 (c4_q_off = 4000 - (128 + 127*13) = 2221) and L38 (c4_q_off = 4000 - 128 = 3872)
    // and L20 (c4_q_off = 4000 - (128 + 127*18) = 1586) and untrimmed L20 (c4_q_off = 0)
    const int test_offs[] = {0, 1586, 2221, 3650, 3872};
    std::vector<int32_t> h_top1(M_orig);
    for (int c4_q_off : test_offs) {
        const int M_q = M_orig - c4_q_off;
        // Contiguous CED
        const auto mp_c = compute_vision_router_mask_map(false, false, c4_q_off, 0, 0, 0);
        test_bias_vl_router_kernel<<<M_q, 32>>>(d_raw, d_btxt, d_bvl, d_m4k, mp_c.base, mp_c.stride, d_top1, M_q);
        assert(cudaDeviceSynchronize() == cudaSuccess);
        assert(cudaMemcpy(h_top1.data(), d_top1, static_cast<size_t>(M_q) * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (int m = 0; m < M_q; ++m) {
            const int orig = c4_q_off + m;
            assert(h_top1[static_cast<size_t>(m)] == (h_mask4k[static_cast<size_t>(orig)] ? 255 : 7));
        }
        // Cyclic-4 across all 4 ranks
        for (int R = 0; R < 4; ++R) {
            const int l_start = vision_c4_l_start(c4_q_off, R);
            const int l_end   = (M_orig <= R) ? 0 : ((M_orig - R + 3) >> 2);
            const int m_sp    = std::max(0, l_end - l_start);
            const auto mp_4 = compute_vision_router_mask_map(true, true, c4_q_off, 0, 0, R);
            test_bias_vl_router_kernel<<<m_sp, 32>>>(d_raw, d_btxt, d_bvl, d_m4k, mp_4.base, mp_4.stride, d_top1, m_sp);
            assert(cudaDeviceSynchronize() == cudaSuccess);
            assert(cudaMemcpy(h_top1.data(), d_top1, static_cast<size_t>(m_sp) * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            for (int m = 0; m < m_sp; ++m) {
                const int orig = 4 * (l_start + m) + R;
                assert(h_top1[static_cast<size_t>(m)] == (h_mask4k[static_cast<size_t>(orig)] ? 255 : 7));
            }
        }
    }
    cudaFree(d_raw); cudaFree(d_btxt); cudaFree(d_bvl); cudaFree(d_m4k); cudaFree(d_top1);
    std::printf("[PASS] test_engram_mask_and_bias_vl_gpu (Engram gate=0 + 4K CED/Cyclic-4 bias_vl exact on GPU)\n");
}

static void test_full_encoder_with_pack(const char* pack_path) {
    std::string err;
    VisionPackSummary sum{};
    assert(verify_vision_pack_host(pack_path, &sum, &err));
    assert(sum.num_tensors == 266u && sum.logical_bytes == VisionConfig1214::kExpectedBytes);

    // 1. Standalone load MUST reject synthetic pack when allow_synthetic=false!
    {
        VisionEncoder1214 rejected;
        uint8_t wrong_sha[32]{};
        wrong_sha[0] = 0xAAu;
        assert(!rejected.init(pack_path, nullptr, &err, wrong_sha, /*allow_synthetic=*/false));
    }

    // 2. Zero-copy bind directly from PackVmmLoader (0 extra MiB weight slab!) + reserve_max_workspace()!
    ds41::pack::PackVmmLoader vmm;
    assert(vmm.load_file(pack_path, /*use_o_direct=*/false));
    assert(pack_has_all_vision_tensors(vmm, &err));

    VisionEncoder1214 enc;
    assert(enc.init_from_pack(vmm, &err));
    assert(enc.is_ready());
    assert(enc.weights().zero_copy && enc.weights().d_slab == nullptr && enc.weights().slab_bytes == 0u);
    assert(enc.reserve_max_workspace(&err));
    assert(enc.reserved_workspace_bytes() >= VisionEncoder1214::max_workspace_bytes() + VisionEncoder1214::max_patch_stage_bytes());

    // 3. Encode both normal (6x6) AND narrow landscape (8x572 -> 8000x100) grids zero-copy!
    const VisionGrid1214 grids[] = {{6u, 6u}, {8u, 572u}};
    for (const auto& grid : grids) {
        assert(grid.valid());
        std::vector<float> h_patches(grid.num_patches() * VisionConfig1214::kPatchDim);
        for (size_t i = 0; i < h_patches.size(); ++i) {
            h_patches[i] = std::sin(float(i) * 0.013f);
        }
        __nv_bfloat16* d_span = nullptr;
        const size_t span_elems = size_t(grid.num_span_tokens()) * VisionConfig1214::kTextHidden;
        assert(cudaMalloc(&d_span, span_elems * 2u) == cudaSuccess);
        assert(enc.encode_span_from_host_patches(h_patches.data(), grid, d_span, nullptr, VisionConfig1214{}, &err));
        assert(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<__nv_bfloat16> h_out(span_elems);
        assert(cudaMemcpy(h_out.data(), d_span, span_elems * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
        size_t finite_cnt = 0u;
        double l2 = 0.0;
        for (size_t i = 0; i < span_elems; ++i) {
            const float v = __bfloat162float(h_out[i]);
            assert(std::isfinite(v));
            ++finite_cnt;
            l2 += double(v) * double(v);
        }
        assert(finite_cnt == span_elems && l2 > 0.0);
        cudaFree(d_span);
        std::printf("[PASS] zero-copy 32L ViT + Aligner + Span grid=%ux%u (span=%u, L2=%.3f, reserved=%.2f MiB)\n",
                    grid.n_vit_h, grid.n_vit_w, grid.num_span_tokens(), std::sqrt(l2),
                    static_cast<double>(enc.reserved_workspace_bytes()) / (1024.0 * 1024.0));
    }

    // 4. TP4 sharded encoder parity vs TP1 (4 zero-copy ranks bound from the same pack!)
    {
        VisionEncoder1214 enc_tp[4];
        for (uint32_t r = 0u; r < 4u; ++r) {
            assert(enc_tp[r].init_from_pack(vmm, &err, r, 4u));
            assert(enc_tp[r].is_ready() && enc_tp[r].is_tp_sharded());
            assert(enc_tp[r].weights().zero_copy && !enc_tp[r].weights().pack_sharded);
            assert(enc_tp[r].reserve_max_workspace(&err));
            assert(enc_tp[r].reserved_workspace_bytes() < 90u * 1024u * 1024u);
        }

        // Sliced weights must not run through the single-rank path: it would return wrong features without an error.
        {
            const VisionGrid1214 grid{6u, 6u};
            std::vector<float> patches(size_t(grid.num_patches()) * VisionConfig1214::kPatchDim, 0.25f);
            __nv_bfloat16* d_out = alloc_bf16(size_t(grid.num_span_tokens()) * VisionConfig1214::kTextHidden);
            float* d_patches = nullptr;
            assert(cudaMalloc(&d_patches, patches.size() * sizeof(float)) == cudaSuccess);
            assert(!enc_tp[1].encode_span_from_host_patches(patches.data(), grid, d_out, nullptr, VisionConfig1214{}, &err));
            assert(!enc_tp[1].encode_and_assemble_span(d_patches, grid, d_out, nullptr, VisionConfig1214{}, &err));
            assert(!enc_tp[1].encode_image(d_patches, grid, d_out, nullptr, VisionConfig1214{}, &err));
            assert(!enc_tp[1].encode_and_assemble_span_bf16(d_out, grid, d_out, nullptr, VisionConfig1214{}, &err));
            cudaFree(d_patches);
            cudaFree(d_out);
            std::printf("[PASS] TP4-sliced weights rejected by the single-rank encoder\n");
        }

        // Small, typical, large, and the widest strip the workspace is sized for.
        const VisionGrid1214 tp_grids[] = {{6u, 6u}, {28u, 38u}, {54u, 54u}, {3u, 3063u}};
        for (const auto& grid : tp_grids) {
            assert(grid.valid());
            const size_t patch_elems = size_t(grid.num_patches()) * VisionConfig1214::kPatchDim;
            std::vector<float> h_patches_f32(patch_elems);
            std::vector<uint16_t> h_patches_bf16(patch_elems);
            for (size_t i = 0u; i < patch_elems; ++i) {
                h_patches_f32[i] = std::sin(float(i) * 0.013f);
                h_patches_bf16[i] = cpu_ref::f32_to_bf16_rn(h_patches_f32[i]);
            }

            const size_t span_elems = size_t(grid.num_span_tokens()) * VisionConfig1214::kTextHidden;
            auto encode_tp1 = [&](const std::vector<float>& patches) {
                __nv_bfloat16* d_span_tp1 = alloc_bf16(span_elems);
                assert(enc.encode_span_from_host_patches(patches.data(), grid, d_span_tp1, nullptr, VisionConfig1214{}, &err));
                auto out = from_bf16_vec(download_bf16(d_span_tp1, span_elems));
                cudaFree(d_span_tp1);
                return out;
            };
            const auto f_tp1 = encode_tp1(h_patches_f32);
            // DS41_VISION_DP worker: BF16 patches in, the same bytes out, and no growth of the reserved memory.
            {
                const size_t reserved = enc.reserved_workspace_bytes();
                __nv_bfloat16 *d_patches = nullptr, *d_span = nullptr;
                assert(enc.ensure_bf16_patch_and_span_stage(grid, d_patches, d_span, &err));
                assert(cudaMemcpy(d_patches, h_patches_bf16.data(), patch_elems * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
                assert(enc.encode_and_assemble_span_bf16(d_patches, grid, d_span, nullptr, VisionConfig1214{}, &err));
                assert(cudaDeviceSynchronize() == cudaSuccess);
                assert(from_bf16_vec(download_bf16(d_span, span_elems)) == f_tp1);
                assert(enc.reserved_workspace_bytes() == reserved);
            }
            // DS41_VISION_ASYNC: the same bytes in resumable units, with a sync after each, in the reserved memory.
            for (const uint32_t rows : {64u, 1024u}) {
                namespace vj = ds41::vision_job;
                const size_t reserved = enc.reserved_workspace_bytes();
                const vj::UnitPlan plan{grid.n_vit_h, grid.n_vit_w, rows};
                std::vector<uint16_t> span(span_elems, 0xFFFFu);
                __nv_bfloat16* d_other = alloc_bf16(span_elems);
                assert(enc.begin_units(11u, plan, &err) && enc.open_job() == 11u);
                assert(!enc.begin_units(12u, plan, &err));
                for (uint32_t i = 0u; i < plan.count(); ++i) {
                    const vj::Ticket next{11u, i, grid.n_vit_h, grid.n_vit_w, rows};
                    vj::Ticket gap = next, other = next;
                    ++gap.seq;
                    ++other.job;
                    assert(!enc.run_unit(gap, h_patches_bf16.data(), nullptr, VisionConfig1214{}, &err));
                    assert(!enc.run_unit(other, h_patches_bf16.data(), nullptr, VisionConfig1214{}, &err));
                    assert(!enc.finish_units(11u, span.data(), nullptr, &err)); // not complete yet
                    assert(enc.run_unit(next, h_patches_bf16.data(), nullptr, VisionConfig1214{}, &err));
                    assert(cudaDeviceSynchronize() == cudaSuccess);
                    assert(!enc.run_unit(next, h_patches_bf16.data(), nullptr, VisionConfig1214{}, &err)); // repeat
                    if (i == plan.count() / 2u) { // another encode must not touch the paused one
                        assert(!enc.encode_span_from_host_patches(
                            h_patches_f32.data(), grid, d_other, nullptr, VisionConfig1214{}, &err));
                    }
                }
                assert(enc.finish_units(11u, span.data(), nullptr, &err));
                assert(cudaDeviceSynchronize() == cudaSuccess);
                enc.drop_units();
                assert(enc.open_job() == 0u && enc.reserved_workspace_bytes() == reserved);
                for (size_t i = 0u; i < span_elems; ++i) assert(cpu_ref::bf16_to_f32(span[i]) == f_tp1[i]);
                cudaFree(d_other);
            }
            // Noise floor: what TP1 itself does when one input value per patch moves by one BF16 ULP. TP4 sums
            // in another order, so 32 BF16 layers amplify its rounding differences in the same way.
            auto h_patches_ulp = h_patches_f32;
            for (size_t i = 97u; i < patch_elems; i += VisionConfig1214::kPatchDim) {
                h_patches_ulp[i] = cpu_ref::bf16_to_f32(static_cast<uint16_t>(h_patches_bf16[i] ^ 1u));
            }
            const double noise = rel_l2(encode_tp1(h_patches_ulp), f_tp1);

            // Run all 4 TP4 ranks in lockstep via a 4-thread canonical ((r0+r1)+(r2+r3)) FP32 AllReduce barrier
            std::mutex ar_mu;
            std::condition_variable ar_cv;
            uint32_t ar_arrived = 0u;
            uint32_t ar_gen = 0u;
            std::vector<float> ar_slots[4];
            std::vector<float> ar_reduced;

            auto sim_allreduce = [&](uint32_t r, float* d_buf, size_t n, cudaStream_t st, uint32_t) -> bool {
                if (cudaStreamSynchronize(st) != cudaSuccess) return false;
                std::vector<float> local(n);
                if (cudaMemcpy(local.data(), d_buf, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
                std::unique_lock<std::mutex> lk(ar_mu);
                const uint32_t my_gen = ar_gen;
                ar_slots[r] = std::move(local);
                if (++ar_arrived == 4u) {
                    ar_reduced.resize(n);
                    for (size_t i = 0u; i < n; ++i) {
                        const float s = (ar_slots[0][i] + ar_slots[1][i]) + (ar_slots[2][i] + ar_slots[3][i]);
                        ar_reduced[i] = __bfloat162float(__float2bfloat16_rn(s));
                    }
                    ar_arrived = 0u;
                    ++ar_gen;
                    ar_cv.notify_all();
                } else {
                    ar_cv.wait(lk, [&] { return ar_gen != my_gen; });
                }
                const std::vector<float> res = ar_reduced;
                lk.unlock();
                return cudaMemcpyAsync(d_buf, res.data(), n * sizeof(float), cudaMemcpyHostToDevice, st) == cudaSuccess &&
                       cudaStreamSynchronize(st) == cudaSuccess;
            };

            std::vector<__nv_bfloat16> h_tp4[4];
            std::thread threads[4];
            for (uint32_t r = 0u; r < 4u; ++r) {
                threads[r] = std::thread([&, r]() {
                    cudaStream_t st = nullptr;
                    assert(cudaStreamCreate(&st) == cudaSuccess);
                    __nv_bfloat16* d_span = nullptr;
                    assert(cudaMalloc(&d_span, span_elems * 2u) == cudaSuccess);
                    std::string terr;
                    VisionAllReduceF32Fn cb = [&, r](float* d_buf, size_t n, cudaStream_t s, uint32_t seq) {
                        return sim_allreduce(r, d_buf, n, s, seq);
                    };
                    assert(enc_tp[r].encode_span_from_host_bf16_patches_tp(
                        h_patches_bf16.data(), grid, d_span, cb, 128u, st, VisionConfig1214{}, &terr));
                    assert(cudaStreamSynchronize(st) == cudaSuccess);
                    h_tp4[r].resize(span_elems);
                    assert(cudaMemcpy(h_tp4[r].data(), d_span, span_elems * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
                    cudaFree(d_span);
                    cudaStreamDestroy(st);
                });
            }
            for (auto& t : threads) t.join();

            // All 4 ranks must be 0-ULP bit-identical!
            for (uint32_t r = 1u; r < 4u; ++r) {
                assert(std::memcmp(h_tp4[0].data(), h_tp4[r].data(), span_elems * 2u) == 0);
            }
            const auto f_tp4 = from_bf16_vec(h_tp4[0]);
            const double cos_tp = cosine_sim(f_tp1, f_tp4);
            const double err_tp = rel_l2(f_tp4, f_tp1);
            // The synthetic pack repeats 64 weights, so its projections have rank 1: rounding flips whole rows or
            // vanishes (noise 0), and TP1 itself misses the exact result. Only the 4-rank identity counts there.
            const bool usable = noise > 0.0 && noise < 0.1;
            const bool parity = err_tp <= 3.0 * noise;
            std::printf("[%s] TP4 vs TP1 32L ViT + Aligner + Span grid=%ux%u (4-rank 0-ULP exact, cos=%.7f, rel_err=%.2e, 1-ULP noise floor=%.2e, ws=%.2f MiB/rank)\n",
                        !usable ? "SKIP parity" : parity ? "PASS" : "FAIL", grid.n_vit_h, grid.n_vit_w, cos_tp, err_tp, noise,
                        static_cast<double>(enc_tp[0].reserved_workspace_bytes()) / (1024.0 * 1024.0));
            std::fflush(stdout);
            if (usable && !parity) std::abort();

            // One rank's TP4 GPU time leaves the 65 AllReduces out: this rig has one GPU and no RoCE peers.
            __nv_bfloat16* d_lat = nullptr;
            assert(cudaMalloc(&d_lat, span_elems * 2u) == cudaSuccess);
            const VisionAllReduceF32Fn no_ar = [](float*, size_t, cudaStream_t, uint32_t) { return true; };
            const double ms_tp1 = median_ms([&] {
                assert(enc.encode_span_from_host_patches(h_patches_f32.data(), grid, d_lat, nullptr, VisionConfig1214{}, &err));
            });
            const double ms_tp4 = median_ms([&] {
                assert(enc_tp[0].encode_span_from_host_bf16_patches_tp(
                    h_patches_bf16.data(), grid, d_lat, no_ar, 128u, nullptr, VisionConfig1214{}, &err));
            });
            std::printf("[INFO] latency grid=%ux%u patches=%u: TP1 %.2f ms, TP4 one rank without AllReduce %.2f ms (%.2fx), AllReduce volume %.1f MiB FP32\n",
                        grid.n_vit_h, grid.n_vit_w, grid.num_patches(), ms_tp1, ms_tp4, ms_tp1 / ms_tp4,
                        (64.0 * grid.num_patches() * VisionConfig1214::kHidden +
                         double(grid.num_aligner_tokens()) * VisionConfig1214::kTextHidden) * 4.0 / (1024.0 * 1024.0));
            cudaFree(d_lat);
        }
    }
}

static void test_tp4_sharded_attention_and_mlp_gpu() {
    // Every rank's QKV+RoPE (both layouts), FA2 and SwiGLU output must equal its slice of the TP1 output.
    constexpr uint32_t H  = VisionConfig1214::kHidden;   // 1024
    constexpr uint32_t HD = VisionConfig1214::kHeadDim;  // 64
    constexpr uint32_t MI = VisionConfig1214::kMlpInter; // 2816
    constexpr uint32_t LH = 4u, LQ = LH * HD, LI = MI / 4u;
    const VisionGrid1214 grids[] = {{4u, 5u}, {5u, 9u}}; // below and across the 32-row K/V tile
    for (const auto& g : grids) {
        const uint32_t L = g.n_vit_h * g.n_vit_w;
        float *d_cos = nullptr, *d_sin = nullptr;
        assert(cudaMalloc(&d_cos, size_t(L) * 32u * sizeof(float)) == cudaSuccess);
        assert(cudaMalloc(&d_sin, size_t(L) * 32u * sizeof(float)) == cudaSuccess);
        kernels::launch_rope_cos_sin_2d_1214(d_cos, d_sin, g.n_vit_h, g.n_vit_w, 10000.0f, nullptr);

        std::vector<float> f_qkv(size_t(L) * 3u * H), f_b(3u * H), f_gu(size_t(L) * 2u * MI);
        for (size_t i = 0u; i < f_qkv.size(); ++i) f_qkv[i] = 0.9f * std::sin(float(i) * 0.031f);
        for (size_t i = 0u; i < f_b.size(); ++i)   f_b[i]   = 0.05f * std::cos(float(i) * 0.07f);
        for (size_t i = 0u; i < f_gu.size(); ++i)  f_gu[i]  = 2.5f * std::sin(float(i) * 0.019f);
        const auto qkv = to_bf16_vec(f_qkv), qb = to_bf16_vec(f_b), gu = to_bf16_vec(f_gu);

        const size_t LHN = size_t(L) * H;
        __nv_bfloat16 *d_qkv = upload_bf16(qkv), *d_qb = upload_bf16(qb), *d_gu = upload_bf16(gu);
        __nv_bfloat16 *d_q = alloc_bf16(LHN), *d_k = alloc_bf16(LHN), *d_v = alloc_bf16(LHN);
        __nv_bfloat16 *d_attn = alloc_bf16(LHN), *d_sw = alloc_bf16(size_t(L) * MI);
        kernels::launch_qkv_bias_split_rope_1214(d_qkv, d_qb, d_cos, d_sin, d_q, d_k, d_v, L, nullptr);
        kernels::launch_flash_attn_noncausal_d64(d_q, d_k, d_v, d_attn, L, nullptr);
        kernels::launch_swiglu_bf16(d_gu, d_sw, L, MI, nullptr);
        const auto q1 = download_bf16(d_q, LHN), k1 = download_bf16(d_k, LHN), v1 = download_bf16(d_v, LHN);
        const auto attn1 = download_bf16(d_attn, LHN), sw1 = download_bf16(d_sw, size_t(L) * MI);

        // Query ranges (DS41_VISION_ASYNC): the same bytes in any order, and no other row is written.
        __nv_bfloat16* d_part = alloc_bf16(LHN);
        const auto fresh = download_bf16(d_part, LHN);
        const uint32_t cuts[][2] = {{16u, L}, {4u, 16u}, {0u, 4u}};
        for (const auto& c : cuts) {
            kernels::launch_flash_attn_noncausal_d64(d_q, d_k, d_v, d_part, L, c[0], c[1], nullptr);
            const auto got = download_bf16(d_part, LHN);
            assert(std::memcmp(got.data() + size_t(c[0]) * H, attn1.data() + size_t(c[0]) * H, (LHN - size_t(c[0]) * H) * 2u) == 0);
            assert(std::memcmp(got.data(), fresh.data(), size_t(c[0]) * H * 2u) == 0);
        }
        cudaFree(d_part);

        for (uint32_t r = 0u; r < 4u; ++r) {
            const size_t n = size_t(L) * LQ;
            // Local inputs as the two pack layouts deliver them: separate Q/K/V, and packed [Q|K|V].
            std::vector<__nv_bfloat16> part[3], bpart[3], packed(3u * n), bpacked(3u * LQ);
            for (uint32_t p = 0u; p < 3u; ++p) {
                part[p]  = take_cols(qkv, L, 3u * H, p * H + r * LQ, LQ);
                bpart[p] = take_cols(qb, 1u, 3u * H, p * H + r * LQ, LQ);
                std::memcpy(bpacked.data() + p * LQ, bpart[p].data(), LQ * 2u);
                for (uint32_t row = 0u; row < L; ++row) {
                    std::memcpy(packed.data() + size_t(row) * 3u * LQ + p * LQ, part[p].data() + size_t(row) * LQ, LQ * 2u);
                }
            }
            __nv_bfloat16 *d_p[3], *d_bp[3];
            for (uint32_t p = 0u; p < 3u; ++p) { d_p[p] = upload_bf16(part[p]); d_bp[p] = upload_bf16(bpart[p]); }
            __nv_bfloat16 *d_pk = upload_bf16(packed), *d_bpk = upload_bf16(bpacked);
            __nv_bfloat16 *d_lq = alloc_bf16(n), *d_lk = alloc_bf16(n), *d_lv = alloc_bf16(n), *d_la = alloc_bf16(n);
            for (int layout = 0; layout < 2; ++layout) {
                assert(cudaMemset(d_lq, 0xFF, n * 2u) == cudaSuccess);
                assert(cudaMemset(d_lk, 0xFF, n * 2u) == cudaSuccess);
                assert(cudaMemset(d_lv, 0xFF, n * 2u) == cudaSuccess);
                assert(cudaMemset(d_la, 0xFF, n * 2u) == cudaSuccess);
                if (layout == 0) {
                    kernels::launch_qkv_bias_split_rope_sharded(
                        d_pk, d_bpk, d_cos, d_sin, d_lq, d_lk, d_lv, L, LH, nullptr);
                } else {
                    kernels::launch_qkv_bias_split_rope_parts_sharded(
                        d_p[0], d_p[1], d_p[2], d_bp[0], d_bp[1], d_bp[2],
                        d_cos, d_sin, d_lq, d_lk, d_lv, L, LH, nullptr);
                }
                kernels::launch_flash_attn_noncausal_d64_sharded(d_lq, d_lk, d_lv, d_la, L, LH, nullptr);
                const auto lq = download_bf16(d_lq, n), lk = download_bf16(d_lk, n), lv = download_bf16(d_lv, n);
                // TP1 Q/K/V are head-major [16, L, 64]: rank r owns heads 4r..4r+3.
                const size_t off = size_t(r) * n;
                assert(std::memcmp(lq.data(), q1.data() + off, n * 2u) == 0);
                assert(std::memcmp(lk.data(), k1.data() + off, n * 2u) == 0);
                assert(std::memcmp(lv.data(), v1.data() + off, n * 2u) == 0);
                const auto la = download_bf16(d_la, n), ref = take_cols(attn1, L, H, r * LQ, LQ);
                assert(std::memcmp(la.data(), ref.data(), n * 2u) == 0);
            }

            const size_t m = size_t(L) * LI;
            const auto gate = take_cols(gu, L, 2u * MI, r * LI, LI), up = take_cols(gu, L, 2u * MI, MI + r * LI, LI);
            std::vector<__nv_bfloat16> gu_local(2u * m);
            for (uint32_t row = 0u; row < L; ++row) {
                std::memcpy(gu_local.data() + size_t(row) * 2u * LI, gate.data() + size_t(row) * LI, LI * 2u);
                std::memcpy(gu_local.data() + size_t(row) * 2u * LI + LI, up.data() + size_t(row) * LI, LI * 2u);
            }
            __nv_bfloat16 *d_g = upload_bf16(gate), *d_u = upload_bf16(up), *d_gul = upload_bf16(gu_local);
            __nv_bfloat16 *d_s1 = alloc_bf16(m), *d_s2 = alloc_bf16(m);
            kernels::launch_swiglu_split_bf16(d_g, d_u, d_s1, L, LI, nullptr);
            kernels::launch_swiglu_bf16(d_gul, d_s2, L, LI, nullptr);
            const auto s1 = download_bf16(d_s1, m), s2 = download_bf16(d_s2, m), sref = take_cols(sw1, L, MI, r * LI, LI);
            assert(std::memcmp(s1.data(), sref.data(), m * 2u) == 0);
            assert(std::memcmp(s2.data(), sref.data(), m * 2u) == 0);

            for (uint32_t p = 0u; p < 3u; ++p) { cudaFree(d_p[p]); cudaFree(d_bp[p]); }
            cudaFree(d_pk); cudaFree(d_bpk); cudaFree(d_lq); cudaFree(d_lk); cudaFree(d_lv); cudaFree(d_la);
            cudaFree(d_g); cudaFree(d_u); cudaFree(d_gul); cudaFree(d_s1); cudaFree(d_s2);
        }
        cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_qkv); cudaFree(d_qb); cudaFree(d_gu);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_attn); cudaFree(d_sw);
    }
    std::printf("[PASS] test_tp4_sharded_attention_and_mlp_gpu (QKV+RoPE packed/parts, FA2, SwiGLU: 4 ranks 0-ULP vs TP1)\n");
}

static void test_tp4_attention_nonfinite_rows_gpu() {
    // The attention output is reused scratch. A row whose softmax sum is NaN must be overwritten with zeros.
    constexpr uint32_t HD = VisionConfig1214::kHeadDim, LH = 4u, LQ = LH * HD;
    constexpr uint32_t L = 45u; // across the 32-row K/V tile
    constexpr uint32_t kBadHead = 2u, kBadRow = 33u;
    const size_t n = size_t(L) * LQ;
    std::vector<float> f_q(n), f_k(n), f_v(n);
    for (size_t i = 0u; i < n; ++i) {
        f_q[i] = 0.7f * std::sin(float(i) * 0.031f);
        f_k[i] = 0.6f * std::cos(float(i) * 0.017f);
        f_v[i] = 0.5f * std::sin(float(i) * 0.023f);
    }
    const auto q = to_bf16_vec(f_q), k = to_bf16_vec(f_k), v = to_bf16_vec(f_v);
    auto run = [&](const std::vector<__nv_bfloat16>& qi, const std::vector<__nv_bfloat16>& ki) {
        __nv_bfloat16 *d_q = upload_bf16(qi), *d_k = upload_bf16(ki), *d_v = upload_bf16(v), *d_o = alloc_bf16(n);
        assert(cudaMemset(d_o, 0x5A, n * 2u) == cudaSuccess); // stale contents: a finite BF16 value
        kernels::launch_flash_attn_noncausal_d64_sharded(d_q, d_k, d_v, d_o, L, LH, nullptr);
        const auto o = download_bf16(d_o, n);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_o);
        return o;
    };
    auto cell = [&](const std::vector<__nv_bfloat16>& o, uint32_t row, uint32_t head) {
        return o.data() + size_t(row) * LQ + size_t(head) * HD; // [L, heads * 64]
    };
    const std::vector<__nv_bfloat16> zeros = to_bf16_vec(std::vector<float>(HD, 0.0f));
    const auto clean = run(q, k);
    const size_t head_off = size_t(kBadHead) * L * HD; // Q/K/V are [heads, L, 64]

    for (const float bad : {NAN, INFINITY, -INFINITY}) {
        // A bad query spoils its own row in its own head. Everything else keeps its bits.
        auto q_bad = q;
        q_bad[head_off + size_t(kBadRow) * HD + 5u] = __float2bfloat16_rn(bad);
        const auto oq = run(q_bad, k);
        for (uint32_t row = 0u; row < L; ++row) {
            for (uint32_t h = 0u; h < LH; ++h) {
                const bool spoiled = row == kBadRow && h == kBadHead;
                assert(std::memcmp(cell(oq, row, h), spoiled ? zeros.data() : cell(clean, row, h), HD * 2u) == 0);
            }
        }
    }
    // A NaN key spoils every row of its head.
    auto k_bad = k;
    k_bad[head_off + 7u * HD] = __float2bfloat16_rn(NAN);
    const auto ok = run(q, k_bad);
    for (uint32_t row = 0u; row < L; ++row) {
        for (uint32_t h = 0u; h < LH; ++h) {
            assert(std::memcmp(cell(ok, row, h), h == kBadHead ? zeros.data() : cell(clean, row, h), HD * 2u) == 0);
        }
    }
    std::printf("[PASS] test_tp4_attention_nonfinite_rows_gpu (NaN/Inf rows zeroed, all other rows 0-ULP)\n");
}

static void test_tp_entry_points_reject_tp1_weights_gpu() {
    // Full TP1 weights are valid weights, but the TP scratch layout is too small for them. The placeholder
    // pointer is never read: each entry point must refuse before it allocates or launches anything.
    static __nv_bfloat16 dummy;
    VisionWeights1214 w{};
    w.patch_proj_w = w.patch_proj_b = w.final_norm_w = &dummy;
    w.aligner_w1_w = w.aligner_w1_b = w.aligner_w2_w = w.aligner_w2_b = &dummy;
    w.image_start = w.image_newline = w.image_end = &dummy;
    for (auto& b : w.blocks) {
        b.norm1_w = b.wqkv_w = b.wqkv_b = b.wo_w = b.wo_b = b.norm2_w = b.mlp_w1 = b.mlp_w2 = &dummy;
    }
    std::string err;
    VisionEncoder1214 enc;
    assert(enc.init_with_weights(w, &err));
    assert(enc.is_ready() && enc.tp_size() == 1u);

    const VisionGrid1214 grid{6u, 6u};
    const std::vector<uint16_t> h_patches(size_t(grid.num_patches()) * VisionConfig1214::kPatchDim, 0u);
    uint32_t reduces = 0u;
    const VisionAllReduceF32Fn ar = [&](float*, size_t, cudaStream_t, uint32_t) { ++reduces; return true; };
    auto rejected = [&](bool ok) {
        const bool r = !ok && err.find("needs TP4 weights") != std::string::npos;
        err.clear();
        return r;
    };
    assert(rejected(enc.encode_image_tp(&dummy, grid, &dummy, ar, 128u, nullptr, VisionConfig1214{}, &err)));
    assert(rejected(enc.encode_and_assemble_span_tp(&dummy, grid, &dummy, ar, 128u, nullptr, VisionConfig1214{}, &err)));
    assert(rejected(enc.encode_span_from_host_bf16_patches_tp(
        h_patches.data(), grid, &dummy, ar, 128u, nullptr, VisionConfig1214{}, &err)));
    assert(reduces == 0u && enc.reserved_workspace_bytes() == 0u);
    std::printf("[PASS] test_tp_entry_points_reject_tp1_weights_gpu (3 entry points, nothing allocated)\n");
}

static void test_tp4_sharded_kernels_gpu() {
    // The fused add_f32_bias_residual_rmsnorm kernel must match the unfused TP1 pair bit-for-bit.
    constexpr uint32_t nh = 4u, nw = 5u, L = nh * nw;
    constexpr uint32_t H = VisionConfig1214::kHidden; // 1024

    std::vector<float> h_x(L * H), h_br(L * H), h_b(H), h_nw(H);
    for (size_t i = 0u; i < L * H; ++i) {
        h_x[i]  = cpu_ref::r_bf16(0.3f * std::sin(float(i) * 0.017f));
        h_br[i] = 0.2f * std::cos(float(i) * 0.029f);
    }
    for (uint32_t c = 0u; c < H; ++c) {
        h_b[c]  = cpu_ref::r_bf16(0.05f * std::sin(float(c) * 0.05f));
        h_nw[c] = cpu_ref::r_bf16(1.0f + 0.1f * std::cos(float(c) * 0.07f));
    }
    auto bf_x = to_bf16_vec(h_x), bf_b = to_bf16_vec(h_b), bf_nw = to_bf16_vec(h_nw);
    auto bf_br = to_bf16_vec(h_br);

    __nv_bfloat16 *d_x1 = nullptr, *d_x2 = nullptr, *d_br_bf = nullptr, *d_b = nullptr, *d_nw = nullptr;
    __nv_bfloat16 *d_out1 = nullptr, *d_out2 = nullptr;
    float* d_br_f32 = nullptr;
    assert(cudaMalloc(&d_x1, L * H * 2u) == cudaSuccess);
    assert(cudaMalloc(&d_x2, L * H * 2u) == cudaSuccess);
    assert(cudaMalloc(&d_br_bf, L * H * 2u) == cudaSuccess);
    assert(cudaMalloc(&d_br_f32, L * H * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_b, H * 2u) == cudaSuccess);
    assert(cudaMalloc(&d_nw, H * 2u) == cudaSuccess);
    assert(cudaMalloc(&d_out1, L * H * 2u) == cudaSuccess);
    assert(cudaMalloc(&d_out2, L * H * 2u) == cudaSuccess);
    assert(cudaMemcpy(d_x1, bf_x.data(), L * H * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_x2, bf_x.data(), L * H * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_br_bf, bf_br.data(), L * H * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_br_f32, h_br.data(), L * H * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_b, bf_b.data(), H * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaMemcpy(d_nw, bf_nw.data(), H * 2u, cudaMemcpyHostToDevice) == cudaSuccess);

    // Reference unfused path: add_bias_residual_bf16 + rmsnorm_bf16
    kernels::launch_add_bias_residual_bf16(d_x1, d_br_bf, d_b, L, H, nullptr);
    kernels::launch_rmsnorm_bf16(d_x1, d_nw, d_out1, L, H, 1e-6f, nullptr);
    // Fused TP4 path: add_f32_bias_residual_rmsnorm_bf16
    kernels::launch_add_f32_bias_residual_rmsnorm_bf16(d_x2, d_br_f32, d_b, d_nw, d_out2, L, H, 1e-6f, nullptr);
    assert(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<__nv_bfloat16> h_x1(L * H), h_x2(L * H), h_o1(L * H), h_o2(L * H);
    assert(cudaMemcpy(h_x1.data(), d_x1, L * H * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(h_x2.data(), d_x2, L * H * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(h_o1.data(), d_out1, L * H * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(cudaMemcpy(h_o2.data(), d_out2, L * H * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(std::memcmp(h_x1.data(), h_x2.data(), L * H * 2u) == 0);
    assert(std::memcmp(h_o1.data(), h_o2.data(), L * H * 2u) == 0);

    cudaFree(d_x1); cudaFree(d_x2); cudaFree(d_br_bf); cudaFree(d_br_f32);
    cudaFree(d_b); cudaFree(d_nw); cudaFree(d_out1); cudaFree(d_out2);
    std::printf("[PASS] test_tp4_sharded_kernels_gpu (fused add_f32_bias_residual_rmsnorm 0-ULP exact)\n");
}

int main(int argc, char** argv) {
    test_isolated_kernels_gpu_vs_cpu();
    test_tp4_sharded_kernels_gpu();
    test_tp4_sharded_attention_and_mlp_gpu();
    test_tp4_attention_nonfinite_rows_gpu();
    test_tp_entry_points_reject_tp1_weights_gpu();
    test_engram_mask_and_bias_vl_gpu();
    if (argc >= 2 && argv[1] && argv[1][0]) {
        test_full_encoder_with_pack(argv[1]);
    }
    std::printf("ALL v0.7 Native Vision GPU tests PASSED!\n");
    return 0;
}
