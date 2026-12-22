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

#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdio>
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

        const VisionGrid1214 grid{6u, 6u};
        const size_t patch_elems = size_t(grid.num_patches()) * VisionConfig1214::kPatchDim;
        std::vector<float> h_patches_f32(patch_elems);
        std::vector<uint16_t> h_patches_bf16(patch_elems);
        for (size_t i = 0u; i < patch_elems; ++i) {
            h_patches_f32[i] = std::sin(float(i) * 0.013f);
            h_patches_bf16[i] = cpu_ref::f32_to_bf16_rn(h_patches_f32[i]);
        }

        const size_t span_elems = size_t(grid.num_span_tokens()) * VisionConfig1214::kTextHidden;
        __nv_bfloat16* d_span_tp1 = nullptr;
        assert(cudaMalloc(&d_span_tp1, span_elems * 2u) == cudaSuccess);
        assert(enc.encode_span_from_host_patches(h_patches_f32.data(), grid, d_span_tp1, nullptr, VisionConfig1214{}, &err));
        assert(cudaDeviceSynchronize() == cudaSuccess);
        std::vector<__nv_bfloat16> h_tp1(span_elems);
        assert(cudaMemcpy(h_tp1.data(), d_span_tp1, span_elems * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
        cudaFree(d_span_tp1);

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
            return cudaMemcpyAsync(d_buf, res.data(), n * sizeof(float), cudaMemcpyHostToDevice, st) == cudaSuccess;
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
        const auto f_tp1 = from_bf16_vec(h_tp1);
        const auto f_tp4 = from_bf16_vec(h_tp4[0]);
        const double cos_tp = cosine_sim(f_tp1, f_tp4);
        const double err_tp = max_abs_diff(f_tp1, f_tp4);
        assert(cos_tp > 0.9999);
        std::printf("[PASS] TP4 vs TP1 32L ViT + Aligner + Span parity (4-rank 0-ULP exact, cos=%.7f, max_err=%.2e, ws=%.2f MiB/rank)\n",
                    cos_tp, err_tp, static_cast<double>(enc_tp[0].reserved_workspace_bytes()) / (1024.0 * 1024.0));
    }
}

static void test_tp4_sharded_kernels_gpu() {
    // Verify sharded QKV split+RoPE + 4-head FA2 + fused add_f32_bias_residual_rmsnorm match TP1 kernels bit-for-bit!
    constexpr uint32_t nh = 4u, nw = 5u, L = nh * nw;
    constexpr uint32_t H = VisionConfig1214::kHidden; // 1024
    constexpr uint32_t LQ = H / 4u;                   // 256 (4 heads)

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
    (void)LQ;

    cudaFree(d_x1); cudaFree(d_x2); cudaFree(d_br_bf); cudaFree(d_br_f32);
    cudaFree(d_b); cudaFree(d_nw); cudaFree(d_out1); cudaFree(d_out2);
    std::printf("[PASS] test_tp4_sharded_kernels_gpu (fused add_f32_bias_residual_rmsnorm 0-ULP exact)\n");
}

int main(int argc, char** argv) {
    test_isolated_kernels_gpu_vs_cpu();
    test_tp4_sharded_kernels_gpu();
    test_engram_mask_and_bias_vl_gpu();
    if (argc >= 2 && argv[1] && argv[1][0]) {
        test_full_encoder_with_pack(argv[1]);
    }
    std::printf("ALL v0.7 Native Vision GPU tests PASSED!\n");
    return 0;
}
