// tests/test_glp_fused_gpu.cu — GB10 bit-exactness check for the opt-in DS41_GLP_FUSED
// FFN->next boundary kernel (`rt_glp_ffn_post_fold_premix_kernel`).
//
// Reference = the unfused GLP-on decode sequence of production:
//   rt_mhc_post_update_kernel<false> -> launch_ds41_glp_project_mhc4_mean_bf16 ->
//   rt_mhc_pre_mix_rmsnorm_kernel (BF16 norm + MXFP8 quant)
// Fused     = rt_glp_ffn_post_fold_premix_kernel (one launch).
// Every output byte (h4, x_norm, act_fp8, act_scale) must match bit for bit.
// Uses the same include preamble as src/ds41_tp4_runtime.cu so the kernels compile
// from the very same source files.
#include "ds41_tp4_runtime.hpp"
#include "ds41_fork_slot_reserve.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_block_verify_cuda.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_c1_decode.hpp"
#include "ds41_prefill_cdfp16_gate.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_decode_ar_overlap.hpp"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_dspark_int8_head.cuh"
#include "ds41_cert_head_tc_cuda.cuh"
#include "ds41_glp.hpp"
#include "kernels/ds41_glp.cu"
#include "ds41_hfd_fastweights_cuda.cuh"
#include "ds41_pb_cert_bv_cuda.cuh"
#include "ds41_router_l2_prefetch_cuda.cuh"
#include "ds41_pdl_fused_epilogue.cuh"
#include "ds41_dspark_fast_body.cuh"
#include "ds41_dspark_gumbel_1ag.cuh"
#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_predraft_compact.hpp"
#include "ds41_hybrid_toprace.hpp"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_ced_w2_slotbuf.cuh"
#include "ds41_ced_w2_tiled.cuh"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_pp_profile.cuh"
#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"
#include "ds41_engram_dedup.hpp"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"
#include "ds41_prefill_w2_resw2.cuh"
#include "ds41_prefill_w2_cdfp16_cuda.cuh"
#include "ds41_prefill_wob_canon4.cuh"
#include "ds41_prefill_superbatch.cuh"
#include "ds41_sharded_reads.cuh"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_wormhole_roce.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <math_constants.h>
#if defined(__linux__)
#include <dlfcn.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <utility>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
#include "src/runtime/02_env_flags.cuh"
#include "src/runtime/03_device_mem_mma.cuh"
#include "src/runtime/04_prefill_wire_philox.cuh"
#include "src/runtime/05_embed_mhc.cuh"
#include "src/runtime/05b_glp_fused.cuh"
#undef DS41_TP4_RUNTIME_TU
} // namespace
} // namespace ds41::runtime

#define GF_CHECK(expr)                                                                     \
    do {                                                                                   \
        cudaError_t err__ = (expr);                                                        \
        if (err__ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s (%s)\n", __FILE__, __LINE__, #expr, \
                         cudaGetErrorString(err__));                                       \
            std::exit(2);                                                                  \
        }                                                                                  \
    } while (0)

namespace {

constexpr int kH = ds41::kHiddenSize;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1ull) {}
    uint32_t u32() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return static_cast<uint32_t>(s >> 11); }
    float uni() { return static_cast<float>(u32() & 0xFFFFFFu) / 16777216.0f; }      // [0,1)
    float sym() { return 2.0f * uni() - 1.0f; }                                         // [-1,1)
    float gauss() { float a = 0.f; for (int i = 0; i < 4; ++i) a += sym(); return a; }  // ~N(0,1.33)
};

uint16_t f2bf(float f) { return ds41::glp::f32_to_bf16_rn_cpu(f); }

std::vector<float> unit_dir(Rng& r) {
    std::vector<float> v(kH);
    double n = 0.0;
    for (auto& x : v) { x = r.gauss(); n += static_cast<double>(x) * x; }
    const double inv = 1.0 / std::sqrt(n);
    for (auto& x : v) x = static_cast<float>(x * inv);
    return v;
}

template <class T>
T* dalloc(size_t n) { T* p = nullptr; GF_CHECK(cudaMalloc(&p, n * sizeof(T))); return p; }

struct Case { int M; int pattern; float alpha; uint64_t seed; };

// pattern 0: plain gaussian; 1: wide dynamic range (2^-24 .. 2^12); 2: row 0 all-zero + aligned dir;
// pattern 3: large-magnitude outliers; 4: direction orthogonal-ish sparse (few non-zeros)
size_t run_case(const Case& c, bool verbose) {
    const int M = c.M;
    Rng r(c.seed);
    std::vector<uint16_t> h4b(static_cast<size_t>(M) * 4 * kH);
    std::vector<float> sub(static_cast<size_t>(M) * kH), post(M * 4), comb(M * 16), pm(M * 4);
    std::vector<uint16_t> norm(kH);
    auto mag = [&](void) -> float {
        if (c.pattern == 1) return std::ldexp(1.0f, static_cast<int>(r.u32() % 37) - 24);
        if (c.pattern == 3) return (r.u32() % 97 == 0) ? 512.0f : 1.0f;
        return 1.0f;
    };
    for (auto& v : h4b) v = f2bf(r.gauss() * mag());
    for (auto& v : sub) v = r.gauss() * 0.5f * mag();
    for (auto& v : post) v = 2.0f * r.uni();
    for (auto& v : comb) v = r.uni();
    for (auto& v : pm) v = r.uni();
    for (auto& v : norm) v = f2bf(0.5f + r.uni());
    std::vector<float> dir = unit_dir(r);
    if (c.pattern == 4) {
        std::fill(dir.begin(), dir.end(), 0.0f);
        dir[r.u32() % kH] = 0.6f; dir[r.u32() % kH] = 0.8f;
    }
    if (c.pattern == 2) {
        for (int k = 0; k < 4 * kH; ++k) h4b[k] = 0;
        for (int k = 0; k < kH; ++k) sub[k] = 0.0f;
    }

    __nv_bfloat16* d_h4b = dalloc<__nv_bfloat16>(h4b.size());
    float* d_sub = dalloc<float>(sub.size());
    float* d_post = dalloc<float>(post.size());
    float* d_comb = dalloc<float>(comb.size());
    float* d_pm = dalloc<float>(pm.size());
    __nv_bfloat16* d_norm = dalloc<__nv_bfloat16>(kH);
    float* d_dir = dalloc<float>(kH);
    const size_t h4n = static_cast<size_t>(M) * 4 * kH, xn = static_cast<size_t>(M) * kH, scn = xn / 32;
    __nv_bfloat16 *d_h4_ref = dalloc<__nv_bfloat16>(h4n), *d_h4_f = dalloc<__nv_bfloat16>(h4n);
    __nv_bfloat16 *d_x_ref = dalloc<__nv_bfloat16>(xn), *d_x_f = dalloc<__nv_bfloat16>(xn);
    uint8_t *d_q_ref = dalloc<uint8_t>(xn), *d_q_f = dalloc<uint8_t>(xn);
    uint8_t *d_s_ref = dalloc<uint8_t>(scn), *d_s_f = dalloc<uint8_t>(scn);
    float *d_rs_ref = dalloc<float>(M), *d_rs_f = dalloc<float>(M);
    double* d_part = dalloc<double>(static_cast<size_t>(M) * 8);
    GF_CHECK(cudaMemcpy(d_h4b, h4b.data(), h4b.size() * 2, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_sub, sub.data(), sub.size() * 4, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_post, post.data(), post.size() * 4, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_comb, comb.data(), comb.size() * 4, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_pm, pm.data(), pm.size() * 4, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_norm, norm.data(), kH * 2, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_dir, dir.data(), kH * 4, cudaMemcpyHostToDevice));
    // Different poison patterns so an unwritten byte can never compare equal.
    GF_CHECK(cudaMemset(d_h4_ref, 0xA5, h4n * 2)); GF_CHECK(cudaMemset(d_h4_f, 0x5A, h4n * 2));
    GF_CHECK(cudaMemset(d_x_ref, 0xA5, xn * 2));   GF_CHECK(cudaMemset(d_x_f, 0x5A, xn * 2));
    GF_CHECK(cudaMemset(d_q_ref, 0xA5, xn));       GF_CHECK(cudaMemset(d_q_f, 0x5A, xn));
    GF_CHECK(cudaMemset(d_s_ref, 0xA5, scn));      GF_CHECK(cudaMemset(d_s_f, 0x5A, scn));
    GF_CHECK(cudaMemset(d_rs_ref, 0xA5, M * 4));   GF_CHECK(cudaMemset(d_rs_f, 0x5A, M * 4));

    using namespace ds41::runtime;
    const float eps = ds41::kRmsNormEps;
    // Reference: production unfused GLP-on sequence.
    rt_mhc_post_update_kernel<false><<<dim3((kH / 8 + 255) / 256, M), 256>>>(
        d_h4b, d_sub, d_post, d_comb, d_h4_ref, M, kH);
    GF_CHECK(cudaGetLastError());
    std::vector<uint16_t> h4_post(h4n);
    GF_CHECK(cudaMemcpy(h4_post.data(), d_h4_ref, h4n * 2, cudaMemcpyDeviceToHost));
    GF_CHECK(ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(d_h4_ref, d_dir, M, kH, c.alpha, nullptr));
    rt_mhc_pre_mix_rmsnorm_kernel<<<M, 256>>>(
        d_h4_ref, d_pm, d_norm, ds41::pack::DTYPE_BF16, d_x_ref, M, kH, eps, d_q_ref, d_s_ref);
    rt_mhc_rsqrt_kernel<<<M, 256>>>(d_h4_ref, d_rs_ref, M, 4 * kH, eps); // Layer L+1 deferred rsqrt
    GF_CHECK(cudaGetLastError());
    // Fused.
    rt_glp_ffn_post_fold_premix_kernel<<<M, 256>>>(
        d_h4b, d_sub, d_post, d_comb, d_h4_f, d_dir, c.alpha, d_pm, d_norm, d_x_f, d_q_f, d_s_f, M, eps);
    rt_glp_rsqrt_part_kernel<<<dim3(8, M), 32>>>(d_h4_f, d_part, M);
    rt_glp_rsqrt_final_kernel<<<(M + 127) / 128, 128>>>(d_part, d_rs_f, M, eps);
    GF_CHECK(cudaGetLastError());
    GF_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> a(h4n), b(h4n), xa(xn), xb(xn);
    std::vector<uint8_t> qa(xn), qb(xn), sa(scn), sb(scn);
    GF_CHECK(cudaMemcpy(a.data(), d_h4_ref, h4n * 2, cudaMemcpyDeviceToHost));
    GF_CHECK(cudaMemcpy(b.data(), d_h4_f, h4n * 2, cudaMemcpyDeviceToHost));
    GF_CHECK(cudaMemcpy(xa.data(), d_x_ref, xn * 2, cudaMemcpyDeviceToHost));
    GF_CHECK(cudaMemcpy(xb.data(), d_x_f, xn * 2, cudaMemcpyDeviceToHost));
    GF_CHECK(cudaMemcpy(qa.data(), d_q_ref, xn, cudaMemcpyDeviceToHost));
    GF_CHECK(cudaMemcpy(qb.data(), d_q_f, xn, cudaMemcpyDeviceToHost));
    GF_CHECK(cudaMemcpy(sa.data(), d_s_ref, scn, cudaMemcpyDeviceToHost));
    GF_CHECK(cudaMemcpy(sb.data(), d_s_f, scn, cudaMemcpyDeviceToHost));
    size_t diff = 0, folded = 0;
    for (size_t i = 0; i < h4n; ++i) { diff += (a[i] != b[i]); folded += (a[i] != h4_post[i]); }
    for (size_t i = 0; i < xn; ++i) diff += (xa[i] != xb[i]) + (qa[i] != qb[i]);
    for (size_t i = 0; i < scn; ++i) diff += (sa[i] != sb[i]);
    std::vector<uint32_t> ra(M), rb(M);
    GF_CHECK(cudaMemcpy(ra.data(), d_rs_ref, M * 4, cudaMemcpyDeviceToHost));
    GF_CHECK(cudaMemcpy(rb.data(), d_rs_f, M * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < M; ++i) diff += (ra[i] != rb[i]);
    if (verbose || diff) {
        std::printf("  M=%3d pattern=%d alpha=%.3g seed=%llu: diff=%zu (h4 elems changed by fold: %zu)\n",
                    M, c.pattern, c.alpha, static_cast<unsigned long long>(c.seed), diff, folded);
    }
    if (c.pattern != 2 && c.alpha != 0.0f && folded == 0) {
        std::fprintf(stderr, "FAIL: fold had no effect (test would be vacuous)\n");
        std::exit(3);
    }
    void* bufs[] = {d_h4b, d_sub, d_post, d_comb, d_pm, d_norm, d_dir, d_h4_ref, d_h4_f, d_x_ref, d_x_f,
                    d_q_ref, d_q_f, d_s_ref, d_s_f, d_rs_ref, d_rs_f, d_part};
    for (void* p : bufs) GF_CHECK(cudaFree(p));
    return diff;
}

// Times both sequences as CUDA Graphs (as in decode replay): 3 launches vs 1 launch.
void bench(int M) {
    using namespace ds41::runtime;
    Rng r(777u + static_cast<uint64_t>(M));
    const size_t h4n = static_cast<size_t>(M) * 4 * kH, xn = static_cast<size_t>(M) * kH;
    std::vector<uint16_t> h4b(h4n); for (auto& v : h4b) v = f2bf(r.gauss());
    std::vector<float> sub(xn); for (auto& v : sub) v = r.gauss();
    std::vector<float> post(M * 4, 0.5f), comb(M * 16, 0.25f), pm(M * 4, 0.25f);
    std::vector<uint16_t> norm(kH, f2bf(1.0f));
    std::vector<float> dir = unit_dir(r);
    __nv_bfloat16* d_h4b = dalloc<__nv_bfloat16>(h4n); float* d_sub = dalloc<float>(xn);
    float* d_post = dalloc<float>(M * 4); float* d_comb = dalloc<float>(M * 16); float* d_pm = dalloc<float>(M * 4);
    __nv_bfloat16* d_norm = dalloc<__nv_bfloat16>(kH); float* d_dir = dalloc<float>(kH);
    __nv_bfloat16* d_h4 = dalloc<__nv_bfloat16>(h4n); __nv_bfloat16* d_x = dalloc<__nv_bfloat16>(xn);
    uint8_t* d_q = dalloc<uint8_t>(xn); uint8_t* d_s = dalloc<uint8_t>(xn / 32);
    float* d_rs = dalloc<float>(M);
    double* d_part = dalloc<double>(static_cast<size_t>(M) * 8);
    GF_CHECK(cudaMemcpy(d_h4b, h4b.data(), h4n * 2, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_sub, sub.data(), xn * 4, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_post, post.data(), post.size() * 4, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_comb, comb.data(), comb.size() * 4, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_pm, pm.data(), pm.size() * 4, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_norm, norm.data(), kH * 2, cudaMemcpyHostToDevice));
    GF_CHECK(cudaMemcpy(d_dir, dir.data(), kH * 4, cudaMemcpyHostToDevice));
    cudaStream_t st; GF_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const float eps = ds41::kRmsNormEps;
    constexpr int kReps = 20; // 20 boundaries per graph, like a decode segment
    auto capture = [&](int fused) {
        cudaGraph_t g; cudaGraphExec_t ge;
        GF_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        for (int k = 0; k < kReps; ++k) {
            if (fused == 2) {
                rt_mhc_post_update_kernel<false><<<dim3((kH / 8 + 255) / 256, M), 256, 0, st>>>(
                    d_h4b, d_sub, d_post, d_comb, d_h4, M, kH);
            } else if (fused == 3) {
                (void)ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(d_h4, d_dir, M, kH, 1.0f, st);
            } else if (fused == 4) {
                rt_mhc_pre_mix_rmsnorm_kernel<<<M, 256, 0, st>>>(
                    d_h4, d_pm, d_norm, ds41::pack::DTYPE_BF16, d_x, M, kH, eps, d_q, d_s);
            } else if (fused == 5) {
                rt_mhc_rsqrt_kernel<<<M, 256, 0, st>>>(d_h4, d_rs, M, 4 * kH, eps);
            } else if (fused == 7) {
                rt_glp_rsqrt_part_kernel<<<dim3(8, M), 32, 0, st>>>(d_h4, d_part, M);
                rt_glp_rsqrt_final_kernel<<<(M + 127) / 128, 128, 0, st>>>(d_part, d_rs, M, eps);
            } else if (fused == 6) {
                (void)ds41::cuda::launch_ds41_glp_project_rows_f32_bf16canon(d_sub, d_dir, M, kH, 1.0f, st);
            } else if (fused == 1) {
                rt_glp_ffn_post_fold_premix_kernel<<<M, 256, 0, st>>>(
                    d_h4b, d_sub, d_post, d_comb, d_h4, d_dir, 1.0f, d_pm, d_norm, d_x, d_q, d_s, M, eps);
            } else {
                rt_mhc_post_update_kernel<false><<<dim3((kH / 8 + 255) / 256, M), 256, 0, st>>>(
                    d_h4b, d_sub, d_post, d_comb, d_h4, M, kH);
                (void)ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(d_h4, d_dir, M, kH, 1.0f, st);
                rt_mhc_pre_mix_rmsnorm_kernel<<<M, 256, 0, st>>>(
                    d_h4, d_pm, d_norm, ds41::pack::DTYPE_BF16, d_x, M, kH, eps, d_q, d_s);
            }
        }
        GF_CHECK(cudaStreamEndCapture(st, &g));
        GF_CHECK(cudaGraphInstantiate(&ge, g, 0));
        GF_CHECK(cudaGraphDestroy(g));
        return ge;
    };
    cudaGraphExec_t g_ref = capture(false), g_fused = capture(true);
    cudaEvent_t e0, e1; GF_CHECK(cudaEventCreate(&e0)); GF_CHECK(cudaEventCreate(&e1));
    auto time_graph = [&](cudaGraphExec_t ge) {
        for (int i = 0; i < 20; ++i) GF_CHECK(cudaGraphLaunch(ge, st));
        GF_CHECK(cudaStreamSynchronize(st));
        constexpr int kIters = 300;
        GF_CHECK(cudaEventRecord(e0, st));
        for (int i = 0; i < kIters; ++i) GF_CHECK(cudaGraphLaunch(ge, st));
        GF_CHECK(cudaEventRecord(e1, st));
        GF_CHECK(cudaEventSynchronize(e1));
        float ms = 0.f; GF_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return 1000.0 * ms / (kIters * kReps); // us per boundary
    };
    double ref_us = 0, fused_us = 0;
    for (int rep = 0; rep < 3; ++rep) { ref_us += time_graph(g_ref); fused_us += time_graph(g_fused); }
    ref_us /= 3; fused_us /= 3;
    double part[6] = {0, 0, 0, 0, 0, 0};
    for (int k = 0; k < 6; ++k) {
        cudaGraphExec_t gp = capture(2 + k);
        part[k] = time_graph(gp);
        GF_CHECK(cudaGraphExecDestroy(gp));
    }
    std::printf("  bench M=%3d: unfused 3 launches %.2f us (post %.2f, fold %.2f, premix %.2f alone), "
                "fused 1 launch %.2f us, saved %.2f us per GLP layer\n",
                M, ref_us, part[0], part[1], part[2], fused_us, ref_us - fused_us);
    std::printf("               deferred rsqrt: rt_mhc_rsqrt_kernel %.2f us -> exact 8-CTA twin %.2f us "
                "(context: GLP o_proj kernel %.2f us)\n", part[3], part[5], part[4]);
    GF_CHECK(cudaGraphExecDestroy(g_ref)); GF_CHECK(cudaGraphExecDestroy(g_fused));
    GF_CHECK(cudaEventDestroy(e0)); GF_CHECK(cudaEventDestroy(e1)); GF_CHECK(cudaStreamDestroy(st));
    void* bufs[] = {d_h4b, d_sub, d_post, d_comb, d_pm, d_norm, d_dir, d_h4, d_x, d_q, d_s, d_rs, d_part};
    for (void* p : bufs) GF_CHECK(cudaFree(p));
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
        for (int M : {1, 2, 3, 4, 5, 6, 7, 8, 9, 16}) bench(M);
        return 0;
    }
    const int rounds = (argc > 1) ? std::atoi(argv[1]) : 40;
    const int Ms[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 33, 64, 128};
    const float alphas[] = {1.0f, 0.65f, 8.0f, 0.0f};
    size_t total = 0, cases = 0, rows = 0;
    uint64_t seed = 1;
    for (int rd = 0; rd < rounds; ++rd) {
        for (int M : Ms) {
            for (int pat = 0; pat < 5; ++pat) {
                const float alpha = alphas[(rd + pat) % 4];
                total += run_case(Case{M, pat, alpha, seed++}, rd == 0 && pat == 0);
                ++cases;
                rows += static_cast<size_t>(M);
            }
        }
    }
    std::printf("test_glp_fused_gpu: %zu cases, %zu rows, %zu differing bytes/elements\n", cases, rows, total);
    if (total != 0) {
        std::printf("FAIL\n");
        return 1;
    }
    std::printf("PASS (0-ULP: h4, x_norm, act_fp8, act_scale, mhc_rsqrt)\n");
    return 0;
}
