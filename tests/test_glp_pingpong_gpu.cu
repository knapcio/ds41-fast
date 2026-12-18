// tests/test_glp_pingpong_gpu.cu — GB10 bit checks for GLP `hc_fold_pre_engram` in ping-pong prefill.
//
// Boundary of one microbatch between layer L-1 and layer L, as forward_prefill_pingpong_range runs it:
//   o_proj projection (Site B) -> FFN post-update + fold (Site A) -> standalone Attention pre-mix.
//  1. fused      rt_glp_pp_post_update_fold_kernel == rt_mhc_post_update_skip_h4b_kernel + the
//                single-batch GLP fold launcher, contiguous and banded FFN input, all alphas;
//                alpha 0 == the plain post-update.
//  2. alpha 0    split boundary (post-update + pre-mix<2>) == stock fused boundary (pre-mix<1>),
//                so an alpha-0 vector, or an unsteered layer, has the bits of a run without GLP.
//  2b. o_proj    one coefficient per row (ds41_glp_row_scale_bf16) applied on load by the Attention->FFN
//                kernel (P21B MODE 0, GLP_SUB) and by the post-update + fold == rows projected in place.
//  3. half/row   every row of halves A and B, on every rank, for cold, resumed and small chunks has
//                the bits of the same row computed alone in another batch.
// `bench` prints the cost per layer at the 16K split. Kernels come from the production sources.
#include "ds41_tp4_runtime.hpp"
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

// Named, not anonymous: kernels in two visible anonymous namespaces make the nvcc stubs ambiguous.
namespace glp_pp_test {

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


using namespace ds41::runtime;

template <class T>
T* upload(const std::vector<T>& v) { T* p = dalloc<T>(v.size()); GF_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
__nv_bfloat16* upload_bf(const std::vector<uint16_t>& v) { return reinterpret_cast<__nv_bfloat16*>(upload(v)); }

// Gathers rows of a device pool: dst[i] = pool[idx[i]], row size in 4-byte words.
__global__ void gather_rows_kernel(const uint32_t* __restrict__ pool, uint32_t* __restrict__ dst,
                                   const int* __restrict__ idx, int rows, size_t words) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= rows) return;
    for (size_t w = threadIdx.x; w < words; w += blockDim.x)
        dst[static_cast<size_t>(i) * words + w] = pool[static_cast<size_t>(idx[i]) * words + w];
}
// Counts rows i whose words differ from ref[idx[i]].
__global__ void compare_rows_kernel(const uint32_t* __restrict__ ref, const uint32_t* __restrict__ got,
                                    const int* __restrict__ idx, int rows, size_t words, unsigned long long* bad) {
    const int i = static_cast<int>(blockIdx.x);
    if (i >= rows) return;
    unsigned long long n = 0;
    for (size_t w = threadIdx.x; w < words; w += blockDim.x)
        n += ref[static_cast<size_t>(idx[i]) * words + w] != got[static_cast<size_t>(i) * words + w];
    if (n) atomicAdd(bad, n);
}

// Layer state of `rows` microbatch rows: inputs and outputs of the boundary.
struct Rows {
    int cap = 0;
    __nv_bfloat16 *h4, *attn, *ffn, *x;
    float *apost, *acomb, *fpost, *fcomb, *pm, *pm_next;
    uint8_t *q, *s;
    explicit Rows(int n) : cap(n) {
        const size_t r = static_cast<size_t>(n);
        h4 = dalloc<__nv_bfloat16>(r * 4 * kH); attn = dalloc<__nv_bfloat16>(r * kH); ffn = dalloc<__nv_bfloat16>(r * kH);
        x = dalloc<__nv_bfloat16>(r * kH); apost = dalloc<float>(r * 4); acomb = dalloc<float>(r * 16);
        fpost = dalloc<float>(r * 4); fcomb = dalloc<float>(r * 16); pm = dalloc<float>(r * 4);
        pm_next = dalloc<float>(r * 4); q = dalloc<uint8_t>(r * kH); s = dalloc<uint8_t>(r * kH / 32);
    }
    ~Rows() {
        for (void* p : {(void*)h4, (void*)attn, (void*)ffn, (void*)x, (void*)apost, (void*)acomb, (void*)fpost,
                        (void*)fcomb, (void*)pm, (void*)pm_next, (void*)q, (void*)s}) GF_CHECK(cudaFree(p));
    }
    Rows(const Rows&) = delete;
};

struct Fields { uint32_t* p; size_t words; };
std::vector<Fields> in_fields(Rows& r) {
    auto u = [](void* p) { return static_cast<uint32_t*>(p); };
    return {{u(r.h4), 2u * kH}, {u(r.attn), kH / 2u}, {u(r.ffn), kH / 2u}, {u(r.apost), 4}, {u(r.acomb), 16},
            {u(r.fpost), 4}, {u(r.fcomb), 16}, {u(r.pm), 4}};
}
std::vector<Fields> out_fields(Rows& r) { // post/comb are overwritten by the next pre-mix
    auto u = [](void* p) { return static_cast<uint32_t*>(p); };
    return {{u(r.h4), 2u * kH}, {u(r.x), kH / 2u}, {u(r.q), kH / 4u}, {u(r.s), kH / 128u},
            {u(r.pm_next), 4}, {u(r.apost), 4}, {u(r.acomb), 16}};
}
void load_rows(Rows& pool, Rows& dst, const std::vector<int>& idx) {
    int* d_idx = upload(idx);
    auto a = in_fields(pool), b = in_fields(dst);
    const int n = static_cast<int>(idx.size());
    for (size_t f = 0; f < a.size(); ++f) gather_rows_kernel<<<n, 256>>>(a[f].p, b[f].p, d_idx, n, a[f].words);
    GF_CHECK(cudaMemset(dst.x, 0x5A, static_cast<size_t>(dst.cap) * kH * 2)); // unwritten outputs never match
    GF_CHECK(cudaMemset(dst.q, 0x5A, static_cast<size_t>(dst.cap) * kH));
    GF_CHECK(cudaMemset(dst.s, 0x5A, static_cast<size_t>(dst.cap) * kH / 32));
    GF_CHECK(cudaMemset(dst.pm_next, 0x5A, static_cast<size_t>(dst.cap) * 16));
    GF_CHECK(cudaDeviceSynchronize()); GF_CHECK(cudaFree(d_idx));
}
unsigned long long diff_rows(Rows& ref, Rows& got, const std::vector<int>& idx) {
    int* d_idx = upload(idx);
    auto* bad = dalloc<unsigned long long>(1); GF_CHECK(cudaMemset(bad, 0, 8));
    auto a = out_fields(ref), b = out_fields(got);
    const int n = static_cast<int>(idx.size());
    for (size_t f = 0; f < a.size(); ++f) compare_rows_kernel<<<n, 256>>>(a[f].p, b[f].p, d_idx, n, a[f].words, bad);
    unsigned long long h = 0; GF_CHECK(cudaMemcpy(&h, bad, 8, cudaMemcpyDeviceToHost));
    GF_CHECK(cudaFree(d_idx)); GF_CHECK(cudaFree(bad));
    return h;
}

struct Layer { float* dir; uint4* hilo; float* scale; float* base; __nv_bfloat16* norm; __nv_bfloat16* scratch; };
Layer make_layer(Rng& r) {
    Layer l{};
    l.dir = upload(unit_dir(r));
    std::vector<float> fn(static_cast<size_t>(24) * 4 * kH), sc(3), base(24);
    for (auto& v : fn) v = r.gauss() * 0.02f;
    for (auto& v : sc) v = 0.5f + 0.25f * r.uni();
    for (auto& v : base) v = r.gauss() * 0.2f;
    std::vector<uint16_t> nw(kH); for (auto& v : nw) v = f2bf(0.5f + r.uni());
    float* d_fn = upload(fn);
    l.hilo = dalloc<uint4>(static_cast<size_t>(kH / 64) * 2304u);
    rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<kH / 64, 256>>>(d_fn, l.hilo, kH);
    l.scale = upload(sc); l.base = upload(base); l.norm = upload_bf(nw);
    l.scratch = dalloc<__nv_bfloat16>(static_cast<size_t>(128) * 16 * kH);
    GF_CHECK(cudaDeviceSynchronize()); GF_CHECK(cudaFree(d_fn));
    return l;
}
void fill_pool(Rows& p, Rng& r) {
    const size_t n = static_cast<size_t>(p.cap);
    auto bf = [&](size_t k, float s) { std::vector<uint16_t> v(k); for (auto& e : v) e = f2bf(r.gauss() * s * ((r.u32() % 211 == 0) ? 64.0f : 1.0f)); return v; };
    auto fl = [&](size_t k, float s) { std::vector<float> v(k); for (auto& e : v) e = r.uni() * s; return v; };
    auto put = [&](void* d, const void* h, size_t b) { GF_CHECK(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice)); };
    auto h4 = bf(n * 4 * kH, 1.0f), at = bf(n * kH, 0.5f), ff = bf(n * kH, 0.5f);
    // Row 0: all zero with negative zeros, so the fold sees scale == 0 and must keep the sign bits.
    for (size_t k = 0; k < 4u * kH; ++k) h4[k] = (k % 3) ? 0x8000u : 0u;
    for (size_t k = 0; k < static_cast<size_t>(kH); ++k) at[k] = ff[k] = 0x8000u;
    put(p.h4, h4.data(), h4.size() * 2); put(p.attn, at.data(), at.size() * 2); put(p.ffn, ff.data(), ff.size() * 2);
    auto a = fl(n * 4, 2.0f), b = fl(n * 16, 0.5f), c = fl(n * 4, 2.0f), d = fl(n * 16, 0.5f), e = fl(n * 4, 0.5f);
    put(p.apost, a.data(), a.size() * 4); put(p.acomb, b.data(), b.size() * 4); put(p.fpost, c.data(), c.size() * 4);
    put(p.fcomb, d.data(), d.size() * 4); put(p.pm, e.data(), e.size() * 4);
}

int g_write_x = 1; // need_x_norm: 1 on KV and index source layers only

// Standalone / stock-fused Attention pre-mix, same arguments as run_mb_prev_ffn_post_and_attn_pre.
template <int MODE>
void premix(const Layer& l, Rows& r, int off, int m, cudaStream_t st = nullptr) {
    const size_t o = static_cast<size_t>(off);
    const int g = ds41_mhc_p13e_grid(m, 48, g_write_x);
    const bool one = MODE == 1;
    rt_mhc_p21b_128t_kernel<MODE><<<g, 128, 0, st>>>(
        r.h4 + o * 4 * kH, one ? r.attn + o * kH : nullptr, one ? r.apost + o * 4 : nullptr, one ? r.acomb + o * 16 : nullptr,
        one ? r.ffn + o * kH : nullptr, one ? r.fpost + o * 4 : nullptr, one ? r.fcomb + o * 16 : nullptr,
        r.pm + o * 4, l.hilo, l.scale, ds41::pack::DTYPE_F32, l.base, ds41::pack::DTYPE_F32, l.norm,
        nullptr, r.pm_next + o * 4, r.apost + o * 4, r.acomb + o * 16, l.scratch, r.x + o * kH,
        r.q + o * kH, r.s + o * (kH / 32), nullptr, m, kH, ds41::kRmsNormEps, g_write_x, false, 0, one ? m : 0);
}
void post_update(Rows& r, int off, int m, cudaStream_t st = nullptr) {
    const size_t o = static_cast<size_t>(off);
    rt_mhc_post_update_skip_h4b_kernel<<<dim3((kH / 8 + 255) / 256, m), 256, 0, st>>>(
        r.h4 + o * 4 * kH, r.attn + o * kH, r.apost + o * 4, r.acomb + o * 16, r.ffn + o * kH,
        r.fpost + o * 4, r.fcomb + o * 16, m, kH, 0, m);
}
void post_fold(const Layer& l, Rows& r, int off, int m, float alpha, cudaStream_t st = nullptr) {
    const size_t o = static_cast<size_t>(off);
    rt_glp_pp_post_update_fold_kernel<<<m, 256, 0, st>>>(
        r.h4 + o * 4 * kH, r.attn + o * kH, r.apost + o * 4, r.acomb + o * 16, r.ffn + o * kH,
        r.fpost + o * 4, r.fcomb + o * 16, l.dir, alpha, m, 0, m);
}
void oproj(const Layer& l, Rows& r, int off, int m, float alpha, cudaStream_t st = nullptr) {
    GF_CHECK(ds41::cuda::launch_ds41_glp_project_rows_bf16(r.attn + static_cast<size_t>(off) * kH, l.dir, m, kH, alpha, st));
}
// Deferred o_proj: coefficient only, applied by the readers of `attn`.
float* g_coef = nullptr; // [16384]
void oproj_coef(const Layer& l, Rows& r, int off, int m, float alpha, cudaStream_t st = nullptr) {
    ds41::cuda::ds41_glp_row_scale_bf16<kH><<<m, 256, 0, st>>>(r.attn + static_cast<size_t>(off) * kH, l.dir, alpha, g_coef + off);
}
void post_fold_deferred(const Layer& l, Rows& r, int off, int m, float alpha, cudaStream_t st = nullptr) {
    const size_t o = static_cast<size_t>(off);
    rt_glp_pp_post_update_fold_kernel<<<m, 256, 0, st>>>(
        r.h4 + o * 4 * kH, r.attn + o * kH, r.apost + o * 4, r.acomb + o * 16, r.ffn + o * kH,
        r.fpost + o * 4, r.fcomb + o * 16, l.dir, alpha, m, 0, m, g_coef + off);
}
// Attention post-update + FFN pre-mix (production: launch_ffn_mhc_p21b). Outputs go to the pre-mix fields.
template <bool DEFER, bool GLP>
void attn_to_ffn(const Layer& l, Rows& r, int off, int m, float* inv, uint8_t* packed, cudaStream_t st = nullptr) {
    const size_t o = static_cast<size_t>(off);
    const int g = ds41_mhc_p13e_grid(m, 48, 1);
    rt_mhc_p21b_128t_kernel<0, DEFER, GLP><<<g, 128, 0, st>>>(
        r.h4 + o * 4 * kH, r.attn + o * kH, r.apost + o * 4, r.acomb + o * 16, nullptr, nullptr, nullptr,
        r.pm + o * 4, l.hilo, l.scale, ds41::pack::DTYPE_F32, l.base, ds41::pack::DTYPE_F32, l.norm, nullptr,
        r.pm_next + o * 4, r.fpost + o * 4, r.fcomb + o * 16, l.scratch, r.x + o * kH,
        r.q + o * kH, r.s + o * (kH / 32), packed, m, kH, ds41::kRmsNormEps, 1, true, 0, 0,
        ds41::prefill_p21b::kMoeAgRowBytes, inv, GLP ? l.dir : nullptr, GLP ? g_coef + off : nullptr);
}
bool g_deferred = false;
void glp_boundary(const Layer& l, Rows& r, int off, int m, float alpha) {
    if (m <= 0) return;
    if (g_deferred) { oproj_coef(l, r, off, m, alpha); post_fold_deferred(l, r, off, m, alpha); }
    else { oproj(l, r, off, m, alpha); post_fold(l, r, off, m, alpha); }
    premix<2>(l, r, off, m);
    GF_CHECK(cudaGetLastError());
}

std::vector<int> iota_idx(int n) { std::vector<int> v(n); for (int i = 0; i < n; ++i) v[i] = i; return v; }

// 1. Fused kernel vs post-update + fold launcher (h4 only), contiguous and banded FFN input.
unsigned long long test_fused(const Layer& l, Rows& pool, size_t* cases) {
    unsigned long long bad = 0;
    auto* d_bad = dalloc<unsigned long long>(1);
    for (int m : {1, 3, 33, 256, 257, 512}) {
        const auto idx = iota_idx(m);
        int* d_idx = upload(idx);
        Rows a(m), b(m);
        for (float alpha : {1.0f, 0.65f, 8.0f, 0.0f}) for (int cols : {0, 1280, 1024, 2560, 512}) {
            load_rows(pool, a, idx); load_rows(pool, b, idx);
            post_update(a, 0, m);
            GF_CHECK(ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(a.h4, l.dir, m, kH, alpha, nullptr));
            // Banded layout [bands, row_stride, cols] with padding rows, as Mode 1 leaves it.
            const int row_stride = cols ? m + 2 : m;
            __nv_bfloat16* sub = b.ffn;
            std::vector<uint16_t> src(static_cast<size_t>(m) * kH);
            GF_CHECK(cudaMemcpy(src.data(), a.ffn, src.size() * 2, cudaMemcpyDeviceToHost));
            if (cols) {
                std::vector<uint16_t> banded(static_cast<size_t>(row_stride) * kH, 0x7FC0u); // NaN padding
                for (int i = 0; i < m; ++i) for (int d = 0; d < kH; ++d)
                    banded[(static_cast<size_t>(d / cols) * row_stride + i) * cols + d % cols] = src[static_cast<size_t>(i) * kH + d];
                sub = upload_bf(banded);
            }
            rt_glp_pp_post_update_fold_kernel<<<m, 256>>>(b.h4, b.attn, b.apost, b.acomb, sub, b.fpost, b.fcomb,
                                                          l.dir, alpha, m, cols, row_stride);
            GF_CHECK(cudaGetLastError());
            GF_CHECK(cudaMemset(d_bad, 0, 8));
            compare_rows_kernel<<<m, 256>>>(reinterpret_cast<uint32_t*>(a.h4), reinterpret_cast<uint32_t*>(b.h4), d_idx, m, 2u * kH, d_bad);
            unsigned long long h = 0; GF_CHECK(cudaMemcpy(&h, d_bad, 8, cudaMemcpyDeviceToHost));
            if (h) std::printf("  fused M=%d alpha=%g cols=%d: %llu differing words\n", m, alpha, cols, h);
            bad += h; ++*cases;
            if (cols) GF_CHECK(cudaFree(sub));
        }
        GF_CHECK(cudaFree(d_idx));
    }
    GF_CHECK(cudaFree(d_bad));
    return bad;
}

// 2. alpha 0 (GLP kernels run with alpha 0, and the launchers skipped) == stock fused boundary.
unsigned long long test_alpha0(const Layer& l, Rows& pool, size_t* cases) {
    unsigned long long bad = 0;
    for (int m : {512, 997}) {
        const auto idx = iota_idx(m);
        Rows stock(m), split(m), zero(m), steered(m);
        for (Rows* r : {&stock, &split, &zero, &steered}) load_rows(pool, *r, idx);
        premix<1>(l, stock, 0, m);
        post_update(split, 0, m); premix<2>(l, split, 0, m);
        glp_boundary(l, zero, 0, m, 0.0f);
        glp_boundary(l, steered, 0, m, 1.0f);
        GF_CHECK(cudaGetLastError());
        const auto d1 = diff_rows(stock, split, idx), d2 = diff_rows(stock, zero, idx), d3 = diff_rows(stock, steered, idx);
        std::printf("  alpha0 M=%d: split-vs-stock %llu, alpha0-vs-stock %llu, alpha1-vs-stock %llu words\n", m, d1, d2, d3);
        if (d3 == 0) { std::fprintf(stderr, "FAIL: steering had no effect (vacuous)\n"); std::exit(3); }
        bad += d1 + d2; *cases += 2;
    }
    return bad;
}

// 2b. Deferred o_proj == in-place o_proj in both readers. Row 0 has a zero dot (signed zeros kept).
template <bool DEFER>
unsigned long long attn_case(const Layer& l, Rows& pool, int m, float alpha) {
    const auto idx = iota_idx(m);
    Rows a(m), b(m);
    load_rows(pool, a, idx); load_rows(pool, b, idx);
    float *ia = dalloc<float>(m), *ib = dalloc<float>(m);
    const size_t pk = static_cast<size_t>(m) * ds41::prefill_p21b::kMoeAgRowBytes;
    uint8_t *pa = dalloc<uint8_t>(pk), *pb = dalloc<uint8_t>(pk);
    for (void* p : {(void*)ia, (void*)ib}) GF_CHECK(cudaMemset(p, 0, static_cast<size_t>(m) * 4));
    GF_CHECK(cudaMemset(pa, 0, pk)); GF_CHECK(cudaMemset(pb, 0, pk));
    oproj(l, a, 0, m, alpha);      attn_to_ffn<DEFER, false>(l, a, 0, m, ia, pa);
    oproj_coef(l, b, 0, m, alpha); attn_to_ffn<DEFER, true>(l, b, 0, m, ib, pb);
    GF_CHECK(cudaGetLastError()); GF_CHECK(cudaDeviceSynchronize());
    unsigned long long bad = 0;
    auto cmp = [&](const void* x, const void* y, size_t n) {
        std::vector<uint8_t> hx(n), hy(n);
        GF_CHECK(cudaMemcpy(hx.data(), x, n, cudaMemcpyDeviceToHost)); GF_CHECK(cudaMemcpy(hy.data(), y, n, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < n; ++i) bad += hx[i] != hy[i];
    };
    const size_t n = static_cast<size_t>(m);
    cmp(a.x, b.x, n * kH * 2); cmp(a.q, b.q, n * kH); cmp(a.s, b.s, n * kH / 32); cmp(a.pm_next, b.pm_next, n * 16);
    cmp(a.fpost, b.fpost, n * 16); cmp(a.fcomb, b.fcomb, n * 64); cmp(ia, ib, n * 4); cmp(pa, pb, pk);
    for (void* p : {(void*)ia, (void*)ib, (void*)pa, (void*)pb}) GF_CHECK(cudaFree(p));
    return bad;
}
unsigned long long test_deferred(const Layer& l, Rows& pool, size_t* cases) {
    unsigned long long bad = 0;
    for (int m : {512, 997}) for (float alpha : {1.0f, 0.65f, 8.0f, 0.0f}) {
        const auto d0 = attn_case<false>(l, pool, m, alpha), d1 = attn_case<true>(l, pool, m, alpha);
        Rows a(m), b(m); const auto idx = iota_idx(m);
        load_rows(pool, a, idx); load_rows(pool, b, idx);
        g_deferred = false; glp_boundary(l, a, 0, m, alpha);
        g_deferred = true;  glp_boundary(l, b, 0, m, alpha);
        const auto d2 = diff_rows(a, b, idx);
        if (d0 + d1 + d2) std::printf("  deferred o_proj M=%d alpha=%g: FFN pre-mix %llu, with router fusion %llu, boundary %llu\n", m, alpha, d0, d1, d2);
        bad += d0 + d1 + d2; *cases += 3;
    }
    return bad;
}

// 3. Rows of A/B halves on all ranks vs the same rows computed in one separate batch.
unsigned long long test_rows(const Layer& l, Rows& pool, size_t* cases, size_t* rows_checked) {
    const int P = pool.cap;
    unsigned long long bad = 0;
    for (float alpha : {1.0f, 0.65f}) {
        Rows ref(P); load_rows(pool, ref, iota_idx(P));
        glp_boundary(l, ref, 0, P, alpha);
        struct Chunk { const char* what; int pos0, m; };
        // Cold 16K chunk; its tail recomputed by resumes at other offsets; first small PP chunk; odd sizes.
        for (const Chunk c : {Chunk{"cold 16384", 0, 16384}, Chunk{"resume 8192", 8192, 8192}, Chunk{"resume 4096", 12288, 4096},
                              Chunk{"resume 4227", 12157, 4227}, Chunk{"cold 16381", 16384, 16381}, Chunk{"cold 8193", 0, 8193}}) {
            const auto sp = c.m >= 12288 ? ds41::pingpong::compute_h16_asymmetric_split(c.m) : ds41::pingpong::compute_microbatch_split(c.m);
            if (!sp.valid) { std::fprintf(stderr, "FAIL: split %d\n", c.m); std::exit(3); }
            for (int rank = 0; rank < 4; ++rank) {
                // Both halves live in one allocation, B directly after A, like d_h4_a_ rows of a rank.
                std::vector<int> idx; int cnt[2];
                for (int h = 0; h < 2; ++h) {
                    const int m = h ? sp.b_tokens : sp.a_tokens, st = (m + 3) / 4;
                    cnt[h] = std::max(0, std::min(st, m - rank * st));
                    for (int i = 0; i < cnt[h]; ++i)
                        idx.push_back(static_cast<int>((static_cast<long long>(c.pos0 + (h ? sp.a_tokens : 0) + rank * st + i) * 7) % P));
                }
                Rows r(static_cast<int>(idx.size())); load_rows(pool, r, idx);
                glp_boundary(l, r, 0, cnt[0], alpha);
                glp_boundary(l, r, cnt[0], cnt[1], alpha);
                const auto d = diff_rows(ref, r, idx);
                if (d) std::printf("  %s alpha=%g rank=%d: %llu differing words\n", c.what, alpha, rank, d);
                bad += d; ++*cases; *rows_checked += idx.size();
            }
        }
    }
    return bad;
}

// Time of one layer's GLP-dependent kernels. write_x_norm=0 is the common case (no KV or index source).
void bench(const Layer& l, Rows& pool) {
    double chunk[5] = {};
    for (int m : {2336, 1760, 512}) { // rank rows of A and B at 16384, and of a half at 4096
        std::vector<int> idx(m); for (int i = 0; i < m; ++i) idx[i] = i % pool.cap;
        Rows r(m); load_rows(pool, r, idx);
        cudaStream_t st; GF_CHECK(cudaStreamCreate(&st));
        cudaEvent_t e0, e1; GF_CHECK(cudaEventCreate(&e0)); GF_CHECK(cudaEventCreate(&e1));
        float* inv = dalloc<float>(m);
        auto one = [&](auto f, int it) {
            GF_CHECK(cudaEventRecord(e0, st)); for (int i = 0; i < it; ++i) f(); GF_CHECK(cudaEventRecord(e1, st));
            GF_CHECK(cudaEventSynchronize(e1)); float ms = 0; GF_CHECK(cudaEventElapsedTime(&ms, e0, e1)); return ms / double(it);
        };
        auto stock = [&] { premix<1>(l, r, 0, m, st); };
        auto pre2 = [&] { premix<2>(l, r, 0, m, st); };
        auto fold = [&] { post_fold(l, r, 0, m, 1.0f, st); };
        auto unfused = [&] { post_update(r, 0, m, st);
            GF_CHECK(ds41::cuda::launch_ds41_glp_project_mhc4_mean_bf16(r.h4, l.dir, m, kH, 1.0f, st)); };
        auto mhc0 = [&] { attn_to_ffn<true, false>(l, r, 0, m, inv, nullptr, st); };
        // Whole GLP-dependent part of a layer, in production order.
        auto seq_stock = [&] { mhc0(); stock(); };
        auto seq_v0 = [&] { oproj(l, r, 0, m, 1.0f, st); mhc0(); unfused(); pre2(); };
        auto seq_v1 = [&] { oproj(l, r, 0, m, 1.0f, st); mhc0(); fold(); pre2(); };
        auto seq_d1 = [&] { oproj_coef(l, r, 0, m, 1.0f, st); attn_to_ffn<true, true>(l, r, 0, m, inv, nullptr, st);
                            post_fold_deferred(l, r, 0, m, 1.0f, st); pre2(); };
        // Lower bound for a lazy rank-one correction: no extra h4 pass at all, only the coefficient.
        auto seq_d2 = [&] { oproj_coef(l, r, 0, m, 1.0f, st); attn_to_ffn<true, true>(l, r, 0, m, inv, nullptr, st); stock(); };
        std::vector<double> t[5];
        for (int rep = 0; rep < 9; ++rep) { // interleaved, medians
            t[0].push_back(one(seq_stock, 10)); t[1].push_back(one(seq_v0, 10)); t[2].push_back(one(seq_v1, 10));
            t[3].push_back(one(seq_d1, 10)); t[4].push_back(one(seq_d2, 10));
        }
        double med[5];
        for (int k = 0; k < 5; ++k) { std::sort(t[k].begin(), t[k].end()); med[k] = t[k][4]; if (m != 512) chunk[k] += med[k]; }
        std::printf("rows %4d ms/layer: stock %.3f | separate fold %.3f | v1 %.3f | deferred o_proj %.3f | lazy lower bound %.3f\n",
                    m, med[0], med[1], med[2], med[3], med[4]);
        std::printf("          parts: pre-mix<1> %.3f, pre-mix<2> %.3f, post+fold %.3f, o_proj in place %.3f, coefficient %.3f\n",
                    one(stock, 20), one(pre2, 20), one(fold, 20), one([&] { oproj(l, r, 0, m, 1.0f, st); }, 20),
                    one([&] { oproj_coef(l, r, 0, m, 1.0f, st); }, 20));
        GF_CHECK(cudaFree(inv));
        GF_CHECK(cudaEventDestroy(e0)); GF_CHECK(cudaEventDestroy(e1)); GF_CHECK(cudaStreamDestroy(st));
    }
    std::printf("16,384-row chunk, A+B, 19 steered layers: GLP cost separate fold %.1f ms, v1 %.1f, deferred o_proj %.1f; "
                "lazy correction saves at most %.1f more (17 boundaries)\n",
                19 * (chunk[1] - chunk[0]), 19 * (chunk[2] - chunk[0]), 19 * (chunk[3] - chunk[0]), 17 * (chunk[3] - chunk[4]));
}

} // namespace glp_pp_test

int main(int argc, char** argv) {
    using namespace glp_pp_test;
    Rng r(20261218);
    Layer l = make_layer(r);
    Rows pool(997);
    fill_pool(pool, r);
    g_coef = dalloc<float>(16384);
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) { g_write_x = 0; bench(l, pool); return 0; }
    size_t cases = 0, rows = 0;
    const auto b1 = test_fused(l, pool, &cases);
    const auto b2 = test_alpha0(l, pool, &cases);
    const auto b4 = test_deferred(l, pool, &cases);
    unsigned long long b3 = 0;
    for (bool d : {false, true}) { g_deferred = d; b3 += test_rows(l, pool, &cases, &rows); }
    std::printf("test_glp_pingpong_gpu: %zu cases, %zu half rows; differing words: fused %llu, alpha0 %llu, deferred o_proj %llu, rows %llu\n",
                cases, rows, b1, b2, b4, b3);
    if (b1 + b2 + b3 + b4) { std::printf("FAIL\n"); return 1; }
    std::printf("PASS\n");
    return 0;
}
