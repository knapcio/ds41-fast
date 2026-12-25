// make test-tp1-dspark-moe-gpu on one GB10. The routed and shared experts of a draft layer at expert width 2304 (one node):
//
//   old    run_dspark_moe_sublayer(): about ten kernels, DS41_TP1_DSPARK_FAST_MOE=0
//   fast   launch_dspark_moe_sublayer_fast(), more than 16 rows
//   m3     launch_dspark_moe_m3_pdl(), up to 16 rows
//
// Must hold (exit 1): the router scores, the chosen experts and their weights, the lists of experts and rows, the
// activations of both experts and the FP32 output have the same bytes for every row count.
// Then the time of one layer with a cold L2, for rows that choose different experts and for rows that share them.
// Synthetic weights, no model pack, about 4 GB. The launches of `old` repeat those of the runtime.
#include "ds41_tp4_runtime.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_block_verify_cuda.cuh"
#include "ds41_csa2_longctx.cuh"
#include "ds41_csa2_prefill_prune.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_opt.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_c1_decode.hpp"
#include "ds41_conc_unify.hpp"
#include "ds41_prefill_cdfp16_gate.hpp"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_decode_ar_overlap.hpp"
#include "ds41_dspark_body_opt.cuh"
#include "ds41_cert_head_tc_cuda.cuh"
#include "ds41_numeric_guard.hpp"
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
#include "ds41_scratch_arena.hpp"
#include "ds41_sharded_reads.cuh"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_vision_roce_bcast.hpp"
#include "ds41_wormhole_roce.cuh"
#include "ds41_z2b_runtime_bridge.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "../src/runtime/01_device_primitives.cuh"
#include "../src/runtime/02_env_flags.cuh"
#include "../src/runtime/03_device_mem_mma.cuh"
#include "../src/runtime/04_prefill_wire_philox.cuh"
#include "../src/runtime/06_norm_rope_quant.cuh"
#include "../src/runtime/07_linear_mxfp8.cuh"
#include "../src/runtime/08_linear_bf16.cuh"
#include "../src/runtime/15_moe_exact_shared.cuh"
#include "../src/runtime/18_dspark_kernels.cuh"

#define CUDA(...) do { const cudaError_t ec = (__VA_ARGS__); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #__VA_ARGS__, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)

constexpr int H = kHiddenSize, I = moe_w2::kTp1InterPerRank, E = kDsparkRoutedExperts, TOP = kDsparkTopK;
constexpr int MaxM = 80, HB = H / 32, IB = I / 32;
constexpr int kFlushU4 = 4 << 20; // 64 MiB

__global__ void flush_l2_kernel(uint4* buf) { // the L2 then holds clean lines of something else
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kFlushU4; i += gridDim.x * blockDim.x) {
        const uint4 v = buf[i];
        acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    if (acc.x == 0x12345678u && acc.y == 0x9ABCDEF0u) buf[0] = acc; // never
}

template <class T> T* dev(size_t n) { T* p = nullptr; CUDA(cudaMalloc(&p, n * sizeof(T))); CUDA(cudaMemset(p, 0, n * sizeof(T))); return p; }
template <class T> T* put(const std::vector<T>& v) { T* p = dev<T>(v.size()); CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }

std::mt19937_64 g_rng(20261225);
std::vector<uint8_t> bytes(size_t n, uint8_t mask) {
    std::vector<uint8_t> v((n + 7) & ~size_t(7));
    uint64_t m = 0; std::memset(&m, mask, 8);
    for (size_t i = 0; i < v.size(); i += 8) { const uint64_t r = g_rng() & m; std::memcpy(v.data() + i, &r, 8); }
    v.resize(n);
    return v;
}
std::vector<uint8_t> scales(size_t n, int base) {
    std::vector<uint8_t> v = bytes(n, 3u);
    for (auto& b : v) b = static_cast<uint8_t>(b + base);
    return v;
}

struct Out { // everything an arm writes
    float* raw; int32_t* eids; float* rw; int32_t* active; int32_t* offs; int32_t* rows; float* pair_rw; int32_t* pairs;
    int32_t* n_act; uint32_t* ctr; uint8_t* sh_act; uint8_t* sh_sc; uint8_t* act; uint8_t* sc; float* out;
    Out() : raw(dev<float>(MaxM * E)), eids(dev<int32_t>(MaxM * TOP)), rw(dev<float>(MaxM * TOP)), active(dev<int32_t>(E)),
            offs(dev<int32_t>(E + 1)), rows(dev<int32_t>(MaxM * TOP)), pair_rw(dev<float>(MaxM * TOP)), pairs(dev<int32_t>(MaxM * TOP)),
            n_act(dev<int32_t>(1)), ctr(dev<uint32_t>(64)), sh_act(dev<uint8_t>(MaxM * I)), sh_sc(dev<uint8_t>(MaxM * IB)),
            act(dev<uint8_t>(MaxM * TOP * I)), sc(dev<uint8_t>(MaxM * TOP * IB)), out(dev<float>(MaxM * H)) {}
    void poison(int b) const {
        CUDA(cudaMemset(raw, b, MaxM * E * 4)); CUDA(cudaMemset(eids, b, MaxM * TOP * 4)); CUDA(cudaMemset(rw, b, MaxM * TOP * 4));
        CUDA(cudaMemset(active, b, E * 4)); CUDA(cudaMemset(offs, b, (E + 1) * 4)); CUDA(cudaMemset(rows, b, MaxM * TOP * 4));
        CUDA(cudaMemset(pair_rw, b, MaxM * TOP * 4)); CUDA(cudaMemset(pairs, b, MaxM * TOP * 4)); CUDA(cudaMemset(n_act, b, 4));
        CUDA(cudaMemset(sh_act, b, MaxM * I)); CUDA(cudaMemset(sh_sc, b, MaxM * IB)); CUDA(cudaMemset(act, b, MaxM * TOP * I));
        CUDA(cudaMemset(sc, b, MaxM * TOP * IB)); CUDA(cudaMemset(out, b, MaxM * H * 4));
        CUDA(cudaDeviceSynchronize()); // the kernels run on streams that do not wait for the default one
    }
};

bool same(const void* a, const void* b, size_t n, const char* what, const char* arm, int M) {
    std::vector<uint8_t> x(n), y(n);
    CUDA(cudaMemcpy(x.data(), a, n, cudaMemcpyDeviceToHost)); CUDA(cudaMemcpy(y.data(), b, n, cudaMemcpyDeviceToHost));
    size_t bad = 0; for (size_t i = 0; i < n; ++i) bad += x[i] != y[i];
    if (bad) std::printf("FAIL %s M=%d %s: %zu of %zu bytes differ\n", arm, M, what, bad, n);
    return bad == 0;
}

struct Fixture {
    cudaStream_t s = nullptr, aux = nullptr; cudaEvent_t in = nullptr, done = nullptr, t0 = nullptr, t1 = nullptr;
    int sms = 48;
    __nv_bfloat16 *x = dev<__nv_bfloat16>(MaxM * H), *gate = nullptr, *sh_mid = dev<__nv_bfloat16>(MaxM * I);
    float *bias = nullptr, *sh_g = dev<float>(MaxM * I), *sh_u = dev<float>(MaxM * I), *sh_out = dev<float>(MaxM * H);
    float *pair_out = dev<float>(size_t(MaxM) * TOP * H), *gu = dev<float>(2 * MaxM * I + 256 * I);
    uint8_t *fp8 = dev<uint8_t>(MaxM * H), *sc = dev<uint8_t>(MaxM * HB), *slot = dev<uint8_t>(MaxM * TOP);
    uint32_t *arrive = dev<uint32_t>(16 * IB), *ticket = dev<uint32_t>(MaxM * ((H + 63) / 64));
    uint4* flush = dev<uint4>(kFlushU4);
    Fp8WeightView w1, w3, w2;
    const uint8_t **ew1, **es1, **ew3, **es3, **ew2, **es2;

    Fixture() {
        CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); CUDA(cudaStreamCreateWithFlags(&aux, cudaStreamNonBlocking));
        for (cudaEvent_t* e : {&in, &done}) CUDA(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        for (cudaEvent_t* e : {&t0, &t1}) CUDA(cudaEventCreate(e));
        cudaDeviceProp p{}; CUDA(cudaGetDeviceProperties(&p, 0)); sms = p.multiProcessorCount;
        std::normal_distribution<float> nd;
        std::vector<__nv_bfloat16> g(size_t(E) * H); for (auto& v : g) v = __float2bfloat16(0.02f * nd(g_rng));
        std::vector<float> b(E); for (auto& v : b) v = 0.05f * nd(g_rng);
        gate = put(g); bias = put(b);
        const auto fp8w = [](int rows, int cols) {
            Fp8WeightView v; v.weight = put(bytes(size_t(rows) * cols, 0xBFu)); v.scale = put(scales(size_t(rows / 32) * (cols / 32), 118));
            v.rows = rows; v.cols = cols; v.fp8_block32_valid = v.m3_fp8_layout_valid = true; return v;
        };
        w1 = fp8w(I, H); w3 = fp8w(I, H); w2 = fp8w(H, I);
        const auto table = [](size_t each, int base) { // one block for all experts; base > 0: scales
            const uint8_t* d = put(base ? scales(each * E, base) : bytes(each * E, 0xFFu));
            std::vector<const uint8_t*> v(E); for (int e = 0; e < E; ++e) v[e] = d + each * e;
            return put(v);
        };
        ew1 = table(size_t(I) * H / 2, 0); ew3 = table(size_t(I) * H / 2, 0); ew2 = table(size_t(I) * H / 2, 0);
        es1 = table(size_t(I) * HB, 119); es3 = table(size_t(I) * HB, 119); es2 = table(size_t(H) * IB, 119);
    }

    void input(int M, float shared) { // `shared`: how much of a row all rows have in common
        std::normal_distribution<float> nd;
        std::vector<float> base(H); for (auto& v : base) v = nd(g_rng);
        std::vector<__nv_bfloat16> v(size_t(M) * H);
        for (int m = 0; m < M; ++m) for (int c = 0; c < H; ++c)
            v[size_t(m) * H + c] = __float2bfloat16(shared * base[c] + std::sqrt(1.0f - shared * shared) * nd(g_rng));
        CUDA(cudaMemcpy(x, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize()); // a small copy can return before it is done
        launch_act_quant_mxfp8(x, fp8, sc, M, H, s); CUDA(cudaStreamSynchronize(s));
    }

    void old(int M, const Out& o) {
        CUDA(launch_linear_dense<false, 2>(x, gate, pack::DTYPE_BF16, o.raw, M, E, H, 1.0f, nullptr, s, false, 1, 1, 1));
        rt_router_topk_generic_canonical_kernel<<<M, 32, 0, s>>>(o.raw, bias, pack::DTYPE_F32, o.eids, o.rw, M, E, TOP);
        rt_moe_pack_csr_generic_kernel<<<1, 256, 0, s>>>(o.eids, o.rw, M, E, TOP, o.active, o.offs, o.rows, o.pair_rw, o.pairs, o.n_act);
        launch_act_quant_mxfp8(x, fp8, sc, M, H, s);
        CUDA(cudaEventRecord(in, s)); CUDA(cudaStreamWaitEvent(aux, in, 0));
        CUDA(launch_linear_fp8_prequant(fp8, sc, w1, sh_g, false, M, I, H, 0, 0, aux));
        CUDA(launch_linear_fp8_prequant(fp8, sc, w3, sh_u, false, M, I, H, 0, 0, aux));
        rt_shared_swiglu_clamp_bf16_kernel<<<(M * I + 255) / 256, 256, 0, aux>>>(sh_g, sh_u, sh_mid, M * I);
        CUDA(launch_linear_fp8(sh_mid, o.sh_act, o.sh_sc, w2, sh_out, false, M, H, I, 0, 0, aux));
        CUDA(cudaEventRecord(done, aux));
        const int act = std::min(M * TOP, E);
        if (M <= 16) {
            rt_moe_exact1214_w1w3_swiglu_quant_kernel<1, 4><<<dim3(I / 32, act), 128, 0, s>>>(
                fp8, sc, o.rows, o.pair_rw, o.offs, o.active, ew1, es1, nullptr, ew3, es3, nullptr, o.act, o.sc, H, I);
            rt_moe_exact1214_w2_kernel<1, 8><<<dim3(H / 256, act), 128, 0, s>>>(
                o.act, o.sc, o.offs, o.active, ew2, es2, nullptr, pair_out, I, H);
        } else {
            rt_moe_exact1214_w1w3_swiglu_quant_kernel<2, 8><<<dim3(I / 64, act), 256, 0, s>>>(
                fp8, sc, o.rows, o.pair_rw, o.offs, o.active, ew1, es1, nullptr, ew3, es3, nullptr, o.act, o.sc, H, I);
            rt_moe_exact1214_w2_kernel<2, 8><<<dim3(H / 256, act), 128, 0, s>>>(
                o.act, o.sc, o.offs, o.active, ew2, es2, nullptr, pair_out, I, H);
        }
        CUDA(cudaStreamWaitEvent(s, done, 0));
        rt_moe_canonical_combine_generic_kernel<<<dim3(H / 256, M), 256, 0, s>>>(pair_out, o.pairs, sh_out, o.out, M, H, TOP);
        CUDA(cudaGetLastError());
    }
    void fast(int M, const Out& o) {
        CUDA(dspark_body_opt::launch_dspark_moe_sublayer_fast(
            x, fp8, sc, gate, bias, pack::DTYPE_F32, w1.weight, w1.scale, w3.weight, w3.scale, w2.weight, w2.scale,
            ew1, es1, nullptr, ew3, es3, nullptr, ew2, es2, nullptr, o.raw, o.eids, o.rw, o.active, o.offs, o.rows, o.pair_rw, o.pairs,
            slot, o.n_act, o.ctr, ticket, gu, arrive, o.sh_act, o.sh_sc, sh_out, o.act, o.sc, o.out,
            true, M, E, I, I, H, sms, s, aux, in, done));
    }
    void m3(int M, const Out& o) {
        CUDA(dspark_body_opt::launch_dspark_moe_m3_pdl(
            x, fp8, sc, gate, bias, pack::DTYPE_F32, w1.weight, w1.scale, w3.weight, w3.scale, w2.weight, w2.scale,
            ew1, es1, nullptr, ew3, es3, nullptr, ew2, es2, nullptr, o.raw, o.eids, o.rw, o.active, o.offs, o.rows, o.pair_rw, o.pairs,
            slot, o.n_act, o.ctr, o.sh_act, o.sh_sc, o.act, o.sc, o.out, M, E, I, H, sms, true, s));
    }
    template <class Fn> double us(Fn&& fn, int reps) { // median, cold L2
        std::vector<double> v;
        for (int r = 0; r < reps; ++r) {
            flush_l2_kernel<<<sms * 4, 256, 0, s>>>(flush);
            CUDA(cudaEventRecord(t0, s)); fn(); CUDA(cudaEventRecord(t1, s)); CUDA(cudaStreamSynchronize(s));
            float ms = 0; CUDA(cudaEventElapsedTime(&ms, t0, t1)); v.push_back(ms * 1e3);
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }
};

int check(Fixture& f, const Out& a, const Out& b, const char* arm, int M) {
    CUDA(cudaDeviceSynchronize());
    const size_t P = size_t(M) * TOP;
    const struct { const void *x, *y; size_t n; const char* what; } parts[] = {
        {a.raw, b.raw, size_t(M) * E * 4, "router scores"}, {a.eids, b.eids, P * 4, "experts"}, {a.rw, b.rw, P * 4, "expert weights"},
        {a.active, b.active, E * 4, "active experts"}, {a.offs, b.offs, (E + 1) * 4, "offsets"}, {a.rows, b.rows, P * 4, "rows"},
        {a.pair_rw, b.pair_rw, P * 4, "pair weights"}, {a.pairs, b.pairs, P * 4, "pairs"}, {a.n_act, b.n_act, 4, "active count"},
        {a.sh_act, b.sh_act, size_t(M) * I, "shared activations"}, {a.sh_sc, b.sh_sc, size_t(M) * IB, "shared scales"},
        {a.act, b.act, P * I, "routed activations"}, {a.sc, b.sc, P * IB, "routed scales"}, {a.out, b.out, size_t(M) * H * 4, "output"}};
    int bad = 0;
    for (const auto& p : parts) bad += !same(p.x, p.y, p.n, p.what, arm, M);
    (void)f;
    return bad;
}
} // namespace
} // namespace ds41::runtime

int main(int argc, char** argv) {
    using namespace ds41::runtime;
    const int reps = argc > 1 ? std::atoi(argv[1]) : 31;
    Fixture f; Out a, b;
    int bad = 0, passes = 0;
    for (int M = 1; M <= MaxM; M += M < 24 ? 1 : 8) for (float shared : {0.0f, 0.95f}) {
        f.input(M, shared); a.poison(0x5A); f.old(M, a);
        b.poison(0xA5); f.fast(M, b); bad += check(f, a, b, "fast", M); ++passes;
        if (M <= 16) { b.poison(0xC3); f.m3(M, b); bad += check(f, a, b, "m3", M); ++passes; }
    }
    std::vector<float> o(H); CUDA(cudaMemcpy(o.data(), a.out, H * 4, cudaMemcpyDeviceToHost));
    double e2 = 0; for (float v : o) e2 += double(v) * v;
    if (!(e2 > 0) || !std::isfinite(e2)) { std::printf("FAIL the output is zero or not finite\n"); ++bad; }
    std::printf("%s %d comparisons, width %d\n", bad ? "FAIL" : "PASS", passes, I);
    if (bad) return 1;
    std::printf("one draft layer, us, cold L2, median of %d\nrows shared active     old    fast      m3\n", reps);
    for (int M : {1, 2, 3, 4, 5, 6, 8, 10, 16, 24, 40}) for (float shared : {0.0f, 0.9f, 0.98f}) {
        f.input(M, shared); f.m3(std::min(M, 16), b); f.old(M, a); CUDA(cudaDeviceSynchronize());
        int n = 0; CUDA(cudaMemcpy(&n, a.n_act, 4, cudaMemcpyDeviceToHost));
        const double t_old = f.us([&] { f.old(M, a); }, reps), t_fast = f.us([&] { f.fast(M, b); }, reps);
        const double t_m3 = M <= 16 ? f.us([&] { f.m3(M, b); }, reps) : 0.0, t_old2 = f.us([&] { f.old(M, a); }, reps);
        std::printf("%4d %6.2f %6d %7.1f %7.1f %7.1f   old again %.1f\n", M, shared, n, t_old, t_fast, t_m3, t_old2);
    }
    return 0;
}
