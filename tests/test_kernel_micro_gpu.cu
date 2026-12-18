// make test-kernel-micro-gpu on GB10. Bit-equality and timing of the kernel micro-optimizations
// (router top-6 selection, Engram gate).
//
// argv: [reps, default 40]. 0 = exactness only.
// Timing replays a CUDA graph of 40 serialized kernel nodes (as in decode) in A B B A order and
// prints the median per kernel.
#include "ds41_tp4_runtime.hpp"
#include "ds41_decode_fused.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "../src/runtime/01_device_primitives.cuh"
#include "ds41_engram_gate.cuh"

#define CUDA(call) do { cudaError_t ec = (call); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(ec)); \
    std::exit(1); } } while (0)
void check(bool ok, const char* what) { if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(1); } }

constexpr int H = kHiddenSize, E = kNumRoutedExperts, L = 40;
std::mt19937_64 rng(1218);
cudaStream_t S;

struct Arena {
    std::vector<void*> ptrs;
    template<class T> T* alloc(size_t n) {
        void* p; CUDA(cudaMalloc(&p, sizeof(T) * n)); ptrs.push_back(p);
        CUDA(cudaMemset(p, 0, sizeof(T) * n)); return static_cast<T*>(p);
    }
    template<class T> T* up(const std::vector<T>& v) {
        T* p = alloc<T>(v.size()); CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
    }
    ~Arena() { for (auto p : ptrs) CUDA(cudaFree(p)); }
};
template<class T> std::vector<uint8_t> bytes(const T* p, size_t n) {
    std::vector<uint8_t> v(n * sizeof(T)); CUDA(cudaMemcpy(v.data(), p, v.size(), cudaMemcpyDeviceToHost)); return v;
}
float f32(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
__nv_bfloat16 bf(float f) { return __float2bfloat16_rn(f); }
__nv_bfloat16 bfbits(uint16_t b) { __nv_bfloat16 v; std::memcpy(&v, &b, 2); return v; }
float gauss(float s) { static std::normal_distribution<float> d; return d(rng) * s; }

using Launch = std::function<void(int)>;
double graph_us(const Launch& f, int nodes, cudaGraphExec_t* exec, cudaGraph_t* g) {
    CUDA(cudaStreamBeginCapture(S, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < nodes; ++i) f(i);
    CUDA(cudaStreamEndCapture(S, g));
    CUDA(cudaGraphInstantiate(exec, *g, nullptr, nullptr, 0));
    return 0;
}
// Median us per kernel for each variant. Runs v0..vn-1, vn-1..v0 per repetition.
std::vector<double> abba(const std::vector<Launch>& v, int reps, int nodes = L) {
    const int n = v.size();
    std::vector<cudaGraphExec_t> ex(n); std::vector<cudaGraph_t> g(n);
    for (int i = 0; i < n; ++i) graph_us(v[i], nodes, &ex[i], &g[i]);
    cudaEvent_t a, b; CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b));
    std::vector<std::vector<double>> t(n);
    for (int r = -3; r < reps; ++r) for (int j = 0; j < 2 * n; ++j) {
        const int i = j < n ? j : 2 * n - 1 - j;
        CUDA(cudaEventRecord(a, S)); CUDA(cudaGraphLaunch(ex[i], S)); CUDA(cudaEventRecord(b, S));
        CUDA(cudaStreamSynchronize(S));
        float ms; CUDA(cudaEventElapsedTime(&ms, a, b));
        if (r >= 0) t[i].push_back(ms * 1000.0 / nodes);
    }
    std::vector<double> out;
    for (int i = 0; i < n; ++i) {
        std::nth_element(t[i].begin(), t[i].begin() + t[i].size() / 2, t[i].end());
        out.push_back(t[i][t[i].size() / 2]);
        CUDA(cudaGraphExecDestroy(ex[i])); CUDA(cudaGraphDestroy(g[i]));
    }
    return out;
}
template<class K> void attrs(K k, const char* name) {
    cudaFuncAttributes a{}; CUDA(cudaFuncGetAttributes(&a, k));
    std::printf("  attrs %-28s regs=%d smem=%zu local=%zu\n", name, a.numRegs, a.sharedSizeBytes, a.localSizeBytes);
}
__global__ void empty_kernel() {}

// ---------------------------------------------------------------- 1. router
constexpr int MaxM = 128, Pairs = MaxM * kTopK;
struct Route {
    int ids[Pairs], active[E], offs[E + 1], rows[Pairs], map[Pairs], n;
    float weights[Pairs], rw[Pairs];
    uint32_t ctr[2];
    uint16_t tap[Pairs];
    uint8_t slot[Pairs];
};
// pdl: launched as the PDL secondary of whatever precedes it in the stream, as in decode (M <= 16).
template<decode_fused::RouterSelect SEL>
void route(const float* raw, const void* bias, uint32_t dt, Route* r, int m, bool tap = true, bool pdl = false) {
    CUDA(decode_fused::launch_router_topk6_csr_p15i_select<SEL>(raw, bias, dt, r->ids, r->weights, r->active, r->offs,
        r->rows, r->rw, r->map, r->slot, &r->n, r->ctr, m, S, pdl ? 1 : 0, tap ? r->tap : nullptr));
}
// Selector alone. Also covers rows with fewer than six eligible experts, which the CSR packer does
// not support (a missing ID has no CSR slot), so those rows cannot go through the full kernel.
template<decode_fused::RouterSelect SEL>
__global__ void select_kernel(const float* raw, const float* bias, int* ids, float* r) {
    const int m = blockIdx.x, lane = threadIdx.x;
    const float* rs = raw + size_t(m) * E;
    float rr[12], br[12];
    #pragma unroll
    for (int t = 0; t < 12; ++t) { rr[t] = rs[t * 32 + lane]; br[t] = rr[t] + bias[t * 32 + lane]; }
    int id = 0; float v = 0.f;
    decode_fused::detail::router_select_top6<SEL>(rs, rr, br, lane, id, v);
    if (lane < kTopK) { ids[m * kTopK + lane] = id; r[m * kTopK + lane] = v; }
}
const char* kRouterCases[] = {"random", "ties", "all-equal", "nan", "signed-zero", "denormal", "inf",
                              "few-valid", "sentinel", "random-bits", "raw-differs-on-tie"};
void router_scores(int c, int m, std::vector<float>& s, std::vector<float>& b) {
    const float nan = f32(0x7fc00000u), inf = INFINITY;
    for (auto& v : b) v = c == 10 ? float(int(rng() % 5) - 2) : (c == 0 || c == 3) ? gauss(0.05f) : 0.0f;
    for (int i = 0; i < m * E; ++i) {
        const unsigned q = rng() % 1000;
        float v = 1.0f / (1.0f + std::exp(-gauss(2.f)));
        switch (c) {
            case 1: v = float(q % 4) * 0.25f; break;
            case 2: v = 0.5f; break;
            case 3: if (q < 300) v = f32(0x7fc00000u | (rng() & 0x803fffffu)); break;
            case 4: v = q % 3 == 0 ? 0.0f : (q % 3 == 1 ? -0.0f : -1.0f * (q % 2)); break;
            case 5: v = f32((rng() & 0x80000000u) | (rng() % 64)); break;
            case 6: v = q < 5 ? inf : (q < 400 ? -inf : v); break;
            case 7: v = q < 8 ? v : (q < 500 ? nan : -2e30f); break;
            case 8: v = q % 3 == 0 ? -1e30f : (q % 3 == 1 ? std::nextafter(-1e30f, -inf) : std::nextafter(-1e30f, 0.f)); break;
            case 9: v = f32(uint32_t(rng())); break;
            case 10: v = float(int(rng() % 3)) - b[i % E]; break;
        }
        s[i] = v;
    }
}
void router_exact() {
    using RS = decode_fused::RouterSelect;
    Arena a; auto* r = a.alloc<Route>(1);
    long rows = 0, missing = 0;
    constexpr int SM = 4096;
    for (int c = 0; c < int(std::size(kRouterCases)); ++c) {
        Arena t; std::vector<float> s(size_t(SM) * E), b(E);
        router_scores(c, SM, s, b);
        const float *raw = t.up(s), *bias = t.up(b);
        int* ids = t.alloc<int>(SM * kTopK); float* v = t.alloc<float>(SM * kTopK);
        auto run = [&](auto tag) {
            select_kernel<decltype(tag)::value><<<SM, 32, 0, S>>>(raw, bias, ids, v); CUDA(cudaStreamSynchronize(S));
            auto x = bytes(ids, SM * kTopK), y = bytes(v, SM * kTopK); x.insert(x.end(), y.begin(), y.end()); return x;
        };
        const auto ref = run(std::integral_constant<RS, RS::Scan>{});
        for (int i = 0; i < SM * kTopK; ++i) { int id; std::memcpy(&id, &ref[i * 4], 4); missing += id >= E; }
        check(ref == run(std::integral_constant<RS, RS::Sort4>{}), kRouterCases[c]);
    }
    std::printf("selector: scan == sort4, %zu cases x %d rows, %ld missing winners\n", std::size(kRouterCases), SM, missing);
    check(missing > 0, "no row with missing winners");
    for (int c = 0; c < int(std::size(kRouterCases)); ++c) for (int m : {1,2,3,4,5,6,7,8,9,16,17,32,48,64,65,128})
    for (int rep = 0; rep < 12; ++rep) for (int bt = 0; bt < 2; ++bt) for (int pdl = 0; pdl < (m <= 16 ? 2 : 1); ++pdl) {
        if (c == 7) continue; // few-valid: selector test above
        Arena t; std::vector<float> s(m * E), b(E);
        router_scores(c, m, s, b);
        std::vector<__nv_bfloat16> bb(E); for (int i = 0; i < E; ++i) bb[i] = bf(b[i]);
        const float* raw = t.up(s);
        const void* bias = bt ? static_cast<const void*>(t.up(bb)) : t.up(b);
        const uint32_t dt = bt ? pack::DTYPE_BF16 : pack::DTYPE_F32;
        auto run = [&](auto tag) {
            CUDA(cudaMemset(r, 0xa5, sizeof(Route)));
            if (pdl) empty_kernel<<<1, 256, 0, S>>>();
            route<decltype(tag)::value>(raw, bias, dt, r, m, true, pdl); CUDA(cudaStreamSynchronize(S));
            return bytes(r, 1);
        };
        const auto ref = run(std::integral_constant<RS, RS::Scan>{});
        check(ref == run(std::integral_constant<RS, RS::Sort4>{}), kRouterCases[c]);
        rows += m;
    }
    std::printf("router: scan == sort4, %zu cases, %ld rows (ids, weights, CSR, taps, counters)\n", std::size(kRouterCases), rows);
}
void router_time(int reps) {
    using RS = decode_fused::RouterSelect;
    attrs(decode_fused::rt_router_topk6_csr_pdl_p15i_kernel<true,256,16,true,RS::Scan>, "router scan 256T");
    attrs(decode_fused::rt_router_topk6_csr_pdl_p15i_kernel<true,256,16,true,RS::Sort4>, "router sort4 256T");
    std::printf("  M   empty   scan  sort4 us/kernel, ms/step (x40) | empty+PDL: scan  sort4 us, ms/step (x40)\n");
    for (int m : {1,2,3,4,5,6,7,8,16,32}) {
        Arena a; auto* r = a.alloc<Route>(1);
        std::vector<float> s(size_t(m) * E * L), b(E);
        for (auto& v : s) v = 1.0f / (1.0f + std::exp(-gauss(2.f)));
        for (auto& v : b) v = gauss(0.05f);
        const float* raw = a.up(s); const float* bias = a.up(b);
        const bool pdl = m <= 16;
        auto at = [&](int i) { return raw + size_t(i) * m * E; };
        auto t = abba({[&](int) { empty_kernel<<<1, 256, 0, S>>>(); },
            [&](int i) { route<RS::Scan>(at(i), bias, pack::DTYPE_F32, r, m, false); },
            [&](int i) { route<RS::Sort4>(at(i), bias, pack::DTYPE_F32, r, m, false); },
            [&](int i) { empty_kernel<<<1, 256, 0, S>>>(); route<RS::Scan>(at(i), bias, pack::DTYPE_F32, r, m, false, pdl); },
            [&](int i) { empty_kernel<<<1, 256, 0, S>>>(); route<RS::Sort4>(at(i), bias, pack::DTYPE_F32, r, m, false, pdl); }}, reps);
        std::printf("  %-3d %6.2f %6.2f %6.2f  %+.4f | %6.2f %6.2f  %+.4f\n", m, t[0], t[1], t[2], (t[2] - t[1]) * .04,
                    t[3], t[4], (t[4] - t[3]) * .04);
    }
}

// ---------------------------------------------------------------- 2. Engram gate
std::vector<__nv_bfloat16> bf_vec(size_t n, int c) {
    std::vector<__nv_bfloat16> v(n);
    for (size_t i = 0; i < n; ++i) {
        const unsigned q = rng() % 1000;
        switch (c) {
            case 0: v[i] = bf(gauss(1.f)); break;
            case 1: v[i] = bf(float(int(q % 5) - 2) * 0.5f); break;                                // ties, +-0
            case 2: v[i] = q < 60 ? bfbits(uint16_t(0x7fc0u | (rng() & 0x803fu))) : bf(gauss(1.f)); break; // NaN
            case 3: v[i] = q < 2 ? bf(q ? INFINITY : -INFINITY) : bf(gauss(1.f)); break;
            case 4: v[i] = bfbits(uint16_t(rng())); break;                                        // any bits
            case 5: v[i] = bfbits(q % 2 ? 0x8000u : 0x0000u); break;                              // all +-0
            case 6: v[i] = bfbits(0x7fffu); break;                                                // all NaN
            case 7: v[i] = bf(std::ldexp(1.f + (q % 128) / 128.f, int(rng() % 12) - 6) * (q % 2 ? 1 : -1)); break; // near powers of two
            case 8: v[i] = (i / 32) % 3 == 0 ? bfbits(0x7fffu) : bf(gauss(1e30f)); break;          // NaN groups, overflow
        }
    }
    return v;
}
struct Eng {
    const void *q, *k; uint32_t qd, kd; bool q4, k4; const float* prod;
};
void gate_old(__nv_bfloat16* h4, const __nv_bfloat16* kv, const Eng& e, int m, const int* map = nullptr, const uint8_t* mask = nullptr) {
    rt_engram_gate_add_kernel<<<dim3(kHcMult, m), 256, 0, S>>>(h4, kv, e.q, e.qd, e.q4, e.k, e.kd, e.k4, m, H, kRmsNormEps, map, mask);
}
template<bool P> void gate_new(__nv_bfloat16* h4, const __nv_bfloat16* kv, const Eng& e, int m, const int* map = nullptr, const uint8_t* mask = nullptr) {
    rt_engram_gate_add_fast_kernel<P><<<dim3(kHcMult, m), 256, 0, S>>>(h4, kv, e.prod, e.q4 || e.k4, e.q, e.qd, e.q4, e.k, e.kd, e.k4, m, H, kRmsNormEps, map, mask);
}
void engram_exact() {
    long n = 0, with_prod = 0;
    for (int ch = 0; ch < 9; ++ch) for (int ck : {0, 1, 2, 4, 5}) for (int cw : {0, 7, 4}) for (int lay = 0; lay < 4; ++lay) for (int m : {1, 3, 8, 17}) {
        Arena a;
        const bool q4 = lay & 1, k4 = lay & 2;
        const size_t wn = lay ? 4 * H : H;
        const auto hh = bf_vec(size_t(m) * 4 * H, ch);
        auto* kv = a.up(bf_vec(size_t(m) * kEngramKvOutDim, ck));
        const auto qh = bf_vec(wn, cw), kh = bf_vec(wn, cw);
        std::vector<float> ph(wn); bool exact = true;
        for (size_t i = 0; i < wn; ++i) {
            const double d = double(__bfloat162float(qh[q4 ? i : i % H])) * double(__bfloat162float(kh[k4 ? i : i % H]));
            ph[i] = float(d); exact &= double(ph[i]) == d;
        }
        Eng e{a.up(qh), a.up(kh), pack::DTYPE_BF16, pack::DTYPE_BF16, q4, k4, a.up(ph)};
        if (cw == 7) { // FP32 storage
            std::vector<float> qf(wn); for (size_t i = 0; i < wn; ++i) qf[i] = __bfloat162float(qh[i]);
            e.q = a.up(qf); e.qd = pack::DTYPE_F32;
        }
        auto* dp = a.alloc<float>(wn); int* bad = a.alloc<int>(1);
        rt_engram_weight_product_kernel<<<lay ? 4 : 1, 256, 0, S>>>(e.q, e.qd, e.q4, e.k, e.kd, e.k4, dp, bad, lay ? 4 : 1, H);
        CUDA(cudaStreamSynchronize(S));
        int nb; CUDA(cudaMemcpy(&nb, bad, 4, cudaMemcpyDeviceToHost));
        check((nb == 0) == exact, "inexact product count");
        if (exact) check(bytes(dp, wn) == bytes(e.prod, wn), "weight product");
        std::vector<int> mh(m); std::vector<uint8_t> vh(m);
        for (int i = 0; i < m; ++i) { mh[i] = rng() % m; vh[i] = rng() % 4 == 0; }
        auto* map = a.up(mh); auto* mask = a.up(vh);
        auto run = [&](int v) {
            auto* h4 = a.up(hh);
            if (v == 0) gate_old(h4, kv, e, m, map, mask);
            if (v == 1) gate_new<false>(h4, kv, e, m, map, mask);
            if (v == 2) gate_new<true>(h4, kv, e, m, map, mask);
            CUDA(cudaStreamSynchronize(S)); return bytes(h4, size_t(m) * 4 * H);
        };
        const auto ref = run(0);
        check(ref == run(1), "engram fast");
        if (exact) { check(ref == run(2), "engram fast product"); with_prod += m; }
        n += m;
    }
    std::printf("engram: fast == reference, %ld rows; product form %ld rows\n", n, with_prod);
}
void engram_time(int reps) {
    attrs(rt_engram_gate_add_kernel, "engram ref"); attrs(rt_engram_gate_add_fast_kernel<false>, "engram fast"); attrs(rt_engram_gate_add_fast_kernel<true>, "engram fast+prod");
    std::printf("  M    ref   fast  fast+prod us/kernel | fast, fast+prod ms/step (2 layers)\n");
    for (int m : {1,2,3,4,5,6,7,8,16,32,1024}) {
        Arena a;
        auto* h4 = a.up(bf_vec(size_t(m) * 4 * H, 0)); auto* kv = a.up(bf_vec(size_t(m) * kEngramKvOutDim, 0));
        auto* q = a.up(bf_vec(4 * H, 0)); auto* k = a.up(bf_vec(4 * H, 0)); auto* p = a.up(std::vector<float>(4 * H, 1e-3f));
        Eng e{q, k, pack::DTYPE_BF16, pack::DTYPE_BF16, true, true, p};
        auto t = abba({[&](int) { gate_old(h4, kv, e, m); }, [&](int) { gate_new<false>(h4, kv, e, m); }, [&](int) { gate_new<true>(h4, kv, e, m); }}, reps, 10);
        std::printf("  %-4d %7.2f %7.2f %7.2f | %+.4f %+.4f\n", m, t[0], t[1], t[2], (t[1] - t[0]) * .002, (t[2] - t[0]) * .002);
    }
}
} // namespace

int kernel_micro_main(int reps) {
    CUDA(cudaStreamCreate(&S));
    router_exact(); engram_exact();
    if (reps > 0) { router_time(reps); engram_time(reps); }
    std::puts("PASS");
    return 0;
}
} // namespace ds41::runtime

int main(int argc, char** argv) { return ds41::runtime::kernel_micro_main(argc > 1 ? std::atoi(argv[1]) : 40); }
