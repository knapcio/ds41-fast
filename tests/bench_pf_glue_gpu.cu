// tests/bench_pf_glue_gpu.cu — per-kernel timing of the non-tensor-core prefill stages at the
// 16K ping-pong shapes (A: 2,336 local rows, B: 1,760), same TU sources as the runtime.
// DRAM-cold L2 before every sample. Usage: bench_pf_glue_gpu [filter]
#include "ds41_tp4_runtime.hpp"
#include "ds41_fork_slot_reserve.hpp"
#include "ds41_cuda_primitives.cuh"
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_engram_dedup.hpp"
#include "ds41_router_guard.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_staging.hpp"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_discard_stride.cuh"
#include "ds41_wormhole_roce.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <atomic>
#include <chrono>
#include <sstream>
#include <thread>
#include <vector>
#include <unistd.h>

namespace ds41::runtime {
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
#include "src/runtime/03_device_mem_mma.cuh"
// from ds41_prefill_opt.cuh
template <int BYTE_ID>
__device__ __forceinline__ void dev_mma_m16n8k32_e4m3_e2m1_bid(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa_pk, uint32_t sfb_pk
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3),
          "r"(sfa_pk), "h"((uint16_t)BYTE_ID), "h"((uint16_t)0),
          "r"(sfb_pk), "h"((uint16_t)BYTE_ID), "h"((uint16_t)0)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa_pk; (void)sfb_pk;
#endif
}
#include "ds41_prefill_mhc_opt.cuh"
#include "ds41_prefill_fused.cuh"
#define DS41_PREFILL_MHC_P21B_DEFINE_KERNELS 1
#include "ds41_prefill_mhc_direct_ag.cuh"
#undef DS41_PREFILL_MHC_P21B_DEFINE_KERNELS
#include "src/runtime/05_embed_mhc.cuh"
#include "src/runtime/06_norm_rope_quant.cuh"
#include "src/runtime/09_engram_csa2_kv.cuh"
#include "src/runtime/12_moe_router_csr.cuh"
#undef DS41_TP4_RUNTIME_TU

#define CK(e) do { cudaError_t r_ = (e); if (r_ != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(r_)); std::exit(2); } } while (0)

// Deterministic values with a roughly log-normal spread, like hidden states.
__global__ void g_fill_bf16(__nv_bfloat16* p, size_t n, uint32_t seed, float scale) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t x = uint32_t(i) * 2654435761u + seed; x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
        const float u = ((x & 0xffffu) + 0.5f) / 65536.0f, v = ((x >> 16) + 0.5f) / 65536.0f;
        p[i] = __float2bfloat16(scale * sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v));
    }
}
__global__ void g_fill_f32(float* p, size_t n, uint32_t seed, float lo, float hi) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t x = uint32_t(i) * 2654435761u + seed; x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
        p[i] = lo + (hi - lo) * ((x >> 8) / 16777216.0f);
    }
}
__global__ void g_empty() {}

template <class T> T* dev(size_t n) { T* p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }
void fb(__nv_bfloat16* p, size_t n, uint32_t s, float sc) { g_fill_bf16<<<512, 256>>>(p, n, s, sc); }
void ff(float* p, size_t n, uint32_t s, float lo, float hi) { g_fill_f32<<<512, 256>>>(p, n, s, lo, hi); }

void* g_flush; constexpr size_t kFlush = 64u << 20;
// Some kernels update h4 in place. Repeats would drift its values out of the fast exponent
// window and time the FP64 fallback instead, so every sample starts from the same rows.
__nv_bfloat16 *g_h4 = nullptr, *g_h4_init = nullptr; size_t g_h4_bytes = 0;
void reset_inputs(cudaStream_t s) {
    if (g_h4) CK(cudaMemcpyAsync(g_h4, g_h4_init, g_h4_bytes, cudaMemcpyDeviceToDevice, s));
}
const char* g_filter = "";
cudaStream_t g_s;

bool g_ab_only = false;
template <class F> float time_ms(const char* name, double gb, F f, int reps = 9) {
    if (g_ab_only || !std::strstr(name, g_filter)) return 0;
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> t;
    for (int i = 0; i < reps + 2; ++i) {
        reset_inputs(g_s);
        CK(cudaMemsetAsync(g_flush, i, kFlush, g_s));
        CK(cudaEventRecord(a, g_s)); f(); CK(cudaEventRecord(b, g_s)); CK(cudaStreamSynchronize(g_s));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (i > 1) t.push_back(ms);
    }
    CK(cudaGetLastError());
    std::sort(t.begin(), t.end());
    std::printf("%-44s %8.3f ms", name, t[t.size() / 2]);
    if (gb > 0) std::printf("  %6.1f GB/s of %.0f MB", gb / t[t.size() / 2] * 1e3, gb * 1e3);
    std::printf("\n"); std::fflush(stdout);
    return t[t.size() / 2];
}

// Another process on the GPU makes a timing worthless, whatever the node lock says. Polls for the
// whole measurement, so a job that comes and goes inside it is caught as well.
struct GpuMonitor {
    std::atomic<bool> stop{false}, foreign{false};
    std::atomic<int> polls{0};
    std::thread t;
    static bool others() {
        FILE* f = popen("nvidia-smi --query-compute-apps=pid --format=csv,noheader", "r");
        if (!f) return true;
        int pid; bool bad = false;
        while (std::fscanf(f, "%d", &pid) == 1) bad |= pid != int(getpid());
        return pclose(f) != 0 || bad;
    }
    GpuMonitor() { foreign = others(); polls = 1; t = std::thread([this] { while (!stop) { if (others()) foreign = true; ++polls; } }); }
    bool clean() { stop = true; if (t.joinable()) t.join(); if (others()) foreign = true; return !foreign; }
    ~GpuMonitor() { clean(); }
};
// Interleaved old/new pairs, order swapped every pair. Reports medians and the median of the
// paired differences, and only counts a block during which no other process used the GPU.
int g_rejected = 0;
template <class A, class B> void ab(const char* name, A old_f, B new_f, int pairs = 12) {
    if (!std::strstr(name, g_filter)) return;
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    auto one = [&](auto& f) {
        reset_inputs(g_s);
        CK(cudaMemsetAsync(g_flush, 1, kFlush, g_s));
        CK(cudaEventRecord(a, g_s)); f(); CK(cudaEventRecord(b, g_s)); CK(cudaStreamSynchronize(g_s));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); return ms;
    };
    auto mid = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    for (int attempt = 0; attempt < 6; ++attempt) {
        GpuMonitor gpu;
        std::vector<float> o, n, d;
        one(old_f); one(new_f);
        for (int i = 0; i < pairs; ++i) {
            float x, y;
            if (i & 1) { y = one(new_f); x = one(old_f); } else { x = one(old_f); y = one(new_f); }
            o.push_back(x); n.push_back(y); d.push_back(y - x);
        }
        if (!gpu.clean()) { ++g_rejected; std::this_thread::sleep_for(std::chrono::seconds(2)); continue; }
        int wins = 0; for (float x : d) wins += x < 0;
        std::printf("AB %-44s old %7.3f  new %7.3f  diff %+7.3f ms  (%+5.1f%%)  new faster %d/%d\n",
                    name, mid(o), mid(n), mid(d), 100 * mid(d) / mid(o), wins, pairs);
        std::fflush(stdout);
        return;
    }
    std::printf("AB %-44s NO CLEAN SAMPLE (another process on the GPU)\n", name); std::fflush(stdout);
}

void run_all() {
    constexpr int H = kHiddenSize, MA = 2336, MB = 1760, MM = MA;
    g_flush = dev<uint8_t>(kFlush);
    auto* h4 = dev<__nv_bfloat16>(size_t(MM) * 4 * H); fb(h4, size_t(MM) * 4 * H, 1, 0.8f);
    g_h4 = h4; g_h4_bytes = size_t(MM) * 8 * H; g_h4_init = dev<__nv_bfloat16>(size_t(MM) * 4 * H); fb(g_h4_init, size_t(MM) * 4 * H, 1, 0.8f);
    auto* asub = dev<__nv_bfloat16>(size_t(MM) * H); fb(asub, size_t(MM) * H, 2, 0.3f);
    auto* fsub = dev<__nv_bfloat16>(size_t(MM) * H); fb(fsub, size_t(MM) * H, 3, 0.3f);
    auto* apost = dev<float>(MM * 4); ff(apost, MM * 4, 4, 0.1f, 1.f);
    auto* acomb = dev<float>(MM * 16); ff(acomb, MM * 16, 5, 0.1f, 0.4f);
    auto* fpost = dev<float>(MM * 4); ff(fpost, MM * 4, 6, 0.1f, 1.f);
    auto* fcomb = dev<float>(MM * 16); ff(fcomb, MM * 16, 7, 0.1f, 0.4f);
    auto* pm = dev<float>(MM * 4); ff(pm, MM * 4, 8, 0.1f, 0.4f);
    auto* pm2 = dev<float>(MM * 4);
    auto* post2 = dev<float>(MM * 4); auto* comb2 = dev<float>(MM * 16);
    auto* hcfn = dev<float>(24 * 4 * H); ff(hcfn, 24 * 4 * H, 9, -0.05f, 0.05f);
    auto* hilo = dev<uint4>((H / 64) * 2304);
    auto* sc = dev<float>(3); ff(sc, 3, 10, 0.05f, 0.1f);
    auto* base = dev<float>(24); ff(base, 24, 11, -0.2f, 0.2f);
    auto* nw = dev<__nv_bfloat16>(H); fb(nw, H, 12, 1.0f);
    auto* xs = dev<__nv_bfloat16>(size_t((MM + 15) / 16) * 16 * H); // one-wave grids need a row each
    auto* xn = dev<__nv_bfloat16>(size_t(MM) * H);
    auto* fp8 = dev<uint8_t>(size_t(16384) * 6144); auto* fsc = dev<uint8_t>(size_t(16384) * 192);
    auto* ag = dev<uint8_t>(size_t(MM) * 5376);
    auto* inv = dev<float>(MM); auto* scores = dev<float>(size_t(MM) * 384);
    auto* gate = dev<__nv_bfloat16>(size_t(384) * H); fb(gate, size_t(384) * H, 13, 0.02f);
    auto* bias = dev<float>(384); ff(bias, 384, 14, -0.02f, 0.02f);
    auto* eids = dev<int32_t>(16384 * 6); auto* rw = dev<float>(16384 * 6);
    CK(cudaDeviceSynchronize());
    const int F32 = ds41::pack::DTYPE_F32;

    time_ms("hilo presplit", 0, [&] { rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256, 0, g_s>>>(hcfn, hilo, H); });
    // Deferred-norm post kernel: balanced persistent grid against one tile per CTA.
    for (int m : {1025, 1280, 1536, 1648, 1760, 1792, 1920, 2048, 2176, 2336}) {
        char nm[96];
        const int g1 = ds41_mhc_p13e_grid(m, 48, 1), full = (m + 15) / 16;
        auto post = [&](int grid) { return [=] { rt_mhc_p21b_128t_kernel<0, true, false><<<grid, 128, 0, g_s>>>(h4, asub, apost, acomb, nullptr, nullptr, nullptr, pm, hilo,
            sc, F32, base, F32, nw, nullptr, pm2, post2, comb2, xs, xn, nullptr, nullptr, ag, m, H, kRmsNormEps, 1, true, 0, 0, 5376, inv); }; };
        if (g1 == full) continue;
        std::snprintf(nm, sizeof nm, "sweep post m=%d grid %d -> %d", m, g1, full); ab(nm, post(g1), post(full));
    }
    for (int m : {MA, MB}) {
        char nm[96];
        auto pre = [&](auto p, int grid, int wx) { return [=] { rt_mhc_p21b_128t_kernel<1, false, decltype(p)::value><<<grid, 128, 0, g_s>>>(h4, asub, apost, acomb, fsub, fpost, fcomb, pm, hilo,
            sc, F32, base, F32, nw, nullptr, pm2, post2, comb2, xs, xn, fp8, fsc, nullptr, m, H, kRmsNormEps, wx, false, 0, m); }; };
        auto post = [&](auto p, int grid) { return [=] { rt_mhc_p21b_128t_kernel<0, true, decltype(p)::value><<<grid, 128, 0, g_s>>>(h4, asub, apost, acomb, nullptr, nullptr, nullptr, pm, hilo,
            sc, F32, base, F32, nw, nullptr, pm2, post2, comb2, xs, xn, nullptr, nullptr, ag, m, H, kRmsNormEps, 1, true, 0, 0, 5376, inv); }; };
        const int g0 = ds41_mhc_p13e_grid(m, 48, 0), g1 = ds41_mhc_p13e_grid(m, 48, 1);
        const std::false_type off{}; const std::true_type on{};
        std::snprintf(nm, sizeof nm, "pre  m=%d grid=%d pipe", m, g0);              ab(nm, pre(off, g0, 0), pre(on, g0, 0));
        for (int g : {64, 80, 96, (m + 15) / 16}) {
            std::snprintf(nm, sizeof nm, "pre  m=%d pipe, grid %d -> %d", m, g0, g); ab(nm, pre(on, g0, 0), pre(on, g, 0));
        }
        std::snprintf(nm, sizeof nm, "post m=%d grid=%d pipe", m, g1);              ab(nm, post(off, g1), post(on, g1));
        for (int g : {80, 96, (m + 15) / 16}) {
            std::snprintf(nm, sizeof nm, "post m=%d pipe, grid %d -> %d", m, g1, g); ab(nm, post(on, g1), post(on, g));
        }
        std::snprintf(nm, sizeof nm, "topk6 m=%d canonical -> p39e", m);
        ab(nm, [&] { rt_router_topk6_canonical_kernel<<<m, 32, 0, g_s>>>(scores, bias, F32, eids, rw, m, ag, 5376); },
               [&] { rt_prefill_p39e_router_packed_kernel<<<(m + 3) / 4, 128, 0, g_s>>>(scores, bias, F32, eids, rw, m, ag); });
    }
    for (int m : {MA, MB}) {
        char nm[96];
        const double row = H * 2.0 / 1e9;
        for (int pipe : {0, 1}) for (int g : {0, 48, 96}) for (int wx : {0, 1}) {
            const int grid = g ? g : ds41_mhc_p13e_grid(m, 48, wx);
            std::snprintf(nm, sizeof nm, "mhc_pre  MODE1 m=%d grid=%d%s xnorm=%d pipe=%d", m, grid, g ? "" : "*", wx, pipe);
            time_ms(nm, m * row * (4 + 4 + 2 + 0.5 + wx), [&] {
                auto go = [&](auto p) { rt_mhc_p21b_128t_kernel<1, false, decltype(p)::value><<<grid, 128, 0, g_s>>>(h4, asub, apost, acomb, fsub, fpost, fcomb, pm, hilo,
                    sc, F32, base, F32, nw, nullptr, pm2, post2, comb2, xs, xn, fp8, fsc, nullptr, m, H, kRmsNormEps, wx, false, 0, m); };
                if (pipe) go(std::true_type{}); else go(std::false_type{});
            });
        }
        for (int pipe : {0, 1}) for (int g : {0, 48, 96}) {
            const int grid = g ? g : ds41_mhc_p13e_grid(m, 48, 1);
            std::snprintf(nm, sizeof nm, "mhc_post MODE0 defer m=%d grid=%d%s pipe=%d", m, grid, g ? "" : "*", pipe);
            time_ms(nm, m * row * (4 + 1 + 1), [&] {
                auto go = [&](auto p) { rt_mhc_p21b_128t_kernel<0, true, decltype(p)::value><<<grid, 128, 0, g_s>>>(h4, asub, apost, acomb, nullptr, nullptr, nullptr, pm, hilo,
                    sc, F32, base, F32, nw, nullptr, pm2, post2, comb2, xs, xn, nullptr, nullptr, ag, m, H, kRmsNormEps, 1, true, 0, 0, 5376, inv); };
                if (pipe) go(std::true_type{}); else go(std::false_type{});
            });
        }
        std::snprintf(nm, sizeof nm, "router p43b m=%d", m);
        time_ms(nm, m * row * 1.5, [&] { ds41::prefill_attn_opt::launch_ffn_router_p43b(xn, gate, scores, m, {nw, inv, nullptr, nullptr, ag, 5376}, g_s); });
        std::snprintf(nm, sizeof nm, "topk6 canonical m=%d", m);
        time_ms(nm, 0, [&] { rt_router_topk6_canonical_kernel<<<m, 32, 0, g_s>>>(scores, bias, F32, eids, rw, m, ag, 5376); });
        std::snprintf(nm, sizeof nm, "topk6 p39e m=%d", m);
        time_ms(nm, 0, [&] { rt_prefill_p39e_router_packed_kernel<<<(m + 3) / 4, 128, 0, g_s>>>(scores, bias, F32, eids, rw, m, ag); });
        std::snprintf(nm, sizeof nm, "FFN chain (post+router+topk6) m=%d", m);
        time_ms(nm, m * row * 7.5, [&] {
            rt_mhc_p21b_128t_kernel<0, true><<<ds41_mhc_p13e_grid(m, 48, 1), 128, 0, g_s>>>(h4, asub, apost, acomb, nullptr, nullptr, nullptr, pm, hilo,
                sc, F32, base, F32, nw, nullptr, pm2, post2, comb2, xs, xn, nullptr, nullptr, ag, m, H, kRmsNormEps, 1, true, 0, 0, 5376, inv);
            ds41::prefill_attn_opt::launch_ffn_router_p43b(xn, gate, scores, m, {nw, inv, nullptr, nullptr, ag, 5376}, g_s);
            rt_router_topk6_canonical_kernel<<<m, 32, 0, g_s>>>(scores, bias, F32, eids, rw, m, ag, 5376);
        });
    }
    { // q_norm quant and KV emit
        auto* qr = dev<__nv_bfloat16>(size_t(MM) * 1280); fb(qr, size_t(MM) * 1280, 20, 0.5f);
        auto* kv = dev<__nv_bfloat16>(size_t(MM) * 512); fb(kv, size_t(MM) * 512, 21, 0.5f);
        auto* qn = dev<__nv_bfloat16>(1280); fb(qn, 1280, 22, 1.f);
        auto* pos = dev<int32_t>(MM); auto* fr = dev<float>(32); ff(fr, 32, 23, 0.f, 1.f);
        auto* kvq = dev<uint8_t>(size_t(MM) * 528);
        for (int m : {MA, MB}) {
            char nm[96]; std::snprintf(nm, sizeof nm, "q_norm+quant m=%d", m);
            time_ms(nm, m * 1280 * 3e-9, [&] { rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<false><<<m, 256, 0, g_s>>>(qr, qn, ds41::pack::DTYPE_BF16, fp8, fsc, m, 1280, kRmsNormEps); });
            std::snprintf(nm, sizeof nm, "kv norm+rope+emit m=%d", m);
            time_ms(nm, m * 512 * 3e-9, [&] { ds41::prefill_cqsp64::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<m, 256, 0, g_s>>>(kv, qn, ds41::pack::DTYPE_BF16, pos, fr, kvq, nullptr, m, kRmsNormEps); });
        }
    }
    { // Engram, one layer, local rows
        constexpr int K = kEngramFlatDim, N = kEngramKvOutDim;
        auto* raw = dev<uint8_t>(size_t(MM) * 24 * 264); auto* rows = dev<__nv_bfloat16>(size_t(MM) * K); fb(rows, size_t(MM) * K, 30, 0.5f);
        CK(cudaMemset(raw, 0x3a, size_t(MM) * 24 * 264));
        auto* ekv = dev<__nv_bfloat16>(size_t(MM) * N); fb(ekv, size_t(MM) * N, 31, 0.5f);
        auto* qw = dev<__nv_bfloat16>(4 * H); fb(qw, 4 * H, 32, 1.f);
        auto* kw = dev<__nv_bfloat16>(4 * H); fb(kw, 4 * H, 33, 1.f);
        auto* uniq = dev<int32_t>(MM); std::vector<int32_t> id(MM); for (int i = 0; i < MM; ++i) id[i] = i; CK(cudaMemcpy(uniq, id.data(), MM * 4, cudaMemcpyHostToDevice));
        for (int m : {MA, MB}) {
            char nm[96];
            std::snprintf(nm, sizeof nm, "engram gather+quant m=%d", m);
            time_ms(nm, m * K * 3e-9, [&] { ds41::engram_dedup_p24d::launch_engram_gather_quant_mxfp8(rows, uniq, fp8, fsc, m, K, g_s); });
            std::snprintf(nm, sizeof nm, "engram gate_add m=%d", m);
            ab(nm, [&] { rt_engram_gate_add_kernel<<<dim3(kHcMult, m), 256, 0, g_s>>>(h4, ekv, qw, ds41::pack::DTYPE_BF16, true, kw, ds41::pack::DTYPE_BF16, true, m, H, kRmsNormEps, uniq, nullptr); },
                   [&] { rt_engram_gate_add_prefill_kernel<<<dim3(kHcMult, m), 256, 0, g_s>>>(h4, ekv, qw, true, kw, true, m, kRmsNormEps, uniq, nullptr); });
            std::snprintf(nm, sizeof nm, "engram gate_add fast m=%d", m);
            time_ms(nm, m * H * 2e-9 * (4 + 4 + 4 + 1), [&] {
                launch_engram_gate_add(h4, ekv, qw, ds41::pack::DTYPE_BF16, true, kw, ds41::pack::DTYPE_BF16, true, m, uniq, nullptr, g_s); });
            std::snprintf(nm, sizeof nm, "engram gate_add m=%d", m);
            time_ms(nm, m * H * 2e-9 * (4 + 4 + 4 + 1), [&] {
                rt_engram_gate_add_kernel<<<dim3(kHcMult, m), 256, 0, g_s>>>(h4, ekv, qw, ds41::pack::DTYPE_BF16, true, kw, ds41::pack::DTYPE_BF16, true, m, H, kRmsNormEps, uniq, nullptr); });
        }
    }
    if (std::strstr("gaps: ", g_filter)) { // launch and event overhead
        cudaStream_t c; CK(cudaStreamCreateWithFlags(&c, cudaStreamNonBlocking));
        std::vector<cudaEvent_t> ev(128); for (auto& e : ev) CK(cudaEventCreate(&e));
        time_ms("gaps: 64 empty kernels", 0, [&] { for (int i = 0; i < 64; ++i) g_empty<<<1, 1, 0, g_s>>>(); });
        time_ms("gaps: 64 empty kernels + 2 events each", 0, [&] { for (int i = 0; i < 64; ++i) { cudaEventRecord(ev[i], g_s); g_empty<<<1, 1, 0, g_s>>>(); cudaEventRecord(ev[64 + i], g_s); } });
        time_ms("gaps: 64 event pairs, no kernels", 0, [&] { for (int i = 0; i < 64; ++i) { cudaEventRecord(ev[i], g_s); cudaEventRecord(ev[64 + i], g_s); } });
        time_ms("gaps: 64 cross-stream round trips", 0, [&] { for (int i = 0; i < 32; ++i) {
            g_empty<<<1, 1, 0, g_s>>>(); cudaEventRecord(ev[i], g_s); cudaStreamWaitEvent(c, ev[i], 0);
            g_empty<<<1, 1, 0, c>>>(); cudaEventRecord(ev[64 + i], c); cudaStreamWaitEvent(g_s, ev[64 + i], 0); } });
    }
}

// Byte comparison of every changed kernel against the one it replaces.
template <class T> std::vector<T> host(const T* p, size_t n) { std::vector<T> v(n); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
int g_cases = 0;
template <class T> void same(const std::vector<T>& a, const std::vector<T>& b, const char* what, int m) {
    ++g_cases;
    if (a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(T))) return;
    size_t i = 0, bad = 0, first = 0;
    for (; i < a.size(); ++i) if (std::memcmp(&a[i], &b[i], sizeof(T))) { if (!bad) first = i; ++bad; }
    std::printf("MISMATCH %s m=%d: %zu of %zu, first at %zu\n", what, m, bad, a.size(), first); std::exit(1);
}
// Sprinkles values that leave the fast exponent window: zeros, subnormals, tiny and huge.
void extremes(__nv_bfloat16* p, size_t n, int seed) {
    std::mt19937 rng(seed);
    const uint16_t odd[] = {0x0000, 0x8000, 0x0001, 0x807f, 0x0080, 0x1c12, 0x9c80, 0x2070, 0x2080, 0x5f01, 0xdf10, 0x5e80};
    auto v = host(p, n);
    for (size_t k = 0; k < n / 97 + 8; ++k) reinterpret_cast<uint16_t&>(v[rng() % n]) = odd[rng() % 12];
    CK(cudaMemcpy(p, v.data(), n * 2, cudaMemcpyHostToDevice));
}
// Runs old, new, old, new from the same rows, so a mismatch can be told apart from a kernel (or a
// test) that is not deterministic. g_s is a non-blocking stream: nothing orders it against the
// default stream, so every copy is followed by a device sync before a kernel may start.
void test_gate_add(int rounds = 1, bool unordered_copy = false) {
    constexpr int H = kHiddenSize, MM = 200, N = kEngramKvOutDim, BF = ds41::pack::DTYPE_BF16;
    const size_t nh = size_t(MM) * 4 * H;
    static auto *h0 = dev<__nv_bfloat16>(nh), *h1 = dev<__nv_bfloat16>(nh);
    static auto *kv = dev<__nv_bfloat16>(size_t(MM) * N), *qw = dev<__nv_bfloat16>(4 * H), *kw = dev<__nv_bfloat16>(4 * H);
    static auto* map = dev<int32_t>(MM); static auto* mask = dev<uint8_t>(MM);
    for (int round = 0; round < rounds; ++round) for (int seed = 0; seed < 12; ++seed) for (int m : {1, 129, 200}) {
        const int sd = seed + 100000 * round;
        fb(h0, nh, 100 + sd, seed % 3 == 0 ? 0.01f : seed % 3 == 1 ? 1.f : 60.f);
        fb(kv, size_t(MM) * N, 200 + sd, 0.5f); fb(qw, 4 * H, 300 + sd, 1.f); fb(kw, 4 * H, 400 + sd, 0.1f);
        CK(cudaDeviceSynchronize());
        if (seed >= 4) { extremes(h0, nh, sd); extremes(kv, size_t(MM) * N, sd + 50); }
        if (seed >= 8) { extremes(qw, 4 * H, sd); extremes(kw, 4 * H, sd); }
        std::vector<int32_t> mp(MM); std::vector<uint8_t> mk(MM);
        for (int i = 0; i < MM; ++i) { mp[i] = (i * 7) % m; mk[i] = i % 5 == 3; }
        CK(cudaMemcpy(map, mp.data(), MM * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(mask, mk.data(), MM, cudaMemcpyHostToDevice));
        const bool four = seed % 2; const int32_t* mpp = seed % 4 < 2 ? map : nullptr; const uint8_t* mkp = seed % 3 == 2 ? mask : nullptr;
        auto run = [&](bool fast, __nv_bfloat16* h) {
            if (fast) rt_engram_gate_add_prefill_kernel<<<dim3(4, m), 256, 0, g_s>>>(h, kv, qw, four, kw, four, m, kRmsNormEps, mpp, mkp);
            else rt_engram_gate_add_kernel<<<dim3(4, m), 256, 0, g_s>>>(h, kv, qw, BF, four, kw, BF, four, m, H, kRmsNormEps, mpp, mkp);
        };
        if (unordered_copy) { // the first version of this test: shows the race, proves nothing about the kernels
            CK(cudaMemcpy(h1, h0, nh * 2, cudaMemcpyDeviceToDevice));
            run(false, h0); run(true, h1);
            const auto x = host(h0, nh), y = host(h1, nh);
            g_rejected += std::memcmp(x.data(), y.data(), nh * 2) != 0;
            continue;
        }
        std::vector<__nv_bfloat16> out[4];
        for (int k = 0; k < 4; ++k) {
            CK(cudaMemcpy(h1, h0, nh * 2, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize());
            run(k & 1, h1); out[k] = host(h1, nh);
        }
        same(out[0], out[2], "gate_add old is not deterministic", m);
        same(out[1], out[3], "gate_add new is not deterministic", m);
        same(out[0], out[1], "engram gate_add", m);
    }
    if (!unordered_copy) std::printf("PASS engram gate_add fast: %d comparisons bit-identical\n", g_cases);
}

// PIPE variant of the P21B mHC kernel against the shipped one: every output buffer, all three
// modes, odd row counts, banded FFN input, deferred norm, persistent and one-wave grids.
template <int MODE, bool DEFER> void test_mhc_mode(int m, int grid, int seed, int wx, int bands) {
    constexpr int H = kHiddenSize, MM = 192, F32 = ds41::pack::DTYPE_F32;
    static __nv_bfloat16 *h0 = dev<__nv_bfloat16>(size_t(MM) * 4 * H), *asub = dev<__nv_bfloat16>(size_t(MM) * H),
                         *fsub = dev<__nv_bfloat16>(size_t(MM) * H), *nw = dev<__nv_bfloat16>(H), *xs = dev<__nv_bfloat16>(size_t(96) * 16 * H);
    static float *ap = dev<float>(MM * 4), *ac = dev<float>(MM * 16), *fp = dev<float>(MM * 4), *fc = dev<float>(MM * 16), *pm = dev<float>(MM * 4),
                 *fn = dev<float>(24 * 4 * H), *sc = dev<float>(3), *base = dev<float>(24);
    static uint4* hilo = dev<uint4>((H / 64) * 2304);
    struct Out { __nv_bfloat16 *h4, *h4o, *xn; float *pre, *post, *comb, *inv; uint8_t *fp8, *sc, *ag; };
    static Out o[2] = {};
    if (!o[0].h4) for (auto& x : o) x = {dev<__nv_bfloat16>(size_t(MM) * 4 * H), dev<__nv_bfloat16>(size_t(MM) * 4 * H), dev<__nv_bfloat16>(size_t(MM) * H),
        dev<float>(MM * 4), dev<float>(MM * 4), dev<float>(MM * 16), dev<float>(MM), dev<uint8_t>(size_t(MM) * H), dev<uint8_t>(size_t(MM) * 160), dev<uint8_t>(size_t(MM) * 5376)};
    fb(h0, size_t(MM) * 4 * H, seed, seed % 2 ? 0.8f : 40.f); fb(asub, size_t(MM) * H, seed + 1, 0.3f); fb(fsub, size_t(MM) * H, seed + 2, 0.3f); fb(nw, H, seed + 3, 1.f);
    if (seed % 3 == 2) { extremes(h0, size_t(MM) * 4 * H, seed); extremes(asub, size_t(MM) * H, seed + 9); }
    ff(ap, MM * 4, seed + 4, 0.1f, 1.f); ff(ac, MM * 16, seed + 5, 0.f, 0.4f); ff(fp, MM * 4, seed + 6, 0.1f, 1.f); ff(fc, MM * 16, seed + 7, 0.f, 0.4f);
    ff(pm, MM * 4, seed + 8, 0.f, 0.4f); ff(fn, 24 * 4 * H, seed + 10, -0.05f, 0.05f); ff(sc, 3, seed + 11, 0.05f, 0.1f); ff(base, 24, seed + 12, -0.2f, 0.2f);
    rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256, 0, 0>>>(fn, hilo, H);
    auto go = [&](auto p, Out& x) {
        CK(cudaMemcpyAsync(x.h4, h0, size_t(MM) * 8 * H, cudaMemcpyDeviceToDevice, 0));
        CK(cudaMemsetAsync(x.xn, 0, size_t(MM) * 2 * H, 0)); CK(cudaMemsetAsync(x.ag, 0, size_t(MM) * 5376, 0)); CK(cudaMemsetAsync(x.fp8, 0, size_t(MM) * H, 0));
        rt_mhc_p21b_128t_kernel<MODE, DEFER, decltype(p)::value><<<grid, 128, 0, 0>>>(x.h4, asub, ap, ac, fsub, fp, fc, pm, hilo, sc, F32, base, F32, nw,
            MODE == 0 && wx == 2 ? x.h4o : nullptr, x.pre, x.post, x.comb, xs, x.xn, x.fp8, x.sc, x.ag, m, H, kRmsNormEps, wx != 0, MODE == 0, bands ? H / bands : 0, bands ? m : 0, 5376, x.inv);
    };
    go(std::false_type{}, o[0]); go(std::true_type{}, o[1]);
    same(host(o[0].h4, size_t(m) * 4 * H), host(o[1].h4, size_t(m) * 4 * H), "mhc h4", m);
    if (MODE == 0) same(host(o[0].h4o, size_t(m) * 4 * H), host(o[1].h4o, size_t(m) * 4 * H), "mhc h4 out", m);
    same(host(o[0].xn, size_t(MM) * H), host(o[1].xn, size_t(MM) * H), "mhc x_norm", m);
    same(host(o[0].pre, m * 4), host(o[1].pre, m * 4), "mhc pre", m); same(host(o[0].post, m * 4), host(o[1].post, m * 4), "mhc post", m);
    same(host(o[0].comb, m * 16), host(o[1].comb, m * 16), "mhc comb", m); same(host(o[0].fp8, size_t(MM) * H), host(o[1].fp8, size_t(MM) * H), "mhc fp8", m);
    same(host(o[0].sc, size_t(MM) * 160), host(o[1].sc, size_t(MM) * 160), "mhc scale", m); same(host(o[0].ag, size_t(MM) * 5376), host(o[1].ag, size_t(MM) * 5376), "mhc ag", m);
    if (DEFER) same(host(o[0].inv, m), host(o[1].inv, m), "mhc inv_rms", m);
}
void test_topk() {
    const int before = g_cases;
    constexpr int MM = 512, E = 384;
    auto* sc = dev<float>(size_t(MM) * E); auto* bias = dev<float>(E);
    int32_t* id[2] = {dev<int32_t>(MM * 6), dev<int32_t>(MM * 6)}; float* rw[2] = {dev<float>(MM * 6), dev<float>(MM * 6)};
    uint8_t* ag[2] = {dev<uint8_t>(size_t(MM) * 5376), dev<uint8_t>(size_t(MM) * 5376)};
    std::mt19937 rng(9);
    for (int seed = 0; seed < 24; ++seed) for (int m : {1, 5, 440, 512}) {
        // sigmoid-like scores; from seed 8 many exact ties, from seed 16 also zeros of both signs
        std::vector<float> v(size_t(MM) * E), b(E);
        for (auto& x : v) { const float u = (rng() >> 8) / 16777216.0f; x = seed < 8 ? u * u * u : std::floor(u * 12) / 12.0f; if (seed >= 16 && rng() % 3 == 0) x = rng() % 2 ? 0.0f : -0.0f; }
        for (auto& x : b) x = seed % 4 == 3 ? 0.0f : seed < 8 ? ((rng() >> 8) / 16777216.0f - 0.5f) * 0.1f : float(int(rng() % 5) - 2) / 12.0f;
        // Rows without six eligible experts, or with a score sum that is not finite: both kernels
        // must apply the same repair (ds41_router_guard.cuh).
        if (seed % 3 == 1) for (int r = 0; r < MM; r += 7) {
            const int keep = int(rng() % 8), kind = int(rng() % 4);
            for (int e = 0; e < E; ++e) {
                float& x = v[size_t(r) * E + e];
                if (kind == 0) x = int(rng() % 64) < keep ? x : NAN;
                if (kind == 1) x = e < keep ? 0.5f : -INFINITY;
                if (kind == 2 && e % 100 == keep) x = INFINITY;
                if (kind == 3) x = e % 96 < keep ? 0.25f : -2e30f;
            }
        }
        CK(cudaMemcpy(sc, v.data(), v.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(bias, b.data(), E * 4, cudaMemcpyHostToDevice));
        for (int k = 0; k < 2; ++k) { CK(cudaMemset(id[k], 0xff, MM * 24)); CK(cudaMemset(rw[k], 0, MM * 24)); CK(cudaMemset(ag[k], 0, size_t(MM) * 5376)); }
        rt_router_topk6_canonical_kernel<<<m, 32, 0, 0>>>(sc, bias, ds41::pack::DTYPE_F32, id[0], rw[0], m, ag[0], 5376);
        rt_prefill_p39e_router_packed_kernel<<<(m + 3) / 4, 128, 0, 0>>>(sc, bias, ds41::pack::DTYPE_F32, id[1], rw[1], m, ag[1]);
        same(host(id[0], MM * 6), host(id[1], MM * 6), "topk ids", m); same(host(rw[0], MM * 6), host(rw[1], MM * 6), "topk weights", m);
        same(host(ag[0], size_t(MM) * 5376), host(ag[1], size_t(MM) * 5376), "topk packed", m);
    }
    std::printf("PASS topk6 p39e: %d buffer comparisons bit-identical, ties and signed zeros included\n", g_cases - before);
}
void test_mhc() {
    const int before = g_cases;
    int seed = 1000;
    for (int m : {1, 16, 37, 160, 192}) for (int grid : {(m + 15) / 16, 3}) for (int k = 0; k < 6; ++k) {
        test_mhc_mode<1, false>(m, grid, ++seed, k % 2, k % 3 == 1 ? 2 : k % 3 == 2 ? 5 : 0);
        test_mhc_mode<0, false>(m, grid, ++seed, k % 3, 0);
        test_mhc_mode<0, true>(m, grid, ++seed, 1 + k % 2, 0);
        test_mhc_mode<2, false>(m, grid, ++seed, k % 2, 0);
    }
    std::printf("PASS mhc PIPE: %d buffer comparisons bit-identical\n", g_cases - before);
}
// One rank: the sublayer outputs are FP32. `Mhc1` runs the two mHC steps of a prefill layer the way of the shipped
// kernels (P13E and a Sinkhorn launch) or with P21B<SUB_F32>, and P21B MODE 1 for both updates of h4 in one pass.
__global__ void rt_round_bf16_kernel(const float* in, __nv_bfloat16* out, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}
struct Mhc1 {
    static constexpr int H = kHiddenSize, F32 = ds41::pack::DTYPE_F32;
    int m = 0;
    __nv_bfloat16 *h4 = nullptr, *h4o = nullptr, *nw = nullptr, *xs = nullptr, *xn = nullptr, *sub2b = nullptr;
    float *sub1 = nullptr, *sub2 = nullptr, *post1 = nullptr, *comb1 = nullptr, *post2 = nullptr, *comb2 = nullptr, *pm = nullptr;
    float *fn = nullptr, *sc = nullptr, *base = nullptr, *mix = nullptr, *pre_o = nullptr, *post_o = nullptr, *comb_o = nullptr, *inv = nullptr, *scores = nullptr;
    uint8_t *fp8 = nullptr, *fsc = nullptr;
    __nv_bfloat16* gate = nullptr;
    uint4* hilo = nullptr;
    void alloc(int rows) {
        m = rows; const size_t M = rows;
        h4 = dev<__nv_bfloat16>(M * 4 * H); h4o = dev<__nv_bfloat16>(M * 4 * H); nw = dev<__nv_bfloat16>(H); xs = dev<__nv_bfloat16>(size_t(96) * 16 * H); xn = dev<__nv_bfloat16>(M * H); sub2b = dev<__nv_bfloat16>(M * H);
        sub1 = dev<float>(M * H); sub2 = dev<float>(M * H); post1 = dev<float>(M * 4); comb1 = dev<float>(M * 16); post2 = dev<float>(M * 4); comb2 = dev<float>(M * 16); pm = dev<float>(M * 4);
        fn = dev<float>(24 * 4 * H); sc = dev<float>(3); base = dev<float>(24); mix = dev<float>(M * 24); pre_o = dev<float>(M * 4); post_o = dev<float>(M * 4); comb_o = dev<float>(M * 16);
        inv = dev<float>(M); scores = dev<float>(M * 384); fp8 = dev<uint8_t>(M * H); fsc = dev<uint8_t>(M * (H / 32)); gate = dev<__nv_bfloat16>(size_t(384) * H); hilo = dev<uint4>((H / 64) * 2304);
    }
    void inputs(int seed, float scale) {
        const size_t M = m;
        fb(h4, M * 4 * H, seed, scale); fb(nw, H, seed + 3, 1.f); fb(gate, size_t(384) * H, seed + 4, 0.02f);
        ff(sub1, M * H, seed + 1, -0.6f, 0.6f); ff(sub2, M * H, seed + 2, -0.6f, 0.6f);
        ff(post1, M * 4, seed + 5, 0.1f, 1.f); ff(comb1, M * 16, seed + 6, 0.f, 0.4f); ff(post2, M * 4, seed + 7, 0.1f, 1.f); ff(comb2, M * 16, seed + 8, 0.f, 0.4f);
        ff(pm, M * 4, seed + 9, 0.f, 0.4f); ff(fn, 24 * 4 * H, seed + 10, -0.05f, 0.05f); ff(sc, 3, seed + 11, 0.05f, 0.1f); ff(base, 24, seed + 12, -0.2f, 0.2f);
    }
    void sinkhorn(cudaStream_t s) { rt_mhc_split_sinkhorn_kernel<<<m, 16, 0, s>>>(mix, sc, F32, base, F32, pre_o, post_o, comb_o, m); }
    void presplit(cudaStream_t s) { rt_mhc_presplit_hc_fn_f32_p21b_kernel<<<H / 64, 256, 0, s>>>(fn, hilo, H); }
    // The attention output in BF16, as wo_b writes it. The inputs come on the default stream.
    void round_sub(cudaStream_t s) { CK(cudaDeviceSynchronize()); rt_round_bf16_kernel<<<(size_t(m) * H + 255) / 256, 256, 0, s>>>(sub2, sub2b, size_t(m) * H); }
    // One update of h4 and the input of the next sublayer.
    void step_old(cudaStream_t s, const __nv_bfloat16* in, const float* sub, const float* post, const float* comb, __nv_bfloat16* out, int wx, bool sink = true) {
        rt_mhc_post_update_next_fused_p13e_kernel<false, true><<<ds41_mhc_p13e_grid(m, 48, wx), 128, 0, s>>>(
            in, sub, post, comb, pm, fn, nw, out, mix, xn, fp8, fsc, m, H, kRmsNormEps, wx);
        if (sink) sinkhorn(s);
    }
    template <bool DEFER> void step_new(cudaStream_t s, __nv_bfloat16* in, const float* sub, const float* post, const float* comb, __nv_bfloat16* out, int wx, int grid = 0) {
        presplit(s);
        launch_mhc_p21b<0, DEFER, 1>(grid ? grid : ds41::prefill_p21b::mhc_p21b_grid(m, 48, wx), s,
            in, sub, post, comb, nullptr, nullptr, nullptr, pm, hilo, sc, F32, base, F32, nw, out, pre_o, post_o, comb_o, xs, xn,
            DEFER ? nullptr : fp8, DEFER ? nullptr : fsc, nullptr, m, H, kRmsNormEps, wx, wx != 0, 0, 0, 5376, inv);
    }
    // Both updates of h4 in place.
    template <bool DEFER, bool BF16 = false> void both(cudaStream_t s, int wx, int grid = 0, float* post_to = nullptr, float* comb_to = nullptr) {
        presplit(s);
        launch_mhc_p21b<1, DEFER, BF16 ? 1 : 3>(grid ? grid : ds41::prefill_p21b::mhc_p21b_grid(m, 48, wx), s,
            h4, sub1, post1, comb1, BF16 ? static_cast<const void*>(sub2b) : sub2, post2, comb2, pm, hilo, sc, F32, base, F32, nw, nullptr,
            pre_o, post_to ? post_to : post_o, comb_to ? comb_to : comb_o, xs, xn,
            DEFER ? nullptr : fp8, DEFER ? nullptr : fsc, nullptr, m, H, kRmsNormEps, wx, wx != 0, 0, 0, 5376, inv);
    }
    void router_old(cudaStream_t s) { ds41::prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(xn, gate, scores, m, 384, H, 1.0f, nullptr, s); }
    void router_p43b(cudaStream_t s) { ds41::prefill_attn_opt::launch_ffn_router_p43b(xn, gate, scores, m, {nw, inv, fp8, fsc, nullptr, 5376}, s); }
};
void bench_one_rank(int m) {
    static Mhc1 k; k.alloc(m); k.inputs(77, 0.8f); k.round_sub(g_s); CK(cudaDeviceSynchronize());
    g_flush = g_flush ? g_flush : dev<uint8_t>(kFlush); g_h4 = nullptr;
    char nm[96]; const auto s = g_s; const int G = ds41::prefill_p21b::mhc_p21b_grid(m, 48, 1);
    const auto old_ffn = [&] { k.step_old(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 1); };
    const auto old_att = [&] { k.step_old(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 0); };
    std::snprintf(nm, sizeof nm, "w1 m=%d attn->ffn p13e -> p21b", m); ab(nm, old_ffn, [&] { k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 1); });
    std::snprintf(nm, sizeof nm, "w1 m=%d attn->ffn+router p13e -> p21b", m);
    ab(nm, [&] { old_ffn(); k.router_old(s); }, [&] { k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 1); k.router_old(s); });
    std::snprintf(nm, sizeof nm, "w1 m=%d attn->ffn+router p13e -> p21b+p43b", m);
    ab(nm, [&] { old_ffn(); k.router_old(s); }, [&] { k.step_new<true>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 1); k.router_p43b(s); });
    std::snprintf(nm, sizeof nm, "w1 m=%d ffn->attn p13e -> p21b", m); ab(nm, old_att, [&] { k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 0); });
    std::snprintf(nm, sizeof nm, "w1 m=%d ffn->attn xnorm p13e -> p21b", m); ab(nm, old_ffn, [&] { k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 1); });
    const auto pair_old = [&] { old_att(); k.step_old(s, k.h4o, k.sub2, k.post2, k.comb2, k.h4, 1); k.router_old(s); };
    const auto pair_new = [&](bool defer) {
        k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, nullptr, 0);
        if (defer) { k.both<true>(s, 1); k.router_p43b(s); } else { k.both<false>(s, 1); k.router_old(s); }
    };
    std::snprintf(nm, sizeof nm, "w1 m=%d both steps+router -> p21b", m);
    ab(nm, pair_old, [&] { k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 0); k.step_new<false>(s, k.h4o, k.sub2, k.post2, k.comb2, k.h4, 1); k.router_old(s); });
    std::snprintf(nm, sizeof nm, "w1 m=%d both steps+router -> p21b+p43b", m);
    ab(nm, pair_old, [&] { k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 0); k.step_new<true>(s, k.h4o, k.sub2, k.post2, k.comb2, k.h4, 1); k.router_p43b(s); });
    std::snprintf(nm, sizeof nm, "w1 m=%d both steps+router -> h4 once", m); ab(nm, pair_old, [&] { pair_new(false); });
    std::snprintf(nm, sizeof nm, "w1 m=%d both steps+router -> h4 once+p43b", m); ab(nm, pair_old, [&] { pair_new(true); });
    std::snprintf(nm, sizeof nm, "w1 m=%d h4 once+p43b, attention FP32 -> BF16", m);
    ab(nm, [&] { k.both<true>(s, 1); k.router_p43b(s); }, [&] { k.both<true, true>(s, 1); k.router_p43b(s); });
    for (int g : {48, 64, 80}) if (g < G) {
        std::snprintf(nm, sizeof nm, "w1 m=%d grid %d -> %d attn->ffn defer", m, G, g);
        ab(nm, [&] { k.step_new<true>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 1); }, [&] { k.step_new<true>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 1, g); });
        std::snprintf(nm, sizeof nm, "w1 m=%d grid %d -> %d h4 once defer", m, G, g); ab(nm, [&] { k.both<true>(s, 1); }, [&] { k.both<true>(s, 1, g); });
    }
    for (int g : {64, 80, G}) {
        std::snprintf(nm, sizeof nm, "w1 m=%d grid 48 -> %d ffn->attn", m, g);
        ab(nm, [&] { k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 0); }, [&] { k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 0, g); });
        std::snprintf(nm, sizeof nm, "w1 m=%d grid 48 -> %d ffn->attn, h4 not written", m, g);
        ab(nm, [&] { k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, nullptr, 0); }, [&] { k.step_new<false>(s, k.h4, k.sub1, k.post1, k.comb1, nullptr, 0, g); });
    }
    for (int wx : {0, 1}) {
        std::snprintf(nm, sizeof nm, "w1 m=%d p13e wx=%d without sinkhorn", m, wx); time_ms(nm, 0, [&] { k.step_old(s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, wx, false); });
    }
    std::snprintf(nm, sizeof nm, "w1 m=%d sinkhorn", m); time_ms(nm, 0, [&] { k.sinkhorn(s); });
    std::snprintf(nm, sizeof nm, "w1 m=%d router", m); time_ms(nm, 0, [&] { k.router_old(s); });
    std::snprintf(nm, sizeof nm, "w1 m=%d copy act_fp8+scale", m);
    time_ms(nm, 0, [&] { CK(cudaMemcpyAsync(k.xn, k.fp8, size_t(m) * Mhc1::H, cudaMemcpyDeviceToDevice, s)); CK(cudaMemcpyAsync(k.xn + size_t(m) * Mhc1::H / 2, k.fsc, size_t(m) * Mhc1::H / 32, cudaMemcpyDeviceToDevice, s)); });
    std::snprintf(nm, sizeof nm, "w1 m=%d discard fp32 sub", m);
    time_ms(nm, 0, [&] { ds41::prefill_p15o::launch_p15o_discard_l2_range(k.sub1, size_t(m) * Mhc1::H * 4, s); });
}
// Every output of P21B<SUB_F32> against P13E, a Sinkhorn launch and the router kernel.
void test_one_rank() {
    const int before = g_cases; constexpr int H = kHiddenSize;
    for (int m : {1, 17, 160, 1025, 1793}) {
        Mhc1 k; k.alloc(m); const size_t M = m;
        auto* keep = dev<__nv_bfloat16>(M * 4 * H);
        struct Snap { std::vector<__nv_bfloat16> h4, xn; std::vector<uint8_t> fp8, sc; std::vector<float> pre, post, comb, scores; };
        const auto snap = [&](const __nv_bfloat16* h, bool x) {
            Snap r; if (h) r.h4 = host(h, M * 4 * H);
            if (x) r.xn = host(k.xn, M * H);
            r.fp8 = host(k.fp8, M * H); r.sc = host(k.fsc, M * (H / 32)); r.pre = host(k.pre_o, M * 4); r.post = host(k.post_o, M * 4); r.comb = host(k.comb_o, M * 16); r.scores = host(k.scores, M * 384);
            for (void* p : {(void*)k.fp8, (void*)k.fsc, (void*)k.pre_o, (void*)k.scores}) CK(cudaMemset(p, 0x55, p == k.fp8 ? M * H : p == k.fsc ? M * (H / 32) : p == k.pre_o ? M * 16 : M * 384 * 4));
            CK(cudaMemset(k.xn, 0x55, M * H * 2)); CK(cudaMemset(k.post_o, 0x55, M * 16)); CK(cudaMemset(k.comb_o, 0x55, M * 64)); CK(cudaMemset(k.h4o, 0x55, M * 8 * H));
            CK(cudaDeviceSynchronize()); return r;
        };
        const auto cmp = [&](const Snap& a, const Snap& b, const char* what) {
            char t[96]; const auto n = [&](const char* f) { std::snprintf(t, sizeof t, "one rank %s: %s", what, f); return t; };
            if (!a.h4.empty() && !b.h4.empty()) same(a.h4, b.h4, n("h4"), m);
            if (!a.xn.empty() && !b.xn.empty()) same(a.xn, b.xn, n("x_norm"), m);
            same(a.fp8, b.fp8, n("fp8"), m); same(a.sc, b.sc, n("scale"), m); same(a.pre, b.pre, n("pre"), m); same(a.post, b.post, n("post"), m); same(a.comb, b.comb, n("comb"), m); same(a.scores, b.scores, n("scores"), m);
        };
        (void)snap(nullptr, false);
        for (int seed = 0; seed < 6; ++seed) {
            k.inputs(5000 + 40 * seed + m, seed % 2 ? 0.8f : 40.f);
            if (seed % 3 == 2) {
                extremes(k.h4, M * 4 * H, seed);
                auto v = host(k.sub1, M * H); std::mt19937 rng(seed);
                const float odd[] = {0.f, -0.f, 1e-40f, 1.00390625f, 1.01171875f, 3e38f, -1e20f, 1e-30f}; // ties of the BF16 rounding, too
                for (size_t i = 0; i < v.size() / 97 + 8; ++i) v[rng() % v.size()] = odd[rng() % 8];
                CK(cudaMemcpy(k.sub1, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
            }
            k.round_sub(g_s);
            CK(cudaDeviceSynchronize()); CK(cudaMemcpy(keep, k.h4, M * 8 * H, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize());
            const auto rewind = [&] { CK(cudaMemcpy(k.h4, keep, M * 8 * H, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize()); };
            for (int wx : {0, 1}) {
                k.step_old(g_s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, wx); if (wx) k.router_old(g_s);
                const Snap a = snap(k.h4o, wx);
                for (int grid : {0, 3}) {
                    if (grid && grid > (m + 15) / 16) continue;
                    k.step_new<false>(g_s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, wx, grid); if (wx) k.router_old(g_s);
                    cmp(a, snap(k.h4o, wx), "p21b");
                    k.step_new<false>(g_s, k.h4, k.sub1, k.post1, k.comb1, nullptr, wx, grid); if (wx) k.router_old(g_s);
                    cmp(a, snap(nullptr, wx), "p21b without h4");
                }
                if (wx) { k.step_new<true>(g_s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 1); k.router_p43b(g_s); cmp(a, snap(k.h4o, false), "p21b+p43b"); }
            }
            // Two updates, one kernel after the other and both in one, in place.
            k.step_old(g_s, k.h4, k.sub1, k.post1, k.comb1, k.h4o, 0); k.step_old(g_s, k.h4o, k.sub2, k.post2, k.comb2, k.h4, 1); k.router_old(g_s);
            const Snap a = snap(k.h4, true); rewind();
            for (int grid : {0, 3}) {
                if (grid && grid > (m + 15) / 16) continue;
                k.both<false>(g_s, 1, grid); k.router_old(g_s); cmp(a, snap(k.h4, true), "both updates"); rewind();
                k.both<true>(g_s, 1, grid); k.router_p43b(g_s); cmp(a, snap(k.h4, false), "both updates+p43b"); rewind();
                k.both<false, true>(g_s, 1, grid); k.router_old(g_s); cmp(a, snap(k.h4, true), "both updates, BF16"); rewind();
                k.both<true, true>(g_s, 1, grid); k.router_p43b(g_s); cmp(a, snap(k.h4, false), "both updates+p43b, BF16"); rewind();
            }
            // The engine writes the new coefficients over those of the first update.
            k.both<true, true>(g_s, 1, 0, k.post1, k.comb1); k.router_p43b(g_s);
            CK(cudaMemcpyAsync(k.post_o, k.post1, M * 16, cudaMemcpyDeviceToDevice, g_s)); CK(cudaMemcpyAsync(k.comb_o, k.comb1, M * 64, cudaMemcpyDeviceToDevice, g_s));
            cmp(a, snap(k.h4, false), "both updates, coefficients in place"); rewind();
        }
        for (void* p : {(void*)keep, (void*)k.h4, (void*)k.h4o, (void*)k.sub1, (void*)k.sub2, (void*)k.xn, (void*)k.scores, (void*)k.xs, (void*)k.fp8}) CK(cudaFree(p));
    }
    std::printf("PASS one rank mHC: %d buffer comparisons bit-identical\n", g_cases - before);
}
} // namespace
int glue_bench(int argc, char** argv) {
    if (argc > 1) g_filter = argv[1];
    if (argc > 1 && !std::strcmp(argv[1], "ab")) { g_ab_only = true; g_filter = argc > 2 ? argv[2] : ""; }
    CK(cudaStreamCreateWithFlags(&g_s, cudaStreamNonBlocking));
    if (argc > 1 && !std::strcmp(argv[1], "gate-stress")) { // under a competing load on another stream
        cudaStream_t busy; CK(cudaStreamCreateWithFlags(&busy, cudaStreamNonBlocking));
        std::atomic<bool> stop{false};
        auto* junk = dev<float>(size_t(64) << 20);
        std::thread load([&] { while (!stop) { for (int i = 0; i < 8; ++i) g_fill_f32<<<4096, 256, 0, busy>>>(junk, size_t(64) << 20, i, 0.f, 1.f); cudaStreamSynchronize(busy); } });
        test_gate_add(12, true);
        std::printf("unordered copy (old test): %d of 432 cases differ\n", g_rejected); g_rejected = 0;
        test_gate_add(25);
        stop = true; load.join();
        return 0;
    }
    if (argc > 1 && !std::strcmp(argv[1], "eq")) { test_gate_add(); test_topk(); test_mhc(); test_one_rank(); return 0; }
    if (argc > 1 && !std::strcmp(argv[1], "eq1")) { test_one_rank(); return 0; }
    if (argc > 1 && !std::strcmp(argv[1], "w1")) { g_filter = "w1"; bench_one_rank(argc > 2 ? std::atoi(argv[2]) : 16384); return 0; }
    run_all();
    if (g_rejected) std::printf("%d blocks rejected: another process was on the GPU\n", g_rejected);
    return 0;
}
} // namespace ds41::runtime
int main(int argc, char** argv) { return ds41::runtime::glue_bench(argc, argv); }
