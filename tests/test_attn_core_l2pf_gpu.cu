// tests/test_attn_core_l2pf_gpu.cu: the L2 prefetch beside the attention core with the shapes of one, two and four nodes.
//
//   make test-attn-core-l2pf-gpu            bytes, then the timing table
//
// Twenty layers in one captured graph, cold weights: a core that leaves memory idle for 40 us, an mHC-sized read beside it,
// the prefetch on the aux stream, then the production wo_a and wo_b and a read of 24 MB in place of the router. Every arm has
// to give the bytes of the arm without prefetch in all outputs of all layers, must not write behind them and must leave the
// weights alone. The table compares size and CTAs of the prefetch, and whether wo_a waits for it (early join) or not (late
// join, DS41_ATTN_L2PF_LATE_JOIN). Weights are synthetic, and a real core reads memory too: the table says what is possible,
// not what a step gains. Exit 0: bytes equal. 1: not. 2: no GPU.
#include "ds41_config.h"
#include "ds41_decode_fused.cuh"
#include "ds41_router_l2_prefetch_cuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace ds41;
namespace {
#define GPU(...) do { const cudaError_t ec = (__VA_ARGS__); if (ec != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(ec)); std::exit(2); } } while (0)

constexpr int R = kOLoraRank, K = 4096, H = kHiddenSize, L = 20, MaxM = 64, Guard = 4096;
constexpr size_t Wa = size_t(kOGroups) * R * K, Wb = size_t(H) * kOGroups * R, MB = size_t(1) << 20;
constexpr size_t MidMax = size_t(MaxM) * kOGroups * R * 33 / 32, OutMax = size_t(MaxM) * H * 4, Slot = MidMax + OutMax + 2 * Guard;

__host__ __device__ uint32_t mix(uint32_t x) { x = (x ^ (x >> 16)) * 0x7feb352du; x = (x ^ (x >> 15)) * 0x846ca68bu; return x ^ (x >> 16); }
// 1: finite E4M3. 2: UE8M0 near one.
__global__ void fill_kernel(uint8_t* p, size_t n, uint32_t seed, int kind) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t x = mix(uint32_t(i) ^ seed);
        p[i] = kind == 1 ? uint8_t((x & 128) | ((x >> 8) % 127)) : uint8_t(119 + x % 9);
    }
}
__global__ void idle_kernel(unsigned long long ns) {
    unsigned long long t0, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now)); } while (now < t0 + ns);
}
__global__ void read_kernel(const uint4* p, size_t n, uint32_t* sink) {
    uint32_t a = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) a ^= p[i].x;
    if (a == 0x9e3779b9u) sink[blockIdx.x] = 1;
}
__global__ void sum_kernel(const uint32_t* p, size_t n, unsigned long long* out) {
    unsigned long long a = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) a += p[i] * (2ull * i + 1ull);
    atomicAdd(out, a);
}

struct Cfg { double mb; int ctas; unsigned pace; bool late; };
constexpr Cfg kCfg[] = {{0, 1, 0, false}, {2, 1, 128, false}, {2, 1, 128, true}, {4, 1, 128, false}, {8, 2, 128, false}, {8, 2, 128, true},
                        {8, 4, 128, false}, {8, 4, 128, true}, {10, 4, 128, true}, {12, 4, 128, false}, {12, 4, 128, true}, {12, 6, 128, true},
                        {14, 4, 128, true}, {16, 4, 128, true}};
constexpr size_t kArms = sizeof(kCfg) / sizeof(kCfg[0]), kToday = 1;
} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) { std::fprintf(stderr, "no GPU\n"); return 2; }
    cudaStream_t S{}, A{}, X{};
    int least, greatest;
    GPU(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    GPU(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    GPU(cudaStreamCreateWithPriority(&A, cudaStreamNonBlocking, greatest));
    GPU(cudaStreamCreateWithPriority(&X, cudaStreamNonBlocking, greatest));
    cudaEvent_t fork{}, fetched{}, mhc{}, t0{}, t1{};
    for (cudaEvent_t* e : {&fork, &fetched, &mhc}) GPU(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    GPU(cudaEventCreate(&t0));
    GPU(cudaEventCreate(&t1));
    const auto alloc = [](size_t n) { void* p{}; GPU(cudaMalloc(&p, n)); return static_cast<uint8_t*>(p); };
    const size_t weights = (Wa + Wb) * 33 / 32 * L;
    uint8_t *w = alloc(weights), *pool = alloc(256 * MB), *act = alloc(size_t(MaxM) * kOGroups * K * 33 / 32), *out = alloc(Slot * L);
    uint8_t *wa = w, *sa = wa + Wa * L, *wb = sa + Wa / 32 * L, *sb = wb + Wb * L, *asc = act + size_t(MaxM) * kOGroups * K;
    auto* sink = reinterpret_cast<uint32_t*>(alloc(MB));
    auto* sum = reinterpret_cast<unsigned long long*>(alloc(8));
    const auto fill = [&](uint8_t* p, size_t n, uint32_t seed, int kind) { fill_kernel<<<2048, 256, 0, S>>>(p, n, seed, kind); GPU(cudaGetLastError()); };
    fill(wa, Wa * L, 1, 1); fill(sa, Wa / 32 * L, 2, 2); fill(wb, Wb * L, 3, 1); fill(sb, Wb / 32 * L, 4, 2);
    fill(pool, 256 * MB, 6, 1); fill(act, asc - act, 7, 1); fill(asc, size_t(MaxM) * kOGroups * K / 32, 8, 2);
    const auto checksum = [&] {
        GPU(cudaMemsetAsync(sum, 0, 8, S));
        sum_kernel<<<2048, 256, 0, S>>>(reinterpret_cast<const uint32_t*>(w), weights / 4, sum);
        unsigned long long v = 0;
        GPU(cudaMemcpyAsync(&v, sum, 8, cudaMemcpyDeviceToHost, S)); GPU(cudaStreamSynchronize(S));
        return v;
    };
    const auto before = checksum();

    int compared = 0;
    for (int nodes : {2, 1, 4}) for (int m : {1, 3, 5, 8, 12, 16, 24, 32, 39, 64}) {
        if (m > 12 && nodes != 2) continue;
        const int g = kOGroups / nodes, cols = g * R;
        const size_t la = size_t(g) * R * K, lb = size_t(H) * cols;
        std::vector<cudaGraphExec_t> exec;
        std::vector<uint8_t> want, got(Slot * L);
        for (const Cfg& c : kCfg) {
            cudaGraph_t graph{};
            cudaGraphExec_t e{};
            GPU(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
            for (int l = 0; l < L; ++l) {
                const uint8_t *a = wa + Wa * l, *b = wb + Wb * l;
                uint8_t *mid = out + Slot * l, *msc = mid + size_t(m) * cols, *y = mid + MidMax + Guard;
                GPU(cudaEventRecord(fork, S));
                GPU(cudaStreamWaitEvent(X, fork, 0));
                read_kernel<<<120, 128, 0, X>>>(reinterpret_cast<const uint4*>(pool + (240 + 2 * (l & 1)) * MB), 2 * MB / 16 / nodes, sink);
                GPU(cudaEventRecord(mhc, X));
                if (c.mb > 0) {
                    GPU(cudaStreamWaitEvent(A, fork, 0));
                    const size_t cap = p20bd::clamp_attn_l2pf_cap_bytes(size_t(c.mb * double(MB)), c.ctas, c.pace);
                    p20bd::cuda::launch_attn_window_l2pf(p20bd::plan_attn_window_l2pf_spans(a, la, false, b, lb, false, cap), c.ctas, c.pace, A, false, true);
                    GPU(cudaEventRecord(fetched, A));
                }
                idle_kernel<<<1, 32, 0, S>>>(40000ull);
                if (c.mb > 0 && !c.late) GPU(cudaStreamWaitEvent(S, fetched, 0));
                GPU(decode_fused::launch_wo_a_fp8_p12(act, asc, a, sa + Wa / 32 * l, mid, msc, m, R, K, g, 0, S));
                GPU(decode_fused::launch_wo_b_p12(mid, msc, b, sb + Wb / 32 * l, reinterpret_cast<float*>(y), m, H, cols, 0, cols, S));
                GPU(cudaStreamWaitEvent(S, mhc, 0));
                read_kernel<<<192, 128, 0, S>>>(reinterpret_cast<const uint4*>(pool + size_t(l % 10) * 24 * MB), 24 * MB / 16, sink);
            }
            GPU(cudaGetLastError());
            if (c.mb > 0 && c.late) GPU(cudaStreamWaitEvent(S, fetched, 0));
            GPU(cudaStreamEndCapture(S, &graph));
            GPU(cudaGraphInstantiate(&e, graph, 0));
            GPU(cudaGraphDestroy(graph));
            exec.push_back(e);
            GPU(cudaMemsetAsync(out, 0xa5, Slot * L, S));
            GPU(cudaGraphLaunch(e, S));
            GPU(cudaStreamSynchronize(S));
            GPU(cudaMemcpy(got.data(), out, got.size(), cudaMemcpyDeviceToHost));
            for (int l = 0; l < L; ++l) {
                const uint8_t* s = got.data() + Slot * l;
                const size_t mid = size_t(m) * cols * 33 / 32, y = MidMax + Guard, end = y + size_t(m) * H * 4;
                const auto untouched = [&](size_t from, size_t to) { return std::all_of(s + from, s + to, [](uint8_t v) { return v == 0xa5; }); };
                if (!untouched(mid, y) || !untouched(end, Slot) || untouched(0, mid) || untouched(y, end)) {
                    std::printf("FAIL nodes %d M=%d %.0f MB %d CTA layer %d: a write behind the output, or none\n", nodes, m, c.mb, c.ctas, l);
                    return 1;
                }
            }
            if (want.empty()) want = got;
            if (want != got) { std::printf("FAIL nodes %d M=%d %.0f MB %d CTA late=%d: other bytes\n", nodes, m, c.mb, c.ctas, c.late); return 1; }
            compared += L;
        }
        if (m == 3 || m == 8 || m > 12) {
            std::vector<std::vector<float>> t(kArms);
            for (size_t i = 0; i < 32; ++i) for (size_t k = 0; k < kArms; ++k) {
                const size_t j = (k + i) % kArms;
                float ms;
                GPU(cudaEventRecord(t0, S)); GPU(cudaGraphLaunch(exec[j], S)); GPU(cudaEventRecord(t1, S));
                GPU(cudaEventSynchronize(t1)); GPU(cudaEventElapsedTime(&ms, t0, t1));
                if (i > 1) t[j].push_back(ms);
            }
            for (auto& v : t) std::sort(v.begin(), v.end());
            const auto median = [&](size_t k) { return double(t[k][t[k].size() / 2]); };
            std::printf("nodes %d M=%d: median us per layer, and ms per step of 40 layers against 2 MB, 1 CTA, early join\n", nodes, m);
            for (size_t k = 0; k < kArms; ++k)
                std::printf("  %4.0f MB %d CTA %3u ns %-5s %8.2f  %+.3f\n", kCfg[k].mb, kCfg[k].ctas, kCfg[k].pace, kCfg[k].late ? "late" : "early",
                            1000 * median(k) / L, 40.0 / L * (median(k) - median(kToday)));
        }
        for (auto e : exec) GPU(cudaGraphExecDestroy(e));
    }
    if (checksum() != before) { std::printf("FAIL the weights changed\n"); return 1; }
    std::printf("PASS %d layers with the bytes of the arm without prefetch\n", compared);
    return 0;
}
