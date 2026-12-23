// tests/test_decode_evict_first_gpu.cu — DS41_DECODE_EVICT_FIRST on one GB10 (no NIC, no model pack)
//
//   make test-decode-evict-first-gpu
//   build/test_decode_evict_first_gpu [--no-timing]
//
// 1. Bytes. Every launcher the flag touches (wo_b, the BF16 router, shared W2) with mask 0 against 1, 2
//    and 3, on both sides of the row limits, with the weight shards of four ranks and of three (wo_b is
//    then half as wide again, shared W2 a third). Outputs are poisoned first. All bytes must match.
// 2. Time. 40 layers with cold weights as one CUDA graph per mask. Each layer reads a hot set twice,
//    before the weights and between wo_b and the MoE part. It stands for KV and activations: the same
//    lines every time, 0, 4 or 8 MiB. Masks alternate, a delta is the median of the differences
//    within one rotation, with the quartiles. "room" is what is lost to evictions with mask 0: its time
//    less the weights alone and less the hot set alone. No policy can gain more than that.
//    With 0 MiB the delta is the cost of the hint itself. At 48 and 128 rows every mask launches the
//    same kernels, so that delta is the noise.
//
// A real step reads other KV in each layer, so the hot set is kinder to the flag than the runtime is.
// The default needs an A/B on the cluster. Not covered: the Wormhole sinks and the routed experts.
//
// Exit code: 0 all bytes equal, 1 a mismatch, 2 no GB10 or a CUDA error. Speed is only printed.
#include "ds41_decode_fused.cuh"
#include "ds41_prefill_attn_opt.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

namespace {
using namespace ds41;
namespace df = ds41::decode_fused;
namespace ef = ds41::decode_evict_first;
using BF = __nv_bfloat16;
using Bytes = std::vector<uint8_t>;

constexpr int H = kHiddenSize, L = kNumLayers, E = kNumRoutedExperts, Inter = kMoeInterPerRank * 4;
constexpr int Mmax = 128, Samples = 41, Warmup = 3;
constexpr int ParityMs[] = {1, 8, 16, 32, 33, 48, 49, 50, 56, 63, 64, 65, 96, 128};
constexpr int BenchMs[] = {48, 49, 56, 64, 128};
constexpr int HotMiB[] = {0, 4, 8};
cudaStream_t S{};

void require(bool ok, const char* what, int m = 0, int variant = 0) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s (M=%d variant=%d)\n", what, m, variant);
    std::exit(1);
}

__host__ __device__ uint32_t mix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}
// kind 1: finite E4M3. 2: UE8M0 near one.
__global__ void fill_kernel(uint8_t* p, size_t n, uint32_t seed, int kind) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t x = mix(uint32_t(i) ^ seed);
        p[i] = kind == 1 ? uint8_t((x & 128) | ((x >> 8) % 127)) : uint8_t(119 + x % 9);
    }
}
__global__ void fill_bf16_kernel(BF* p, size_t n, uint32_t seed, float scale) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        p[i] = __float2bfloat16((int(mix(uint32_t(i) ^ seed) % 65535u) - 32767) * (scale / 32767.f));
}
// Reads n vectors at normal priority.
__global__ void hot_kernel(const uint4* p, size_t n, uint32_t* out) {
    uint32_t x = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        x ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = x;
}

struct Arena {
    std::vector<void*> all;
    template <class T> T* alloc(size_t n) {
        void* p{};
        GPU(cudaMalloc(&p, n * sizeof(T)));
        GPU(cudaMemsetAsync(p, 0, n * sizeof(T), S));
        all.push_back(p);
        return static_cast<T*>(p);
    }
    template <class T> T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        GPU(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, S));
        GPU(cudaStreamSynchronize(S));
        return p;
    }
    uint8_t* bytes(size_t n, uint32_t seed, int kind) {
        uint8_t* p = alloc<uint8_t>(n);
        fill_kernel<<<2048, 256, 0, S>>>(p, n, seed, kind);
        GPU(cudaGetLastError());
        return p;
    }
    BF* bf16(size_t n, uint32_t seed, float scale) {
        BF* p = alloc<BF>(n);
        fill_bf16_kernel<<<2048, 256, 0, S>>>(p, n, seed, scale);
        GPU(cudaGetLastError());
        return p;
    }
    ~Arena() { for (void* p : all) cudaFree(p); }
};

// `layers` FP8 matrices, one after another.
struct Fp8 {
    uint8_t *w, *s;
    size_t rows, cols;
    Fp8(Arena& mem, int layers, int r, int c, uint32_t seed)
        : w(mem.bytes(size_t(layers) * r * c, seed, 1)), s(mem.bytes(size_t(layers) * (r / 32) * (c / 32), seed + 1, 2)), rows(r), cols(c) {}
    const uint8_t* weight(int l) const { return w + l * rows * cols; }
    const uint8_t* scale(int l) const { return s + l * (rows / 32) * (cols / 32); }
};

struct Rig {
    const int WoK, I; // columns of a rank's wo_b and shared W2
    Arena mem;
    Fp8 wo_b{mem, L, H, WoK, 11}, w2{mem, L, H, I, 51};
    BF* gate = mem.bf16(size_t(L) * E * H, 61, 0.05f);
    // Activations, then outputs.
    uint8_t *mid = mem.bytes(size_t(Mmax) * WoK, 71, 1), *mid_s = mem.bytes(Mmax * WoK / 32, 72, 2);
    uint8_t *act = mem.bytes(size_t(Mmax) * I, 111, 1), *act_s = mem.bytes(Mmax * I / 32, 112, 2);
    BF* x = mem.bf16(size_t(Mmax) * H, 101, 1.f);
    float *attn = mem.alloc<float>(size_t(Mmax) * H), *raw = mem.alloc<float>(size_t(Mmax) * E), *sh = mem.alloc<float>(size_t(Mmax) * H);
    uint32_t* sum = mem.alloc<uint32_t>(size_t(192) * 256);
    uint4* hot = reinterpret_cast<uint4*>(mem.bytes(size_t(16) << 20, 121, 1));

    explicit Rig(int ranks) : WoK(ranks == 3 ? 3072 : 2048), I(Inter / ranks) { GPU(cudaStreamSynchronize(S)); }

    void launch_wo_b(unsigned mask, int m, int l, int pdl) {
        GPU(df::launch_wo_b_p12(mid, mid_s, wo_b.weight(l), wo_b.scale(l), attn, m, H, WoK, 0, WoK, S, pdl, {}, mask));
    }
    void launch_router(unsigned mask, int m, int l) {
        const BF* g = gate + size_t(l) * E * H;
        if (ef::applies(mask, ef::kMoe, m))
            GPU(prefill_attn_opt::launch_router_bf16_once(x, g, raw, m, E, H, 1.0f, nullptr, S));
        else
            GPU(prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(x, g, raw, m, E, H, 1.0f, nullptr, S));
    }
    void launch_w2(unsigned mask, int m, int l, int pdl) {
        GPU(df::launch_shared_w2_p12(act, act_s, w2.weight(l), w2.scale(l), sh, m, H, I, 0, I, S, pdl, nullptr, nullptr, {}, mask));
    }
    void read_hot(int mib) {
        if (mib == 0) return;
        hot_kernel<<<192, 256, 0, S>>>(hot, (size_t(mib) << 20) / sizeof(uint4), sum);
        GPU(cudaGetLastError());
    }

    void step(unsigned mask, int m, int mib, bool weights) {
        for (int l = 0; l < L; ++l) {
            read_hot(mib);
            if (weights) launch_wo_b(mask, m, l, -1);
            read_hot(mib);
            if (weights) { launch_router(mask, m, l); launch_w2(mask, m, l, -1); }
        }
    }
};

template <class T> void append(Bytes& b, const T* p, size_t n) {
    const size_t at = b.size();
    b.resize(at + n * sizeof(T));
    GPU(cudaMemcpyAsync(b.data() + at, p, n * sizeof(T), cudaMemcpyDeviceToHost, S));
    GPU(cudaStreamSynchronize(S));
}

// run(mask, m, pdl) launches, read(out, m) appends all outputs, poison(byte) fills them.
template <class Run, class Read, class Poison>
void parity(const char* name, int ranks, int min_m, Run run, Read read, Poison poison) {
    int cases = 0;
    for (int m : ParityMs) {
        if (m < min_m) continue;
        for (int pdl : {0, 1}) {
            const auto bytes = [&](unsigned mask, int fill) {
                poison(fill);
                run(mask, m, pdl);
                GPU(cudaStreamSynchronize(S));
                Bytes b;
                read(b, m);
                return b;
            };
            const Bytes ref = bytes(0u, 0x41);
            require(std::any_of(ref.begin(), ref.end(), [](uint8_t v) { return (v & 127) != 0; }), name, m, -1);
            require(bytes(0u, 0x52) == ref, (std::string(name) + ": an output byte was not written").c_str(), m);
            for (unsigned mask : {1u, 2u, 3u}) {
                require(bytes(mask, 0x63) == ref, (std::string(name) + ": bytes differ from mask 0").c_str(), m, int(mask));
                ++cases;
            }
        }
    }
    std::printf("PASS %-12s %d ranks, %3d comparisons byte-identical to mask 0\n", name, ranks, cases);
}

struct Timing { double ms, delta, lo, hi; };

// Capture launch(variant) as one graph each and time them in rotation.
template <class F> std::vector<Timing> time_graphs(int variants, F launch) {
    std::vector<cudaGraphExec_t> exec(variants);
    for (int v = 0; v < variants; ++v) {
        cudaGraph_t graph{};
        GPU(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
        launch(v);
        GPU(cudaStreamEndCapture(S, &graph));
        GPU(cudaGraphInstantiate(&exec[v], graph, 0));
        GPU(cudaGraphDestroy(graph));
    }
    cudaEvent_t t0{}, t1{};
    GPU(cudaEventCreate(&t0));
    GPU(cudaEventCreate(&t1));
    std::vector<std::vector<double>> t(variants, std::vector<double>(Samples));
    for (int i = -Warmup; i < Samples; ++i) for (int j = 0; j < variants; ++j) {
        // Every other rotation runs backwards, so each variant follows each other one equally often.
        const int k = (i + Warmup + j) % variants, v = (i & 1) ? variants - 1 - k : k;
        float ms = 0;
        GPU(cudaEventRecord(t0, S));
        GPU(cudaGraphLaunch(exec[v], S));
        GPU(cudaEventRecord(t1, S));
        GPU(cudaEventSynchronize(t1));
        GPU(cudaEventElapsedTime(&ms, t0, t1));
        if (i >= 0) t[v][i] = ms;
    }
    const auto sorted = [](std::vector<double> x) { std::sort(x.begin(), x.end()); return x; };
    std::vector<Timing> r(variants);
    for (int v = 0; v < variants; ++v) {
        std::vector<double> d(Samples);
        for (int i = 0; i < Samples; ++i) d[i] = t[v][i] - t[0][i];
        d = sorted(d);
        r[v] = {sorted(t[v])[Samples / 2], d[Samples / 2], d[Samples / 4], d[Samples - 1 - Samples / 4]};
        GPU(cudaGraphExecDestroy(exec[v]));
    }
    GPU(cudaEventDestroy(t0));
    GPU(cudaEventDestroy(t1));
    return r;
}

template <class Kernel> void describe(const char* name, Kernel plain, Kernel once, int threads) {
    for (Kernel fn : {plain, once}) {
        cudaFuncAttributes at{};
        int ctas = 0;
        GPU(cudaFuncGetAttributes(&at, fn));
        GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, fn, threads, 0));
        std::printf("  %-24s %-6s %3d regs %6zu smem %4zu local %d CTAs/SM\n", name, fn == plain ? "plain" : "hinted",
                    at.numRegs, at.sharedSizeBytes, at.localSizeBytes, ctas);
    }
}

int run(int argc, char** argv) {
    const bool timing = !(argc == 2 && !std::strcmp(argv[1], "--no-timing"));
    if (argc > 2 || (argc == 2 && timing)) { std::fprintf(stderr, "usage: %s [--no-timing]\n", argv[0]); return 2; }
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 1) { std::fprintf(stderr, "Requires sm_121a\n"); return 2; }
    std::printf("%s, %d SMs, L2 %.0f MiB\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize / 1048576.0);
    GPU(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    for (int ranks : {4, 3}) {
        Rig g(ranks);
        const auto fill = [](float* p, int cols, int v) { GPU(cudaMemsetAsync(p, v, size_t(Mmax) * cols * sizeof(float), S)); };
        parity("wo_b", ranks, 1, [&](unsigned k, int m, int pdl) { g.launch_wo_b(k, m, 1, pdl); },
               [&](Bytes& b, int m) { append(b, g.attn, size_t(m) * H); }, [&](int v) { fill(g.attn, H, v); });
        parity("router BF16", ranks, 33, [&](unsigned k, int m, int) { g.launch_router(k, m, 1); },
               [&](Bytes& b, int m) { append(b, g.raw, size_t(m) * E); }, [&](int v) { fill(g.raw, E, v); });
        parity("shared W2", ranks, 1, [&](unsigned k, int m, int pdl) { g.launch_w2(k, m, 1, pdl); },
               [&](Bytes& b, int m) { append(b, g.sh, size_t(m) * H); }, [&](int v) { fill(g.sh, H, v); });
    }

    std::puts("\nRegisters and stack, plain and hinted");
    using df::DenseLoad;
    describe("wo_b, 64 rows", df::rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 8, 2, 0, 512, false, 64, DenseLoad::P12>,
             df::rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 8, 2, 0, 512, false, 64, DenseLoad::P12Once>, 256);
    describe("shared W2, 64 rows", df::rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 6, 2, 0, 512, false, 64, DenseLoad::P12>,
             df::rt_linear_mxfp8_tc_decode_p12_kernel<false, 4, 2, 6, 2, 0, 512, false, 64, DenseLoad::P12Once>, 256);
    describe("router BF16, 64 rows", prefill_attn_opt::rt_prefill_bf16_64x128_k64_opt_kernel<false, 2, false, false>,
             prefill_attn_opt::rt_prefill_bf16_64x128_k64_opt_kernel<false, 2, false, true>, 256);

    if (timing) for (int ranks : {4, 3}) {
        Rig g(ranks);
        std::printf("\n%d ranks, %d layers, ms: median with mask 0, then paired delta (quartiles) of each mask\n", ranks, L);
        std::puts("    M  hot MiB    mask 0     room   mask 1 attention            mask 2 MoE                  mask 3 both");
        for (int m : BenchMs) {
            double weights_only = 0.0;
            for (int mib : HotMiB) {
                const auto t = time_graphs(4, [&](int v) { g.step(unsigned(v), m, mib, true); });
                double room = 0.0;
                if (mib == 0) weights_only = t[0].ms;
                else room = t[0].ms - weights_only - time_graphs(1, [&](int) { g.step(0u, m, mib, false); })[0].ms;
                std::printf("  %3d  %7d  %8.3f  %7.3f", m, mib, t[0].ms, room);
                for (int v = 1; v < 4; ++v) std::printf("   %+7.3f (%+.3f..%+.3f)", t[v].delta, t[v].lo, t[v].hi);
                std::puts(ef::applies(ef::kKnown, ef::kMoe, m) ? "" : "   same kernels");
            }
        }
    }
    std::puts("\nPASS DS41_DECODE_EVICT_FIRST: every output byte identical to mask 0");
    return 0;
}
} // namespace

int main(int argc, char** argv) { return run(argc, argv); }
