// tests/test_m192_fast_gpu.cu — DS41_DECODE_M192_FAST on one GB10 (no NIC, no model pack)
//
//   make test-m192-fast-gpu
//   build/test_m192_fast_gpu [attn] [engram] [shared] [router] [w1w3] [head] [step]    default: all
//
// For M = 65, 80, 96, 128, 129, 144, 160, 191 and 192, what a decode pass launches with mask 0 against
// what it launches with each bit. Up to 128 rows both are the same kernels, except for the LM head. The
// runtime TU is compiled into the test, so the launchers and the fallbacks are the shipped ones. The
// conditions that choose between them are repeated here and use the gates of the flag's header.
//
//   attn    bit 2    q/kv after the norm, the quantised q and Q after RoPE. Also with the packet
//                    written straight into the send slot, as the Direct-MR ring takes it.
//   engram  bit 4    the 25,600 columns of the Engram projection
//   shared  bit 8    quantised W1/W3 output and the FP32 output of W2
//   router  bit 16   raw scores, expert ids, weights and every CSR array
//   w1w3    bit 32   quantised output of all pairs, two routings. Not part of DS41_DECODE_M192_FAST=1:
//                    slower with skewed routing (w1w3-s), so it is timed on its own.
//   head    bit 64   score bits and token ids, T = 0, 0.7 and 1, planted and random rows
//
// Every byte must match, and each row must not depend on M: row r of a pass on the kernels of
// <= 128 rows equals row r of 192 rows on the fallback. Then every part is timed as a CUDA graph of
// one step (40 layers with cold weights, two Engram layers, one head), and `step` times all of them
// in the order of the runtime, with the shared expert beside the router and W1/W3. A delta is the
// median of the differences within one rotation, with the quartiles, so slow drift cancels.
//
// All setup, uploads and readbacks run on the stream of the kernels (S). It is nonblocking, so work on
// the default stream, like cudaMemset, would not be ordered with it.
//
// Not covered: all-gathers and AllReduce, attention itself, wo_a/wo_b, routed W2, mHC, the exchange of
// the head's thresholds between ranks, and the INT8 head that mask 0 may use up to 96 rows. Weights are
// synthetic. The head scan reads the same bytes with any weights, but the number of survivors, and
// so a part of its time, is that of the planted rows. Whole steps need the four-node run.
//
// Exit code: 0 all bytes equal, 1 a mismatch, 2 no GB10 or a CUDA error. Speed is only printed.
#include "../src/ds41_tp4_runtime.cu"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

// A namespace of its own: its names hide those of the runtime.
namespace ds41::runtime::m192_test {
namespace m192 = ds41::m192_fast;
namespace df = ds41::decode_fused;

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

using BF = __nv_bfloat16;
using Bytes = std::vector<uint8_t>;
constexpr int H = kHiddenSize, L = kNumLayers, Mmax = 192, Samples = 31, Warmup = 2;
constexpr int ParityMs[] = {65, 80, 96, 128, 129, 144, 160, 191, 192}; // with both sides of every limit
constexpr int BenchMs[] = {80, 96, 128, 144, 160, 192};                // the graph sizes of the planner, and 144
int g_sms = 48;
cudaStream_t S{}, Aux{};

void require(bool ok, const char* what, int m = 0, int variant = 0) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s (M=%d variant=%d)\n", what, m, variant);
    std::exit(1);
}

// The kernels of <= 128 rows, or the fallback of 129 rows and more.
bool fused(unsigned mask, unsigned bit, int m) { return m <= m192::max_m(m192::kernel_on(mask, bit, m, true, true)); }

// Return only when S is done, so the host memory may be freed or read.
template <class T> void to_device(T* dst, const T* src, size_t n) {
    GPU(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyHostToDevice, S));
    GPU(cudaStreamSynchronize(S));
}
template <class T> void to_host(T* dst, const T* src, size_t n) {
    GPU(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyDeviceToHost, S));
    GPU(cudaStreamSynchronize(S));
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
        to_device(p, v.data(), v.size());
        return p;
    }
    ~Arena() { for (void* p : all) cudaFree(p); }
};

template <class T> Bytes host(const T* p, size_t n) {
    Bytes b(n * sizeof(T));
    to_host(b.data(), reinterpret_cast<const uint8_t*>(p), b.size());
    return b;
}

// One output array of a pass: `n` elements per row, or a whole array (rows = 0).
struct Out {
    struct Part { Bytes b; int rows; };
    std::vector<Part> parts;
    template <class T> void rows(const T* p, int m, size_t n) { parts.push_back({host(p, m * n), m}); }
    template <class T> void whole(const T* p, size_t n) { parts.push_back({host(p, n), 0}); }
    bool operator==(const Out& o) const {
        if (parts.size() != o.parts.size()) return false;
        for (size_t i = 0; i < parts.size(); ++i) if (parts[i].b != o.parts[i].b) return false;
        return true;
    }
    // The first rows of `wide`, a pass with more of them.
    bool prefix_of(const Out& wide) const {
        for (size_t i = 0; i < parts.size(); ++i) {
            const Part &a = parts[i], &b = wide.parts[i];
            if (a.rows == 0) continue;
            if (a.b.size() / a.rows != b.b.size() / b.rows || std::memcmp(a.b.data(), b.b.data(), a.b.size()) != 0) return false;
        }
        return true;
    }
    bool nonzero() const {
        for (const Part& p : parts) if (std::any_of(p.b.begin(), p.b.end(), [](uint8_t v) { return (v & 127) != 0; })) return true;
        return false;
    }
};

__host__ __device__ uint32_t mix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

// kind 0: any byte (FP4 pairs). 1: finite E4M3. 2: UE8M0 near one.
__global__ void fill_kernel(uint8_t* p, size_t n, uint32_t seed, int kind) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t x = mix(uint32_t(i) ^ seed);
        p[i] = kind == 0 ? uint8_t(x >> 9) : kind == 1 ? uint8_t((x & 128) | ((x >> 8) % 127)) : uint8_t(119 + x % 9);
    }
}
uint8_t* bytes(Arena& mem, size_t n, uint32_t seed, int kind) {
    uint8_t* p = mem.alloc<uint8_t>(n);
    fill_kernel<<<2048, 256, 0, S>>>(p, n, seed, kind);
    GPU(cudaGetLastError());
    return p;
}
// Uniform in -scale..scale.
__global__ void fill_bf16_kernel(BF* p, size_t n, uint32_t seed, float scale) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        p[i] = __float2bfloat16((int(mix(uint32_t(i) ^ seed) % 65535u) - 32767) * (scale / 32767.f));
}
BF* bf16(Arena& mem, size_t n, uint32_t seed, float scale) {
    BF* p = mem.alloc<BF>(n);
    fill_bf16_kernel<<<2048, 256, 0, S>>>(p, n, seed, scale);
    GPU(cudaGetLastError());
    return p;
}

// `layers` FP8 matrices, one after another.
struct Fp8 {
    uint8_t *w, *s;
    int rows, cols;
    Fp8(Arena& mem, int layers, int r, int c, uint32_t seed)
        : w(bytes(mem, size_t(layers) * r * c, seed, 1)), s(bytes(mem, size_t(layers) * (r / 32) * (c / 32), seed + 1, 2)), rows(r), cols(c) {}
    const uint8_t* weight(int l) const { return w + size_t(l) * rows * cols; }
    const uint8_t* scale(int l) const { return s + size_t(l) * (rows / 32) * (cols / 32); }
    Fp8WeightView view(int l) const {
        Fp8WeightView v;
        v.weight = weight(l); v.scale = scale(l); v.rows = rows; v.cols = cols;
        return v;
    }
};

struct Timing { double ms, delta, lo, hi; }; // median, then median and quartiles of t - t[variant 0]

// Capture `launch(variant)` as one graph each and time them in rotation.
template <class F> std::vector<Timing> time_graphs(int variants, F launch) {
    std::vector<cudaGraphExec_t> exec(variants);
    for (int v = 0; v < variants; ++v) {
        cudaGraph_t graph{};
        GPU(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
        launch(v);
        GPU(cudaGetLastError());
        GPU(cudaStreamEndCapture(S, &graph));
        GPU(cudaGraphInstantiate(&exec[v], graph, 0));
        GPU(cudaGraphDestroy(graph));
    }
    cudaEvent_t a{}, b{};
    GPU(cudaEventCreate(&a));
    GPU(cudaEventCreate(&b));
    std::vector<std::vector<double>> t(variants, std::vector<double>(Samples));
    for (int i = -Warmup; i < Samples; ++i) for (int j = 0; j < variants; ++j) {
        const int v = (i + Warmup + j) % variants;
        float ms = 0;
        GPU(cudaEventRecord(a, S));
        GPU(cudaGraphLaunch(exec[v], S));
        GPU(cudaEventRecord(b, S));
        GPU(cudaEventSynchronize(b));
        GPU(cudaEventElapsedTime(&ms, a, b));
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
    GPU(cudaEventDestroy(a));
    GPU(cudaEventDestroy(b));
    return r;
}

struct Line { std::string name; int m; double off, on; };
std::vector<Line> g_lines;

// Mask 0 against `mask`. prepare(m) runs before the capture.
template <class F, class P> void bench(const char* name, unsigned mask, F launch, P prepare) {
    for (int m : BenchMs) {
        prepare(m);
        const auto t = time_graphs(2, [&](int v) { launch(v ? mask : 0u, m); });
        std::printf("  %-7s M=%-3d  mask 0 %8.3f ms   mask %-2u %8.3f ms   %+7.3f (%+.3f..%+.3f)\n", name, m, t[0].ms, mask, t[1].ms,
                    t[1].delta, t[1].lo, t[1].hi);
        g_lines.push_back({name, m, t[0].ms, t[1].ms});
    }
}
// What DS41_DECODE_M192_FAST=1 changes.
template <class F> void bench(const char* name, F launch) { bench(name, unsigned(m192::kAll), launch, [](int) {}); }

// run(mask, m) -> Out, with every output poisoned first. All masks are compared at each M, then each
// M with the fallback at 192 rows.
template <class F> void parity(const char* name, unsigned bit, F run) {
    const Out wide = run(0u, Mmax, 0);
    require(wide.nonzero(), "empty output", Mmax);
    for (int m : ParityMs) {
        const Out ref = run(0u, m, 1);
        require(ref.prefix_of(wide), (std::string(name) + ": mask 0 row depends on M").c_str(), m);
        for (unsigned mask : {bit, unsigned(m192::kAll)}) {
            require(run(mask, m, 2) == ref, (std::string(name) + ": bytes differ from mask 0").c_str(), m, int(mask));
        }
    }
    std::printf("PASS %-7s bit %-2u: M = 65, 80, 96, 128, 129, 144, 160, 191, 192 byte-identical to mask 0, rows independent of M\n",
                name, bit);
}

template <class Kernel> void describe(const char* name, Kernel fn, int threads) {
    cudaFuncAttributes at{};
    int ctas = 0;
    GPU(cudaFuncGetAttributes(&at, fn));
    GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, fn, threads, 0));
    std::printf("  %-24s %3d regs %6zu smem %4zu local %d CTAs/SM\n", name, at.numRegs, at.sharedSizeBytes, at.localSizeBytes, ctas);
    require(ctas >= 1, "no room on an SM");
}

// ---------------------------------------------------------------- attention, bit 2
struct Attention {
    static constexpr int Q = kQLoraRank, D = kHeadDim, Heads = kHeadsPerRank, N = Heads * D, R = Q / 4, V = D / 4, Packet = R + V;
    Arena mem;
    Fp8 wq_a{mem, L, Q, H, 11}, wkv{mem, L, D, H, 21}, wq_b{mem, L, N, Q, 31};
    uint8_t *a = bytes(mem, size_t(Mmax) * H, 41, 1), *sa = bytes(mem, Mmax * H / 32, 53, 2);
    BF *qn = bf16(mem, Q, 61, 1.5f), *kn = bf16(mem, D, 71, 1.5f);
    BF *ag = mem.alloc<BF>(size_t(4) * Mmax * Packet), *scratch = mem.alloc<BF>(size_t(Mmax) * Packet);
    BF *qr = mem.alloc<BF>(size_t(Mmax) * Q), *kv = mem.alloc<BF>(size_t(Mmax) * D), *q = mem.alloc<BF>(size_t(Mmax) * N);
    uint8_t *qa = mem.alloc<uint8_t>(size_t(Mmax) * Q), *qs = mem.alloc<uint8_t>(Mmax * Q / 32);
    int32_t* pos{};
    float* freq{};
    comm::GpuRingDevState* rds = mem.alloc<comm::GpuRingDevState>(1);
    comm::GpuDirectRingControl* ctrl = mem.alloc<comm::GpuDirectRingControl>(1);
    wormhole::WormholeSharedWaveSync* wave = mem.alloc<wormhole::WormholeSharedWaveSync>(1);

    Attention() {
        std::vector<int32_t> p(Mmax);
        for (int m = 0; m < Mmax; ++m) p[m] = 1000 * (m / 3) + m % 3;
        std::vector<float> f(32);
        for (int j = 0; j < 32; ++j) f[j] = std::pow(10000.f, -2.f * j / 64.f);
        pos = mem.upload(p);
        freq = mem.upload(f);
    }

    void shard(int m, int l, int rank, bool direct) {
        df::QkvDirectMrSink sink{};
        if (direct) { sink.ring_ctrl = ctrl; sink.ring_ds = rds; sink.wave_sync = wave; sink.flags = comm::kRingFlagDefault; }
        GPU(df::launch_fused_qkv_shard_mxfp8_p12(a, sa, wq_a.weight(l), wq_a.scale(l), wkv.weight(l), wkv.scale(l),
            direct ? scratch : ag + size_t(rank) * m * Packet, m, R, V, H, rank * R, rank * V, S, -1, sink));
    }
    // ranks: 4 = the shards of all ranks, 1 = only the work of one rank (timing).
    void launch(unsigned mask, int m, int l, int ranks, bool direct = false) {
        if (fused(mask, m192::kQkv, m)) {
            const int local = m / 16 % 4;
            for (int r = 0; r < ranks; ++r) shard(m, l, r, direct && r == local);
            GPU(df::launch_fused_qkv_post_norms_p12(direct ? nullptr : ag, qr, kv, qn, pack::DTYPE_BF16, kn, pack::DTYPE_BF16,
                pos, freq, qa, qs, m, kRmsNormEps, S, -1, nullptr, direct ? rds : nullptr));
            GPU(df::launch_wq_b_rope_p12(qa, qs, wq_b.weight(l), wq_b.scale(l), q, m, N, Q, 0, pos, freq, S));
            return;
        }
        GPU(launch_linear_fp8_prequant(a, sa, wkv.view(l), kv, true, m, D, H, 0, 0, S));
        rt_kv_win_norm_rope_fp8qdq_kernel<<<m, 256, 0, S>>>(kv, kn, pack::DTYPE_BF16, pos, freq, m, kRmsNormEps);
        GPU(launch_linear_fp8_prequant(a, sa, wq_a.view(l), qr, true, m, Q, H, 0, 0, S));
        rt_rmsnorm_bf16_and_quant_fp8_inplace_kernel<<<m, 256, 0, S>>>(qr, qn, pack::DTYPE_BF16, qa, qs, m, Q, kRmsNormEps);
        GPU(launch_linear_fp8_prequant(qa, qs, wq_b.view(l), q, true, m, N, Q, 0, 0, S));
        rt_prefill_rope_tail64_bf16_kernel<<<(m + 7) / 8, dim3(32, 8), 0, S>>>(q, pos, freq, m, Heads, D, false);
        GPU(cudaGetLastError());
    }
    Out run(unsigned mask, int m, int salt, bool direct) {
        const int poison = 0x31 + salt;
        direct = direct && fused(mask, m192::kQkv, m);
        if (direct) {
            comm::GpuRingDevState st{};
            const int local = m / 16 % 4;
            st.self_rank = local;
            st.direct_mr_credit_seq = 1;
            const auto s = comm::ring_slot_index(1);
            const auto packet = [&](int rank) { return reinterpret_cast<uint8_t*>(ag + size_t(rank) * m * Packet); };
            st.tx_buf[s] = packet(local);
            for (int j = 0; j < 3; ++j) st.rx_buf[s][j] = packet(comm::ring_peer_rank(local, j));
            to_device(rds, &st, 1);
            GPU(cudaMemsetAsync(ctrl, 0, sizeof(*ctrl), S));
            GPU(cudaMemsetAsync(wave, 0, sizeof(*wave), S));
        }
        GPU(cudaMemsetAsync(ag, poison, size_t(4) * Mmax * Packet * 2, S));
        GPU(cudaMemsetAsync(qr, poison, size_t(Mmax) * Q * 2, S));
        GPU(cudaMemsetAsync(kv, poison, size_t(Mmax) * D * 2, S));
        GPU(cudaMemsetAsync(q, poison, size_t(Mmax) * N * 2, S));
        GPU(cudaMemsetAsync(qa, poison, size_t(Mmax) * Q, S));
        GPU(cudaMemsetAsync(qs, poison, Mmax * Q / 32, S));
        launch(mask, m, 1, 4, direct);
        GPU(cudaStreamSynchronize(S));
        if (direct) {
            comm::GpuRingDevState st{};
            to_host(&st, rds, 1);
            require(st.gpu_seq_counter == 1 && !st.fault_cached, "QKV packet not published once", m, int(mask));
        }
        Out o;
        o.rows(qr, m, Q); o.rows(kv, m, D); o.rows(qa, m, Q); o.rows(qs, m, Q / 32); o.rows(q, m, N);
        return o;
    }
    void check() {
        parity("attn", m192::kQkv, [&](unsigned mask, int m, int salt) { return run(mask, m, salt, false); });
        for (int m : ParityMs) require(run(m192::kQkv, m, 3, true) == run(0u, m, 4, false), "attn: Direct-MR packet bytes", m);
        std::puts("PASS attn    bit 2 : the same with the packet in the Direct-MR send slot");
    }
};

// ---------------------------------------------------------------- Engram wkv, bit 4
struct Engram {
    static constexpr int N = kEngramKvOutDim, K = kEngramFlatDim, Local = N / 4;
    Arena mem;
    Fp8 wkv{mem, 1, N, K, 101}; // 157 MB: cold in every pass
    BF *x = bf16(mem, size_t(Mmax) * K, 111, 2.f), *out = mem.alloc<BF>(size_t(Mmax) * N), *ag = mem.alloc<BF>(size_t(Mmax) * N);
    uint8_t *act = mem.alloc<uint8_t>(size_t(Mmax) * K), *sc = mem.alloc<uint8_t>(Mmax * K / 32);

    void launch(unsigned mask, int m, int ranks) {
        if (fused(mask, m192::kEngramWkv, m)) {
            for (int r = 0; r < ranks; ++r)
                GPU(launch_linear_fp8(x, act, sc, wkv.view(0), ag + size_t(r) * m * Local, true, m, Local, K, r * Local, 0, S));
            sharded::launch_unpack_rowshard_bf16(ag, out, m, Local, S);
        } else {
            GPU(launch_linear_fp8(x, act, sc, wkv.view(0), out, true, m, N, K, 0, 0, S));
        }
        GPU(cudaGetLastError());
    }
    void check() {
        parity("engram", m192::kEngramWkv, [&](unsigned mask, int m, int salt) {
            GPU(cudaMemsetAsync(ag, 0x41 + salt, size_t(Mmax) * N * 2, S));
            GPU(cudaMemsetAsync(out, 0x51 + salt, size_t(Mmax) * N * 2, S));
            launch(mask, m, 4);
            GPU(cudaStreamSynchronize(S));
            Out o;
            o.rows(out, m, N);
            return o;
        });
    }
};

// ---------------------------------------------------------------- shared expert, bit 8
struct Shared {
    static constexpr int I = kMoeInterPerRank;
    Arena mem;
    Fp8 w1{mem, L, I, H, 201}, w3{mem, L, I, H, 211}, w2{mem, L, H, I, 221};
    uint8_t *a = bytes(mem, size_t(Mmax) * H, 231, 1), *sa = bytes(mem, Mmax * H / 32, 241, 2);
    uint8_t *act = mem.alloc<uint8_t>(size_t(Mmax) * I), *sc = mem.alloc<uint8_t>(Mmax * I / 32);
    float* out = mem.alloc<float>(size_t(Mmax) * H);

    void launch(unsigned mask, int m, int l, cudaStream_t s) {
        if (fused(mask, m192::kSharedSide, m)) {
            rt_shared_w1w3_swiglu_quant_decode_kernel<2><<<dim3((I + 31) / 32, (m + 31) / 32), 128, 0, s>>>(
                a, sa, w1.weight(l), w1.scale(l), w3.weight(l), w3.scale(l), act, sc, m, I, H);
            GPU(df::launch_shared_w2_p12(act, sc, w2.weight(l), w2.scale(l), out, m, H, I, 0, I, s));
        } else {
            rt_shared_w1w3_swiglu_quant_kernel<<<dim3((I + 63) / 64, (m + 127) / 128), 256, 0, s>>>(
                a, sa, w1.weight(l), w1.scale(l), w3.weight(l), w3.scale(l), act, sc, m, I, H);
            GPU(launch_linear_fp8_prequant(act, sc, w2.view(l), out, false, m, H, I, 0, 0, s));
        }
        GPU(cudaGetLastError());
    }
    void check() {
        parity("shared", m192::kSharedSide, [&](unsigned mask, int m, int salt) {
            GPU(cudaMemsetAsync(act, 0x41 + salt, size_t(Mmax) * I, S));
            GPU(cudaMemsetAsync(sc, 0x51 + salt, Mmax * I / 32, S));
            GPU(cudaMemsetAsync(out, 0x61 + salt, size_t(Mmax) * H * 4, S));
            launch(mask, m, 1, S);
            GPU(cudaStreamSynchronize(S));
            Out o;
            o.rows(act, m, I); o.rows(sc, m, I / 32); o.rows(out, m, H);
            return o;
        });
    }
};

// ---------------------------------------------------------------- router, bit 16
struct Router {
    static constexpr int E = kNumRoutedExperts, Pairs = Mmax * kTopK;
    Arena mem;
    BF *w = bf16(mem, size_t(L) * E * H, 301, 0.05f), *x = bf16(mem, size_t(Mmax) * H, 311, 1.f), *bias = bf16(mem, E, 321, 0.1f);
    float *raw = mem.alloc<float>(size_t(Mmax) * E), *weights = mem.alloc<float>(Pairs), *rw = mem.alloc<float>(Pairs);
    int32_t *ids = mem.alloc<int32_t>(Pairs), *active = mem.alloc<int32_t>(E), *offs = mem.alloc<int32_t>(E + 1);
    int32_t *rows = mem.alloc<int32_t>(Pairs), *t2p = mem.alloc<int32_t>(Pairs), *n_act = mem.alloc<int32_t>(1);
    int32_t* blk = mem.alloc<int32_t>(size_t(kCsrParallelBlocks) * E);
    uint8_t* slot = mem.alloc<uint8_t>(Pairs);
    uint32_t* ctr = mem.alloc<uint32_t>(64);

    void launch(unsigned mask, int m, int l) {
        const BF* gate = w + size_t(l) * E * H;
        if (fused(mask, m192::kRouter, m)) {
            GPU(prefill_attn_opt::launch_prefill_bf16_opt<false, 2>(x, gate, raw, m, E, H, 1.0f, nullptr, S));
            GPU(df::launch_router_topk6_csr_p15i(raw, bias, pack::DTYPE_BF16, ids, weights, active, offs, rows, rw, t2p, slot,
                                                 n_act, ctr, m, S));
            return;
        }
        GPU(launch_linear_dense<false, 2>(x, gate, pack::DTYPE_BF16, raw, m, E, H, 1.0f, nullptr, S));
        rt_router_topk6_canonical_kernel<<<m, 32, 0, S>>>(raw, bias, pack::DTYPE_BF16, ids, weights, m);
        const int n = m * kTopK;
        rt_moe_pack_csr_hist_kernel<<<kCsrParallelBlocks, 256, 0, S>>>(ids, n, blk);
        rt_moe_pack_csr_scan_kernel<<<1, E, 0, S>>>(blk, active, offs, n_act, 0, nullptr, nullptr, nullptr);
        rt_moe_pack_csr_scatter_kernel<<<kCsrParallelBlocks, 256, 0, S>>>(ids, weights, n, blk, rows, rw, t2p, slot);
        GPU(cudaGetLastError());
    }
    void check() {
        parity("router", m192::kRouter, [&](unsigned mask, int m, int salt) {
            GPU(cudaMemsetAsync(raw, 0x41 + salt, size_t(Mmax) * E * 4, S));
            for (void* p : {static_cast<void*>(weights), static_cast<void*>(rw), static_cast<void*>(ids), static_cast<void*>(rows),
                            static_cast<void*>(t2p)}) GPU(cudaMemsetAsync(p, 0x51 + salt, Pairs * 4, S));
            GPU(cudaMemsetAsync(slot, 0x51 + salt, Pairs, S));
            launch(mask, m, 1);
            GPU(cudaStreamSynchronize(S));
            int n = 0;
            to_host(&n, n_act, 1);
            require(n > 0 && n <= E, "active experts", m, int(mask));
            Out o;
            o.rows(raw, m, E); o.rows(ids, m, kTopK); o.rows(weights, m, kTopK);
            const size_t pairs = size_t(m) * kTopK;
            // Nothing reads the lists behind the last active expert.
            o.whole(n_act, 1); o.whole(active, n); o.whole(offs, n + 1); o.whole(rows, pairs); o.whole(rw, pairs);
            o.whole(t2p, pairs); o.whole(slot, pairs);
            return o;
        });
    }
};

// ---------------------------------------------------------------- routed W1/W3, bit 32
template <int N, int K, int P> // as in test_m32_fast_gpu.cu: per 16 rows 12 one-bit, 3 two-bit and 1 literal scale row
__global__ void init_scales_kernel(uint8_t* blob, uint32_t* offsets, uint32_t seed) {
    constexpr int blocks = K / 32, one = 2 + (blocks + 7) / 8, two = 2 + (blocks + 3) / 4;
    constexpr int group = 12 * one + 3 * two + 1 + blocks;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= P * N) return;
    const int j = row % 16, at = j < 12 ? j * one : 12 * one + (j - 12) * two;
    offsets[row] = row % N / 16 * group + at;
    uint8_t* p = blob + size_t(row / 16) * group + at;
    const int mode = j < 12 ? 1 : (j < 15 ? 2 : 0);
    p[0] = mode;
    if (mode) p[1] = 120 + (mix(row + seed) & 3);
    const int size = mode == 1 ? one : (mode == 2 ? two : blocks + 1);
    for (int i = mode ? 2 : 1; i < size; ++i) {
        const uint32_t bits = mix(seed + row * 173u + i);
        p[i] = mode ? bits >> 24 : 121 + (bits & 3);
    }
}

struct Experts {
    static constexpr int I = kMoeInterPerRank, E = kNumRoutedExperts, P = 768, Pairs = Mmax * kTopK, kMaxTiles = 4096;
    struct Matrix { const uint8_t **w, **s; const uint32_t** o; };
    struct Route { int active, ids[E], offsets[E + 1], rows[Pairs]; float rw[Pairs]; };
    Arena mem;
    Matrix w1 = matrix(401), w3 = matrix(411);
    uint8_t *x = bytes(mem, size_t(Mmax) * H, 421, 1), *xs = bytes(mem, Mmax * H / 32, 431, 2);
    uint8_t *act = mem.alloc<uint8_t>(size_t(Pairs) * I), *sc = mem.alloc<uint8_t>(size_t(Pairs) * I / 32);
    Route* route = mem.alloc<Route>(1);
    uint32_t* ctr = mem.alloc<uint32_t>(64);
    int32_t *sparse = mem.alloc<int32_t>(E), *n_sparse = mem.alloc<int32_t>(1), *n_dense = mem.alloc<int32_t>(1);
    int32_t *dense_ei = mem.alloc<int32_t>(kMaxTiles), *dense_moff = mem.alloc<int32_t>(kMaxTiles);

    // Layer l maps expert e to pool entry (l * E + e) % P: the same weights return after two layers.
    Matrix matrix(uint32_t seed) {
        constexpr int blocks = H / 32, group = 12 * (2 + (blocks + 7) / 8) + 3 * (2 + (blocks + 3) / 4) + 1 + blocks;
        constexpr size_t size = size_t(I) * H / 2;
        uint8_t* w = bytes(mem, P * size, seed, 0);
        uint8_t* s = mem.alloc<uint8_t>(size_t(P) * (I / 16) * group);
        uint32_t* o = mem.alloc<uint32_t>(size_t(P) * I);
        init_scales_kernel<I, H, P><<<(P * I + 127) / 128, 128, 0, S>>>(s, o, seed);
        GPU(cudaGetLastError());
        std::vector<const uint8_t*> pw, ps;
        std::vector<const uint32_t*> po;
        for (int i = 0; i < L * E; ++i) {
            const size_t k = i % P;
            pw.push_back(w + k * size);
            ps.push_back(s + k * (I / 16) * group);
            po.push_back(o + k * I);
        }
        return {mem.upload(pw), mem.upload(ps), mem.upload(po)};
    }
    // Skewed: expert 5 holds every row, 20..22 a third each, 60..66 a seventh, the rest a few.
    // Uniform: six random experts per row. The experts of a row do not depend on M.
    void setup(int m, bool uniform) {
        auto r = std::make_unique<Route>();
        std::vector<std::array<int, kTopK>> pick(m);
        for (int i = 0; i < m; ++i) {
            pick[i] = {5, 20 + i % 3, 60 + i % 7, 100 + i * 5 % 16, 200 + i % 90, 300 + i * 7 % 64};
            for (int s = 0; uniform && s < kTopK; ++s) pick[i][s] = s * (E / kTopK) + int(mix(uint32_t(i * kTopK + s) + 1234567u) % (E / kTopK));
        }
        int n = 0;
        r->active = 0;
        for (int e = 0; e < E; ++e) {
            const int start = n;
            for (int i = 0; i < m; ++i) for (int s = 0; s < kTopK; ++s) if (pick[i][s] == e) { r->rows[n] = i; r->rw[n++] = (s + 1) / 14.f; }
            if (n == start) continue;
            r->ids[r->active] = e;
            r->offsets[r->active++] = start;
        }
        r->offsets[r->active] = n;
        require(n == m * kTopK, "CSR size", m);
        to_device(route, r.get(), 1);
    }
    void launch(unsigned mask, int m, int l) {
        const int e = l * E;
        const auto p13c = [&](const int32_t* count, const int32_t* map) {
            GPU(decode_moe_opt::launch_decode_w1w3_p13c(x, xs, route->rows, route->rw, route->offsets, route->ids, w1.w + e, w1.s + e,
                w1.o + e, w3.w + e, w3.s + e, w3.o + e, act, sc, m, H, I, g_sms, count, ctr, S, -1, map));
        };
        GPU(cudaMemsetAsync(ctr, 0, 2 * sizeof(uint32_t), S));
        if (m < 160 || m192::kernel_on(mask, m192::kOneW1W3, m, true, true)) return p13c(&route->active, nullptr);
        rt_moe_split_sparse_dense_w1w3_kernel<<<1, E, 0, S>>>(route->offsets, &route->active, 16, 128, kMaxTiles, sparse, n_sparse,
                                                              dense_ei, dense_moff, n_dense, ctr);
        p13c(n_sparse, sparse);
        const int max_dt = std::min(kMaxTiles, std::max(1, (m * kTopK) / 17 + 32));
        GPU(cudaFuncSetAttribute(rt_prefill_moe_w1w3_a4_opt_kernel<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 57344));
        rt_prefill_moe_w1w3_a4_opt_kernel<128><<<dim3(I / 96, max_dt), 384, 57344, S>>>(x, xs, route->rows, route->rw, route->offsets,
            route->ids, dense_ei, dense_moff, n_dense, w1.w + e, w1.s + e, w1.o + e, w3.w + e, w3.s + e, w3.o + e, act, sc, H, I);
        GPU(cudaGetLastError());
    }
    void check() {
        for (bool uniform : {false, true}) for (int m : ParityMs) {
            setup(m, uniform);
            const auto run = [&](unsigned mask, int salt) {
                GPU(cudaMemsetAsync(act, 0x41 + salt, size_t(Pairs) * I, S));
                GPU(cudaMemsetAsync(sc, 0x51 + salt, size_t(Pairs) * I / 32, S));
                launch(mask, m, 1);
                GPU(cudaStreamSynchronize(S));
                Out o;
                o.whole(act, size_t(m) * kTopK * I); o.whole(sc, size_t(m) * kTopK * I / 32);
                return o;
            };
            const Out ref = run(0u, 1);
            require(ref.nonzero(), "empty W1/W3 output", m);
            for (unsigned mask : {unsigned(m192::kOneW1W3), unsigned(m192::kAll), unsigned(m192::kKnown)})
                require(run(mask, 2) == ref, "w1w3: bytes differ from mask 0", m, int(mask) + uniform);
        }
        std::puts("PASS w1w3    bit 32: M = 65, 80, 96, 128, 129, 144, 160, 191, 192 byte-identical to mask 0, skewed and uniform routing");
    }
};

// ---------------------------------------------------------------- LM head, bit 64
// Row m = noise + a multiple of head row `target`, so that it has a clear winner like a real one.
__global__ void plant_kernel(BF* x, const BF* noise, const BF* head, int V, int m0, float gain) {
    const int m = blockIdx.x, target = int(mix(uint32_t(m) + 77u) % uint32_t(V));
    for (int k = threadIdx.x; k < H; k += blockDim.x) {
        const float n = __bfloat162float(noise[size_t(m) * H + k]);
        x[size_t(m) * H + k] = __float2bfloat16(m >= m0 ? n : n + gain * __bfloat162float(head[size_t(target) * H + k]));
    }
}

struct Head {
    static constexpr int V = lmhead_g16::kVocabLocal, Off = V, Part = lmhead_g16::kMaxWideRows; // the shard of rank 1
    Arena mem;
    BF *w = bf16(mem, size_t(V) * H, 501, 0.02f), *noise = bf16(mem, size_t(Mmax) * H, 511, 0.5f), *x = mem.alloc<BF>(size_t(Mmax) * H);
    uint8_t *coarse = mem.alloc<uint8_t>(size_t(V) * lmhead_g16::kRowBytes), *residual = mem.alloc<uint8_t>(size_t(V) * lmhead_g16::kRowBytes);
    float *bound1 = mem.alloc<float>(V), *bound2 = mem.alloc<float>(V);
    float *logits = mem.alloc<float>(size_t(Mmax) * V), *x_norms = mem.alloc<float>(Part), *wire = mem.alloc<float>(5 * Part);
    unsigned long long *best_lb = mem.alloc<unsigned long long>(Part), *seed_v = mem.alloc<unsigned long long>(Part);
    int32_t *n_surv = mem.alloc<int32_t>(Part), *survivors = mem.alloc<int32_t>(size_t(16) * V), *id = mem.alloc<int32_t>(Mmax);
    double *scratch = mem.alloc<double>(size_t(Part) * V), *score = mem.alloc<double>(Mmax);
    uint64_t *seeds{}, *pos{};
    float* temps{};

    Head() {
        g16rt::g16_build_kernel<<<V, lmhead_g16::kBlocks, 0, S>>>(w, coarse, residual, bound1, bound2);
        GPU(cudaGetLastError());
        GPU(g16rt::configure(Part));
        std::vector<uint64_t> s(Mmax), p(Mmax);
        std::vector<float> t(Mmax);
        for (int m = 0; m < Mmax; ++m) { s[m] = 0x9e3779b97f4a7c15ull * uint64_t(m / 4 + 1); p[m] = 100 + m; t[m] = m % 3 == 0 ? 0.f : m % 3 == 1 ? 0.7f : 1.f; }
        seeds = mem.upload(s); pos = mem.upload(p); temps = mem.upload(t);
        plant(Mmax);
    }
    // The first `rows` rows get a winner, the others stay noise.
    void plant(int rows) {
        plant_kernel<<<Mmax, 256, 0, S>>>(x, noise, w, V, rows, 30.f);
        GPU(cudaGetLastError());
    }
    // As run_lmhead_g16, without the exchange: each part keeps the thresholds of this rank.
    void launch(unsigned mask, int m) {
        if (m <= m192::head_parts_max_rows(mask, Part)) {
            g16rt::Pass p;
            p.head = w;
            p.planes.coarse = coarse; p.planes.residual = residual; p.planes.bound1 = bound1; p.planes.bound2 = bound2;
            p.planes.vocab_local = V; p.planes.vocab_offset = Off;
            p.x_norms = x_norms; p.best_lb = best_lb; p.seed_v = seed_v; p.n_surv = n_surv;
            p.sms = g_sms; p.wire = wire; p.gathered = wire + Part; p.stream = S;
            const int part = m192::head_part_rows(m, Part);
            for (int m0 = 0; m0 < m; m0 += part) {
                const int rows = std::min(part, m - m0);
                p.x = x + size_t(m0) * H;
                p.seeds = seeds + m0; p.pos = pos + m0; p.temps = temps + m0; p.out_s = score + m0; p.out_id = id + m0;
                p.bind_scratch(scratch, survivors, rows);
                GPU(g16rt::launch(p, rows, 1, nullptr));
            }
            return;
        }
        GPU(launch_linear_dense<false, 0>(x, w, pack::DTYPE_BF16, logits, m, V, H, 1.0f, nullptr, S));
        rt_lm_head_local_argmax_kernel<<<m, 256, 0, S>>>(logits, seeds, pos, temps, score, id, m, V, Off);
        GPU(cudaGetLastError());
    }
    void check() {
        for (int rows : {Mmax, 100, 0}) {
            plant(rows);
            parity("head", m192::kHeadParts, [&](unsigned mask, int m, int salt) {
                GPU(cudaMemsetAsync(score, 0x41 + salt, Mmax * 8, S));
                GPU(cudaMemsetAsync(id, 0x51 + salt, Mmax * 4, S));
                launch(mask, m);
                GPU(cudaStreamSynchronize(S));
                Out o;
                o.rows(score, m, 1); o.rows(id, m, 1);
                return o;
            });
        }
        plant(Mmax);
    }
};

// ---------------------------------------------------------------- one step
double at(const char* name, int m, bool on) {
    for (const Line& l : g_lines) if (l.name == name && l.m == m) return on ? l.on : l.off;
    return 0.0;
}

int run(int argc, char** argv) {
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 1) { std::fprintf(stderr, "Requires sm_121a\n"); return 2; }
    if (env_batch_invariant_exact() <= 0 || !env_tc_decode_gemv() || !env_decode_fused() || !env_prefill_opt_enabled()) {
        std::fprintf(stderr, "Requires the default DS41_BATCH_INVARIANT_EXACT, DS41_TC_DECODE_GEMV, DS41_DECODE_FUSED and DS41_PREFILL_OPT\n");
        return 2;
    }
    g_sms = prop.multiProcessorCount;
    std::printf("%s, %d SMs\n", prop.name, g_sms);
    GPU(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    GPU(cudaStreamCreateWithFlags(&Aux, cudaStreamNonBlocking));

    const char* const parts[] = {"attn", "engram", "shared", "router", "w1w3", "head", "step"};
    for (int i = 1; i < argc; ++i)
        if (std::none_of(std::begin(parts), std::end(parts), [&](const char* p) { return !std::strcmp(p, argv[i]); })) {
            std::fprintf(stderr, "unknown part %s: expected attn, engram, shared, router, w1w3, head or step\n", argv[i]);
            return 2;
        }
    const bool step = argc == 1 || std::any_of(argv + 1, argv + argc, [](const char* a) { return !std::strcmp(a, "step"); });
    const auto want = [&](const char* part) {
        return argc == 1 || std::any_of(argv + 1, argv + argc, [&](const char* a) { return !std::strcmp(a, part); });
    };
    // `step` needs the weights of all parts, about 7 GB.
    std::unique_ptr<Attention> attn;
    std::unique_ptr<Engram> engram;
    std::unique_ptr<Shared> shared;
    std::unique_ptr<Router> router;
    std::unique_ptr<Experts> experts;
    std::unique_ptr<Head> head;
    if (step || want("attn")) attn = std::make_unique<Attention>();
    if (step || want("engram")) engram = std::make_unique<Engram>();
    if (step || want("shared")) shared = std::make_unique<Shared>();
    if (step || want("router")) router = std::make_unique<Router>();
    if (step || want("w1w3")) experts = std::make_unique<Experts>();
    if (step || want("head")) head = std::make_unique<Head>();
    GPU(cudaDeviceSynchronize());

    if (want("attn")) attn->check();
    if (want("engram")) engram->check();
    if (want("shared")) shared->check();
    if (want("router")) router->check();
    if (want("w1w3")) experts->check();
    if (want("head")) head->check();

    std::puts("\nThe one new instantiation, limit 99 KiB of shared memory per CTA");
    using df::RouterSelect;
    describe("top-6 + CSR, 192 rows", df::rt_router_topk6_csr_pdl_p15i_kernel<false, 512, 192, true, RouterSelect::Scan>, 512);
    describe("the same, sort4 select", df::rt_router_topk6_csr_pdl_p15i_kernel<false, 512, 192, true, RouterSelect::Sort4>, 512);

    std::printf("\nOne step on one GPU, no network: median, paired delta and quartiles\n");
    if (want("attn")) bench("attn", [&](unsigned k, int m) { for (int l = 0; l < L; ++l) attn->launch(k, m, l, 1); });
    if (want("engram")) bench("engram", [&](unsigned k, int m) { for (int i = 0; i < 2; ++i) engram->launch(k, m, 1); });
    if (want("shared")) bench("shared", [&](unsigned k, int m) { for (int l = 0; l < L; ++l) shared->launch(k, m, l, S); });
    if (want("router")) bench("router", [&](unsigned k, int m) { for (int l = 0; l < L; ++l) router->launch(k, m, l); });
    if (want("w1w3")) for (bool uniform : {false, true})
        bench(uniform ? "w1w3-u" : "w1w3-s", unsigned(m192::kOneW1W3), [&](unsigned k, int m) { for (int l = 0; l < L; ++l) experts->launch(k, m, l); },
              [&](int m) { experts->setup(m, uniform); });
    if (want("head")) bench("head", [&](unsigned k, int m) { head->launch(k, m); });
    if (step) {
        std::vector<cudaEvent_t> in(L), done(L);
        for (int l = 0; l < L; ++l) {
            GPU(cudaEventCreateWithFlags(&in[l], cudaEventDisableTiming));
            GPU(cudaEventCreateWithFlags(&done[l], cudaEventDisableTiming));
        }
        bench("step", unsigned(m192::kAll), [&](unsigned k, int m) {
            for (int l = 0; l < L; ++l) {
                if (l == 1 || l == 14) engram->launch(k, m, 1);
                attn->launch(k, m, l, 1);
                const bool side = fused(k, m192::kSharedSide, m);
                if (side) {
                    GPU(cudaEventRecord(in[l], S));
                    GPU(cudaStreamWaitEvent(Aux, in[l], 0));
                    shared->launch(k, m, l, Aux);
                    GPU(cudaEventRecord(done[l], Aux));
                }
                router->launch(k, m, l);
                experts->launch(k, m, l);
                if (side) GPU(cudaStreamWaitEvent(S, done[l], 0));
                else shared->launch(k, m, l, S);
            }
            head->launch(k, m);
        }, [&](int m) { experts->setup(m, true); });
        for (int l = 0; l < L; ++l) { GPU(cudaEventDestroy(in[l])); GPU(cudaEventDestroy(done[l])); }

        std::puts("\nFrom 128 rows, in ms (these kernels only)");
        for (int m : {144, 160, 192})
            std::printf("  128 -> %d rows: mask 0 %+7.3f, DS41_DECODE_M192_FAST=1 %+7.3f\n", m, at("step", m, false) - at("step", 128, false),
                        at("step", m, true) - at("step", 128, true));
        const double gain = at("step", 160, false) - at("step", 160, true);
        std::printf("Gate G1, at least 8 ms at 160 rows: %.3f ms, %s\n", gain, gain >= 8.0 ? "met" : "NOT met");
    }
    std::puts("\nPASS DS41_DECODE_M192_FAST: every output byte identical to mask 0");
    return 0;
}
} // namespace ds41::runtime::m192_test

int main(int argc, char** argv) { return ds41::runtime::m192_test::run(argc, argv); }
