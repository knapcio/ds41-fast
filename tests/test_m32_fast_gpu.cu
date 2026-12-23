// tests/test_m32_fast_gpu.cu — DS41_DECODE_M32_FAST and DS41_DECODE_M64_FAST on one GB10
// (no NIC, no model pack)
//
//   make test-m32-fast-gpu
//   make test-m64-fast-g16-gpu                      --m64, after the LM head of the same rows
//   build/test_m32_fast_gpu [--m64] [attn] [moe]    only these parts (default: all)
//
// For M = 8, 9, 12, 16, 17, 24 and 32, the v0.12.0 dispatch (mask 0) against the new one:
//   1. Attention chain: QKV shard, q/kv norm, wq_b + RoPE, top-k resolve, FlashAttention, wo_a.
//      Each kernel reads what the previous one wrote, and every buffer is poisoned first, so a
//      dependent kernel that starts too early under PDL changes the bytes.
//   2. Split LPT MoE, modes 0 and 5, sinks 0 (memory), 1 (Direct-MR) and 2 (two-wave), with
//      experts that hold 1, 2..8, 9..16 and more than 16 rows. Eager and graph replay. Bit 8
//      runs W2 on its own stream. The join callback fails there, so a silent fallback to the
//      ordinary split is an error.
// Every byte must match, and each row must not depend on M. Then 40 layers with cold weights
// are timed as CUDA graphs, interleaved. A delta is the median of the differences within one
// rotation, with the quartiles, so slow drift cancels. The last table is the delta per bit and
// step. Weights are synthetic and there is no network.
//
// --m64 does this for M = 17, 24, 32, 36, 40, 48, 56 and 64. Up to 32 rows the bits are those of
// DS41_DECODE_M32_FAST, above those of DS41_DECODE_M64_FAST. There the MoE baseline is the path
// without bit 8: P13C W1/W3, then W2 into the four-wave send buffer. Its bytes and those of the
// two-wave buffer are put in row order and compared. Timed with two routings, because the gain of
// LPT depends on them. What four or two waves cost on the wire is not part of this test.
//
// -DDS41_TEST_INTER=768 runs only the bytes of part 2, up to 64 rows, at the expert width of three ranks.
// That width has no W2 tile of 32 rows, so mode 5 runs as mode 0. Its two-wave sink is 3, that of
// DS41_TP3_MOE_2WAVE_AR (17..64 rows): put in row order, it must hold the bytes of sink 0.
#include "ds41_csa2_longctx.cuh"
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_wormhole_roce.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define GPU(...) do { const cudaError_t e_ = (__VA_ARGS__); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA failure at line %d: %s\n", __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

#ifndef DS41_TEST_INTER
#define DS41_TEST_INTER 576
#endif

namespace {
using namespace ds41;
using BF = __nv_bfloat16;
using Bytes = std::vector<uint8_t>;
std::vector<int> Ms{8, 9, 12, 16, 17, 24, 32};
bool M64 = false; // --m64
constexpr int Mmax = 64, L = kNumLayers, H = kHiddenSize, SM = 48, Samples = 31, Warmup = 2;

// The same bits for both ranges of rows.
unsigned both(unsigned bits) { return m32_fast::join(bits, bits); }

void require(bool ok, const char* what, int m = 0, int variant = 0) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s (M=%d variant=%d)\n", what, m, variant);
    std::exit(1);
}

struct Arena {
    std::vector<void*> all;
    template<class T> T* alloc(size_t n) {
        void* p{};
        GPU(cudaMalloc(&p, n * sizeof(T)));
        GPU(cudaMemset(p, 0, n * sizeof(T)));
        all.push_back(p);
        return static_cast<T*>(p);
    }
    template<class T> T* upload(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        put(p, v);
        return p;
    }
    template<class T> void put(T* p, const std::vector<T>& v) {
        GPU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Arena() { for (void* p : all) cudaFree(p); }
};

template<class T> Bytes host(const T* p, size_t n) {
    Bytes b(n * sizeof(T));
    GPU(cudaMemcpy(b.data(), p, b.size(), cudaMemcpyDeviceToHost));
    return b;
}

__host__ __device__ uint32_t mix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

// kind 0: any byte (FP4 pairs). 1: finite E4M3. 2: UE8M0 near one.
__global__ void fill(uint8_t* p, size_t n, uint32_t seed, int kind) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t x = mix(uint32_t(i) ^ seed);
        p[i] = kind == 0 ? uint8_t(x >> 9) : kind == 1 ? uint8_t((x & 128) | ((x >> 8) % 127)) : uint8_t(119 + x % 9);
    }
}
void fill_bytes(uint8_t* p, size_t n, uint32_t seed, int kind) {
    fill<<<2048, 256>>>(p, n, seed, kind);
    GPU(cudaGetLastError());
}

struct Timing { double ms, delta, lo, hi; }; // median, then median and quartiles of t - t[variant 0]

// Capture `launch(variant)` as one graph each and time them in rotation.
template<class F>
std::vector<Timing> time_graphs(cudaStream_t stream, int variants, F launch) {
    std::vector<cudaGraphExec_t> exec(variants);
    for (int v = 0; v < variants; ++v) {
        cudaGraph_t graph{};
        GPU(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        launch(v);
        GPU(cudaStreamEndCapture(stream, &graph));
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
        GPU(cudaEventRecord(a, stream));
        GPU(cudaGraphLaunch(exec[v], stream));
        GPU(cudaEventRecord(b, stream));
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

void print(const Timing& t) { std::printf(" %8.3f (%+.3f, %+.3f..%+.3f)", t.ms, t.delta, t.lo, t.hi); }

// Delta per step of each bit, for the last table.
struct Saving { const char* name; int m; double delta; };
std::vector<Saving> savings;

// ---------------------------------------------------------------- attention
namespace attn {
using namespace ds41::decode_fused;
constexpr int Q = kQLoraRank, D = kHeadDim, Heads = kHeadsPerRank, N = Heads * D, O = kOLoraRank;
constexpr int G = kOGroups / kWorldSize, K = N / G, R = Q / 4, V = D / 4, Packet = R + V;
constexpr int Wqb = N * Q, Woa = G * O * K, Qkv = Packet * H;
constexpr int Slots = 8, Pages = 128, Splits = 3;
static_assert(Slots * 8 == Mmax);
static_assert(G == 2 && K == 4096 && N == 8192 && Qkv * 4 <= Wqb && Woa <= Wqb);

struct Fixture {
    Arena mem;
    cudaStream_t stream{};
    uint8_t* w = mem.alloc<uint8_t>(size_t(L) * Wqb);
    uint8_t* sw = mem.alloc<uint8_t>(size_t(L) * Wqb / 1024);
    uint8_t* a = mem.alloc<uint8_t>(Mmax * H);
    uint8_t* sa = mem.alloc<uint8_t>(Mmax * H / 32);
    BF* ag = mem.alloc<BF>(Mmax * Packet * 4);
    BF* qr = mem.alloc<BF>(Mmax * Q);
    BF* kv = mem.alloc<BF>(Mmax * D);
    BF* out = mem.alloc<BF>(Mmax * N);
    uint8_t* qa = mem.alloc<uint8_t>(Mmax * Q);
    uint8_t* qs = mem.alloc<uint8_t>(Mmax * Q / 32);
    uint8_t* act = mem.alloc<uint8_t>(Mmax * N);
    uint8_t* asc = mem.alloc<uint8_t>(Mmax * N / 32);
    uint8_t* mid = mem.alloc<uint8_t>(Mmax * G * O);
    uint8_t* ms = mem.alloc<uint8_t>(Mmax * G * O / 32);
    BF *qw{}, *kw{}, *ring0{}, *ring = mem.alloc<BF>(Slots * kSwaWindow * D);
    uint8_t* pool = mem.alloc<uint8_t>(size_t(Pages) * kv_layout::kKvPageTokens * kKvEntryBytes);
    int32_t *pt{}, *topk{}, *topk_n{}, *slot{}, *pos{}, *prev = mem.alloc<int32_t>(Mmax * kSwaWindow);
    int32_t* phys = mem.alloc<int32_t>(Mmax * kIndexTopK);
    float *freq{}, *sink{};
    float* split_o = mem.alloc<float>(size_t(Mmax) * Heads * Splits * D);
    float* split_ml = mem.alloc<float>(Mmax * Heads * Splits * 2);
    comm::GpuRingDevState* rds = mem.alloc<comm::GpuRingDevState>(1);
    comm::GpuDirectRingControl* ctrl = mem.alloc<comm::GpuDirectRingControl>(1);
    wormhole::WormholeSharedWaveSync* wave = mem.alloc<wormhole::WormholeSharedWaveSync>(1);
    BF* scratch = mem.alloc<BF>(Mmax * Packet);

    Fixture() {
        GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        fill_bytes(w, size_t(L) * Wqb, 17, 1);
        fill_bytes(sw, size_t(L) * Wqb / 1024, 29, 2);
        fill_bytes(a, Mmax * H, 41, 1);
        fill_bytes(sa, Mmax * H / 32, 53, 2);
        // KV entries: 256 FP4 bytes, then 32 positive E4M3 scales.
        const size_t entries = size_t(Pages) * kv_layout::kKvPageTokens;
        std::vector<uint8_t> p(entries * kKvEntryBytes);
        for (size_t i = 0; i < p.size(); ++i)
            p[i] = i % kKvEntryBytes < 256 ? mix(uint32_t(i)) >> 11 : 0x24 + (mix(uint32_t(i)) & 15);
        mem.put(pool, p);
        std::vector<BF> qn(Q), kn(D), r(Slots * kSwaWindow * D);
        for (int j = 0; j < Q; ++j) qn[j] = __float2bfloat16((j % 97 - 43) / 32.f);
        for (int j = 0; j < D; ++j) kn[j] = __float2bfloat16((j % 89 - 40) / 32.f);
        for (size_t j = 0; j < r.size(); ++j) r[j] = __float2bfloat16((int(mix(uint32_t(j)) % 2001) - 1000) / 3000.f);
        qw = mem.upload(qn);
        kw = mem.upload(kn);
        ring0 = mem.upload(r);
        std::vector<float> f(32), s(Heads);
        for (int j = 0; j < 32; ++j) f[j] = std::pow(10000.f, -2.f * j / 64.f);
        for (int j = 0; j < Heads; ++j) s[j] = j / 8.f - 1.f;
        freq = mem.upload(f);
        sink = mem.upload(s);
        // Rows of slot s are consecutive positions, eight to a slot. Row r is the same for any M.
        std::vector<int32_t> sl(Mmax), po(Mmax), n(Mmax, kIndexTopK), t(Mmax * kIndexTopK);
        for (int m = 0; m < Mmax; ++m) {
            sl[m] = m / 8;
            po[m] = 16384 + 1000 * (m / 8) + m % 8;
            for (int k = 0; k < kIndexTopK; ++k) t[m * kIndexTopK + k] = k * 15 + m;
        }
        slot = mem.upload(sl);
        pos = mem.upload(po);
        topk_n = mem.upload(n);
        topk = mem.upload(t);
        std::vector<int32_t> pages(Slots * kNumKvSources * Pages);
        for (size_t i = 0; i < pages.size(); ++i) pages[i] = int(i * 37 % Pages);
        pt = mem.upload(pages);
        // A window entry that belongs to an earlier row of the same slot comes from kv_cur.
        std::vector<int32_t> wp(Mmax * kSwaWindow, -1);
        for (int m = 0; m < Mmax; ++m) for (int j = m / 8 * 8; j <= m; ++j)
            wp[m * kSwaWindow + (po[j] - (po[m] - kSwaWindow + 1))] = j;
        mem.put(prev, wp);
        GPU(cudaDeviceSynchronize());
    }
    ~Fixture() { cudaStreamDestroy(stream); }

    void shard(unsigned mask, int m, int pdl, int rank, int layer, bool direct = false) {
        const size_t base = size_t(layer) * Wqb, kvbase = base + size_t(Q) * H;
        QkvDirectMrSink s{};
        if (direct) s = {ctrl, rds, wave, comm::kRingFlagDefault};
        GPU(launch_fused_qkv_shard_mxfp8_p12(a, sa, w + base, sw + base / 1024, w + kvbase, sw + kvbase / 1024,
            direct ? scratch : ag + rank * m * Packet, m, R, V, H, rank * R, rank * V, stream, pdl, s,
            DenseLoad::Wide, both(mask)));
    }
    void norm(unsigned mask, int m, int pdl, bool direct = false) {
        GPU(launch_fused_qkv_post_norms_p12(direct ? nullptr : ag, qr, kv, qw, pack::DTYPE_BF16, kw, pack::DTYPE_BF16,
            pos, freq, qa, qs, m, kRmsNormEps, stream, pdl, nullptr, direct ? rds : nullptr, DenseLoad::Wide, both(mask)));
    }
    void query(unsigned mask, int m, int pdl, int layer) {
        const size_t base = size_t(layer) * Wqb;
        GPU(launch_wq_b_rope_p12(qa, qs, w + base, sw + base / 1024, out, m, N, Q, 0, pos, freq, stream, pdl,
                                 DenseLoad::Wide, both(mask)));
    }
    void flash(unsigned mask, int m, int pdl, int ratio) {
        const bool dep = attn_pdl_enabled(m, pdl, both(mask));
        const int src = ratio ? 0 : -1;
        if (ratio) longctx::launch_resolve_topk_phys_rows(topk, topk_n, slot, pt, phys, m, src, Pages, stream, dep);
        bool committed = false;
        longctx::launch_flash_decode_cqsp_splitk<false>(out, kv, ring, prev, pool, nullptr, pt, topk, topk_n,
            ratio ? phys : nullptr, slot, pos, sink, pack::DTYPE_F32, freq, nullptr, act, asc, split_o, split_ml,
            1.f / std::sqrt(float(D)), m, Heads, 0, 0, 1, src, ratio, Pages, 16384, ratio ? Splits : 1, stream,
            -1, nullptr, 0, false, ratio ? ring : nullptr, &committed, dep);
        GPU(cudaGetLastError());
        require(committed == (ratio != 0), "ring commit", m, int(mask));
    }
    void output(unsigned mask, int m, int pdl, int layer) {
        const size_t base = size_t(layer) * Wqb;
        GPU(launch_wo_a_fp8_p12(act, asc, w + base, sw + base / 1024, mid, ms, m, O, K, G, 0, stream, pdl,
                                DenseLoad::Wide, both(mask)));
    }

    // proj: rows that must not depend on M either. rest: compared at the same M only, because the
    // in-batch window of a row grows with the rows before it.
    struct Out { std::vector<Bytes> proj; Bytes rest; };
    Out run(unsigned mask, int m, int pdl, int ratio) {
        const bool direct = pdl != 0;
        const int local = m % 4, poison = 0x35 + int(mask) * 16 + pdl;
        if (direct) {
            comm::GpuRingDevState st{};
            st.self_rank = local;
            st.direct_mr_credit_seq = 1;
            const auto s = comm::ring_slot_index(1);
            auto packet = [&](int rank) { return reinterpret_cast<uint8_t*>(ag + rank * m * Packet); };
            st.tx_buf[s] = packet(local);
            for (int j = 0; j < 3; ++j) st.rx_buf[s][j] = packet(comm::ring_peer_rank(local, j));
            GPU(cudaMemcpy(rds, &st, sizeof(st), cudaMemcpyHostToDevice));
            GPU(cudaMemsetAsync(ctrl, 0, sizeof(*ctrl), stream));
            GPU(cudaMemsetAsync(wave, 0, sizeof(*wave), stream));
        }
        auto wipe = [&](void* p, size_t bytes) { GPU(cudaMemsetAsync(p, poison, bytes, stream)); };
        wipe(ag, Mmax * Packet * 8); wipe(qr, Mmax * Q * 2); wipe(kv, Mmax * D * 2); wipe(out, Mmax * N * 2);
        wipe(qa, Mmax * Q); wipe(qs, Mmax * Q / 32); wipe(act, Mmax * N); wipe(asc, Mmax * N / 32);
        wipe(mid, Mmax * G * O); wipe(ms, Mmax * G * O / 32); wipe(phys, Mmax * kIndexTopK * 4);
        wipe(split_o, size_t(m) * Heads * Splits * D * 4); wipe(split_ml, m * Heads * Splits * 8);
        GPU(cudaMemcpyAsync(ring, ring0, Slots * kSwaWindow * D * 2, cudaMemcpyDeviceToDevice, stream));
        for (int r = 0; r < 4; ++r) if (r != local) shard(mask, m, pdl, r, 0);
        shard(mask, m, pdl, local, 0, direct);
        norm(mask, m, pdl, direct);
        query(mask, m, pdl, 1);
        flash(mask, m, pdl, ratio);
        output(mask, m, pdl, 2);
        GPU(cudaStreamSynchronize(stream));
        if (direct) {
            comm::GpuRingDevState st{};
            GPU(cudaMemcpy(&st, rds, sizeof(st), cudaMemcpyDeviceToHost));
            require(st.gpu_seq_counter == 1 && !st.fault_cached, "QKV direct publication", m, int(mask));
        }
        Out o;
        o.proj.resize(m);
        auto rows = [&](const auto* p, int stride) {
            const Bytes b = host(p, size_t(m) * stride);
            const size_t n = b.size() / m;
            for (int i = 0; i < m; ++i) o.proj[i].insert(o.proj[i].end(), b.begin() + i * n, b.begin() + (i + 1) * n);
        };
        for (int r = 0; r < 4; ++r) {
            rows(ag + r * m * Packet, R);
            rows(ag + r * m * Packet + m * R, V);
        }
        rows(qr, Q); rows(kv, D); rows(qa, Q); rows(qs, Q / 32); rows(out, N);
        auto add = [&](const Bytes& b) { o.rest.insert(o.rest.end(), b.begin(), b.end()); };
        add(host(act, m * N)); add(host(asc, m * N / 32)); add(host(mid, m * G * O)); add(host(ms, m * G * O / 32));
        add(host(ring, Slots * kSwaWindow * D));
        return o;
    }
};

void parity(Fixture& f) {
    // The candidate must really be another kernel, not a silent fallback.
    for (int m : Ms) {
        const auto pick = [&](unsigned mask, int k, int step) {
            return dense_load_for_buffers(DenseLoad::Wide, m, k, step, f.a, f.sa, f.w, f.sw, nullptr, nullptr, dense_max_m(both(mask), m));
        };
        for (auto [k, step] : {std::pair{H, 16}, {Q, 8}, {K, 16}})
            require((pick(0, k, step) == DenseLoad::Wide) == (m <= 8) && pick(2, k, step) == DenseLoad::Wide, "dense path", m);
        require(attn_pdl_enabled(m, 1, both(4)) && attn_pdl_enabled(m, 1, 0) == (m <= 16), "PDL path", m);
    }
    for (int ratio : {0, 2}) {
        const auto wide = f.run(0, Mmax, 0, ratio);
        for (int m : Ms) {
            const auto ref = f.run(0, m, 0, ratio);
            bool nonzero = false;
            for (uint8_t b : ref.rest) nonzero |= (b & 127) != 0;
            require(nonzero, "empty attention output", m);
            for (int i = 0; i < m; ++i) require(ref.proj[i] == wide.proj[i], "baseline row depends on M", m, i);
            for (unsigned mask : {0u, 2u, 4u, 6u, 7u}) for (int pdl : {0, 1}) {
                const auto got = f.run(mask, m, pdl, ratio);
                for (int i = 0; i < m; ++i) require(got.proj[i] == ref.proj[i], "projection bytes", m, int(mask) * 10 + pdl);
                require(got.rest == ref.rest, "FlashAttention, wo_a or ring bytes", m, int(mask) * 10 + pdl);
            }
        }
    }
    std::puts("PASS attention chain: masks 0/2/4/6/7, PDL off/on, SWA and CSA2, all M byte-identical");
}

template<class Kernel>
void describe(const char* name, Kernel fn, int threads) {
    cudaFuncAttributes at{};
    int ctas = 0;
    GPU(cudaFuncGetAttributes(&at, fn));
    GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, fn, threads, 0));
    std::printf("  %-22s %3d regs %6zu smem %4zu local %d CTAs/SM\n", name, at.numRegs, at.sharedSizeBytes, at.localSizeBytes, ctas);
    require(at.localSizeBytes == 0, "register spill");
}

void bench(Fixture& f) {
    describe("QKV wide M16", rt_fused_qkv_shard_mxfp8_p12_kernel<1, 4, 16, 2, true, 16, DenseLoad::Wide>, 128);
    describe("QKV wide M32", rt_fused_qkv_shard_mxfp8_p12_kernel<2, 4, 16, 2, true, 32, DenseLoad::Wide>, 128);
    describe("wq_b wide M16", rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 8, 2, 1, D, true, 16, DenseLoad::Wide>, 128);
    describe("wq_b wide M32", rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 1, D, true, 32, DenseLoad::Wide>, 256);
    describe("wo_a wide M16", rt_linear_mxfp8_tc_decode_p12_kernel<true, 1, 4, 16, 2, 3, 512, true, 16, DenseLoad::Wide>, 128);
    describe("wo_a wide M32", rt_linear_mxfp8_tc_decode_p12_kernel<true, 2, 4, 8, 2, 3, 512, true, 32, DenseLoad::Wide>, 256);
    if (M64) {
        describe("QKV wide M48", rt_fused_qkv_shard_mxfp8_p12_kernel<3, 4, 16, 2, true, 48, DenseLoad::Wide>, 128);
        describe("QKV wide M64", rt_fused_qkv_shard_mxfp8_p12_kernel<4, 4, 16, 2, true, 64, DenseLoad::Wide>, 128);
        describe("wq_b wide M48", rt_linear_mxfp8_tc_decode_p12_kernel<true, 3, 2, 8, 2, 1, D, true, 48, DenseLoad::Wide>, 192);
        describe("wq_b wide M64", rt_linear_mxfp8_tc_decode_p12_kernel<true, 4, 2, 8, 2, 1, D, true, 64, DenseLoad::Wide>, 256);
        describe("wo_a wide M48", rt_linear_mxfp8_tc_decode_p12_kernel<true, 3, 4, 8, 2, 3, 512, true, 48, DenseLoad::Wide>, 384);
        describe("wo_a wide M64", rt_linear_mxfp8_tc_decode_p12_kernel<true, 4, 4, 8, 2, 3, 512, true, 64, DenseLoad::Wide>, 512);
    }
    const unsigned masks[] = {0, 2, 4, 6};
    std::printf("\nAttention, %d layers, cold weights, median ms (delta against mask 0)\n", L);
    std::printf("%-8s %3s %9s %34s %34s %34s\n", "op", "M", "mask 0", "mask 2", "mask 4", "mask 6");
    for (int m : Ms) {
        // Three weight regions per layer, 13 layers apart, so no kernel rereads warm lines.
        auto line = [&](const char* name, auto launch) {
            const auto t = time_graphs(f.stream, 4, [&](int v) { for (int l = 0; l < L; ++l) launch(masks[v], l); });
            std::printf("%-8s %3d %9.3f", name, m, t[0].ms);
            for (int v = 1; v < 4; ++v) print(t[v]);
            std::puts("");
            if (!std::strcmp(name, "chain")) savings.push_back({"2+4 attention", m, t[3].delta});
        };
        line("qkv", [&](unsigned k, int l) { f.shard(k, m, -1, 0, l); });
        line("norm", [&](unsigned k, int) { f.norm(k, m, -1); });
        line("wq_b", [&](unsigned k, int l) { f.query(k, m, -1, l); });
        line("wo_a", [&](unsigned k, int l) { f.output(k, m, -1, l); });
        line("chain", [&](unsigned k, int l) {
            f.shard(k, m, -1, 0, l);
            f.norm(k, m, -1);
            f.query(k, m, -1, (l + 13) % L);
            f.flash(k, m, -1, 2);
            f.output(k, m, -1, (l + 26) % L);
        });
    }
}
} // namespace attn

// ---------------------------------------------------------------- routed MoE
namespace moe {
using namespace ds41::decode_moe_lpt;
constexpr int I = DS41_TEST_INTER, P = 768, E = kNumRoutedExperts, Pairs = Mmax * kTopK;
constexpr int Mesh3 = 3;
constexpr int Sinks[] = {0, 1, moe_w2::wormhole_width(I) ? 2 : Mesh3};
static_assert((I == 576 || I == 768) && E == 384);

// Per 16 rows: 12 one-bit, 3 two-bit and 1 literal scale row, as in test_p34a_c1_decode_gpu.cu.
template<int N, int K>
__global__ void init_scales(uint8_t* blob, uint32_t* offsets, uint32_t seed) {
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

struct Matrix { const uint8_t **w, **s; const uint32_t** o; };

// Layer l maps expert e to pool entry (l * E + e) % P: the same weights return after two layers,
// far more than the L2 later.
template<int N, int K>
Matrix make_matrix(Arena& mem, uint32_t seed) {
    constexpr int blocks = K / 32, group = 12 * (2 + (blocks + 7) / 8) + 3 * (2 + (blocks + 3) / 4) + 1 + blocks;
    constexpr size_t bytes = size_t(N) * K / 2;
    auto* w = mem.alloc<uint8_t>(P * bytes);
    auto* s = mem.alloc<uint8_t>(size_t(P) * (N / 16) * group);
    auto* o = mem.alloc<uint32_t>(size_t(P) * N);
    fill_bytes(w, P * bytes, seed, 0);
    init_scales<N, K><<<(P * N + 127) / 128, 128>>>(s, o, seed);
    GPU(cudaGetLastError());
    std::vector<const uint8_t*> pw, ps;
    std::vector<const uint32_t*> po;
    for (int i = 0; i < L * E; ++i) {
        const size_t k = i % P;
        pw.push_back(w + k * bytes);
        ps.push_back(s + k * (N / 16) * group);
        po.push_back(o + k * N);
    }
    return {mem.upload(pw), mem.upload(ps), mem.upload(po)};
}

struct Route { int active, ids[E], offsets[E + 1], rows[Pairs]; float rw[Pairs]; uint8_t slots[Pairs]; };

// The experts of a row do not depend on M. Slots ascend with the expert ID.
// Skewed: expert 5 holds every row; 20..22 a third of them; 60..66 a seventh; the rest a few.
// Uniform: six random experts per row, about 240 active ones at M = 64.
Route routing(int m, bool uniform = false) {
    std::vector<std::array<int, kTopK>> pick(m);
    for (int r = 0; r < m; ++r) {
        pick[r] = {5, 20 + r % 3, 60 + r % 7, 100 + r * 5 % 16, 200 + r, 300 + r * 7 % 64};
        for (int s = 0; uniform && s < kTopK; ++s)
            pick[r][s] = s * (E / kTopK) + int(mix(uint32_t(r * kTopK + s) + 1234567u) % (E / kTopK));
    }
    Route t{};
    int n = 0;
    for (int e = 0; e < E; ++e) {
        const int start = n;
        for (int r = 0; r < m; ++r) for (int s = 0; s < kTopK; ++s) if (pick[r][s] == e) {
            t.rows[n] = r;
            t.slots[n] = s;
            t.rw[n++] = (s + 1) / 14.f;
        }
        if (n == start) continue;
        t.ids[t.active] = e;
        t.offsets[t.active++] = start;
    }
    t.offsets[t.active] = n;
    require(n == m * kTopK, "CSR size", m);
    return t;
}

struct Fixture {
    Arena mem;
    cudaStream_t stream{};
    Matrix w1 = make_matrix<I, H>(mem, 77), w3 = make_matrix<I, H>(mem, 9876543), w2 = make_matrix<H, I>(mem, 31337137);
    uint8_t* x = mem.alloc<uint8_t>(Mmax * H);
    uint8_t* xs = mem.alloc<uint8_t>(Mmax * H / 32);
    float* shared{};
    uint8_t* act = mem.alloc<uint8_t>(size_t(L) * Pairs * I);
    uint8_t* sc = mem.alloc<uint8_t>(size_t(L) * Pairs * I / 32);
    float* out = mem.alloc<float>(size_t(L) * Mmax * H);
    float* pairs = mem.alloc<float>(size_t(Pairs) * H);
    uint32_t* tickets = mem.alloc<uint32_t>(Mmax * H / 64);
    uint32_t* state = mem.alloc<uint32_t>(kLptStateU32Count);
    float* combine = mem.alloc<float>(size_t(Mmax) * H);     // four-wave W2 adds up here, then sends
    uint32_t* work = mem.alloc<uint32_t>(size_t(L) * 2);     // P13C task counters
    Route* route = mem.alloc<Route>(1);
    comm::GpuDirectRingControl* ctrl = mem.alloc<comm::GpuDirectRingControl>(L);
    comm::GpuRingDevState* ds = mem.alloc<comm::GpuRingDevState>(L);
    wormhole::WormholeSharedWaveSync* wave = mem.alloc<wormhole::WormholeSharedWaveSync>(L);
    // As in the runtime: shared W2 on s_aux, RedAsync's W2 on s_w2, four events per layer.
    cudaStream_t s_aux{}, s_w2{};
    cudaEvent_t aux_in{}, ev[L][4]{};

    Fixture() {
        for (cudaStream_t* q : {&stream, &s_aux, &s_w2}) GPU(cudaStreamCreateWithFlags(q, cudaStreamNonBlocking));
        GPU(cudaEventCreateWithFlags(&aux_in, cudaEventDisableTiming));
        for (auto& layer : ev) for (cudaEvent_t& e : layer) GPU(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        GPU(prepare_c1_pdl_redasync_kernels(wormhole::c1_rdma_stripe_env(), I));
        GPU(prepare_m32_redasync_kernels(I));
        GPU(prepare_m32_redasync_fast_m8_kernels(I, m32_fast::kFastM8All));
        if (Sinks[2] == Mesh3) {
            GPU(prepare_mesh3_redasync_kernels());
            GPU(prepare_mesh3_redasync_fast_m8_kernels(m32_fast::kFastM8All));
        }
        fill_bytes(x, Mmax * H, 41, 1);
        fill_bytes(xs, Mmax * H / 32, 53, 2);
        std::vector<float> s(Mmax * H);
        for (size_t i = 0; i < s.size(); ++i) s[i] = (int(i % 73) - 36) * 0.0007f;
        shared = mem.upload(s);
        GPU(cudaDeviceSynchronize());
    }
    ~Fixture() {
        for (auto& layer : ev) for (cudaEvent_t e : layer) cudaEventDestroy(e);
        cudaEventDestroy(aux_in);
        for (cudaStream_t q : {stream, s_aux, s_w2}) cudaStreamDestroy(q);
    }

    void setup(int m, bool uniform = false) {
        const Route r = routing(m, uniform);
        GPU(cudaMemcpy(route, &r, sizeof(r), cudaMemcpyHostToDevice));
        reset(m);
    }
    // Each layer is an independent producer whose sends have all completed.
    void reset(int m) {
        std::vector<comm::GpuDirectRingControl> c(L);
        std::vector<comm::GpuRingDevState> d(L);
        for (int l = 0; l < L; ++l) {
            c[l].direct_mr_enabled = d[l].direct_mr_enabled = 1;
            for (unsigned j = 0; j < comm::kGpuDirectRingSlots; ++j) {
                c[l].slots[j].send_done_seq = 1000000;
                d[l].tx_buf[j] = reinterpret_cast<uint8_t*>(out + size_t(l) * m * H);
            }
        }
        mem.put(ctrl, c);
        mem.put(ds, d);
        GPU(cudaMemset(wave, 0, L * sizeof(*wave)));
        GPU(cudaDeviceSynchronize());
    }

    // The production entry point, split. The shared expert's stream is forked and joined, but empty.
    // `ra`: pass the RedAsync context, as the runtime does. Up to eight rows then take the C1 pair.
    void launch(int m, int layers, int mode, int dmr, c1::Options opts, int pdl, bool ra = false) {
        const bool overlap = ra && pdl != 0 && (m <= 8 ? opts.w1w3 && opts.w2 && mode <= 0 && dmr < 2
                                                   : m <= m32_fast::kMaxM ? opts.redasync : opts.redasync64);
        for (int l = 0; l < layers; ++l) {
            GPU(cudaEventRecord(aux_in, stream));
            GPU(cudaStreamWaitEvent(s_aux, aux_in, 0));
            GPU(cudaEventRecord(ev[l][1], s_aux));
            bool fatal = false;
            LptPdlRedAsyncCtx ctx{};
            if (ra) ctx = {s_w2, ev[l][0], ev[l][1], ev[l][2], ev[l][3], &fatal};
            const auto join = [&] {
                if (overlap) return false; // RedAsync joins on s_w2: this would be the fallback
                GPU(cudaStreamWaitEvent(stream, ev[l][1], 0));
                return true;
            };
            LptDirectMrSink sink{};
            if (dmr) {
                sink.ring_ctrl = ctrl + l;
                sink.ring_ds = ds + l;
                sink.M = m;
                sink.mode = dmr == 1 ? LptDirectMrMode::DIRECT_MR_1WAVE : LptDirectMrMode::WORMHOLE_2WAVE;
                sink.op = dmr == 1 ? comm::GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
                                   : comm::GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16;
                if (dmr == 2) { sink.wave_sync = wave + l; sink.w0_cols = int(comm::kRingWormhole2WaveSymW0Cols); }
                if (dmr == Mesh3) {
                    sink.mode = LptDirectMrMode::MESH3_2WAVE;
                    sink.op = comm::GpuDirectRingOp::MESH3_2WAVE_F32_1HOP;
                    sink.wave_sync = wave + l;
                    sink.w0_cols = tp3_moe_2wave::kW0Cols;
                }
            }
            const int e = l * E;
            require(launch_decode_moe_lpt_ordered(true, join, x, xs, route->rows, route->rw, route->slots,
                route->offsets, route->ids, &route->active, w1.w + e, w1.s + e, w1.o + e, w3.w + e, w3.s + e, w3.o + e,
                w2.w + e, w2.s + e, w2.o + e, act + size_t(l) * m * kTopK * I, sc + size_t(l) * m * kTopK * (I / 32),
                shared, pairs, dmr ? nullptr : out + size_t(l) * m * H, tickets, state, m, H, I, SM, stream, pdl,
                kLptSharedDoneFlag, mode, sink, -1, -1, -1, opts, ctx) && !fatal, "LPT launch", m, dmr);
        }
        GPU(cudaGetLastError());
    }

    // What the runtime launches for 33..64 rows without bit 8. `ring`: the four-wave send buffer,
    // otherwise plain memory. The counters are cleared once here, by the router in the runtime.
    void stock(int m, int layers, bool ring) {
        GPU(cudaMemsetAsync(work, 0, size_t(layers) * 2 * sizeof(*work), stream));
        for (int l = 0; l < layers; ++l) {
            GPU(cudaEventRecord(aux_in, stream));
            GPU(cudaStreamWaitEvent(s_aux, aux_in, 0));
            GPU(cudaEventRecord(ev[l][1], s_aux));
            if (ring) wormhole::launch_ring_wormhole_begin_op(ctrl + l, ds + l,
                comm::GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16, m, comm::kRingFlagInlineHint, stream);
            const int e = l * E;
            uint8_t* const a = act + size_t(l) * m * kTopK * I;
            uint8_t* const as = sc + size_t(l) * m * kTopK * (I / 32);
            GPU(decode_moe_opt::launch_decode_w1w3_p13c(x, xs, route->rows, route->rw, route->offsets, route->ids,
                w1.w + e, w1.s + e, w1.o + e, w3.w + e, w3.s + e, w3.o + e, a, as, m, H, I, SM, &route->active,
                work + 2 * l, stream));
            GPU(cudaStreamWaitEvent(stream, ev[l][1], 0));
            if (ring) {
                wormhole::launch_decode_w2_wormhole_p15o<wormhole::WormholeTxLayout::WAVE_SUBQ_MAJOR>(
                    a, as, route->offsets, route->ids, &route->active, w2.w + e, w2.s + e, w2.o + e, route->rows,
                    route->slots, shared, combine, tickets, work + 2 * l + 1, m, I, H, SM, stream, ctrl + l,
                    static_cast<const comm::GpuRingDevState*>(ds + l), wave + l);
            } else {
                GPU(decode_moe_opt::launch_decode_w2_fused_combine_p13c(a, as, route->offsets, route->ids, &route->active,
                    w2.w + e, w2.s + e, w2.o + e, route->rows, route->slots, shared, out + size_t(l) * m * H, tickets,
                    work + 2 * l + 1, m, I, H, SM, stream));
            }
        }
        GPU(cudaGetLastError());
    }

    void poison(int m, int layers, int byte) {
        GPU(cudaMemsetAsync(act, byte, size_t(layers) * m * kTopK * I, stream));
        GPU(cudaMemsetAsync(sc, byte, size_t(layers) * m * kTopK * I / 32, stream));
        GPU(cudaMemsetAsync(out, 0xff, size_t(layers) * m * H * 4, stream));
        GPU(cudaMemsetAsync(pairs, 0xff, size_t(m) * kTopK * H * 4, stream));
    }
    struct Out { Bytes act, sc, out; bool operator==(const Out& o) const { return act == o.act && sc == o.sc && out == o.out; } };
    Out take(int m, int layers, int dmr) {
        GPU(cudaStreamSynchronize(stream));
        for (uint8_t b : host(state, kLptStateU32Count)) require(!b, "LPT state not reset", m, dmr);
        for (uint8_t b : host(tickets, Mmax * H / 64)) require(!b, "tile arrivals not reset", m, dmr);
        Out o{host(act, size_t(layers) * m * kTopK * I), host(sc, size_t(layers) * m * kTopK * I / 32),
              host(out, size_t(layers) * m * H)};
        for (size_t i = 0; i < o.out.size(); i += 4) {
            float v;
            std::memcpy(&v, &o.out[i], 4);
            require(std::isfinite(v), "missing or nonfinite output", m, dmr);
        }
        return o;
    }
    void published(int m, int layers, int dmr, uint64_t seq) {
        if (!dmr) return;
        std::vector<comm::GpuDirectRingControl> c(layers);
        GPU(cudaMemcpy(c.data(), ctrl, layers * sizeof(c[0]), cudaMemcpyDeviceToHost));
        for (const auto& k : c) {
            const auto& s = k.slots[comm::ring_slot_index(seq, 0)];
            bool ok = !k.fault && k.gpu_seq_counter == seq && s.gpu_ready_seq == seq && s.elem_count == uint64_t(m) * H;
            if (dmr == Mesh3) ok = ok && tp3_moe_2wave::kWaves == 2 && s.op == comm::GpuDirectRingOp::MESH3_2WAVE_F32_1HOP;
            for (int w = 0; w < (dmr == 4 ? 4 : dmr >= 2 ? 2 : 0); ++w) ok = ok && s.gpu_wave_ready_seq[w].seq == seq;
            require(ok, "Direct-MR publication", m, dmr);
        }
    }
};

// 0 = v0.12.0, then bit 1 for W1/W3 only, W2 only and both, then bit 8 alone, with bit 1,
// and with DS41_MOE_REDASYNC_FAST_M8=1 (W1/W3), 2 (W2), 3 (both).
const c1::Options Variant[] = {
    {true, true},
    {true, false, true},
    {false, true, true},
    {true, true, true},
    {true, true, false, true, true, 0u},
    {true, true, true, true, true, 0u},
    {true, true, false, true, true, m32_fast::kFastM8W1W3},
    {true, true, false, true, true, m32_fast::kFastM8W2},
    {true, true, false, true, true, m32_fast::kFastM8All},
};
constexpr int Variants = 9, RedAsync = 4, RedAsyncFastM8 = 8;

// Send buffer in row order. waves: 0 = memory, already so; Mesh3 = the two waves of three ranks.
Bytes by_row(const Bytes& b, int m, int layers, int waves) {
    if (!waves) return b;
    Bytes r(b.size());
    for (int l = 0; l < layers; ++l) for (int t = 0; t < m; ++t) for (int c = 0; c < H; ++c) {
        const size_t at = waves == Mesh3 ? tp3_moe_2wave::index(m, t, c)
                        : waves == 2 ? comm::ring_wormhole_2wave_tx_index(m, t, c, int(comm::kRingWormhole2WaveSymW0Cols))
                                     : (size_t(c / 320) * m + t) * 320 + c % 320;
        std::memcpy(&r[((size_t(l) * m + t) * H + c) * 4], &b[(size_t(l) * m * H + at) * 4], 4);
    }
    return r;
}

// 33..64 rows: the path without bit 8 against LPT with two waves, for both routings.
void against_stock(Fixture& f) {
    static_assert(wormhole::kWormholeSubQuarterCols == 320);
    constexpr int layers = 3;
    const unsigned on = m32_fast::join(0, m32_fast::kAll64);
    for (int m : Ms) if (m > m32_fast::kMaxM) for (bool uniform : {false, true}) {
        f.setup(m, uniform);
        const int mode = select_decode_moe_lpt_fused_mode(m, -1, true, on);
        const LptDispatch path{m, true, false, false, false, true};
        require(mode == 5 && lpt_wormhole_w0_cols(m, on) == 2560 && path.allow_two_wave(2560) && path.use_pair(false, false),
                "bit 8 does not select LPT mode 5 with two waves", m);
        uint64_t seq = 0;
        f.poison(m, layers, 0x55);
        f.stock(m, layers, false);
        auto ref = f.take(m, layers, 0);
        const auto same = [&](const char* what, int waves, int variant) {
            auto got = f.take(m, layers, waves);
            got.out = by_row(got.out, m, layers, waves);
            require(got == ref, what, m, variant);
            f.published(m, layers, waves, ++seq);
        };
        f.poison(m, layers, 0xa1);
        f.stock(m, layers, true);
        same("four-wave send buffer against memory", 4, uniform);
        for (int v : {0, RedAsync, RedAsyncFastM8}) for (int pdl : {0, 1}) {
            f.poison(m, layers, 0xa2 + v);
            f.launch(m, layers, mode, 2, Variant[v], pdl, v >= RedAsync);
            same("two-wave LPT against the four-wave path", 2, v * 10 + pdl);
        }
        std::printf("PASS MoE M=%-2d %s: LPT mode 5 with two waves, split and overlapped, equals P13C with four\n",
                    m, uniform ? "uniform" : "skewed ");
    }
}

void parity(Fixture& f) {
    constexpr int layers = 3;
    Fixture::Out all;
    f.setup(Mmax);
    f.poison(Mmax, layers, 0x55);
    f.launch(Mmax, layers, 5, 0, Variant[0], 0);
    all = f.take(Mmax, layers, 0);
    for (int m : Ms) {
        f.setup(m);
        const Route r = routing(m);
        int kind[3]{};
        for (int i = 0; i < r.active; ++i) {
            const int n = r.offsets[i + 1] - r.offsets[i];
            ++kind[n <= 8 ? 0 : n <= 16 ? 1 : 2];
        }
        Fixture::Out memory;
        for (int mode : {0, 5}) for (int dmr : Sinks) {
            if (dmr == Mesh3 && !tp3_moe_2wave::rows_ok(m)) continue;
            f.reset(m);
            uint64_t seq = 0;
            f.poison(m, layers, 0x55);
            f.launch(m, layers, mode, dmr, {false, false, false}, 0);
            const auto ref = f.take(m, layers, dmr);
            f.published(m, layers, dmr, ++seq);
            if (dmr == 0) memory = ref;
            if (dmr == Mesh3) {
                auto got = ref;
                got.out = by_row(got.out, m, layers, dmr);
                require(got == memory, "two waves of three ranks against memory", m, mode);
            }
            if (dmr == 0) for (int l = 0; l < layers; ++l)
                require(!std::memcmp(ref.out.data() + size_t(l) * m * H * 4, all.out.data() + size_t(l) * Mmax * H * 4,
                                     size_t(m) * H * 4), "baseline row depends on M", m, mode);
            for (int v = 0; v < Variants; ++v) for (int pdl : {0, 1}) {
                f.poison(m, layers, 0xa0 + v);
                f.launch(m, layers, mode, dmr, Variant[v], pdl, v >= RedAsync);
                require(f.take(m, layers, dmr) == ref, "MoE bytes", m, mode * 1000 + dmr * 100 + v * 10 + pdl);
                f.published(m, layers, dmr, ++seq);
            }
            // Three replays of one graph, for bit 1, bit 8, and bit 8 + FAST_M8=3.
            for (int v : {3, RedAsync, RedAsyncFastM8}) {
                cudaGraph_t graph{};
                cudaGraphExec_t exec{};
                GPU(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal));
                f.launch(m, layers, mode, dmr, Variant[v], -1, v >= RedAsync);
                GPU(cudaStreamEndCapture(f.stream, &graph));
                GPU(cudaGraphInstantiate(&exec, graph, 0));
                GPU(cudaGraphDestroy(graph));
                for (int i = 0; i < 3; ++i) {
                    f.poison(m, layers, 0xb0 + i);
                    GPU(cudaGraphLaunch(exec, f.stream));
                    require(f.take(m, layers, dmr) == ref, "MoE graph replay bytes", m, v * 100 + mode * 10 + dmr);
                    f.published(m, layers, dmr, ++seq);
                }
                GPU(cudaGraphExecDestroy(exec));
            }
        }
        std::printf("PASS MoE M=%-2d: %d experts (%d with <=8 rows, %d with 9..16, %d with more), modes 0/5, sinks 0, 1%s\n",
                    m, r.active, kind[0], kind[1], kind[2],
                    Sinks[2] == 2 ? ", 2" : tp3_moe_2wave::rows_ok(m) ? ", 3" : "");
    }
}

template<class Kernel>
void describe(const char* name, Kernel fn) {
    cudaFuncAttributes at{};
    int ctas = 0;
    GPU(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    GPU(cudaFuncGetAttributes(&at, fn));
    GPU(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, fn, 128, 0));
    std::printf("  %-22s %3d regs %6zu smem %4zu local %d CTAs/SM\n", name, at.numRegs, at.sharedSizeBytes, at.localSizeBytes, ctas);
    require(at.localSizeBytes == 0 && ctas >= 3, "register spill or fewer than three CTAs per SM");
}

void bench(Fixture& f) {
    describe("W1W3 base", rt_moe_decode_w1w3_lpt_kernel<false, false, 2>);
    describe("W1W3 tile8", rt_moe_decode_w1w3_lpt_kernel<false, false, 2, false, true>);
    describe("W1W3 tile8 PDL", rt_moe_decode_w1w3_lpt_kernel<false, true, 2, false, true>);
    describe("W2 M16 base", rt_moe_decode_w2_lpt_kernel<kMoeInterPerRank, false, false, false, 2>);
    describe("W2 M16 tile8", rt_moe_decode_w2_lpt_kernel<kMoeInterPerRank, false, false, false, 2, false, true>);
    describe("W2 M32 base", rt_moe_decode_w2_lpt_kernel<kMoeInterPerRank, false, true, false, 2>);
    describe("W2 M32 tile8", rt_moe_decode_w2_lpt_kernel<kMoeInterPerRank, false, true, false, 2, false, true>);
    describe("W1W3 RedAsync", rt_moe_decode_w1w3_lpt_redasync_kernel<2, true>);
    describe("W1W3 RedAsync FM8", rt_moe_decode_w1w3_lpt_redasync_kernel<2, true, true>);
    describe("W2 M16 RedAsync", rt_moe_decode_w2_lpt_redasync_kernel<2, true, false>);
    describe("W2 M16 RedAsync FM8", rt_moe_decode_w2_lpt_redasync_kernel<2, true, false, 576, true>);
    describe("W2 M32 RedAsync", rt_moe_decode_w2_lpt_redasync_kernel<2, true, true>);
    describe("W2 M32 RedAsync FM8", rt_moe_decode_w2_lpt_redasync_kernel<2, true, true, 576, true>);
    std::printf("\nRouted MoE, %d layers, production mode and sink, median ms (paired delta against mask 0, quartiles)\n", L);
    std::printf("M = 8 is the C1 RedAsync pair in every column\n");
    std::printf("%3s %7s %9s %34s %34s %34s\n", "M", "experts", "mask 0", "bit 1", "bit 8", "bit 8 + FAST_M8=3");
    const int pick[] = {0, 3, RedAsync, RedAsyncFastM8};
    for (int m : Ms) {
        f.setup(m);
        const auto t = time_graphs(f.stream, 4, [&](int v) { f.launch(m, L, -1, m <= 8 ? 1 : 2, Variant[pick[v]], -1, true); });
        std::printf("%3d %7d %9.3f", m, routing(m).active, t[0].ms);
        for (int v = 1; v < 4; ++v) print(t[v]);
        std::puts("");
        savings.push_back({"1 MoE tile8", m, t[1].delta});
        savings.push_back({"8 MoE RedAsync", m, t[2].delta});
        savings.push_back({"8 MoE RA+FAST_M8", m, t[3].delta});
    }
}

// "off" is what runs without bit 8: LPT with two waves up to 32 rows, P13C with four above.
void bench64(Fixture& f) {
    describe("W1W3 RedAsync", rt_moe_decode_w1w3_lpt_redasync_kernel<2, true>);
    describe("W1W3 RedAsync FM8", rt_moe_decode_w1w3_lpt_redasync_kernel<2, true, true>);
    describe("W2 M32 RedAsync", rt_moe_decode_w2_lpt_redasync_kernel<2, true, true>);
    describe("W2 M32 RedAsync FM8", rt_moe_decode_w2_lpt_redasync_kernel<2, true, true, 576, true>);
    std::printf("\nRouted MoE, %d layers, producers only (no network), median ms (paired delta against off, quartiles)\n", L);
    std::printf("%-8s %3s %7s %9s %34s %34s %34s\n", "routing", "M", "experts", "off", "LPT, two waves, no overlap", "bit 8", "bit 8 + FAST_M8=3");
    for (bool uniform : {false, true}) for (int m : Ms) {
        f.setup(m, uniform);
        const auto t = time_graphs(f.stream, 4, [&](int v) {
            if (v == 0 && m > m32_fast::kMaxM) f.stock(m, L, true);
            else f.launch(m, L, 5, 2, Variant[v == 3 ? RedAsyncFastM8 : v == 2 ? RedAsync : 0], -1, true);
        });
        std::printf("%-8s %3d %7d %9.3f", uniform ? "uniform" : "skewed", m, routing(m, uniform).active, t[0].ms);
        for (int v = 1; v < 4; ++v) print(t[v]);
        std::puts("");
        savings.push_back({uniform ? "8 MoE, uniform" : "8 MoE, skewed", m, t[2].delta});
        savings.push_back({uniform ? "8+FM8, uniform" : "8+FM8, skewed", m, t[3].delta});
    }
}
} // namespace moe
} // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop, 0));
    if (prop.major != 12 || prop.minor != 1 || !decode_fused::decode_tide_enabled()) {
        std::fprintf(stderr, "Requires sm_121a and DS41_DECODE_TIDE enabled\n");
        return 2;
    }
    std::printf("%s, %d SMs\n", prop.name, prop.multiProcessorCount);
    if (moe::I != kMoeInterPerRank) {
        Ms = {8, 9, 12, 16, 17, 24, 32, 33, 40, 48, 64};
        moe::Fixture f;
        moe::parity(f);
        std::printf("PASS every output byte identical at expert width %d\n", moe::I);
        return 0;
    }
    if (argc > 1 && !std::strcmp(argv[1], "--m64")) {
        M64 = true;
        Ms = {17, 24, 32, 36, 40, 48, 56, 64};
        --argc;
        ++argv;
    }
    int ran = 0;
    const auto want = [&](const char* part) {
        bool on = argc == 1;
        for (int i = 1; i < argc; ++i) on |= !std::strcmp(argv[i], part);
        ran += on;
        return on;
    };
    if (want("attn")) {
        attn::Fixture f;
        attn::parity(f);
        attn::bench(f);
    }
    if (want("moe")) {
        moe::Fixture f;
        moe::parity(f);
        if (M64) {
            moe::against_stock(f);
            moe::bench64(f);
        } else {
            moe::bench(f);
        }
    }
    if (argc > 1 && ran != argc - 1) {
        std::fprintf(stderr, "unknown part: expected attn or moe\n");
        return 2;
    }
    std::printf("\nPaired delta in ms per %d-layer step (negative = faster)\n%-22s", L, "bits");
    for (int m : Ms) std::printf(" %8s%-2d", "M=", m);
    for (size_t i = 0; i < savings.size(); ++i) {
        bool first = true;
        for (size_t j = 0; j < i; ++j) first &= std::strcmp(savings[j].name, savings[i].name) != 0;
        if (!first) continue;
        std::printf("\n%-22s", savings[i].name);
        for (int m : Ms) for (const Saving& v : savings)
            if (v.m == m && !std::strcmp(v.name, savings[i].name)) std::printf(" %+10.3f", v.delta);
    }
    std::printf("\n\nPASS %s: every output byte identical to mask 0\n", M64 ? "DS41_DECODE_M64_FAST" : "DS41_DECODE_M32_FAST");
}
