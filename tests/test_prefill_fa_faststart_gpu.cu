// ============================================================================
// tests/test_prefill_fa_faststart_gpu.cu - DS41_PREFILL_FA_FAST_START on one GB10
//
//   make test-prefill-fa-faststart-gpu
//
//   1. Parity against mode 0 (the default kernels) through the production launcher: mode 1 on
//      window-only layers (0-1), modes 2 and 3 on window + CSA2 layers (2-19). Every byte of the FP8
//      values, UE8M0 scales and BF16 output, at 4096 and 8192 rows, at the rows a rank has in the two
//      halves of a 16K chunk, and at odd row counts with short top-k lists and missing keys. Exact
//      inverse RoPE on and off, window keys from the chunk and from the ring, and also while other
//      kernels hold SMs.
//   2. Time at the rows of those halves (four ranks 2304 + 1792, three ranks 3072 + 2390). Modes
//      alternate inside a repetition, with a cold L2 before every launch, on an idle GPU and with 1 and
//      3 SMs held. Medians, and the median of the differences inside a repetition.
//
// Layers 0-1 and layers 2-19 get a verdict each, because the flag turns them on one after the other.
// Exit code 0 = exact and at least mode 1 passes its gate, 1 = a byte differs or a check failed,
// 3 = exact, but not faster by the gate.
//
//   --reps N       repetitions of the time measurement (default 21)
//   --parity-only  skip part 2
// ============================================================================
#include "w2_gpu_fixture.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"

#include <chrono>
#include <string>

namespace {

namespace cq = ds41::prefill_cqsp64;

// Smallest saving per 16K tokens and rank worth a default: the two window-only layers, the 18 others.
constexpr double kGateWindowMs = 0.5, kGateCsaMs = 1.5;
constexpr int kHalves[2][2] = {{2304, 1792}, {3072, 2390}};   // rows per rank with four and with three ranks
constexpr int kLayers = 3, kLayer = 2, kSlots = 2, kGuard = 4096;
constexpr int kHeldSms = 3;

// -------------------------------- device helpers --------------------------------

__device__ uint32_t mix(size_t i, uint32_t seed) {
    uint32_t x = uint32_t(i) * 2654435761u ^ (uint32_t(i >> 32) + seed) * 1013904223u;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    return x;
}

__global__ void fill_bf16(__nv_bfloat16* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        p[i] = __float2bfloat16_rn((float(mix(i, seed) & 0xFFFFu) / 32768.f - 1.f) * 1.4f);
}

// Rows of `width` value bytes (never the E4M3 NaN) and then scale bytes of sc_lo ... sc_lo + sc_n - 1.
__global__ void fill_rows(uint8_t* p, size_t n, int row, int width, int sc_lo, int sc_n, uint32_t seed) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        const uint32_t r = mix(i, seed);
        uint8_t v = uint8_t(r >> 8);
        if ((v & 0x7Fu) == 0x7Fu) v ^= 1u;
        p[i] = int(i % row) < width ? v : uint8_t(sc_lo + int((r >> 8) % sc_n));
    }
}

__global__ void count_diffs(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* out) {
    unsigned long long d = 0;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) d += a[i] != b[i];
    if (d) atomicAdd(out, d);
}

// out[0]: FP8 values that are not zero, out[1]: NaNs.
__global__ void count_fp8(const uint8_t* a, size_t n, unsigned long long* out) {
    unsigned long long nz = 0, nan = 0;
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        nz += (a[i] & 0x7Fu) != 0; nan += (a[i] & 0x7Fu) == 0x7Fu;
    }
    if (nz) atomicAdd(out, nz);
    if (nan) atomicAdd(out + 1, nan);
}

__global__ void flush_l2(uint4* p, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint4 v = p[i]; v.x += 1u; p[i] = v;
    }
}

// Holds one SM per block (it takes all shared memory) until the host sets *flag, at most ~2 s.
__global__ void hold_sm(const uint32_t* flag, unsigned* started, long long max_clocks) {
    extern __shared__ uint8_t sm[];
    if (threadIdx.x != 0) return;
    sm[0] = 1;
    atomicAdd(started, 1u);
    const long long t0 = clock64();
    uint32_t stop = 0;
    while (!stop && clock64() - t0 < max_clocks)
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(stop) : "l"(flag) : "memory");
}

// -------------------------------- held SMs --------------------------------

struct Holder {
    cudaStream_t side;
    uint32_t* host;      // [0] release flag, [16] started blocks
    long long max_clocks;
    int held = 0;

    Holder() {
        CHECK_CUDA(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&host), 128, cudaHostAllocMapped));
        CHECK_CUDA(cudaFuncSetAttribute(hold_sm, cudaFuncAttributeMaxDynamicSharedMemorySize, int(cq::kCqsp64HalfRegQSmemBytes)));
        int khz = 0;
        CHECK_CUDA(cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, 0));
        max_clocks = 2000ll * khz;
    }
    Holder(const Holder&) = delete;
    ~Holder() { release(); cudaFreeHost(host); cudaStreamDestroy(side); }

    // Call on an idle GPU. Returns when the blocks run.
    void hold(int sms) {
        held = sms;
        if (!sms) return;
        volatile uint32_t* h = host;
        h[0] = 0; h[16] = 0;
        hold_sm<<<sms, 32, cq::kCqsp64HalfRegQSmemBytes, side>>>(host, host + 16, max_clocks);
        CHECK_CUDA(cudaGetLastError());
        const auto t0 = std::chrono::steady_clock::now();
        while (h[16] < uint32_t(sms))
            CHECK_TRUE(std::chrono::steady_clock::now() - t0 < std::chrono::seconds(1), "the SM holder did not start");
    }
    // False if the holder gave up before this call: the SMs were not held all the time.
    bool release() {
        if (!held) return true;
        const bool still = cudaStreamQuery(side) == cudaErrorNotReady;
        *static_cast<volatile uint32_t*>(host) = 1;
        CHECK_CUDA(cudaStreamSynchronize(side));
        held = 0;
        return still;
    }
};

// -------------------------------- one rank's part of one chunk --------------------------------

struct Shape {
    int m;          // rows of this rank
    int p0;         // position of the first row of the chunk
    int first;      // first row of this rank in the chunk; 0 takes the first window keys from the ring
    bool csa;       // layers 2-19, else 0-1
    bool holes;     // short top-k lists and missing keys
};

struct Output {
    Buf<uint8_t> fp8, sc, bf16;
    explicit Output(int m) : fp8(size_t(m) * 32768 + kGuard), sc(size_t(m) * 1024 + kGuard), bf16(size_t(m) * 65536 + kGuard) {}
    // Another fill per side, so a byte that a kernel does not write counts as a difference; the guards are the same.
    void reset(int v) {
        for (auto* b : {&fp8, &sc, &bf16}) {
            CHECK_CUDA(cudaMemsetAsync(b->p, v, b->n - kGuard));
            CHECK_CUDA(cudaMemsetAsync(b->p + b->n - kGuard, 0xEE, kGuard));
        }
    }
};

struct World {
    Shape s;
    int pool_rows;
    Buf<__nv_bfloat16> q, ring, win;
    Buf<uint8_t> kv, pool;
    Buf<int> pos, slot, topk, topk_n;
    Buf<float> sink, freqs;

    explicit World(Shape a, uint32_t seed)
        : s(a), pool_rows(std::max(4096, (a.p0 + a.first + a.m) / 2)), q(size_t(a.m) * 32768),
          ring(size_t(kSlots) * kLayers * kSwaWindow * kHeadDim), win(size_t(a.first + a.m) * kHeadDim),
          kv(size_t(a.first + a.m) * cq::kKvWinMxfp8RowBytes), pool(size_t(pool_rows) * kKvEntryBytes),
          pos(a.m), slot(a.m), topk(size_t(a.m) * kIndexTopK), topk_n(a.m), sink(kNumHeads), freqs(32) {
        fill_bf16<<<512, 256>>>(q.p, q.n, seed);
        fill_bf16<<<256, 256>>>(ring.p, ring.n, seed + 1);
        fill_rows<<<512, 256>>>(kv.p, kv.n, int(cq::kKvWinMxfp8RowBytes), kHeadDim, 116, 6, seed + 2);
        fill_rows<<<512, 256>>>(pool.p, pool.n, kKvEntryBytes, kHeadDim / 2, 0x28, 12, seed + 3);
        CHECK_CUDA(cudaGetLastError());
        std::mt19937 rng(seed);
        std::vector<int> hp(a.m), hs(a.m, 1), hk(topk.n), hn(a.m);
        for (int i = 0; i < a.m; ++i) {
            hp[i] = a.p0 + a.first + i;
            const int avail = std::max(0, hp[i] + 1 - kSwaWindow) / 2;   // compressed keys left of the window
            int n = a.csa ? std::min(avail, int(kIndexTopK)) : 0;
            constexpr int edges[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 65, 511};
            if (a.holes && i % 3 == 0) n = std::min(n, edges[(i / 3) % 11]);
            hn[i] = n;
            // Distinct rows in ascending order. Four of five stay for the next query. No read past the count.
            for (int k = 0; k < kIndexTopK; ++k) {
                int v = 0x7FFFFFF;
                if (k < n) {
                    const int lo = int(int64_t(k) * avail / n), hi = std::max(lo + 1, int(int64_t(k + 1) * avail / n));
                    const int old = i ? hk[size_t(i - 1) * kIndexTopK + k] : -1;
                    v = old >= lo && old < hi && rng() % 5 ? old : lo + int(rng() % (hi - lo));
                    if (a.holes && rng() % 9 == 0) v = -1;
                }
                hk[size_t(i) * kIndexTopK + k] = v;
            }
        }
        std::vector<float> f(32), sk(kNumHeads);
        for (int i = 0; i < 32; ++i) f[i] = std::pow(10000.f, -float(i) / 32.f);
        for (int i = 0; i < kNumHeads; ++i) sk[i] = float(i - 32) / 16.f;
        pos.put(hp.data()); slot.put(hs.data()); topk.put(hk.data()); topk_n.put(hn.data());
        freqs.put(f.data()); sink.put(sk.data());
        cq::prepare_swa_bf16(kv.p, win.p, a.first, a.m, nullptr);
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    // swa_bf16: window keys already expanded, as production does for one contiguous chunk.
    void run(int mode, Output& o, bool bf16 = false, bool rope = true, bool swa_bf16 = true) {
        CHECK_CUDA(cq::launch_prefill_csa2_flash_attn_cqsp64(
            q.p, kv.p, nullptr, ring.p, nullptr, s.csa ? pool.p : nullptr, nullptr, nullptr, topk_n.p, slot.p, pos.p,
            sink.p, pack::DTYPE_F32, rope ? freqs.p : nullptr, bf16 ? reinterpret_cast<__nv_bfloat16*>(o.bf16.p) : nullptr,
            o.fp8.p, o.sc.p, 1.f / std::sqrt(float(kHeadDim)), s.m, kLayer, kLayers, s.csa ? 0 : -1, s.csa ? 2 : 0,
            pool_rows / 64 + 1, nullptr, 0, s.p0, s.csa ? topk.p : nullptr, /*qtiled_mode_override=*/2,
            swa_bf16 ? win.p : nullptr, /*rope_q=*/false, /*fast_start_override=*/mode));
    }
};

// -------------------------------- 1. parity --------------------------------

unsigned long long diffs(const Buf<uint8_t>& a, const Buf<uint8_t>& b) {
    static Buf<unsigned long long> d(1);
    d.fill(0);
    count_diffs<<<512, 256>>>(a.p, b.p, a.n, d.p);
    CHECK_CUDA(cudaGetLastError());
    return d.get()[0];
}

struct Tally { int cases = 0; unsigned long long bytes = 0, bad = 0; };

void parity(World& w, Holder& holder, Tally& t) {
    const Shape& s = w.s;
    Output ref(s.m), out(s.m);
    struct Variant { bool bf16, rope, swa; int held; };
    unsigned long long bad[4] = {}, nz = 0;
    int cases = 0;
    for (Variant v : {Variant{true, true, true, 0}, Variant{false, true, true, 0}, Variant{true, false, true, 0},
                      Variant{false, true, false, 0}, Variant{false, true, true, kHeldSms}}) {
        ref.reset(0xA5);
        w.run(0, ref, v.bf16, v.rope, v.swa);
        Buf<unsigned long long> c(2);
        c.fill(0);
        count_fp8<<<512, 256>>>(ref.fp8.p, ref.fp8.n - kGuard, c.p);
        const auto h = c.get();
        CHECK_TRUE(h[1] == 0, "the control output has NaNs");
        CHECK_TRUE(h[0] > (ref.fp8.n - kGuard) / 2, "the control output is mostly zero");
        nz = h[0];
        for (int mode = s.csa ? 2 : 1; mode <= (s.csa ? 3 : 1); ++mode) {   // the modes that change this kind of layer
            out.reset(0x5A);
            CHECK_CUDA(cudaDeviceSynchronize());
            holder.hold(v.held);
            w.run(mode, out, v.bf16, v.rope, v.swa);
            CHECK_CUDA(cudaStreamSynchronize(nullptr));
            CHECK_TRUE(holder.release(), "the SMs were not held all the time");
            unsigned long long d = diffs(ref.fp8, out.fp8) + diffs(ref.sc, out.sc);
            t.bytes += ref.fp8.n + ref.sc.n;
            if (v.bf16) { d += diffs(ref.bf16, out.bf16); t.bytes += ref.bf16.n; }
            bad[mode] += d;
            ++cases;
        }
    }
    t.cases += cases;
    t.bad += bad[1] + bad[2] + bad[3];
    std::printf("  %-13s M=%4d pos=%6d%s | ", s.csa ? "window + CSA2" : "window only", s.m, s.p0 + s.first,
                s.holes ? " holes" : "      ");
    if (s.csa) std::printf("mode 2: %llu, mode 3: %llu", bad[2], bad[3]);
    else std::printf("mode 1: %llu", bad[1]);
    std::printf(" differing bytes in %d runs | %.0f%% of the values not zero\n", cases,
                100. * double(nz) / double(ref.fp8.n - kGuard));
}

// The comparison must see one wrong byte, a guard byte and an unwritten output.
void self_test(World& w) {
    Output a(w.s.m), b(w.s.m);
    a.reset(0xA5); b.reset(0xA5);
    w.run(0, a); w.run(0, b);
    CHECK_TRUE(diffs(a.fp8, b.fp8) == 0 && diffs(a.sc, b.sc) == 0, "the control is not deterministic");
    for (size_t at : {size_t(0), a.fp8.n / 2 + 1, a.fp8.n - 1}) {
        uint8_t v;
        CHECK_CUDA(cudaMemcpy(&v, b.fp8.p + at, 1, cudaMemcpyDeviceToHost));
        v ^= 1;
        CHECK_CUDA(cudaMemcpy(b.fp8.p + at, &v, 1, cudaMemcpyHostToDevice));
    }
    CHECK_TRUE(diffs(a.fp8, b.fp8) == 3, "the comparison missed a changed byte");
    a.reset(0xA5); b.reset(0x5A);
    CHECK_TRUE(diffs(a.sc, b.sc) == a.sc.n - kGuard, "the comparison missed an unwritten output");
}

// -------------------------------- 2. time --------------------------------

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n & 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

struct Saved { double ms[4] = {}; };   // median of (mode 0 - mode k) inside a repetition

Saved time_shape(World& w, Holder& holder, Buf<uint4>& l2, int held, int reps) {
    const std::vector<int> modes = w.s.csa ? std::vector<int>{0, 2, 3} : std::vector<int>{0, 1};
    Output o(w.s.m);
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    std::vector<double> t[4];
    for (int r = -2; r < reps; ++r) {
        for (size_t k = 0; k < modes.size(); ++k) {
            const int mode = modes[(k + size_t(r + 2)) % modes.size()];   // another order in each repetition
            flush_l2<<<192, 512>>>(l2.p, l2.n);
            CHECK_CUDA(cudaDeviceSynchronize());
            holder.hold(held);
            CHECK_CUDA(cudaEventRecord(e0));
            w.run(mode, o);
            CHECK_CUDA(cudaEventRecord(e1));
            CHECK_CUDA(cudaEventSynchronize(e1));
            CHECK_TRUE(holder.release(), "the SMs were not held all the time");
            float ms;
            CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            if (r >= 0) t[mode].push_back(ms);
        }
    }
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    Saved s;
    const double base = median(t[0]);
    std::printf("  %-13s M=%4d, %d SMs held | mode 0: %7.3f ms", w.s.csa ? "window + CSA2" : "window only", w.s.m, held, base);
    for (int k : modes) {
        if (k == 0) continue;
        std::vector<double> d(t[0].size());
        int wins = 0;
        for (size_t i = 0; i < d.size(); ++i) { d[i] = t[0][i] - t[k][i]; wins += d[i] > 0; }
        s.ms[k] = median(d);
        std::printf(" | mode %d: %7.3f ms, saves %+.3f (%+.1f%%), faster in %d of %zu", k, median(t[k]), s.ms[k],
                    100. * s.ms[k] / base, wins, d.size());
    }
    std::printf("\n");
    return s;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    int reps = 21;
    bool timing = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) reps = std::max(3, std::atoi(argv[++i]));
        else if (a == "--parity-only") timing = false;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    CHECK_CUDA(cudaSetDevice(0));
    int sms = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CHECK_TRUE(sms == cq::kCqsp64AttnSms, "this test is for GB10 (48 SMs)");
    CHECK_CUDA(cq::init_cqsp64_kernel_attributes());
    Holder holder;

    std::printf("1. Parity with mode 0 (FP8 values, UE8M0 scales, BF16)\n");
    Tally t;
    uint32_t seed = 11;
    const Shape shapes[] = {
        {4096, 0, 0, false, false},      {4096, 114688, 4096, false, false}, {8192, 114688, 0, false, false},
        {4096, 0, 4096, true, false},    {4096, 114688, 4096, true, false},  {8192, 114688, 0, true, false},
        {8192, 0, 8192, true, false},    {2336, 0, 0, true, false},          {2336, 16384, 2336, true, false},
        {1760, 25728, 1760, true, false}, {1760, 25728, 0, false, false},
        {2304, 114688, 0, false, false}, {1792, 114688, 9216, true, false},
        {3072, 114688, 0, true, false},  {2390, 114688, 9216, false, false}, {2390, 114688, 9216, true, false},
        {257, 16384, 0, false, true},    {257, 0, 0, true, true},            {1761, 114688, 63, true, true},
        {2047, 0, 100, true, true},      {4094, 65536, 0, true, true}};
    for (const Shape& s : shapes) {
        World w(s, seed += 10);
        if (t.cases == 0) self_test(w);
        parity(w, holder, t);
    }
    std::printf("PARITY: %d runs, %llu bytes compared, %llu differ\n", t.cases, t.bytes, t.bad);
    if (t.bad) {
        std::printf("RESULT: FAIL DS41_PREFILL_FA_FAST_START, the output is not bit-exact\n");
        return 1;
    }
    if (!timing) return 0;

    std::printf("2. Time of one layer, median of %d repetitions, cold L2\n", reps);
    Buf<uint4> l2((96u << 20) / 16);
    l2.fill(1);
    constexpr int helds[] = {0, 1, kHeldSms};
    double least[4];                     // smallest saving per 16K tokens over both rank counts and all held SMs
    std::fill(least, least + 4, 1e9);
    for (int three = 0; three < 2; ++three) {
        double chunk[3][4] = {};         // [held SMs][mode], both halves of a chunk
        for (bool csa : {false, true}) for (int m : kHalves[three]) {
            World w({m, 114688, m, csa, false}, seed += 10);
            for (int h = 0; h < 3; ++h) {
                const Saved s = time_shape(w, holder, l2, helds[h], reps);
                for (int k = 1; k < 4; ++k) chunk[h][k] += (csa ? 18 : 2) * s.ms[k];
            }
        }
        for (int h = 0; h < 3; ++h) {
            std::printf("%s ranks, %d SMs held, ms saved per 16K tokens: layers 0-1 %+.2f | layers 2-19 %+.2f with four queries per CTA, "
                        "%+.2f with one\n", three ? "Three" : "Four", helds[h], chunk[h][1], chunk[h][2], chunk[h][3]);
            for (int k = 1; k < 4; ++k) least[k] = std::min(least[k], chunk[h][k]);
        }
    }
    const bool go = least[1] >= kGateWindowMs;
    const int csa_mode = least[3] > least[2] ? 3 : 2;
    const bool csa_go = least[csa_mode] >= kGateCsaMs;
    std::printf("RESULT: bit-exact. Layers 0-1 %s (least %.2f ms, gate %.1f). Layers 2-19 %s (mode %d, least %.2f ms, gate %.1f).\n",
                go ? "GO" : "KILL", least[1], kGateWindowMs, csa_go ? "GO" : "KILL", csa_mode, least[csa_mode], kGateCsaMs);
    if (go) std::printf("Next: DS41_PREFILL_FA_FAST_START=%d on all nodes, against 0\n", csa_go ? csa_mode : 1);
    return go ? 0 : 3;
}
