// ============================================================================
// tests/bench_fa_64h_gpu.cu - flash attention of a whole 64-head rank on one GB10
//
//   make bench-fa-64h-gpu
//
// One Spark computes all 64 heads itself. Its decoder tail, and its encoder layers with DS41_ENC_CQSP64=0, run
// rt_p15k_csa2_flash_attn_opt_kernel<16>: four blocks of 16 heads per row, each of which reads the keys of the row
// again. The CQSP-64 kernels take 64 heads per block and read the keys once. Both get the same inputs here: Q in BF16,
// the window keys of the chunk, the ring for the keys before it, the FP4 pool, the page tables and the top-k lists.
//
//   1. Every byte of the FP8 values and UE8M0 scales of each arm against the 16-head kernel, also with short lists,
//      missing keys and odd row counts.
//      The window keys as well: the kernel that writes them in MXFP8 and BF16 against the one that writes BF16.
//   2. Time of one layer at 16384 and 8192 rows (chunks), and 1025 (the decoder tail). The arms alternate inside a
//      repetition, with a cold L2 before every launch. Medians, and the median of the differences.
//
// Exit code 0 = exact and the best CQSP-64 arm saves the gate per CSA2 layer at 16384 rows, 1 = a byte differs or a
// check failed, 3 = exact, but not faster by the gate.
//
//   --reps N       repetitions of the time measurement (default 15)
//   --gate MS      smallest saving per layer at 16384 rows (default 1.0)
//   --parity-only  skip part 2
// ============================================================================
#include "w2_gpu_fixture.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_mhc_direct_ag.cuh"
#include "ds41_prefill_sp_a2a_kernels.cuh"

#include "ds41_tp4_runtime.hpp"

#include <cublasLt.h>
#include <dlfcn.h>
#include <math_constants.h>

#include <sstream>
#include <string>

namespace ds41::runtime_keys { // the BF16 kernel for the window keys, from the runtime's own file
using namespace ds41::runtime;
namespace {
#define DS41_TP4_RUNTIME_TU 1
#include "src/runtime/01_device_primitives.cuh"
#include "src/runtime/03_device_mem_mma.cuh"
#include "ds41_prefill_opt.cuh"
#include "src/runtime/06_norm_rope_quant.cuh"
#undef DS41_TP4_RUNTIME_TU
} // namespace
} // namespace ds41::runtime_keys

namespace {

namespace cq = ds41::prefill_cqsp64;
constexpr int kLayers = 3, kLayer = 2, kSlots = 2, kSlot = 1, kGuard = 4096;

__device__ uint32_t mix(size_t i, uint32_t seed) {
    uint32_t x = uint32_t(i) * 2654435761u ^ (uint32_t(i >> 32) + seed) * 1013904223u;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    return x;
}
#define EACH(i, n) for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < (n); i += size_t(gridDim.x) * blockDim.x)
__global__ void fill_bf16(__nv_bfloat16* p, size_t n, uint32_t seed) {
    EACH(i, n) p[i] = __float2bfloat16_rn((float(mix(i, seed) & 0xFFFFu) / 32768.f - 1.f) * 1.4f);
}
// Rows of `width` value bytes (never the E4M3 NaN) and then scale bytes of sc_lo ... sc_lo + sc_n - 1.
__global__ void fill_rows(uint8_t* p, size_t n, int row, int width, int sc_lo, int sc_n, uint32_t seed) {
    EACH(i, n) {
        const uint32_t r = mix(i, seed);
        uint8_t v = uint8_t(r >> 8);
        if ((v & 0x7Fu) == 0x7Fu) v ^= 1u;
        p[i] = int(i % row) < width ? v : uint8_t(sc_lo + int((r >> 8) % sc_n));
    }
}
__global__ void count_diffs(const uint8_t* a, const uint8_t* b, size_t n, unsigned long long* out) {
    unsigned long long d = 0;
    EACH(i, n) d += a[i] != b[i];
    if (d) atomicAdd(out, d);
}
__global__ void count_nonzero(const uint8_t* a, size_t n, unsigned long long* out) {
    unsigned long long d = 0;
    EACH(i, n) d += (a[i] & 0x7Fu) != 0;
    if (d) atomicAdd(out, d);
}
__global__ void flush_l2(uint4* p, size_t n) {
    EACH(i, n) { uint4 v = p[i]; v.x += 1u; p[i] = v; }
}

struct Shape {
    int  m;      // rows of the chunk
    int  p0;     // position of its first row
    bool csa;    // layers 2-19, else 0-1
    int  keep;   // of 100 top-k keys, how many a row shares with the row before
    bool holes;  // short top-k lists and missing keys
};

struct Output {
    Buf<uint8_t> fp8, sc;
    explicit Output(int m) : fp8(size_t(m) * 32768 + kGuard), sc(size_t(m) * 1024 + kGuard) {}
    void reset(int v) {      // another fill per arm, so a byte that a kernel does not write counts as a difference
        for (auto* b : {&fp8, &sc}) {
            CHECK_CUDA(cudaMemsetAsync(b->p, v, b->n - kGuard));
            CHECK_CUDA(cudaMemsetAsync(b->p + b->n - kGuard, 0xEE, kGuard));
        }
    }
};

struct Arm { const char* name; int id; bool csa_only; };
constexpr int kP15k = 0, kP15kPhys = 1;
constexpr Arm kArms[] = {
    {"p15k<16> page tables", kP15k, false},     // DS41_ENC_CQSP64=0
    {"p15k<16> resolved", kP15kPhys, true},     // the same with the pool rows of the top-k
    {"halfregq", 2, false},                      // CQSP-64 without fast start: 48 blocks, or four rows per block
    {"halfregq fast", 3, false},                 // fast start: 48 blocks, or four rows per block
    {"halfregq fast q1", 4, true},               // fast start, one row per block (default with more Sparks)
    {"halfregq fast mxfp8", 5, false},           // the same with window keys in MXFP8: DS41_ENC_CQSP64=1
    {"cqsp64", 6, false},                        // 64 heads per block, one stage, page tables
    {"halfregq fast mxfp8, RoPE", 7, false},     // arm 5 with the RoPE of Q in this kernel (DS41_PREFILL_DENSE_PERSIST)
};
constexpr int kNumArms = int(sizeof(kArms) / sizeof(kArms[0]));
constexpr int kForgotten = 8;                    // arm 7, but nobody applies the RoPE: has to differ

struct World {
    Shape s;
    int pages;
    Buf<__nv_bfloat16> q, q_no_rope, ring, win;
    Buf<uint8_t> kv, pool;
    Buf<int> pos, slot, table, topk, topk_n, phys;
    Buf<float> sink, freqs;

    explicit World(Shape a, uint32_t seed)
        : s(a), pages((a.p0 + a.m) / 128 + 2), q(size_t(a.m) * 32768), q_no_rope(q.n),
          ring(size_t(kSlots) * kLayers * kSwaWindow * kHeadDim), win(size_t(a.m) * kHeadDim),
          kv(size_t(a.m) * cq::kKvWinMxfp8RowBytes), pool(size_t(pages) * 64 * kKvEntryBytes), pos(a.m), slot(a.m),
          table(size_t(kSlots) * 4 * pages), topk(size_t(a.m) * kIndexTopK), topk_n(a.m), phys(topk.n),
          sink(kNumHeads), freqs(32) {
        fill_bf16<<<512, 256>>>(q_no_rope.p, q.n, seed);
        fill_bf16<<<256, 256>>>(ring.p, ring.n, seed + 1);
        fill_rows<<<512, 256>>>(kv.p, kv.n, int(cq::kKvWinMxfp8RowBytes), kHeadDim, 116, 6, seed + 2);
        fill_rows<<<512, 256>>>(pool.p, pool.n, kKvEntryBytes, kHeadDim / 2, 0x28, 12, seed + 3);
        CHECK_CUDA(cudaGetLastError());
        std::mt19937 rng(seed);
        std::vector<int> hp(a.m), hs(a.m, kSlot), hk(topk.n), hn(a.m), ht(table.n, -1), order(pages);
        for (int i = 0; i < pages; ++i) order[i] = i;
        std::shuffle(order.begin(), order.end(), rng);
        std::copy(order.begin(), order.end(), ht.begin() + size_t(kSlot) * 4 * pages);
        for (int i = 0; i < a.m; ++i) {
            hp[i] = a.p0 + i;
            const int avail = std::max(0, hp[i] + 1 - kSwaWindow) / 2;   // compressed keys left of the window
            int n = a.csa ? std::min(avail, int(kIndexTopK)) : 0;
            constexpr int edges[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 65, 511};
            if (a.holes && i % 3 == 0) n = std::min(n, edges[(i / 3) % 11]);
            hn[i] = n;
            for (int k = 0; k < kIndexTopK; ++k) {                       // distinct keys in ascending order
                int v = -1;
                if (k < n) {
                    const int lo = int(int64_t(k) * avail / n), hi = std::max(lo + 1, int(int64_t(k + 1) * avail / n));
                    const int old = i ? hk[size_t(i - 1) * kIndexTopK + k] : -1;
                    v = old >= lo && old < hi && int(rng() % 100) < a.keep ? old : lo + int(rng() % (hi - lo));
                    if (a.holes && rng() % 9 == 0) v = -1;
                }
                hk[size_t(i) * kIndexTopK + k] = v;
            }
        }
        std::vector<float> f(32), sk(kNumHeads);
        for (int i = 0; i < 32; ++i) f[i] = std::pow(10000.f, -float(i) / 32.f);
        for (int i = 0; i < kNumHeads; ++i) sk[i] = float(i - 32) / 16.f;
        pos.put(hp.data()); slot.put(hs.data()); table.put(ht.data()); topk.put(hk.data()); topk_n.put(hn.data());
        freqs.put(f.data()); sink.put(sk.data());
        CHECK_CUDA(cudaMemcpy(q.p, q_no_rope.p, q.bytes(), cudaMemcpyDeviceToDevice));
        ds41::runtime_keys::rt_prefill_rope_tail64_bf16_kernel<<<(a.m + 7) / 8, dim3(32, 8)>>>(
            q.p, pos.p, freqs.p, a.m, kNumHeads, kHeadDim, false);
        cq::prepare_swa_bf16(kv.p, win.p, 0, a.m, nullptr);
        resolve();
        CHECK_CUDA(cudaDeviceSynchronize());
    }

    void resolve() {
        ds41::longctx::lctx_resolve_topk_phys_rows_kernel<<<s.m, 256>>>(
            topk.p, topk_n.p, slot.p, table.p, phys.p, s.m, 0, pages);
        CHECK_CUDA(cudaGetLastError());
    }

    void run(int arm, Output& o) {
        const float scale = 1.f / std::sqrt(float(kHeadDim));
        const int src = s.csa ? 0 : -1, ratio = s.csa ? 2 : 0;
        const uint8_t* keys = s.csa ? pool.p : nullptr;
        if (arm <= kP15kPhys) {
            CHECK_CUDA(ds41::prefill_p15k::launch_p15k_csa2_flash_attn_opt(
                q.p, win.p, ring.p, nullptr, keys, table.p, topk.p, topk_n.p, slot.p, pos.p, sink.p, pack::DTYPE_F32,
                freqs.p, nullptr, o.fp8.p, o.sc.p, scale, s.m, kNumHeads, 0, kLayer, kLayers, src, ratio, pages, nullptr,
                s.p0, arm == kP15kPhys ? phys.p : nullptr));
            return;
        }
        const int  fast  = arm == 2 || arm == 6 ? 0 : arm == 4 || (arm >= 5 && s.csa) ? 3 : s.csa ? 2 : 1;
        const bool mxfp8 = arm == 5 || arm >= 7;
        CHECK_CUDA(cq::launch_prefill_csa2_flash_attn_cqsp64(
            arm >= 7 ? q_no_rope.p : q.p, arm == 6 ? nullptr : kv.p, win.p, ring.p, nullptr, keys, table.p, topk.p,
            topk_n.p, slot.p, pos.p, sink.p, pack::DTYPE_F32, freqs.p, nullptr, o.fp8.p, o.sc.p, scale, s.m, kLayer, kLayers,
            src, ratio, pages, nullptr, 0,
            s.p0, s.csa && arm != 6 ? phys.p : nullptr, /*qtiled_mode_override=*/arm == 6 ? 0 : 2,
            mxfp8 || arm == 6 ? nullptr : win.p, /*rope_q=*/arm == 7, /*fast_start_override=*/fast));
    }
};

unsigned long long count(const Buf<uint8_t>& a, const Buf<uint8_t>* b) {
    static Buf<unsigned long long> d(1);
    d.fill(0);
    if (b) count_diffs<<<512, 256>>>(a.p, b->p, a.n, d.p);
    else   count_nonzero<<<512, 256>>>(a.p, a.n - kGuard, d.p);
    CHECK_CUDA(cudaGetLastError());
    return d.get()[0];
}

unsigned long long parity(World& w) {
    const Shape& s = w.s;
    Output ref(s.m), out(s.m);
    ref.reset(0xA5);
    w.run(kP15k, ref);
    const double nz = double(count(ref.fp8, nullptr)) / double(ref.fp8.n - kGuard);
    CHECK_TRUE(nz > 0.5, "the output of the 16-head kernel is mostly zero");
    std::printf("  %-13s M=%5d p0=%6d keep=%3d%s | %2.0f%% not zero | differing bytes:", s.csa ? "window + CSA2" : "window only",
                s.m, s.p0, s.keep, s.holes ? " holes" : "      ", 100. * nz);
    unsigned long long bad = 0;
    for (const Arm& a : kArms) {
        if (a.id == kP15k || (a.csa_only && !s.csa)) continue;
        out.reset(0x5A);
        w.run(a.id, out);
        const unsigned long long d = count(ref.fp8, &out.fp8) + count(ref.sc, &out.sc);
        bad += d;
        std::printf(" %s %llu%s", a.name, d, a.id + 1 < kNumArms ? "," : "\n");
    }
    out.reset(0x5A);
    w.run(kForgotten, out);
    CHECK_TRUE(count(ref.fp8, &out.fp8) != 0, "the comparison missed a Q without its RoPE");
    // The comparison has to see one changed byte.
    uint8_t v;
    CHECK_CUDA(cudaMemcpy(&v, out.fp8.p + out.fp8.n / 2, 1, cudaMemcpyDeviceToHost));
    v ^= 1;
    CHECK_CUDA(cudaMemcpy(out.fp8.p + out.fp8.n / 2, &v, 1, cudaMemcpyHostToDevice));
    CHECK_TRUE(count(ref.fp8, &out.fp8) != 0, "the comparison missed a changed byte");
    return bad;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n & 1 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
}

// Norm, RoPE and rounding of the window keys of a chunk. Both start from the same wkv output and write over it.
unsigned long long window_keys(int m, int p0, int reps) {
    Buf<__nv_bfloat16> raw(size_t(m) * kHeadDim), a(raw.n), b(raw.n), c(raw.n);
    Buf<uint8_t> kv(size_t(m) * cq::kKvWinMxfp8RowBytes);
    Buf<float> w(kHeadDim), freqs(32);
    Buf<int> pos(m);
    std::vector<float> hw(kHeadDim), hf(32);
    std::vector<int> hp(m);
    for (int i = 0; i < kHeadDim; ++i) hw[i] = 0.25f + float(i % 37) / 16.f;
    for (int i = 0; i < 32; ++i) hf[i] = std::pow(10000.f, -float(i) / 32.f);
    for (int i = 0; i < m; ++i) hp[i] = p0 + i;
    w.put(hw.data()); freqs.put(hf.data()); pos.put(hp.data());
    fill_bf16<<<256, 256>>>(raw.p, raw.n, 77 + p0);
    CHECK_CUDA(cudaMemsetAsync(raw.p, 0, kHeadDim * sizeof(__nv_bfloat16))); // a row of zeros
    cudaEvent_t e[3];
    for (auto& x : e) CHECK_CUDA(cudaEventCreate(&x));
    std::vector<double> ta, tb;
    for (int r = -1; r < reps; ++r) {
        CHECK_CUDA(cudaMemcpyAsync(a.p, raw.p, raw.bytes(), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaMemcpyAsync(b.p, raw.p, raw.bytes(), cudaMemcpyDeviceToDevice));
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaEventRecord(e[0]));
        ds41::runtime_keys::rt_kv_win_norm_rope_fp8qdq_kernel<<<m, 256>>>(a.p, w.p, pack::DTYPE_F32, pos.p, freqs.p, m, 1e-6f);
        CHECK_CUDA(cudaEventRecord(e[1]));
        cq::rt_kv_win_norm_rope_mxfp8_emit_kernel<<<m, 256>>>(b.p, w.p, pack::DTYPE_F32, pos.p, freqs.p, kv.p, b.p, m, 1e-6f);
        CHECK_CUDA(cudaEventRecord(e[2]));
        CHECK_CUDA(cudaDeviceSynchronize());
        float x, y;
        CHECK_CUDA(cudaEventElapsedTime(&x, e[0], e[1]));
        CHECK_CUDA(cudaEventElapsedTime(&y, e[1], e[2]));
        if (r >= 0) { ta.push_back(x); tb.push_back(y); }
    }
    for (auto& x : e) CHECK_CUDA(cudaEventDestroy(x));
    cq::rt_kv_win_mxfp8_dequant_to_bf16_kernel<<<(m + 7) / 8, 256>>>(kv.p, c.p, m);
    static Buf<unsigned long long> d(2);
    d.fill(0);
    count_diffs<<<512, 256>>>(reinterpret_cast<uint8_t*>(a.p), reinterpret_cast<uint8_t*>(b.p), a.bytes(), d.p);
    count_diffs<<<512, 256>>>(reinterpret_cast<uint8_t*>(a.p), reinterpret_cast<uint8_t*>(c.p), a.bytes(), d.p + 1);
    CHECK_CUDA(cudaGetLastError());
    const auto n = d.get();
    std::printf("  window keys   M=%5d p0=%6d | differing bytes: BF16 copy %llu, MXFP8 read back %llu | BF16 only %.3f ms, both %.3f ms\n",
                m, p0, n[0], n[1], median(ta), median(tb));
    return n[0] + n[1];
}

// Best saving against the 16-head kernel over the CQSP-64 arms, the time to resolve the rows included.
double time_shape(World& w, Buf<uint4>& l2, int reps) {
    Output o(w.s.m);
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    std::vector<int> ids;
    for (const Arm& a : kArms) if (w.s.csa || !a.csa_only) ids.push_back(a.id);
    constexpr int kResolve = kNumArms;
    if (w.s.csa) ids.push_back(kResolve);
    std::vector<double> t[kNumArms + 1];
    for (int r = -2; r < reps; ++r) {
        for (size_t k = 0; k < ids.size(); ++k) {
            const int id = ids[(k + size_t(r + 2)) % ids.size()];   // another order in each repetition
            flush_l2<<<192, 512>>>(l2.p, l2.n);
            CHECK_CUDA(cudaDeviceSynchronize());
            CHECK_CUDA(cudaEventRecord(e0));
            if (id == kResolve) w.resolve(); else w.run(id, o);
            CHECK_CUDA(cudaEventRecord(e1));
            CHECK_CUDA(cudaEventSynchronize(e1));
            float ms;
            CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
            if (r >= 0) t[id].push_back(ms);
        }
    }
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    const double base = median(t[kP15k]), resolve = w.s.csa ? median(t[kResolve]) : 0.;
    std::printf("  %-13s M=%5d p0=%6d keep=%3d | %s %.3f ms", w.s.csa ? "window + CSA2" : "window only", w.s.m, w.s.p0,
                w.s.keep, kArms[kP15k].name, base);
    if (w.s.csa) std::printf(" | resolve %.3f", resolve);
    double best = -1e9;
    for (int id : ids) {
        if (id == kP15k || id == kResolve) continue;
        std::vector<double> d(t[kP15k].size());
        int wins = 0;
        for (size_t i = 0; i < d.size(); ++i) { d[i] = t[kP15k][i] - t[id][i]; wins += d[i] > 0; }
        const double saved = median(d);
        if (id > kP15kPhys) best = std::max(best, saved - (id == 6 ? 0. : resolve));
        std::printf("\n      %-25s %8.3f ms, saves %+.3f (%+.1f%%), faster in %d of %zu", kArms[id].name, median(t[id]), saved,
                    100. * saved / base, wins, d.size());
    }
    std::printf("\n      best CQSP-64 arm saves %+.3f ms with the resolve\n", best);
    return best;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    int reps = 15;
    double gate = 1.;
    bool timing = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) reps = std::max(3, std::atoi(argv[++i]));
        else if (a == "--gate" && i + 1 < argc) gate = std::atof(argv[++i]);
        else if (a == "--parity-only") timing = false;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    CHECK_CUDA(cudaSetDevice(0));
    std::printf("1. Parity with p15k<16> (FP8 values and UE8M0 scales of all 64 heads)\n");
    unsigned long long bad = 0;
    uint32_t seed = 11;
    for (const Shape& s : {Shape{16384, 0, false, 0, false}, Shape{16384, 114688, true, 80, false}, Shape{8192, 0, true, 80, false},
                           Shape{1025, 7167, true, 50, false}, Shape{257, 16384, false, 0, false}, Shape{2047, 0, true, 80, true},
                           Shape{1761, 49152, true, 0, true}, Shape{4094, 65536, true, 95, true}}) {
        World w(s, seed += 10);
        bad += parity(w);
    }
    for (int p0 : {0, 114688, 1040000}) bad += window_keys(16384, p0, reps);
    bad += window_keys(1025, 7167, reps);
    std::printf("PARITY: %llu bytes differ\n", bad);
    if (bad) return 1;
    if (!timing) return 0;

    std::printf("2. Time of one layer, median of %d repetitions, cold L2\n", reps);
    Buf<uint4> l2((96u << 20) / 16);
    l2.fill(1);
    double least = 1e9;
    for (const Shape& s : {Shape{16384, 0, false, 0, false}, Shape{16384, 0, true, 80, false}, Shape{16384, 49152, true, 80, false},
                           Shape{16384, 114688, true, 0, false}, Shape{16384, 114688, true, 50, false},
                           Shape{16384, 114688, true, 80, false}, Shape{16384, 114688, true, 95, false},
                           Shape{8192, 0, false, 0, false}, Shape{8192, 0, true, 80, false}, Shape{1025, 7167, true, 80, false},
                           Shape{1025, 130047, true, 80, false}}) {
        World w(s, seed += 10);
        const double saved = time_shape(w, l2, reps);
        if (s.m == 16384 && s.csa) least = std::min(least, saved);
    }
    std::printf("RESULT: bit-exact. 16384 rows with CSA2: least saving %.3f ms per layer (gate %.1f): %s\n", least, gate,
                least >= gate ? "GO" : "KILL");
    return least >= gate ? 0 : 3;
}
