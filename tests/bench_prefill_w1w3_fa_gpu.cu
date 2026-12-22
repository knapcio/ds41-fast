// tests/bench_prefill_w1w3_fa_gpu.cu - parity and timing of two prefill stages on one GB10.
//
//   1. Parity: DS41_PREFILL_W1W3_PIPE against the production P24D 4-way kernel. Every FP8 and
//      UE8M0 output byte, over even, skewed and degenerate routings, short second chunks,
//      odd splits, and one-bit, two-bit and raw weight-scale rows.
//   2. Timing: the joint 32K W1/W3 pass of all 20 encoder layers with captured expert counts
//      (tests/w1w3_routes_32k.txt), both kernels in turn, output bytes compared per layer.
//   3. Timing only: the production CQSP-64 FlashAttention of one 16K chunk (no candidate).
//
//   bench_prefill_w1w3_fa_gpu [--routes FILE] [--reps N] [--skip-parity] [--skip-fa]
//   bench_prefill_w1w3_fa_gpu --single [--routes FILE] [--reps N] [--skip-parity]
//
//   --single: DS41_PREFILL_W1W3_PIPE_SINGLE instead. The same kernel on one chunk of 12,288,
//   14,336, 15,463 and 16,384 rows (plus odd tails 12,289 and 16,383 in parity), split into halves
//   A and B as the runtime does, against the two-way P24D launch of 28_prefill_pingpong.cuh.
//   Parity over the same routings, then paired times over 20 layers with the captured counts scaled
//   to the chunk. GO needs 8 ms per chunk at 15,463 rows and no size that is slower; else KILL (exit code 3).
//
// The verdict uses the smallest saving over the texts, per 16K rows and 20 layers:
//   GO at 10 ms or more, GAIN BELOW TARGET from 3 ms, else KILL.
// Exit code: 0 = GO or GAIN BELOW TARGET, 1 = an output byte differs or CUDA failed, 3 = KILL on speed.
#include "w2_gpu_fixture.cuh"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"

#include <array>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>

namespace {
namespace w = ds41::prefill_w1w3_p24d;
namespace fa = ds41::prefill_cqsp64;

constexpr double kTargetMs = 10.0, kMinGainMs = 3.0;
constexpr double kPeakFp8Fp4 = 215.3; // TFLOPS at 48 SMs, measured from registers
constexpr double kPeakBf16 = 107.06;
constexpr int kMaxM = 32768, kStride = 5376, kKb = kH / 32;
constexpr size_t kWBytes = size_t(kI) * kH / 2;
constexpr int kCap = 4096 * 6;        // p16a_work_cap_ on TP4

using Tokens = std::vector<std::array<int, 6>>;

template<class T> T* up(const std::vector<T>& v) {
    T* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)));
    if (!v.empty()) CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

double median(std::vector<double> t) {
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

// ---------------------------------- routings ----------------------------------

// Six distinct experts per row, drawn by weight (Efraimidis-Spirakis).
Tokens sample_weights(int m, const std::vector<double>& p, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(1e-12, 1.0);
    std::vector<std::pair<double, int>> keys(kE);
    Tokens out(m);
    for (auto& row : out) {
        for (int e = 0; e < kE; ++e) keys[e] = {std::log(U(rng)) / p[e], e};
        std::partial_sort(keys.begin(), keys.begin() + 6, keys.end(), std::greater<>());
        for (int s = 0; s < 6; ++s) row[s] = keys[s].second;
    }
    return out;
}

Tokens zipf(int m, double a, uint32_t seed) {
    std::vector<double> p(kE);
    for (int e = 0; e < kE; ++e) p[e] = std::pow(1.0 + e, -a);
    std::mt19937 rng(seed);
    std::shuffle(p.begin(), p.end(), rng);
    return sample_weights(m, p, seed);
}

// All rows on six experts, except `spread` rows that move one pair to a cold expert.
Tokens hot_six(int m, int spread) {
    Tokens t(m, {3, 64, 65, 200, 382, 383});
    for (int i = 0; i < spread; ++i) t[(size_t(i) * 7919) % m][i % 6] = 66 + (i * 5) % 130;
    return t;
}

// Rows with exactly the given per-expert counts: largest expert first, each taking
// the rows with the most free places, at random among equals (Gale-Ryser).
Tokens realize_counts(int m, const std::vector<int>& cnt, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<std::vector<int>> bucket(7);
    bucket[6].resize(m);
    std::iota(bucket[6].begin(), bucket[6].end(), 0);
    Tokens out(m);
    std::vector<int> order(kE);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
    for (int e : order) {
        int need = cnt[e];
        std::vector<std::pair<int, int>> moved;
        for (int k = 6; k >= 1 && need > 0; --k) {
            auto& b = bucket[k];
            const int take = std::min<int>(need, int(b.size()));
            for (int i = 0; i < take; ++i) {
                std::swap(b[i], b[i + int(rng() % (b.size() - i))]);
                out[b[i]][6 - k] = e;
                moved.push_back({b[i], k - 1});
            }
            b.erase(b.begin(), b.begin() + take);
            need -= take;
        }
        CHECK_TRUE(need == 0, "expert counts cannot be realized");
        for (auto& [t, k] : moved) bucket[k].push_back(t);
    }
    CHECK_TRUE(int(bucket[0].size()) == m, "a row has fewer than six experts");
    return out;
}

// The CSR of the joint scan: ascending expert, then row.
struct Csr {
    int m, active = 0;
    int32_t *offs, *act, *rows, *n;
    explicit Csr(const Tokens& tok) : m(int(tok.size())) {
        std::vector<std::vector<int32_t>> per(kE);
        for (int t = 0; t < m; ++t) for (int e : tok[t]) per[e].push_back(t);
        std::vector<int32_t> o, a, r;
        for (int e = 0; e < kE; ++e) {
            if (per[e].empty()) continue;
            a.push_back(e);
            o.push_back(int32_t(r.size()));
            r.insert(r.end(), per[e].begin(), per[e].end());
        }
        o.push_back(int32_t(r.size()));
        active = int(a.size());
        offs = up(o); act = up(a); rows = up(r); n = up(std::vector<int32_t>{active});
    }
    Csr(const Csr&) = delete;
    ~Csr() { cudaFree(offs); cudaFree(act); cudaFree(rows); cudaFree(n); }
};

// ------------------------------------ W1/W3 -----------------------------------

// One W1 or W3 stack with row-coded scales as bind_experts_with_prefix() builds them.
// Weights are random MXFP4. Scale rows follow the pack's mix: 18 % two-bit, rest one-bit.
struct Stack {
    uint8_t *wt = nullptr, *sc = nullptr;
    uint32_t* flat = nullptr;
    const uint8_t **wp = nullptr, **sp = nullptr;
    const uint32_t** op = nullptr;
    CUtensorMap* tm = nullptr;
    const void* tm64 = nullptr;
    std::vector<void*> owned;

    Stack() {
        CHECK_CUDA(cudaMalloc(&wt, kE * kWBytes));
        std::vector<const uint8_t*> h(kE);
        std::vector<CUtensorMap> maps(kE);
        for (int e = 0; e < kE; ++e) {
            h[e] = wt + e * kWBytes;
            CHECK_TRUE(ds41::prefill_moe_tma::encode_tma_2d_u8_raw(maps[e], h[e], kH / 2, kI, kH / 2, 64u, 96u,
                           CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B), "P24D map");
        }
        tm = up(maps);
        const void* second = nullptr; // the W3 half, the same weights here
        CHECK_CUDA(ds41::prefill_moe_tma::build_w1w3_pipe_maps(h, h, kH, kI, owned, tm64, second));
        CHECK_TRUE(tm64 != nullptr, "pipe maps");
        wp = up(h);
    }
    void synth(unsigned seed, double two_bit, double raw) {
        pattern<<<768, 256>>>(wt, kE * kWBytes, seed, 255);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<double> U(0, 1);
        std::vector<uint8_t> blob;
        std::vector<uint32_t> off;
        std::vector<size_t> base;
        for (int e = 0; e < kE; ++e) {
            base.push_back(blob.size());
            for (int r = 0; r < kI; ++r) {
                off.push_back(uint32_t(blob.size() - base[e]));
                const double u = U(rng);
                const int mode = u < raw ? ds41::pack::kScaleRowRaw
                               : u < raw + two_bit ? ds41::pack::kScaleRow2Bit : ds41::pack::kScaleRow1Bit;
                blob.push_back(uint8_t(mode));
                if (mode) blob.push_back(uint8_t(115 + rng() % 6));
                const int n = mode == 1 ? kKb / 8 : mode == 2 ? kKb / 4 : kKb;
                for (int i = 0; i < n; ++i) blob.push_back(mode ? uint8_t(rng()) : uint8_t(112 + rng() % 12));
            }
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        if (sc) { cudaFree(sc); cudaFree(flat); cudaFree(sp); cudaFree(op); }
        sc = up(blob); flat = up(off);
        std::vector<const uint8_t*> s(kE);
        std::vector<const uint32_t*> o(kE);
        for (int e = 0; e < kE; ++e) { s[e] = sc + base[e]; o[e] = flat + size_t(e) * kI; }
        sp = up(s); op = up(o);
    }
};

// Packed all-gather rows: finite E4M3 with both signs, scales over eight exponents.
__global__ void fill_x(uint8_t* p, int rows, unsigned seed) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < size_t(rows) * kStride;
         i += size_t(gridDim.x) * blockDim.x) {
        unsigned x = (unsigned(i) + seed) * 2654435761u;
        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
        p[i] = int(i % kStride) < kH ? uint8_t(x & 0xbfu) : uint8_t(118u + (x >> 8) % 8u);
    }
}

struct World {
    Stack w1, w3;
    uint8_t *x[4]{}, *out = nullptr, *sc = nullptr;
    float* rw = nullptr;
    w::P24dWorkItem* items = nullptr;
    int32_t* jobs = nullptr;
    ds41::paired_32k::AgSplit4 ag4;
    int single = 0;   // rows of half A of a single chunk, 0 = paired 32K

    World() {
        const size_t pairs = size_t(kMaxM) * 6;
        for (int i = 0; i < 4; ++i) {
            CHECK_CUDA(cudaMalloc(&x[i], size_t(kMaxM / 2) * kStride));
            fill_x<<<768, 256>>>(x[i], kMaxM / 2, 11u + 977u * i);
        }
        CHECK_CUDA(cudaMalloc(&out, pairs * kI));
        CHECK_CUDA(cudaMalloc(&sc, pairs * (kI / 32)));
        std::vector<float> r(pairs);
        std::mt19937 rng(5);
        for (auto& v : r) v = float(1 + rng() % 4096) / 4096.f;
        rw = up(r);
        CHECK_CUDA(cudaMalloc(&items, kCap * sizeof(*items)));
        CHECK_CUDA(cudaMalloc(&jobs, sizeof(int32_t)));
    }
    void split(int ma1, int m1, int ma2) { ag4 = {{x[0], x[1], x[2], x[3]}, {ma1, m1, m1 + ma2}, kStride}; single = 0; }
    void split_single(int ma, int m) { ag4 = w::single_chunk_split(x[0], x[1], ma, m, kStride); single = ma; }
    size_t pairs() const { return size_t(single ? kMaxM / 2 : kMaxM) * 6; }   // compared, valid or not
    void queue(const Csr& c) {
        w::rt_p24d_build_work_96_kernel<<<1, kE>>>(c.offs, c.n, 3, kCap, false, items, jobs,
            false, -1, nullptr, nullptr, nullptr, 1, true);
        CHECK_CUDA(cudaGetLastError());
    }
    void launch(const Csr& c, bool pipe) {
        if (pipe) {
            CHECK_TRUE(single ? w::use_w1w3_pipe_single(true, c.m, true, true, false, true, true, kCap, 48)
                              : w::use_w1w3_pipe(c.m, true, false, true, true, kCap, 48), "pipe gate");
            CHECK_CUDA(w::launch_prefill_moe_w1w3_pipe(ag4, c.rows, rw, c.offs, c.act, items, jobs, kCap,
                w1.wp, w3.wp, w1.sp, w1.op, w3.sp, w3.op, w1.tm64, w3.tm64, out, sc, 48, nullptr));
            return;
        }
        // The pack interleaves the experts' tensors, so production has no stacked maps either.
        const uint8_t none[128]{};
        if (single) {
            w::launch_prefill_moe_w1w3_p24d(x[0], x[0] + kH, c.rows, rw, c.offs, c.act, c.n, items, jobs, kCap, c.m,
                w1.tm, w1.sp, w1.op, w3.tm, w3.sp, w3.op, none, none, false, out, sc, kH, kI, nullptr,
                x[1], single, kStride, -2, true, false, -1, false, true);
            CHECK_CUDA(cudaGetLastError());
            return;
        }
        CHECK_CUDA(w::launch_prefill_moe_w1w3_p24d_4way(ag4, c.rows, rw, c.offs, c.act, c.n, items, jobs, kCap, c.m,
            w1.tm, w1.sp, w1.op, w3.tm, w3.sp, w3.op, none, none, false, out, sc, kH, kI, nullptr,
            -2, true, false, false, true));
    }
    using Bytes = std::vector<uint8_t>;
    // The whole buffers: bytes past the last pair must stay untouched too.
    Bytes run(const Csr& c, bool pipe, int fill) {
        const size_t n1 = pairs() * kI, n2 = n1 / 32;
        CHECK_CUDA(cudaMemset(out, fill, n1));
        CHECK_CUDA(cudaMemset(sc, fill, n2));
        queue(c);
        launch(c, pipe);
        return read();
    }
    Bytes read() const {
        const size_t n1 = pairs() * kI, n2 = n1 / 32;
        Bytes b(n1 + n2);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(b.data(), out, n1, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(b.data() + n1, sc, n2, cudaMemcpyDeviceToHost));
        return b;
    }
};

void require_equal(const World::Bytes& a, const World::Bytes& b, const char* what, int m) {
    if (a == b) return;
    const size_t n1 = a.size() / (kI + kI / 32) * kI;
    size_t i = 0, bad = 0;
    while (a[i] == b[i]) ++i;
    for (size_t j = i; j < a.size(); ++j) bad += a[j] != b[j];
    std::printf("MISMATCH %s M=%d: %zu bytes, first in %s at pair %zu\nRESULT: KILL (not bit-exact)\n", what, m, bad,
                i < n1 ? "FP8" : "UE8M0", i < n1 ? i / kI : (i - n1) / (kI / 32));
    std::exit(1);
}

// One routing: the reference once, the pipe three times.
void parity_case(World& W, const char* name, const Tokens& tok) {
    const Csr c(tok);
    const auto ref = W.run(c, false, 0x55);
    for (int rep = 0; rep < 2; ++rep) require_equal(ref, W.run(c, true, 0x55), name, c.m);
    // Another fill value shows that every valid byte is written.
    auto got = W.run(c, true, 0xaa);
    const size_t pairs = size_t(c.m) * 6, n1 = W.pairs() * kI;
    std::fill(got.begin() + pairs * kI, got.begin() + n1, uint8_t(0x55));
    std::fill(got.begin() + n1 + pairs * (kI / 32), got.end(), uint8_t(0x55));
    require_equal(ref, got, name, c.m);
}

int parity_routes(World& W, int m, unsigned& seed) {
    const std::pair<const char*, Tokens> routes[] = {
        {"uniform", sample_weights(m, std::vector<double>(kE, 1.0), ++seed)}, {"zipf 0.85", zipf(m, 0.85, ++seed)},
        {"zipf 1.6", zipf(m, 1.6, ++seed)}, {"six experts", hot_six(m, 0)}, {"six + single rows", hot_six(m, 130)}};
    for (const auto& [name, tok] : routes) parity_case(W, name, tok);
    return int(std::size(routes));
}

int parity(World& W) {
    struct Shape { int ma1, m2, ma2; };
    const Shape shapes[] = {{9344, 16384, 9344}, {9344, 16383, 9340}, {8, 12001, 6848}, {16380, 8193, 4}};
    int cases = 0;
    unsigned seed = 100;
    for (double raw : {0.0, 0.01}) {
        W.w1.synth(1, raw > 0 ? 0.5 : 0.18, raw);
        W.w3.synth(2, raw > 0 ? 0.5 : 0.18, raw);
        for (const auto& s : shapes) {
            const int m = 16384 + s.m2;
            W.split(s.ma1, 16384, s.ma2);
            cases += parity_routes(W, m, seed);
        }
    }
    return cases;
}

struct Route { std::string text; int layer; std::vector<int> cnt; };

std::vector<Route> load_routes(const std::string& path) {
    std::ifstream f(path);
    CHECK_TRUE(f.good(), "cannot open the routes file (run from the repository root or pass --routes)");
    std::vector<Route> out;
    for (std::string line; std::getline(f, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        Route r{"", 0, std::vector<int>(kE)};
        is >> r.text >> r.layer;
        for (int& c : r.cnt) is >> c;
        CHECK_TRUE(!is.fail() && std::accumulate(r.cnt.begin(), r.cnt.end(), 0) == kMaxM * 6, "routes line");
        out.push_back(std::move(r));
    }
    return out;
}

double event_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    CHECK_CUDA(cudaEventSynchronize(b));
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

// Returns the smallest saving over the texts, in ms per 16K rows for all 20 layers.
double time_w1w3(World& W, const std::string& path, int reps) {
    W.w1.synth(1, 0.18, 0.0);
    W.w3.synth(2, 0.18, 0.0);
    W.split(9344, 16384, 9344);
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    struct Sum { double ms[2] = {0, 0}, padded = 0; int layers = 0; };
    std::map<std::string, Sum> sums;
    for (const auto& r : load_routes(path)) {
        const Csr c(realize_counts(kMaxM, r.cnt, 77u + r.layer));
        Sum& s = sums[r.text];
        std::vector<double> t[2];
        World::Bytes ref;
        for (int i = 0; i <= reps; ++i)
            for (int pipe = 0; pipe < 2; ++pipe) {
                if (!i) {   // warm-up round: also the byte check
                    auto got = W.run(c, pipe, 0x55);
                    if (pipe) require_equal(ref, got, r.text.c_str(), c.m); else ref = std::move(got);
                    continue;
                }
                W.queue(c);
                CHECK_CUDA(cudaEventRecord(a));
                W.launch(c, pipe);
                CHECK_CUDA(cudaEventRecord(b));
                t[pipe].push_back(event_ms(a, b));
            }
        double rows16 = 0;
        for (int n : r.cnt) rows16 += (n + 15) / 16 * 16;
        s.padded += rows16;
        ++s.layers;
        for (int k = 0; k < 2; ++k) s.ms[k] += median(t[k]) / 2;
        std::printf("  %-6s L%-2d experts %3d | P24D %7.3f  pipe %7.3f  ms per 32K | bytes equal\n",
                    r.text.c_str(), r.layer, c.active, median(t[0]), median(t[1]));
    }
    double worst = 1e9;
    for (const auto& [text, s] : sums) {
        CHECK_TRUE(s.layers == 20, "the routes file needs layers 0-19 of every text");
        const double floor = s.padded / 2 * 2 * kH * kI * 2 / (kPeakFp8Fp4 * 1e9);
        std::printf("W1/W3 %-6s 20 layers, ms per 16K rows: P24D %.1f, pipe %.1f, saved %.1f | compute floor %.1f (%.0f %% / %.0f %% of peak)\n",
                    text.c_str(), s.ms[0], s.ms[1], s.ms[0] - s.ms[1], floor, 100 * floor / s.ms[0], 100 * floor / s.ms[1]);
        worst = std::min(worst, s.ms[0] - s.ms[1]);
    }
    return worst;
}

// --------------------------------- single chunks -------------------------------

constexpr int kSingleParityRows[] = {12288, 12289, 14336, 15463, 16383, 16384};
constexpr int kSingleRows[] = {12288, 14336, 15463, 16384};   // silicon-verified crossover: P24D wins/flat <= 11417
constexpr int kSingleGateRows = 15463;
constexpr double kSingleTargetMs = 8.0;

// Rows of half A: Mode 1 splits up to 8,192 rows, Mode 4 above.
int single_ma(int m) {
    namespace pp = ds41::pingpong;
    const auto s = m < pp::kHybrid16kMinTokens ? pp::compute_microbatch_split(m) : pp::compute_h16_asymmetric_split(m);
    CHECK_TRUE(s.valid, "chunk split");
    return s.a_tokens;
}

int parity_single(World& W) {
    int cases = 0;
    unsigned seed = 500;
    for (double raw : {0.0, 0.01}) {
        W.w1.synth(1, raw > 0 ? 0.5 : 0.18, raw);
        W.w3.synth(2, raw > 0 ? 0.5 : 0.18, raw);
        for (int m : kSingleParityRows) {
            // The second weight set also gets a very uneven split.
            W.split_single(raw > 0 ? 128 : single_ma(m), m);
            cases += parity_routes(W, m, seed);
        }
    }
    return cases;
}

// The 32K counts of a layer scaled to m rows (largest remainder): they sum to 6 m, none exceeds m.
std::vector<int> scale_counts(const std::vector<int>& cnt, int m) {
    std::vector<int> out(kE), order(kE);
    std::vector<int64_t> rem(kE);
    int left = m * 6;
    for (int e = 0; e < kE; ++e) {
        const int64_t v = int64_t(cnt[e]) * m;
        out[e] = int(v / kMaxM);
        rem[e] = v % kMaxM;
        left -= out[e];
    }
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rem[a] > rem[b]; });
    for (int i = 0; i < left; ++i) ++out[order[i]];
    return out;
}

// True = GO. Each repetition times both kernels back to back, in alternating order.
bool time_single(World& W, const std::string& path, int reps) {
    W.w1.synth(1, 0.18, 0.0);
    W.w3.synth(2, 0.18, 0.0);
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    const auto routes = load_routes(path);
    CHECK_TRUE(!routes.empty(), "routes file must not be empty");
    double gate = 1e9, worst = 1e9;
    for (int m : kSingleRows) {
        const int ma = single_ma(m);
        W.split_single(ma, m);
        struct Sum { double ms[2] = {0, 0}, saved = 0; int layers = 0, slower = 0; };
        std::map<std::string, Sum> sums;
        for (const auto& r : routes) {
            const Csr c(realize_counts(m, scale_counts(r.cnt, m), 77u + r.layer));
            const auto ref = W.run(c, false, 0x55);
            require_equal(ref, W.run(c, true, 0x55), r.text.c_str(), m);
            std::vector<double> t[2], delta;
            for (int i = 0; i < reps; ++i) {
                double ms[2];
                for (int k = 0; k < 2; ++k) {
                    const int pipe = (i + k) & 1;
                    W.queue(c);
                    CHECK_CUDA(cudaEventRecord(a));
                    W.launch(c, pipe);
                    CHECK_CUDA(cudaEventRecord(b));
                    ms[pipe] = event_ms(a, b);
                    t[pipe].push_back(ms[pipe]);
                }
                delta.push_back(ms[0] - ms[1]);
            }
            Sum& s = sums[r.text];
            for (int k = 0; k < 2; ++k) s.ms[k] += median(t[k]);
            const double d = median(delta);
            s.saved += d;
            s.slower += d <= 0;
            ++s.layers;
        }
        for (const auto& [text, s] : sums) {
            CHECK_TRUE(s.layers == 20, "the routes file needs layers 0-19 of every text");
            std::printf("SINGLE M=%-5d (A %d, B %d) %-6s 20 layers, ms per chunk: P24D %.2f, pipe %.2f, "
                        "paired saving %.2f (%.1f %%), slower in %d layers | bytes equal\n",
                        m, ma, m - ma, text.c_str(), s.ms[0], s.ms[1], s.saved, 100 * s.saved / s.ms[0], s.slower);
            worst = std::min(worst, s.saved);
            if (m == kSingleGateRows) gate = std::min(gate, s.saved);
        }
    }
    const bool go = gate >= kSingleTargetMs && worst > 0;
    std::printf("RESULT: %s DS41_PREFILL_W1W3_PIPE_SINGLE, bit-exact, smallest saving %.2f ms per chunk at %d rows "
                "(target %.0f), %.2f ms over all sizes\n",
                go ? "GO" : "KILL", gate, kSingleGateRows, kSingleTargetMs, worst);
    return go;
}

// -------------------------------- FlashAttention -------------------------------

// The stage as 28b_prefill_paired_32k.cuh runs it on rank 1: half A and half B of one
// 16K chunk, 64 heads on a quarter of the rows, 128 window keys and 512 compressed keys.
void time_flash() {
    constexpr int kPages = 256, kPoolRows = kPages * 64, kChunkPos = 16384;
    const int half[2] = {9344, 7040};
    CHECK_CUDA(fa::init_cqsp64_kernel_attributes());
    std::mt19937 rng(9);
    const int m_max = half[0] / 4;
    std::vector<uint16_t> q(size_t(m_max) * 64 * 512), ring(128 * 512);
    for (auto& v : q) v = uint16_t(0x3c00u | (rng() & 0x80ffu));
    for (auto& v : ring) v = uint16_t(0x3c00u | (rng() & 0x80ffu));
    std::vector<uint8_t> kv(size_t(half[0]) * 528), pool(size_t(kPoolRows) * 288);
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = i % 528 < 512 ? uint8_t(rng() & 0xbfu) : uint8_t(118 + rng() % 8);
    for (size_t i = 0; i < pool.size(); ++i) pool[i] = i % 288 < 256 ? uint8_t(rng()) : uint8_t(0x30 + rng() % 16);
    std::vector<int32_t> topk(size_t(m_max) * 512), topk_n(m_max, 512), slot(m_max, 0), pt(4 * kPages, 0);
    std::iota(pt.begin(), pt.begin() + kPages, 0);
    for (int m = 0; m < m_max; ++m) {   // 512 distinct rows in ascending order
        for (int k = 0; k < 512; ++k) topk[size_t(m) * 512 + k] = k * (kPoolRows / 512) + int(rng() % (kPoolRows / 512));
    }
    std::vector<float> sink(64, 0.0f), freqs(32);
    for (int i = 0; i < 32; ++i) freqs[i] = std::pow(160000.0f, -2.0f * i / 64.0f);
    auto* d_q = reinterpret_cast<__nv_bfloat16*>(up(q));
    auto* d_ring = reinterpret_cast<__nv_bfloat16*>(up(ring));
    uint8_t *d_kv = up(kv), *d_pool = up(pool), *d_o = nullptr, *d_osc = nullptr;
    int32_t *d_tk = up(topk), *d_tn = up(topk_n), *d_sl = up(slot), *d_pt = up(pt);
    float *d_sink = up(sink), *d_freqs = up(freqs);
    __nv_bfloat16* d_bf = nullptr;
    CHECK_CUDA(cudaMalloc(&d_bf, size_t(half[0]) * 512 * 2));
    CHECK_CUDA(cudaMalloc(&d_o, size_t(m_max) * 64 * 512));
    CHECK_CUDA(cudaMalloc(&d_osc, size_t(m_max) * 64 * 16));
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    double ms[2] = {0, 0};   // window only (layers 0-1), window + compressed (layers 2-19)
    for (int h = 0; h < 2; ++h) {
        const int m = half[h], sp = m / 4, first = sp, p0 = kChunkPos + h * half[0];
        std::vector<int32_t> pos(sp);
        std::iota(pos.begin(), pos.end(), p0 + first);
        int32_t* d_pos = up(pos);
        for (int csa = 0; csa < 2; ++csa) {
            std::vector<double> t;
            for (int i = 0; i < 12; ++i) {
                CHECK_CUDA(cudaEventRecord(a));
                fa::prepare_swa_bf16(d_kv, d_bf, first, sp, nullptr);
                CHECK_CUDA(fa::launch_prefill_csa2_flash_attn_cqsp64(
                    d_q, d_kv, nullptr, d_ring, nullptr, d_pool, d_pt, d_tk, d_tn, d_sl, d_pos,
                    d_sink, ds41::pack::DTYPE_F32, d_freqs, nullptr, d_o, d_osc, 1.0f / std::sqrt(512.0f),
                    sp, 0, 1, csa ? 0 : -1, csa ? 2 : 0, kPages, nullptr, 0, p0, csa ? d_tk : nullptr, -999, d_bf));
                CHECK_CUDA(cudaEventRecord(b));
                const double e = event_ms(a, b);
                if (i >= 2) t.push_back(e);
            }
            ms[csa] += median(t);
        }
        cudaFree(d_pos);
    }
    const double flop = 4.0 * 4096 * 64 * 512;   // per key: Q K^T and P V
    const double total = 2 * ms[0] + 18 * ms[1];
    const double floor = flop * (2 * 128 + 18 * 640) / (kPeakBf16 * 1e9);
    std::printf("FlashAttention 20 layers, ms per 16K rows: %.1f (window layer %.3f, window + CSA2 layer %.3f) | "
                "compute floor %.1f (%.0f %% of peak)\n", total, ms[0], ms[1], floor, 100 * floor / total);
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string routes = "tests/w1w3_routes_32k.txt";
    int reps = 5;
    bool run_parity = true, run_fa = true, single = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--routes" && i + 1 < argc) routes = argv[++i];
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--skip-parity") run_parity = false;
        else if (a == "--skip-fa") run_fa = false;
        else if (a == "--single") single = true;
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    CHECK_CUDA(cudaSetDevice(0));
    int sms = 0;
    CHECK_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CHECK_TRUE(sms == 48, "this benchmark is for GB10 (48 SMs)");
    w::init_prefill_w1w3_p24d_kernel_attributes();
    CHECK_CUDA(w::init_prefill_w1w3_pipe_kernel_attributes());
    if (single) {
        World W;
        if (run_parity) std::printf("PARITY: %d single-chunk cases, every output byte equal\n", parity_single(W));
        return time_single(W, routes, reps) ? 0 : 3;
    }
    double saved = 0;
    {
        World W;
        if (run_parity) std::printf("PARITY: %d cases, every output byte equal\n", parity(W));
        saved = time_w1w3(W, routes, reps);
    }
    if (run_fa) time_flash();
    std::printf("RESULT: %s DS41_PREFILL_W1W3_PIPE, bit-exact, smallest saving %.1f ms per 16K rows (target %.0f)\n",
                saved >= kTargetMs ? "GO" : saved >= kMinGainMs ? "GAIN BELOW TARGET" : "KILL", saved, kTargetMs);
    return saved >= kMinGainMs ? 0 : 3;
}
