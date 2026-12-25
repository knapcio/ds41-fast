#pragma once
// W1/W3 prefill fixture: routings, CSR, row-coded weight stacks, packed all-gather rows, and one World
// that runs the production kernels on them. Width from w2_gpu_fixture.cuh (DS41_FIXTURE_INTER).
#include "w2_gpu_fixture.cuh"
#include "ds41_prefill_w1w3_pipe.cuh"

#include <array>
#include <fstream>
#include <functional>
#include <numeric>
#include <sstream>
#include <string>

namespace {
namespace w = ds41::prefill_w1w3_p24d;

constexpr int kMaxM = 32768, kStride = 5376, kKb = kH / 32;
constexpr size_t kWBytes = size_t(kI) * kH / 2;
constexpr int kNTiles = w::compute_n_tiles_192(kI);
constexpr int kCap = 4096 * std::max(6, kI / 96);   // p16a_work_cap_

using Tokens = std::vector<std::array<int, 6>>;

template<class T> T* up(const std::vector<T>& v) {
    T* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(1, v.size()) * sizeof(T)));
    if (!v.empty()) CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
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

// The CSR of the joint scan: ascending expert, then row. slot = rank of the expert among the six of its row.
struct Csr {
    int m, active = 0;
    int32_t *offs, *act, *rows, *n;
    uint8_t* slot;
    std::vector<int32_t> h_offs, h_rows;
    explicit Csr(const Tokens& tok) : m(int(tok.size())) {
        std::vector<std::vector<int32_t>> per(kE);
        for (int t = 0; t < m; ++t) for (int e : tok[t]) per[e].push_back(t);
        std::vector<int32_t> a;
        auto &o = h_offs, &r = h_rows;
        std::vector<uint8_t> sl;
        for (int e = 0; e < kE; ++e) {
            if (per[e].empty()) continue;
            a.push_back(e);
            o.push_back(int32_t(r.size()));
            r.insert(r.end(), per[e].begin(), per[e].end());
            for (int t : per[e]) sl.push_back(uint8_t(std::count_if(tok[t].begin(), tok[t].end(), [&](int x) { return x < e; })));
        }
        o.push_back(int32_t(r.size()));
        active = int(a.size());
        offs = up(o); act = up(a); rows = up(r); n = up(std::vector<int32_t>{active}); slot = up(sl);
    }
    Csr(const Csr&) = delete;
    ~Csr() { cudaFree(offs); cudaFree(act); cudaFree(rows); cudaFree(n); cudaFree(slot); }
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
        w::rt_p24d_build_work_96_kernel<kI><<<1, kE>>>(c.offs, c.n, kNTiles, kCap, false, items, jobs,
            false, -1, nullptr, nullptr, nullptr, 1, true);
        CHECK_CUDA(cudaGetLastError());
    }
    bool pipe_gate(const Csr& c) const {
        return single ? w::use_w1w3_pipe_single(true, c.m, true, true, false, true, true, kCap, 48, kI)
                      : w::use_w1w3_pipe(c.m, true, false, true, true, kCap, 48, kI);
    }
    void launch_pipe(const Csr& c) {
        CHECK_CUDA(w::launch_prefill_moe_w1w3_pipe(ag4, c.rows, rw, c.offs, c.act, items, jobs, kCap,
            w1.wp, w3.wp, w1.sp, w1.op, w3.sp, w3.op, w1.tm64, w3.tm64, out, sc, kI, 48, nullptr));
    }
    void launch(const Csr& c, bool pipe) {
        if (pipe) {
            CHECK_TRUE(pipe_gate(c), "pipe gate");
            launch_pipe(c);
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
    void clear(int fill) {
        CHECK_CUDA(cudaMemset(out, fill, pairs() * kI));
        CHECK_CUDA(cudaMemset(sc, fill, pairs() * (kI / 32)));
    }
    // The whole buffers: bytes past the last pair must stay untouched too.
    Bytes run(const Csr& c, bool pipe, int fill) {
        clear(fill);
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

// ---------------------------- timing on captured routings ----------------------------

double median(std::vector<double> t) {
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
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

} // namespace
