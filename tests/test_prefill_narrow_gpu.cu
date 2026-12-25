// make test-prefill-narrow-gpu on GB10. The narrow tiles for chunks of up to 128 rows (wq_a + wkv,
// wo_a, shared W1 + W3) against the 128-row reference kernels, byte for byte: every row count from 1 to
// 128, production shapes, whole output buffers with the rows behind the chunk. The reference is also
// compared with itself at 128 rows, so a row must not depend on the size of its chunk. A run with the K
// blocks in reverse order must differ, which shows that the data can tell one order from another.
// Then the time per launch with a cold L2, reference and narrow.
// Last, W1 + W3 of the shared expert for a long chunk in parts (DS41_PREFILL_SHARED_BEHIND_AG) against the
// whole chunk, for both ranks of two.
#include "ds41_prefill_attn_opt.cuh"
#include "ds41_tp2_prefill_wave_lm.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace pa = ds41::prefill_attn_opt;

#define CHECK_CUDA(call) do {                                                                       \
    const cudaError_t e_ = (call);                                                                  \
    if (e_ != cudaSuccess) {                                                                        \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
        std::exit(1);                                                                               \
    }                                                                                               \
} while (0)

static_assert(pa::use_narrow_tiles(1, 14) && pa::use_narrow_tiles(128, 16));
static_assert(!pa::use_narrow_tiles(129, 14) && !pa::use_narrow_tiles(128, 64)); // eight wo_a groups fill the SMs

namespace {

constexpr int kRows = 128, kGuard = 8;           // guard rows behind the largest chunk
constexpr int kH = ds41::kHiddenSize;            // 5120
constexpr int kQa = ds41::kQLoraRank, kKv = ds41::kHeadDim; // 1280 + 512
constexpr int kO = ds41::kOLoraRank, kGrpK = 4096, kGroups = 2, kAllGroups = 8;
constexpr int kShared = 576;

struct Dev {
    uint8_t* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t bytes) : n(bytes) { CHECK_CUDA(cudaMalloc(&p, n)); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void fill(int v) { CHECK_CUDA(cudaMemset(p, v, n)); }
    std::vector<uint8_t> host() const {
        std::vector<uint8_t> h(n);
        CHECK_CUDA(cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost));
        return h;
    }
};

// rows x k E4M3 values with one UE8M0 scale per 32 columns and per `scale_rows` rows.
struct Mat {
    int rows, k, scale_rows;
    std::vector<uint8_t> v, s;
    Dev dv, ds;
    Mat(int rows_, int k_, int scale_rows_)
        : rows(rows_), k(k_), scale_rows(scale_rows_), v(size_t(rows) * k), s(size_t(rows / scale_rows) * (k / 32)),
          dv(v.size()), ds(s.size()) {}
    void randomize(std::mt19937& rng) {
        for (auto& b : v) {
            b = static_cast<uint8_t>(rng() >> 11);
            if ((b & 0x7Fu) == 0x7Fu) b ^= 1u; // no NaN
        }
        for (auto& b : s) b = static_cast<uint8_t>(119u + (rng() >> 11) % 6u);
        upload();
    }
    void upload() {
        CHECK_CUDA(cudaMemcpy(dv.p, v.data(), v.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ds.p, s.data(), s.size(), cudaMemcpyHostToDevice));
    }
    // Reverses the 64-column K steps of every `span` columns, values and scales alike.
    void reverse_k(int span) {
        auto rev = [](std::vector<uint8_t>& x, int row, int sp, int step) {
            for (size_t r = 0; r + row <= x.size(); r += row)
                for (int c = 0; c < row; c += sp)
                    for (int i = 0, j = sp - step; i < j; i += step, j -= step)
                        std::swap_ranges(x.begin() + r + c + i, x.begin() + r + c + i + step, x.begin() + r + c + j);
        };
        rev(v, k, span, 64);
        rev(s, k / 32, span / 32, 2);
        upload();
    }
};

struct Case {
    std::string name;
    int k_span;                                     // K of one accumulator chain
    std::vector<Mat*> in;
    std::vector<size_t> out_row_bytes;              // one output buffer per entry
    std::function<cudaError_t(int, bool, std::vector<Dev*>&)> launch; // rows, narrow, outputs
};

int g_failed = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    if (++g_failed <= 20) std::printf("FAIL %s\n", what.c_str());
}

std::vector<std::vector<uint8_t>> run(const Case& c, int M, bool narrow, std::vector<Dev*>& out) {
    for (Dev* d : out) d->fill(0xAB);
    CHECK_CUDA(c.launch(M, narrow, out));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<std::vector<uint8_t>> h;
    for (Dev* d : out) h.push_back(d->host());
    return h;
}

size_t differing(const std::vector<std::vector<uint8_t>>& a, const std::vector<std::vector<uint8_t>>& b) {
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        for (size_t j = 0; j < a[i].size(); ++j) n += a[i][j] != b[i][j];
    return n;
}

void parity(Case& c, std::vector<Dev*>& out, int seeds) {
    std::mt19937 rng(20261222u);
    size_t control = 0;
    for (int seed = 0; seed < seeds; ++seed) {
        for (Mat* m : c.in) m->randomize(rng);
        const auto full = run(c, kRows, false, out);
        for (int M = 1; M <= kRows; ++M) {
            const std::string at = c.name + " M=" + std::to_string(M) + " seed=" + std::to_string(seed);
            const auto ref = run(c, M, false, out);
            const auto got = run(c, M, true, out);
            for (size_t i = 0; i < ref.size(); ++i) {
                const size_t used = size_t(M) * c.out_row_bytes[i];
                check(ref[i] == got[i], at + ": narrow differs from the reference, output " + std::to_string(i));
                check(std::memcmp(ref[i].data(), full[i].data(), used) == 0, at + ": reference depends on the chunk size");
                check(std::all_of(got[i].begin() + used, got[i].end(), [](uint8_t b) { return b == 0xAB; }),
                      at + ": wrote behind the chunk");
            }
        }
        for (Mat* m : c.in) m->reverse_k(c.k_span);
        control += differing(full, run(c, kRows, false, out));
    }
    check(control > 0, c.name + ": the data cannot tell a reversed K order");
    std::printf("%-10s M=1..%d, %d seeds: compared; reversed K order changes %zu bytes\n",
                c.name.c_str(), kRows, seeds, control);
}

double median_ms(const Case& c, int M, bool narrow, std::vector<Dev*>& out, Dev& flush, int reps) {
    cudaEvent_t a, b;
    CHECK_CUDA(cudaEventCreate(&a));
    CHECK_CUDA(cudaEventCreate(&b));
    std::vector<float> ms;
    for (int i = 0; i < reps; ++i) {
        flush.fill(i);
        CHECK_CUDA(cudaEventRecord(a));
        CHECK_CUDA(c.launch(M, narrow, out));
        CHECK_CUDA(cudaEventRecord(b));
        CHECK_CUDA(cudaEventSynchronize(b));
        float t = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    CHECK_CUDA(cudaEventDestroy(a));
    CHECK_CUDA(cudaEventDestroy(b));
    std::nth_element(ms.begin(), ms.begin() + reps / 2, ms.end());
    return ms[reps / 2];
}

// A long chunk in the parts that rank `rank` of two launches, first its own rows.
void split_parity(int M, int rank, const Mat& x, const Mat& w1, const Mat& w3, int N) {
    namespace wl = ds41::tp2_wave_lm;
    const int stride = (M + 1) / 2, first = rank * stride, own = std::min(stride, M - first);
    const std::string at = "shared M=" + std::to_string(M) + " rank " + std::to_string(rank);
    check(wl::shared_split_ok(M, first, own), at + ": not split");
    Dev out[2] = {Dev(size_t(M + kGuard) * N), Dev(size_t(M + kGuard) * N)};
    Dev sc[2] = {Dev(size_t(M + kGuard) * (N / 32)), Dev(size_t(M + kGuard) * (N / 32))};
    const auto part = [&](int i, int from, int rows) {
        CHECK_CUDA(pa::launch_prefill_shared_w1w3_opt(
            x.dv.p + size_t(from) * kH, x.ds.p + size_t(from) * (kH / 32), w1.dv.p, w1.ds.p, w3.dv.p, w3.ds.p,
            out[i].p + size_t(from) * N, sc[i].p + size_t(from) * (N / 32), rows, N, kH, nullptr));
    };
    for (int i = 0; i < 2; ++i) { out[i].fill(0xAB); sc[i].fill(0xAB); }
    part(0, 0, M);
    part(1, first, own);
    for (const auto& r : wl::rows_outside(M, first, own)) if (r.rows > 0) part(1, r.first, r.rows);
    CHECK_CUDA(cudaDeviceSynchronize());
    check(out[0].host() == out[1].host() && sc[0].host() == sc[1].host(), at + ": the parts differ from the whole chunk");
}

} // namespace

int main(int argc, char** argv) {
    const int seeds = argc > 1 ? std::max(1, std::atoi(argv[1])) : 3;
    const int reps = argc > 2 ? std::max(1, std::atoi(argv[2])) : 31;

    Mat x(kRows, kH, 1), wq_a(kQa, kH, 32), wkv(kKv, kH, 32), w1(kShared, kH, 32), w3(kShared, kH, 32);
    Mat attn(kRows, kGroups * kGrpK, 1), wo_a(kAllGroups * kO, kGrpK, 32);
    Dev pair_buf(size_t(pa::kNarrowMaxRows) * kShared * sizeof(__nv_bfloat16)), pair_ctr(kShared / 32 * sizeof(uint32_t));
    pair_ctr.fill(0);

    std::vector<Case> cases;
    cases.push_back({"wq_a+wkv", kH, {&x, &wq_a, &wkv}, {kQa * 2, kKv * 2},
        [&](int M, bool narrow, std::vector<Dev*>& o) {
            return pa::launch_prefill_wq_a_wkv_fused(
                x.dv.p, x.ds.p, wq_a.dv.p, wq_a.ds.p, reinterpret_cast<__nv_bfloat16*>(o[0]->p), kQa,
                wkv.dv.p, wkv.ds.p, reinterpret_cast<__nv_bfloat16*>(o[1]->p), kKv, M, kH, nullptr, true, narrow);
        }});
    for (int group_base : {0, kAllGroups - kGroups}) // the first and the last rank
        cases.push_back({"wo_a@" + std::to_string(group_base), kGrpK, {&attn, &wo_a}, {kGroups * kO, kGroups * kO / 32},
            [&, group_base](int M, bool narrow, std::vector<Dev*>& o) {
                return pa::launch_prefill_wo_a_quant(
                    attn.dv.p, attn.ds.p, wo_a.dv.p, wo_a.ds.p, o[0]->p, o[1]->p, M, kO, kGrpK, kGroups,
                    kGroups * kGrpK, kGrpK, kGroups * kO, kO, group_base * kO, kO, nullptr, false, true, narrow);
            }});
    cases.push_back({"shared", kH, {&x, &w1, &w3}, {kShared, kShared / 32},
        [&](int M, bool narrow, std::vector<Dev*>& o) {
            return pa::launch_prefill_shared_w1w3_opt(
                x.dv.p, x.ds.p, w1.dv.p, w1.ds.p, w3.dv.p, w3.ds.p, o[0]->p, o[1]->p, M, kShared, kH, nullptr, true, 0, 0,
                narrow ? reinterpret_cast<__nv_bfloat16*>(pair_buf.p) : nullptr, reinterpret_cast<uint32_t*>(pair_ctr.p));
        }});

    Dev flush(size_t(64) << 20);
    for (Case& c : cases) {
        std::vector<Dev*> out;
        for (size_t b : c.out_row_bytes) out.push_back(new Dev(size_t(kRows + kGuard) * b));
        parity(c, out, seeds);
        for (int M : {1, 16, 50, 96, 128}) {
            const double wide = median_ms(c, M, false, out, flush, reps), narrow = median_ms(c, M, true, out, flush, reps);
            std::printf("  M=%3d  reference %.4f ms  narrow %.4f ms  (%.2fx)\n", M, wide, narrow, wide / narrow);
        }
        for (Dev* d : out) delete d;
    }
    const auto left = pair_ctr.host();
    check(std::all_of(left.begin(), left.end(), [](uint8_t b) { return b == 0; }), "arrival counters not reset");
    {
        constexpr int kLong = 16384, N = 1152; // two ranks
        Mat lx(kLong, kH, 1), lw1(N, kH, 32), lw3(N, kH, 32);
        std::mt19937 rng(20261225u);
        for (int seed = 0; seed < seeds; ++seed) {
            for (Mat* m : {&lx, &lw1, &lw3}) m->randomize(rng);
            for (int M : {4096, 5000, 8193, 10240, kLong}) for (int rank : {0, 1}) split_parity(M, rank, lx, lw1, lw3, N);
        }
        std::printf("shared expert in parts: 4096 to %d rows, both ranks, %d seeds: compared\n", kLong, seeds);
    }
    if (g_failed) {
        std::printf("FAILED: %d checks\n", g_failed);
        return 1;
    }
    std::puts("PASS: narrow tiles give the reference bytes");
    return 0;
}
