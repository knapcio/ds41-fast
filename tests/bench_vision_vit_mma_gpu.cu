// tests/bench_vision_vit_mma_gpu.cu: is the tensor-core ViT attention (DS41_VISION_VIT_MMA) right, and how much
// faster is it than the scalar kernel?
//
// Parity, on synthetic Q, K and V whose 16 heads go from flat to very peaked attention:
//
//   scalar     every output value against the scalar kernel: |difference| <= max(2e-3, 1 BF16 ULP) and cosine
//              >= 0.99999 per head. One ULP is 7.8e-3 from |out| = 1 on, so two outputs on either side of a
//              rounding boundary differ by that much however exact both sums are.
//   FP64       sampled rows against FP64 on the host, for both kernels. `err` is the error beyond the unavoidable
//              half ULP of the BF16 output; it must stay below 2e-3.
//   ranges     launches over [q_begin, q_end) must give the bytes of one full launch and write no other row.
//   4 heads    the DS41_VISION_TP shape, against the same heads of the 16-head launch, byte for byte.
//   long tail  one key with p = 1 and all others with p = 4e-5, below the smallest normal FP16 number.
//   NaN, Inf   a bad query zeroes its own row of its own head and nothing else.
//
// Timing: median of one layer, and 32 layers as in one image. Attention only: the rest of the encoder does not
// change. TFLOPS counts the two matrix products.
//
// With --pack vision_1214.ds41: whole images through all 32 layers and the aligner, with the time per image. The
// features must stay within 3 times the noise floor, which is what the scalar encoder itself does when one input
// value per patch moves by one BF16 ULP (the rule of make test-v07-vision-gpu for DS41_VISION_TP).
//
// Exit 0: all checks pass and 1400x1400 is at least 8 times faster. Exit 1: a check failed. Exit 2: no GPU or bad
// arguments. Exit 3: right but not 8 times faster.
//
// Usage: make bench-vision-vit-mma-gpu VIT_MMA_ARGS="[--reps 9] [--check] [--grid 93x93] [--pack vision_1214.ds41]"
#include "../vision/ds41_vision.hpp"
#include "../vision/ds41_vision_cpu_ref.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(e)                                                                                  \
    do {                                                                                               \
        const cudaError_t err_ = (e);                                                                  \
        if (err_ != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #e, cudaGetErrorString(err_)); \
            std::exit(2);                                                                              \
        }                                                                                              \
    } while (0)

namespace {

using namespace ds41::vision;
namespace vm = ds41::vision_vit_mma;
using cpu_ref::bf16_to_f32;
using cpu_ref::f32_to_bf16_rn;

constexpr uint32_t kHeads = VisionConfig1214::kNumHeads; // 16
constexpr uint32_t kTpHeads = 4u;
constexpr uint32_t kDim = VisionConfig1214::kHeadDim; // 64
constexpr double kMaxAbs = 2e-3;
constexpr double kMinCos = 0.99999;
constexpr double kGate = 8.0; // speedup at 93x93
constexpr uint32_t kGuardRows = 3u;
constexpr uint16_t kStale = 0x5A5Au; // a finite BF16 value

int g_fail = 0;
void fail(const char* what) { std::printf("  FAIL: %s\n", what); ++g_fail; }

// Q, K and V in host and device memory, [16, L, 64] each.
struct Case {
    uint32_t L = 0u;
    std::vector<uint16_t> q, k, v;
    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;

    explicit Case(uint32_t L_) : L(L_), q(size_t(L_) * kHeads * kDim), k(q.size()), v(q.size()) {
        CHECK_CUDA(cudaMalloc(&d_q, q.size() * 2u));
        CHECK_CUDA(cudaMalloc(&d_k, k.size() * 2u));
        CHECK_CUDA(cudaMalloc(&d_v, v.size() * 2u));
    }
    Case(const Case&) = delete;
    Case& operator=(const Case&) = delete;
    ~Case() { cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); }

    size_t at(uint32_t head, uint32_t row, uint32_t d) const { return (size_t(head) * L + row) * kDim + d; }
    void upload() {
        CHECK_CUDA(cudaMemcpy(d_q, q.data(), q.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k, k.data(), k.size() * 2u, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, v.data(), v.size() * 2u, cudaMemcpyHostToDevice));
    }
    // Head h scales its scores by 0.25 .. 16 and its values by 0.1 .. 3. Each query leans towards one key.
    void fill(unsigned seed) {
        std::mt19937 rng(seed);
        std::vector<float> noise(1u << 16);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (float& x : noise) x = normal(rng);
        const auto pick = [&] { return noise[rng() & 0xFFFFu]; };
        for (uint32_t h = 0u; h < kHeads; ++h) {
            const float qs = 0.25f * std::exp2(6.0f * float(h) / float(kHeads - 1u));
            const float vs = 0.1f * std::pow(30.0f, float((h * 7u) % kHeads) / float(kHeads - 1u));
            for (uint32_t r = 0u; r < L; ++r) {
                for (uint32_t d = 0u; d < kDim; ++d) {
                    k[at(h, r, d)] = f32_to_bf16_rn(pick());
                    v[at(h, r, d)] = f32_to_bf16_rn(vs * (pick() + (d == 0u ? 1.0f : 0.0f)));
                }
            }
            for (uint32_t r = 0u; r < L; ++r) {
                const uint32_t near = rng() % L;
                for (uint32_t d = 0u; d < kDim; ++d) {
                    q[at(h, r, d)] = f32_to_bf16_rn(qs * (0.8f * pick() + 0.2f * bf16_to_f32(k[at(h, near, d)])));
                }
            }
        }
        upload();
    }
};

// [L + guard rows, heads * 64], filled with kStale before every launch.
struct Output {
    uint32_t rows, width;
    __nv_bfloat16* d = nullptr;
    Output(uint32_t L, uint32_t heads) : rows(L + kGuardRows), width(heads * kDim) {
        CHECK_CUDA(cudaMalloc(&d, size_t(rows) * width * 2u));
    }
    Output(const Output&) = delete;
    Output& operator=(const Output&) = delete;
    ~Output() { cudaFree(d); }
    void clear() { CHECK_CUDA(cudaMemset(d, kStale & 0xFFu, size_t(rows) * width * 2u)); }
    std::vector<uint16_t> read() const {
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint16_t> h(size_t(rows) * width);
        CHECK_CUDA(cudaMemcpy(h.data(), d, h.size() * 2u, cudaMemcpyDeviceToHost));
        return h;
    }
};

void launch_mma(const Case& c, __nv_bfloat16* out, uint32_t heads, uint32_t first_head, vm::QueryRange r) {
    const size_t off = size_t(first_head) * c.L * kDim;
    if (!kernels::launch_vit_attn_mma_d64(c.d_q + off, c.d_k + off, c.d_v + off, out, c.L, heads, r, nullptr)) {
        fail("launch refused a valid range");
    }
}

double ulp_bf16(double x) {
    x = std::fabs(x);
    return x < 1.1754943508222875e-38 ? 9.183549615799121e-41 : std::ldexp(1.0, std::ilogb(x) - 7);
}

struct Diff {
    double max_abs = 0.0, max_small = 0.0, min_cos = 1.0;
    size_t differ = 0u, bad = 0u, total = 0u;
};

Diff compare(const std::vector<uint16_t>& a, const std::vector<uint16_t>& ref, uint32_t L, uint32_t heads) {
    Diff r;
    for (uint32_t h = 0u; h < heads; ++h) {
        double ab = 0.0, aa = 0.0, bb = 0.0;
        for (uint32_t row = 0u; row < L; ++row) {
            for (uint32_t d = 0u; d < kDim; ++d) {
                const size_t i = size_t(row) * heads * kDim + h * kDim + d;
                const double x = bf16_to_f32(a[i]), y = bf16_to_f32(ref[i]), e = std::fabs(x - y);
                ab += x * y; aa += x * x; bb += y * y;
                ++r.total;
                r.differ += a[i] != ref[i];
                const double ulp = ulp_bf16(std::max(std::fabs(x), std::fabs(y)));
                if (!(e <= std::max(kMaxAbs, ulp))) ++r.bad; // also counts NaN
                r.max_abs = std::max(r.max_abs, e);
                if (ulp < kMaxAbs) r.max_small = std::max(r.max_small, e);
            }
        }
        const double cos = aa > 0.0 && bb > 0.0 ? ab / (std::sqrt(aa) * std::sqrt(bb)) : (aa == bb ? 1.0 : 0.0);
        r.min_cos = std::min(r.min_cos, cos);
    }
    return r;
}

// Exact attention of one row and head.
void exact_row(const Case& c, uint32_t head, uint32_t row, double (&out)[kDim]) {
    std::vector<double> s(c.L);
    double q[kDim], best = -1e300, sum = 0.0;
    for (uint32_t d = 0u; d < kDim; ++d) q[d] = bf16_to_f32(c.q[c.at(head, row, d)]);
    for (uint32_t i = 0u; i < c.L; ++i) {
        double dot = 0.0;
        for (uint32_t d = 0u; d < kDim; ++d) dot += q[d] * bf16_to_f32(c.k[c.at(head, i, d)]);
        best = std::max(best, s[i] = dot * 0.125);
    }
    std::fill(out, out + kDim, 0.0);
    for (uint32_t i = 0u; i < c.L; ++i) {
        const double p = std::exp(s[i] - best);
        sum += p;
        for (uint32_t d = 0u; d < kDim; ++d) out[d] += p * bf16_to_f32(c.v[c.at(head, i, d)]);
    }
    for (double& x : out) x /= sum;
}

// Largest error beyond the half ULP that rounding the output costs, over `rows` rows per head.
double exact_error(const Case& c, const std::vector<uint16_t>& out, uint32_t rows) {
    double worst = 0.0;
    for (uint32_t h = 0u; h < kHeads; ++h) {
        for (uint32_t i = 0u; i < rows; ++i) {
            const uint32_t row = rows >= c.L ? i % c.L : uint32_t((uint64_t(i) * (c.L - 1u)) / (rows - 1u));
            double ref[kDim];
            exact_row(c, h, row, ref);
            for (uint32_t d = 0u; d < kDim; ++d) {
                const double x = bf16_to_f32(out[size_t(row) * kHeads * kDim + h * kDim + d]);
                const double e = std::fabs(x - ref[d]) - 0.5 * ulp_bf16(std::max(std::fabs(x), std::fabs(ref[d])));
                worst = std::max(worst, e == e ? e : 1e30);
            }
        }
    }
    return worst;
}

bool rows_equal(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b, uint32_t width, uint32_t b0, uint32_t e) {
    return b0 >= e || std::memcmp(a.data() + size_t(b0) * width, b.data() + size_t(b0) * width, size_t(e - b0) * width * 2u) == 0;
}

void check_ranges(const Case& c, const std::vector<uint16_t>& full, Output& out) {
    const uint32_t L = c.L, w = out.width;
    const std::vector<uint16_t> stale(full.size(), kStale);
    const auto only = [&](vm::QueryRange r) {
        out.clear();
        launch_mma(c, out.d, kHeads, 0u, r);
        const auto got = out.read();
        if (!rows_equal(got, full, w, r.begin, r.end)) {
            std::printf("  range [%u, %u)\n", r.begin, r.end);
            fail("a range differs from the full launch");
        }
        if (!rows_equal(got, stale, w, 0u, r.begin) || !rows_equal(got, stale, w, r.end, out.rows)) {
            std::printf("  range [%u, %u)\n", r.begin, r.end);
            fail("a launch wrote outside its range");
        }
    };
    only({0u, 1u});
    only({L - 1u, L});
    only({L / 3u, L / 3u + std::min(L - L / 3u, 130u)});
    for (const uint32_t per_slice : {1u, 300u, 1024u}) { // whole query tiles
        out.clear();
        const vm::SlicePlan plan(L, per_slice);
        for (uint32_t i = 0u; i < plan.count(); ++i) launch_mma(c, out.d, kHeads, 0u, plan.slice(i));
        if (out.read() != full) fail("slices of whole query tiles differ from the full launch");
    }
    out.clear();
    for (uint32_t b = 0u, step = 1u; b < L; b += step, step = step * 3u + 14u) { // any other cut
        launch_mma(c, out.d, kHeads, 0u, {b, std::min(L, b + step)});
        step = std::min(step, L - b);
    }
    if (out.read() != full) fail("uneven slices differ from the full launch");
}

void check_tp_heads(const Case& c, const std::vector<uint16_t>& full) {
    Output out(c.L, kTpHeads);
    for (uint32_t rank = 0u; rank < kHeads / kTpHeads; ++rank) {
        out.clear();
        launch_mma(c, out.d, kTpHeads, rank * kTpHeads, {0u, c.L});
        const auto got = out.read();
        for (uint32_t row = 0u; row < c.L; ++row) {
            if (std::memcmp(got.data() + size_t(row) * out.width,
                            full.data() + size_t(row) * kHeads * kDim + rank * out.width, out.width * 2u) != 0) {
                return fail("4 heads differ from the same heads of 16");
            }
        }
        if (!rows_equal(got, std::vector<uint16_t>(got.size(), kStale), out.width, c.L, out.rows)) fail("4 heads: write past the end");
    }
}

void check_parity(uint32_t h, uint32_t w, bool cuts) {
    const uint32_t L = h * w;
    Case c(L);
    c.fill(1000u + L);
    Output out(L, kHeads);
    out.clear();
    kernels::launch_flash_attn_noncausal_d64(c.d_q, c.d_k, c.d_v, out.d, L, nullptr);
    const auto scalar = out.read();
    out.clear();
    launch_mma(c, out.d, kHeads, 0u, {0u, L});
    const auto full = out.read();

    const Diff df = compare(full, scalar, L, kHeads);
    const uint32_t sample = L <= 256u ? L : 6u;
    const double e_mma = exact_error(c, full, sample), e_scalar = exact_error(c, scalar, sample);
    std::printf("%3ux%-4u L=%-5u vs scalar: max|d| %.2e (%.2e where 1 ULP < 2e-3), %.2f%% differ, min cos %.8f | FP64 err: MMA %.2e, scalar %.2e\n",
                h, w, L, df.max_abs, df.max_small, 100.0 * double(df.differ) / double(df.total), df.min_cos, e_mma, e_scalar);
    if (df.bad != 0u) fail("values beyond max(2e-3, 1 ULP) of the scalar kernel");
    if (!(df.min_cos >= kMinCos)) fail("cosine below 0.99999");
    if (!(e_mma <= kMaxAbs)) fail("error against FP64 above 2e-3");
    if (!rows_equal(full, std::vector<uint16_t>(full.size(), kStale), out.width, L, out.rows)) fail("write past the last row");
    if (cuts) {
        check_ranges(c, full, out);
        check_tp_heads(c, full);
    }
    std::fflush(stdout);
}

// Key 0 has p = 1 and the others 4e-5 each: together they still hold a quarter of the sum at 8649 patches.
void check_long_tail(uint32_t L) {
    Case c(L);
    const uint16_t one = f32_to_bf16_rn(1.0f), big = f32_to_bf16_rn(81.0f); // exp(-81 / 8) = 4e-5
    std::mt19937 rng(5u);
    for (uint32_t h = 0u; h < kHeads; ++h) {
        c.k[c.at(h, 0u, 0u)] = big;
        for (uint32_t r = 0u; r < L; ++r) {
            c.q[c.at(h, r, 0u)] = one;
            for (uint32_t d = 0u; d < kDim; ++d) c.v[c.at(h, r, d)] = f32_to_bf16_rn(r == 0u ? 0.0f : 0.5f + float(rng() & 255u) / 256.0f);
        }
    }
    c.upload();
    Output out(L, kHeads);
    out.clear();
    launch_mma(c, out.d, kHeads, 0u, {0u, L});
    const double e = exact_error(c, out.read(), 3u);
    std::printf("long tail L=%u: FP64 err %.2e\n", L, e);
    if (!(e <= 1e-4)) fail("small probabilities are lost");
}

void check_nonfinite() {
    const uint32_t L = 201u, head = 5u, row = 137u;
    Case c(L);
    c.fill(3u);
    Output out(L, kHeads);
    out.clear();
    launch_mma(c, out.d, kHeads, 0u, {0u, L});
    auto want = out.read();
    std::fill_n(want.begin() + size_t(row) * out.width + head * kDim, kDim, uint16_t(0u));
    for (const uint16_t bad : {uint16_t(0x7FC0u), uint16_t(0x7F80u), uint16_t(0xFF80u)}) {
        const uint16_t old = c.q[c.at(head, row, 9u)];
        c.q[c.at(head, row, 9u)] = bad;
        c.upload();
        out.clear();
        launch_mma(c, out.d, kHeads, 0u, {0u, L});
        if (out.read() != want) fail("a NaN or Inf query must zero its own row and nothing else");
        c.q[c.at(head, row, 9u)] = old;
    }
    std::printf("NaN and Inf queries: own row zero, all others unchanged\n");
}

void check_bad_ranges() {
    __nv_bfloat16* const none = nullptr; // never read
    const auto runs = [&](uint32_t L, uint32_t heads, uint32_t b, uint32_t e) {
        return kernels::launch_vit_attn_mma_d64(none, none, none, none, L, heads, {b, e}, nullptr);
    };
    if (runs(0u, 16u, 0u, 0u) || runs(64u, 0u, 0u, 64u) || runs(64u, 16u, 8u, 8u) || runs(64u, 16u, 9u, 8u) || runs(64u, 16u, 0u, 65u)) {
        fail("an empty or invalid range was launched");
    }
}

template <typename Fn>
double median_ms(int reps, Fn&& layer) {
    layer();
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<double> t;
    double spent = 0.0;
    for (int i = 0; i < reps && (i == 0 || spent < 4000.0); ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        layer();
        CHECK_CUDA(cudaDeviceSynchronize());
        t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        spent += t.back();
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2u];
}

double time_grid(uint32_t h, uint32_t w, int reps) {
    const uint32_t L = h * w;
    constexpr double kLayers = VisionConfig1214::kNumLayers;
    Case c(L);
    c.fill(7u);
    Output out(L, kHeads);
    const double scalar = median_ms(reps, [&] { kernels::launch_flash_attn_noncausal_d64(c.d_q, c.d_k, c.d_v, out.d, L, nullptr); });
    const double mma = median_ms(reps, [&] { launch_mma(c, out.d, kHeads, 0u, {0u, L}); });
    const double tp = median_ms(reps, [&] { launch_mma(c, out.d, kTpHeads, 0u, {0u, L}); });
    const vm::SlicePlan plan(L, 1024u);
    const double slice = median_ms(reps, [&] { launch_mma(c, out.d, kHeads, 0u, plan.slice(0u)); });
    const double flop = 4.0 * double(L) * double(L) * kHeads * kDim;
    char name[32];
    std::snprintf(name, sizeof(name), "%ux%u", h * VisionConfig1214::kPatchSize, w * VisionConfig1214::kPatchSize);
    std::printf("%-10s %6u | %9.3f %9.3f %7.1fx %7.1f | %9.1f %9.1f | %8.3f %12.3f\n", name, L, scalar, mma, scalar / mma,
                flop / (mma * 1e9), scalar * kLayers, mma * kLayers, tp, slice);
    std::fflush(stdout);
    return scalar / mma;
}

// The whole encoder on the weights of a vision pack: features against the noise floor, then ms per image.
void check_encoder(const char* path, uint32_t gh, uint32_t gw, bool timing, int reps) {
    std::string err;
    VisionEncoder1214 enc;
    if (!enc.init(path, nullptr, &err, nullptr, /*allow_synthetic=*/true) || !enc.reserve_max_workspace(&err)) {
        std::fprintf(stderr, "cannot load %s: %s\n", path, err.c_str());
        std::exit(2);
    }
    const size_t reserved = enc.reserved_workspace_bytes();
    std::vector<VisionGrid1214> grids = {{39u, 39u}, {54u, 54u}, {93u, 93u}};
    if (gh != 0u) grids = {{gh, gw}};
    std::printf("\nwhole encoder, %s\n", path);
    for (const auto& grid : grids) {
        if (!grid.valid()) { std::fprintf(stderr, "invalid image grid\n"); std::exit(2); }
        const size_t n = size_t(grid.num_patches()) * VisionConfig1214::kPatchDim;
        const size_t span = size_t(grid.num_span_tokens()) * VisionConfig1214::kTextHidden;
        std::vector<float> patches(n);
        for (size_t i = 0u; i < n; ++i) patches[i] = std::sin(float(i) * 0.013f);
        auto moved = patches;
        for (size_t i = 97u; i < n; i += VisionConfig1214::kPatchDim) {
            moved[i] = bf16_to_f32(static_cast<uint16_t>(f32_to_bf16_rn(patches[i]) ^ 1u));
        }
        __nv_bfloat16* d_span = nullptr;
        CHECK_CUDA(cudaMalloc(&d_span, span * 2u));
        const auto encode = [&](const std::vector<float>& in, bool mma) {
            enc.set_vit_mma(mma);
            if (!enc.encode_span_from_host_patches(in.data(), grid, d_span, nullptr, VisionConfig1214{}, &err)) {
                std::fprintf(stderr, "encode failed: %s\n", err.c_str());
                std::exit(2);
            }
        };
        const auto features = [&](const std::vector<float>& in, bool mma) {
            encode(in, mma);
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<uint16_t> h(span);
            CHECK_CUDA(cudaMemcpy(h.data(), d_span, span * 2u, cudaMemcpyDeviceToHost));
            return h;
        };
        const auto ref = features(patches, false);
        const auto rel = [&](const std::vector<uint16_t>& a) {
            double d2 = 0.0, r2 = 0.0;
            for (size_t i = 0u; i < span; ++i) {
                const double x = bf16_to_f32(a[i]), y = bf16_to_f32(ref[i]);
                d2 += (x - y) * (x - y);
                r2 += y * y;
            }
            return std::sqrt(d2 / r2);
        };
        const double noise = rel(features(moved, false)), e = rel(features(patches, true));
        // A synthetic pack repeats 64 weights: its noise floor is 0 or meaningless, so only finiteness counts.
        const bool usable = noise > 0.0 && noise < 0.1, ok = usable ? e <= 3.0 * noise : e == e;
        std::printf("%3ux%-4u features: rel. error %.2e, noise floor %.2e%s\n", grid.n_vit_h, grid.n_vit_w, e, noise,
                    usable ? "" : " (not usable, synthetic weights?)");
        if (!ok) fail("features differ by more than 3 times the noise floor");
        if (timing) {
            const double scalar = median_ms(1, [&] { encode(patches, false); });
            const double mma = median_ms(reps, [&] { encode(patches, true); });
            std::printf("         ms per image: scalar %.1f, MMA %.1f (%.1fx)\n", scalar, mma, scalar / mma);
        }
        std::fflush(stdout);
        cudaFree(d_span);
    }
    if (enc.reserved_workspace_bytes() != reserved) fail("the encoder workspace grew");
}

} // namespace

int main(int argc, char** argv) {
    int reps = 9;
    bool check_only = false;
    const char* pack = nullptr;
    uint32_t gh = 0u, gw = 0u;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--check") check_only = true;
        else if (a == "--reps" && i + 1 < argc && (reps = std::atoi(argv[++i])) > 0) continue;
        else if (a == "--grid" && i + 1 < argc && std::sscanf(argv[++i], "%ux%u", &gh, &gw) == 2 &&
                 gh > 0u && gw > 0u && uint64_t(gh) * gw <= kVisionMaxPatches) continue;
        else if (a == "--pack" && i + 1 < argc) pack = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s [--reps N] [--check] [--grid HxW (patches)] [--pack vision_1214.ds41]\n", argv[0]);
            return 2;
        }
    }
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s, %d SMs, query tile %u, key tile %u\n\n", prop.name, prop.multiProcessorCount, vm::kQueryTile, vm::kKeyTile);

    check_bad_ranges();
    if (gh != 0u) {
        check_parity(gh, gw, true);
    } else {
        // 1 to 129 rows: both sides of every tile edge. Then odd grids, the three square images and the widest strip.
        for (const uint32_t n : {1u, 2u, 7u, 63u, 64u, 65u, 127u, 128u, 129u}) check_parity(1u, n, true);
        check_parity(4u, 5u, true);
        check_parity(13u, 17u, true);
        check_parity(39u, 39u, true);
        check_parity(54u, 54u, true);
        check_parity(93u, 93u, true);
        check_parity(3u, 3063u, false);
        check_long_tail(8649u);
        check_nonfinite();
    }
    if (pack) check_encoder(pack, gh, gw, !check_only, reps);
    std::printf("\nparity: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    if (check_only || g_fail != 0) return g_fail == 0 ? 0 : 1;

    std::printf("\n%-10s %6s | %9s %9s %8s %7s | %9s %9s | %8s %12s\n", "image", "L", "scalar ms", "MMA ms", "speedup", "TFLOPS",
                "scalar/32", "MMA/32", "4 heads", "1024 queries");
    if (gh != 0u) {
        (void)time_grid(gh, gw, reps);
        return g_fail == 0 ? 0 : 1;
    }
    time_grid(39u, 39u, reps);
    time_grid(54u, 54u, reps);
    const double big = time_grid(93u, 93u, reps);
    const bool fast = big >= kGate;
    std::printf("\n%s: %.1fx at 1400x1400, the gate is %.0fx\n", fast ? "PASS" : "STOP", big, kGate);
    return g_fail != 0 ? 1 : fast ? 0 : 3;
}
