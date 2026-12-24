// Host checks of include/ds41_lmhead_g16.hpp: codec, layout, bounds and the complete
// three-stage screen. The scan below walks the packed planes lane by lane with the
// mma.m16n8k16 fragment map of the PTX ISA, i.e. the way the CUDA kernels read them.
// Then include/ds41_lmhead_g16_rt.hpp: which head the runtime takes, the threshold exchange
// of four and of three ranks, the shared scratch and the sizes for the head shards of both.
#include "ds41_lmhead_g16.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_sampler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

namespace g16 = ds41::lmhead_g16;
namespace cert = ds41::cert_p17c;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace {

constexpr int K = g16::kHidden;
std::mt19937_64 rng(1222);

float gauss() {
    static std::normal_distribution<float> d(0.0f, 1.0f);
    return d(rng);
}
uint16_t to_bf16(float f) { return ds41::pb_cert::f32_to_bf16_bits_rn(f); }
bool is_bf16(float f) { return (g16::f32_bits(f) & 0xFFFFu) == 0u; }

struct Head {
    int v = 0; // multiple of kTileRows
    std::vector<float> w;
    std::vector<uint8_t> coarse, residual;
    std::vector<float> bound1, bound2;
    std::vector<double> rel1, rel2;

    void encode() {
        CHECK(v % g16::kTileRows == 0);
        coarse.assign(static_cast<size_t>(v) * g16::kRowBytes, 0xEE);
        residual = coarse;
        for (int r = 0; r < v; ++r) {
            uint8_t* tile = coarse.data() + static_cast<size_t>(r / 8) * g16::kTileBytes;
            uint8_t* row = residual.data() + static_cast<size_t>(r) * g16::kRowBytes;
            double wn = 0.0, r1n = 0.0, r2n = 0.0;
            for (int b = 0; b < g16::kBlocks; ++b) {
                const float* src = w.data() + static_cast<size_t>(r) * K + b * 32;
                float r1[32], r2[32];
                const g16::BlockCode c1 = g16::encode_block(src, r1), c2 = g16::encode_block(r1, r2);
                const int s = b >> 3, j = (b >> 2) & 1, word = b & 3;
                for (int t = 0; t < 4; ++t) {
                    std::memcpy(tile + g16::tile_nibble_offset(r & 7, s, j, t) + 4 * word, &c1.words[t], 4);
                    std::memcpy(row + g16::row_nibble_offset(s, j, t) + 4 * word, &c2.words[t], 4);
                }
                for (int g = 0; g < 2; ++g) {
                    tile[g16::tile_scale_offset(r & 7, s) + (b & 7) * 2 + g] = c1.scale[g];
                    row[g16::row_scale_offset(s) + (b & 7) * 2 + g] = c2.scale[g];
                }
                for (int i = 0; i < 32; ++i) {
                    wn += static_cast<double>(src[i]) * src[i];
                    r1n += static_cast<double>(r1[i]) * r1[i];
                    r2n += static_cast<double>(r2[i]) * r2[i];
                }
            }
            wn = std::sqrt(wn);
            r1n = std::sqrt(r1n);
            r2n = std::sqrt(r2n);
            bound1.push_back(g16::row_bound1(wn, r1n));
            bound2.push_back(g16::row_bound2(wn, r1n, r2n));
            rel1.push_back(wn > 0.0 ? r1n / wn : 0.0);
            rel2.push_back(wn > 0.0 ? r2n / wn : 0.0);
        }
    }
};

// 16 x 8 dot products of one warp. col_base[c] = first byte of column c's plane.
using Out = std::array<std::array<float, 8>, 16>;
Out scan(const std::vector<uint32_t>& xf, const std::array<const uint8_t*, 8>& col_base, bool tile) {
    Out d{};
    for (int step = 0; step < K / 16; ++step) {
        const int s = step >> 4, j = (step >> 3) & 1, i = step & 7;
        std::array<std::array<float, 16>, 16> a{}; // [row][k]
        std::array<std::array<float, 16>, 8> b{};  // [col][k]
        for (int lane = 0; lane < 32; ++lane) {
            const int c = lane >> 2, t = lane & 3;
            const uint8_t* base = col_base[static_cast<size_t>(c)];
            uint32_t word = 0u, pair[4];
            std::memcpy(&word, base + (tile ? g16::tile_nibble_offset(c, s, j, t) : g16::row_nibble_offset(s, j, t)) +
                                   4 * (i >> 1), 4);
            const uint8_t code = base[(tile ? g16::tile_scale_offset(c, s) : g16::row_scale_offset(s)) + (step & 15)];
            g16::unpack_word(word, pair[0], pair[1], pair[2], pair[3]);
            for (int h = 0; h < 2; ++h) {
                const uint32_t q = pair[2 * (i & 1) + h], sc = g16::scale_bf16x2(code);
                for (int e = 0; e < 2; ++e) {
                    const float v = g16::bf16_to_f32(static_cast<uint16_t>(q >> (16 * e))) *
                                    g16::bf16_to_f32(static_cast<uint16_t>(sc >> (16 * e)));
                    CHECK(is_bf16(v)); // the tensor core sees the exact decoded weight
                    b[static_cast<size_t>(c)][static_cast<size_t>(8 * h + 2 * t + e)] = v;
                }
                for (int hi = 0; hi < 2; ++hi) {
                    const uint32_t x = xf[static_cast<size_t>((step * 32 + lane) * 4 + 2 * h + hi)];
                    for (int e = 0; e < 2; ++e) {
                        a[static_cast<size_t>(c + 8 * hi)][static_cast<size_t>(8 * h + 2 * t + e)] =
                            g16::bf16_to_f32(static_cast<uint16_t>(x >> (16 * e)));
                    }
                }
            }
        }
        for (size_t m = 0; m < 16; ++m) for (size_t c = 0; c < 8; ++c) for (size_t k = 0; k < 16; ++k) {
            d[m][c] += a[m][k] * b[c][k];
        }
    }
    return d;
}

std::vector<uint32_t> fragments(const std::vector<float>& x, int m_rows, int first = 0) {
    std::vector<uint32_t> xf(static_cast<size_t>(K / 16) * 32 * 4, 0u);
    for (int m = 0; m < m_rows; ++m) for (int step = 0; step < K / 16; ++step) {
        for (int h = 0; h < 2; ++h) for (int t = 0; t < 4; ++t) {
            const float* p = x.data() + static_cast<size_t>(first + m) * K + step * 16 + h * 8 + t * 2;
            xf[static_cast<size_t>(g16::xfrag_index(4, m, step, h, t))] =
                to_bf16(p[0]) | (static_cast<uint32_t>(to_bf16(p[1])) << 16);
        }
    }
    return xf;
}

float exact_dot(const float* x, const float* w) { // sequential FP32, like the BF16 tensor-core head
    float s = 0.0f;
    for (int k = 0; k < K; ++k) s += x[k] * w[k];
    return s;
}
double norm(const float* x) {
    double s = 0.0;
    for (int k = 0; k < K; ++k) s += static_cast<double>(x[k]) * x[k];
    return std::sqrt(s);
}

void test_codec() {
    for (uint32_t code = 0; code < 256; ++code) {
        const float s = g16::scale_f32(code);
        CHECK(s == std::ldexp(static_cast<float>(8 + (code & 7)), static_cast<int>(code >> 3) - 35));
        CHECK(g16::scale_bf16x2(code) == (g16::f32_bits(s) >> 16) * 0x10001u);
        for (uint32_t l = 0; l < 8; ++l) CHECK(is_bf16(s * g16::level_f32(l)));
    }
    for (int n = 0; n < 20000; ++n) {
        uint32_t word = 0u, pair[4];
        float want[8];
        for (int p = 0; p < 4; ++p) for (int e = 0; e < 2; ++e) {
            const uint32_t l = static_cast<uint32_t>(rng() & 7u), neg = static_cast<uint32_t>(rng() & 1u);
            word |= g16::pack_weight(p, e, l, neg);
            want[2 * p + e] = neg ? -g16::level_f32(l) : g16::level_f32(l);
        }
        g16::unpack_word(word, pair[0], pair[1], pair[2], pair[3]);
        for (int i = 0; i < 8; ++i) {
            CHECK(g16::bf16_to_f32(static_cast<uint16_t>(pair[i >> 1] >> (16 * (i & 1)))) == want[i]);
        }
    }
    // Every level is the nearest one, and groups of any magnitude keep |residual| <= |w| + s.
    for (float a = 0.0f; a < 20.0f; a += 0.01f) {
        const float d = std::fabs(a - g16::level_f32(g16::nearest_level(a)));
        for (uint32_t l = 0; l < 8; ++l) CHECK(d <= std::fabs(a - g16::level_f32(l)));
    }
    for (float mag : {0.0f, 1e-38f, 1e-12f, 1e-6f, 1e-3f, 1.0f, 100.0f, 1e30f}) {
        float w[16], r[16];
        uint32_t l[16], neg[16];
        for (float& v : w) v = g16::bf16_to_f32(to_bf16(gauss() * mag));
        const uint32_t code = g16::encode_group(w, r, l, neg);
        CHECK(code < 256u);
        for (int i = 0; i < 16; ++i) {
            const float q = g16::level_f32(l[i]) * g16::scale_f32(code) * (neg[i] ? -1.0f : 1.0f);
            CHECK(l[i] < 8u && neg[i] < 2u && r[i] == w[i] - q);
        }
    }
    std::puts("codec: exact BF16 products, unpack, nearest level, all magnitudes");
}

void test_layout() {
    std::vector<int> tile(g16::kTileBytes, 0), row(g16::kRowBytes, 0), xf8(K / 16 * 32 * 2, 0), xf16(K / 16 * 32 * 4, 0);
    for (int s = 0; s < g16::kSupers; ++s) for (int c = 0; c < 8; ++c) {
        CHECK(g16::tile_scale_offset(c, s) % 16 == 0);
        for (int i = 0; i < 16; ++i) tile[static_cast<size_t>(g16::tile_scale_offset(c, s) + i)]++;
        for (int j = 0; j < 2; ++j) for (int t = 0; t < 4; ++t) {
            CHECK(g16::tile_nibble_offset(c, s, j, t) % 16 == 0 && g16::row_nibble_offset(s, j, t) % 16 == 0);
            for (int i = 0; i < 16; ++i) {
                tile[static_cast<size_t>(g16::tile_nibble_offset(c, s, j, t) + i)]++;
                if (c == 0) row[static_cast<size_t>(g16::row_nibble_offset(s, j, t) + i)]++;
            }
        }
        for (int i = 0; c == 0 && i < 16; ++i) row[static_cast<size_t>(g16::row_scale_offset(s) + i)]++;
    }
    for (int m = 0; m < 16; ++m) for (int step = 0; step < K / 16; ++step) {
        for (int h = 0; h < 2; ++h) for (int t = 0; t < 4; ++t) {
            if (m < 8) xf8[static_cast<size_t>(g16::xfrag_index(2, m, step, h, t))]++;
            xf16[static_cast<size_t>(g16::xfrag_index(4, m, step, h, t))]++;
        }
    }
    for (const auto* cover : {&tile, &row, &xf8, &xf16}) for (int n : *cover) CHECK(n == 1);
    for (int tiles : {2, 3, 4}) { // more than 16 rows: [k16 step][tile][lane][4]
        std::vector<int> xf(static_cast<size_t>(K / 16 * tiles * 32 * 4), 0);
        for (int m = 0; m < 16 * tiles; ++m) for (int step = 0; step < K / 16; ++step) for (int h = 0; h < 2; ++h) for (int t = 0; t < 4; ++t) {
            const int at = g16::xfrag_index(4, m & 15, step * tiles + (m >> 4), h, t);
            CHECK(at / 128 == step * tiles + (m >> 4)); // one tile reads one block of 32 lanes
            xf[static_cast<size_t>(at)]++;
        }
        for (int n : xf) CHECK(n == 1);
    }
    std::puts("layout: every byte of both planes and of X addressed exactly once");
}

struct Problem {
    Head head;
    std::vector<float> x; // [rows, K]
};

Problem make_problem(int v, bool outliers, int rows = 16) {
    Problem p;
    p.head.v = v;
    p.head.w.resize(static_cast<size_t>(v) * K);
    for (float& w : p.head.w) w = g16::bf16_to_f32(to_bf16(gauss() * 0.01f));
    if (outliers) for (int r = 0; r < v; ++r) for (int k = 7; k < K; k += 701) {
        float& w = p.head.w[static_cast<size_t>(r) * K + static_cast<size_t>(k)];
        w = g16::bf16_to_f32(to_bf16(w * 30.0f));
    }
    // Exact duplicates give exact ties: the smaller id must win.
    std::copy_n(p.head.w.begin() + 5 * K, K, p.head.w.begin() + static_cast<ptrdiff_t>(v - 3) * K);
    std::fill_n(p.head.w.begin() + 9 * K, K, 0.0f);
    p.head.encode();
    p.x.resize(static_cast<size_t>(rows) * static_cast<size_t>(K));
    for (int m = 0; m < rows; ++m) {
        const int hot = m == 0 ? 5 : static_cast<int>(rng() % static_cast<uint64_t>(v));
        const int next = static_cast<int>(rng() % static_cast<uint64_t>(v));
        for (int k = 0; k < K; ++k) {
            p.x[static_cast<size_t>(m) * K + static_cast<size_t>(k)] = g16::bf16_to_f32(to_bf16(
                20.0f * p.head.w[static_cast<size_t>(hot) * K + static_cast<size_t>(k)] +
                18.0f * p.head.w[static_cast<size_t>(next) * K + static_cast<size_t>(k)] + gauss()));
        }
    }
    return p;
}

// Runs the scan over all rows and checks both enclosures for every (m, v).
void test_bounds(const Problem& p) {
    const Head& h = p.head;
    const auto xf = fragments(p.x, 16);
    double use1 = 0.0, use2 = 0.0;
    for (int r0 = 0; r0 < h.v; r0 += 8) {
        std::array<const uint8_t*, 8> tile, row;
        for (int c = 0; c < 8; ++c) {
            tile[static_cast<size_t>(c)] = h.coarse.data() + static_cast<size_t>(r0 / 8) * g16::kTileBytes;
            row[static_cast<size_t>(c)] = h.residual.data() + static_cast<size_t>(r0 + c) * g16::kRowBytes;
        }
        const Out y1 = scan(xf, tile, true), y2 = scan(xf, row, false);
        for (int m = 0; m < 16; ++m) for (int c = 0; c < 8; ++c) {
            const float* x = p.x.data() + static_cast<size_t>(m) * K;
            const double y = exact_dot(x, h.w.data() + static_cast<size_t>(r0 + c) * K), xn = norm(x);
            const float a = y1[static_cast<size_t>(m)][static_cast<size_t>(c)];
            const float b = a + y2[static_cast<size_t>(m)][static_cast<size_t>(c)];
            use1 = std::max(use1, std::fabs(y - a) / (h.bound1[static_cast<size_t>(r0 + c)] * xn));
            use2 = std::max(use2, std::fabs(y - b) / (h.bound2[static_cast<size_t>(r0 + c)] * xn));
        }
    }
    CHECK(use1 <= 1.0 && use2 <= 1.0);
    std::printf("bounds: residual %.2f%% / %.3f%%, worst use of the bound %.3f / %.3f\n",
                100.0 * h.rel1[0], 100.0 * h.rel2[0], use1, use2);
}

// x parallel to the residual of one row: Cauchy-Schwarz is tight and must still hold.
void test_adversarial_bounds() {
    Problem p = make_problem(16, false);
    const Head& h = p.head;
    for (int stage = 1; stage <= 2; ++stage) for (int m = 0; m < 16; ++m) {
        const float* w = h.w.data() + static_cast<size_t>(m) * K;
        for (int b = 0; b < g16::kBlocks; ++b) {
            float r1[32], r2[32];
            g16::encode_block(w + b * 32, r1);
            g16::encode_block(r1, r2);
            for (int i = 0; i < 32; ++i) {
                p.x[static_cast<size_t>(m) * K + static_cast<size_t>(b * 32 + i)] =
                    g16::bf16_to_f32(to_bf16((stage == 1 ? r1[i] : r2[i]) * 1e4f));
            }
        }
        if (norm(p.x.data() + static_cast<size_t>(m) * K) == 0.0) p.x[static_cast<size_t>(m) * K] = 1.0f;
    }
    test_bounds(p);
}

using Scored = std::pair<double, int>;
bool better(const Scored& a, const Scored& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
}

// Complete screen over `shards` equal vocabulary shards with one shared threshold.
void test_screen(const Problem& p, int shards, float temp, int topk) {
    const Head& h = p.head;
    const auto xf = fragments(p.x, 16);
    const bool greedy = temp <= 0.0f;
    const double inv_t = greedy ? 1.0 : 1.0 / static_cast<double>(temp);
    const float inv_rd = cert::d2f_rd(inv_t), inv_ru = cert::d2f_ru(inv_t);
    const int per = h.v / shards;
    size_t n1 = 0, n2 = 0;
    std::vector<Out> y1(static_cast<size_t>(h.v / 8)), y2 = y1;
    for (int tile = 0; tile < h.v / 8; ++tile) {
        std::array<const uint8_t*, 8> a, b;
        for (int c = 0; c < 8; ++c) {
            a[static_cast<size_t>(c)] = h.coarse.data() + static_cast<size_t>(tile) * g16::kTileBytes;
            b[static_cast<size_t>(c)] = h.residual.data() + static_cast<size_t>(tile * 8 + c) * g16::kRowBytes;
        }
        y1[static_cast<size_t>(tile)] = scan(xf, a, true);
        y2[static_cast<size_t>(tile)] = scan(xf, b, false);
    }
    for (int m = 0; m < 16; ++m) {
        const float* x = p.x.data() + static_cast<size_t>(m) * K;
        const float xn = cert::f32_next_up(static_cast<float>(norm(x)));
        const uint64_t seed = 77u + static_cast<uint64_t>(m), pos = 1000u + static_cast<uint64_t>(m);
        auto exact = [&](int v) {
            const double l = exact_dot(x, h.w.data() + static_cast<size_t>(v) * K);
            return Scored{greedy ? l : std::fma(l, inv_t, cert::gumbel_exact_from_bits52(
                                           cert::philox_bits52(seed, pos, static_cast<uint32_t>(v)))), v};
        };
        auto upper = [&](int v, int stage, float& mid) {
            const size_t t = static_cast<size_t>(v / 8), c = static_cast<size_t>(v % 8), r = static_cast<size_t>(m);
            const float y = stage == 1 ? y1[t][r][c] : y1[t][r][c] + y2[t][r][c];
            float glb = 0.0f, gub = 0.0f, lb = 0.0f, ub = 0.0f;
            if (!greedy) cert::gumbel_bounds_from_bits52(cert::philox_bits52(seed, pos, static_cast<uint32_t>(v)), glb, gub);
            cert::certified_score_bounds_f32(y, (stage == 1 ? h.bound1 : h.bound2)[static_cast<size_t>(v)], xn, greedy,
                                             greedy ? 1.0f : inv_rd, greedy ? 1.0f : inv_ru, glb, gub, lb, ub, mid);
            return ub;
        };
        std::vector<Scored> all, seeds;
        for (int v = 0; v < h.v; ++v) all.push_back(exact(v));
        for (int s = 0; s < shards; ++s) {
            std::vector<Scored> mids;
            for (int v = s * per; v < (s + 1) * per; ++v) {
                float mid = 0.0f;
                upper(v, 1, mid);
                mids.push_back({mid, v});
            }
            std::partial_sort(mids.begin(), mids.begin() + g16::kSeeds, mids.end(), better);
            for (int i = 0; i < g16::kSeeds; ++i) seeds.push_back(exact(mids[static_cast<size_t>(i)].second));
        }
        std::sort(seeds.begin(), seeds.end(), better);
        const float threshold = cert::d2f_rd(seeds[static_cast<size_t>(topk - 1)].first);
        std::vector<Scored> kept;
        for (int v = 0; v < h.v; ++v) {
            float mid = 0.0f;
            CHECK(static_cast<double>(upper(v, 1, mid)) >= all[static_cast<size_t>(v)].first);
            CHECK(static_cast<double>(upper(v, 2, mid)) >= all[static_cast<size_t>(v)].first);
            if (!(upper(v, 1, mid) >= threshold)) continue;
            ++n1;
            if (!(upper(v, 2, mid) >= threshold)) continue;
            ++n2;
            kept.push_back(exact(v));
        }
        std::sort(all.begin(), all.end(), better);
        std::sort(kept.begin(), kept.end(), better);
        CHECK(kept.size() >= static_cast<size_t>(topk));
        for (int i = 0; i < topk; ++i) CHECK(kept[static_cast<size_t>(i)] == all[static_cast<size_t>(i)]);
    }
    std::printf("screen: shards=%d T=%.1f top-%d exact, mean survivors %.1f -> %.1f of %d\n", shards,
                static_cast<double>(temp), topk, static_cast<double>(n1) / 16.0, static_cast<double>(n2) / 16.0, h.v);
}

// ------------------------------------------------------------------------- runtime integration

constexpr float kInf = std::numeric_limits<float>::infinity();

void test_wire_thresholds() {
    // Rounded down, by less than one FP32 step, and monotone.
    for (int n = 0; n < 200000; ++n) {
        const double s = static_cast<double>(gauss()) * std::pow(10.0, static_cast<double>(rng() % 60) - 25.0);
        const float w = g16::wire_threshold(s);
        CHECK(static_cast<double>(w) <= s && static_cast<double>(std::nextafter(w, kInf)) > s);
        CHECK(g16::wire_threshold(std::nextafter(s, 1e300)) >= w);
    }
    for (float f : {0.0f, 1.0f, -3.5f, 1e-40f, -1e-40f, 3e38f}) CHECK(g16::wire_threshold(static_cast<double>(f)) == f);
    CHECK(g16::wire_threshold(g16::kNoScore) == -kInf); // no finite seed on this rank
    CHECK(g16::wire_threshold(std::nan("")) == -kInf);
    CHECK(g16::wire_threshold(1e39) == std::numeric_limits<float>::max());
    CHECK(static_cast<double>(g16::wire_threshold(-3e38)) <= -3e38);
}

// Every rank merges the same gathered bytes. All get the maximum, wherever it was sent from. The buffer always has
// four rows: with three ranks nobody writes the last one, so what lies there must not matter.
template <int RANKS>
void test_merge() {
    for (int rows = 1; rows <= g16::kMaxWideRows; ++rows) {
        CHECK(g16::threshold_bytes(rows) == static_cast<size_t>(rows) * 4u);
        std::vector<std::vector<double>> own(RANKS, std::vector<double>(static_cast<size_t>(rows)));
        std::vector<float> gathered(static_cast<size_t>(g16::kRanks * rows), std::nanf(""));
        for (int m = 0; RANKS == 3 && m < rows; ++m) gathered[static_cast<size_t>(3 * rows + m)] = m % 2 ? kInf : 1e30f;
        for (int r = 0; r < RANKS; ++r) for (int m = 0; m < rows; ++m) {
            const bool none = rng() % 5 == 0;
            own[static_cast<size_t>(r)][static_cast<size_t>(m)] = none ? g16::kNoScore : 20.0 * static_cast<double>(gauss());
        }
        for (int r = 0; r < RANKS; ++r) for (int m = 0; m < rows; ++m) { // layout of the ring all-gather
            const float w = g16::wire_threshold(own[static_cast<size_t>(r)][static_cast<size_t>(m)]);
            std::memcpy(reinterpret_cast<char*>(gathered.data()) + static_cast<size_t>(r) * g16::threshold_bytes(rows) + 4 * m, &w, 4);
        }
        for (int m = 0; m < rows; ++m) {
            double best = g16::kNoScore;
            for (const auto& o : own) best = std::max(best, o[static_cast<size_t>(m)]);
            float cut[RANKS];
            for (int r = 0; r < RANKS; ++r) {
                const double t = g16::merge_threshold<RANKS>(own[static_cast<size_t>(r)][static_cast<size_t>(m)], gathered.data(), rows, m);
                CHECK(t <= best && t >= own[static_cast<size_t>(r)][static_cast<size_t>(m)]);
                cut[r] = cert::d2f_rd(std::max(t, -3e38)); // the filter compares in FP32, rounded down
                CHECK(cut[r] == cut[0]);
            }
            if (best > g16::kNoScore) CHECK(cut[0] == g16::wire_threshold(best));
        }
    }
    const float bad[g16::kRanks] = {std::nanf(""), -kInf, 2.0f, RANKS == 4 ? -kInf : 7.0f};
    CHECK(g16::merge_threshold<RANKS>(g16::kNoScore, bad, 1, 0) == 2.0 && g16::merge_threshold<RANKS>(5.0, bad, 1, 0) == 5.0);
    std::printf("thresholds: rounded down, all %d ranks merge to the same cut for M = 1..64\n", RANKS);
}

// First row of a rank. Three shards are uneven like the real ones: the last is one tile shorter if needed.
int first_row(int v, int ranks, int rank) { return std::min(v, (v / 8 + ranks - 1) / ranks * 8 * rank); }

// All ranks as the runtime runs them: own seeds, exchange, own screen, own best row, then the
// (score, smaller id) reduction of the ring argmax. Rows, seeds and temperatures differ per row of X.
template <int RANKS = g16::kRanks>
void test_ranks(const Problem& p, int rows, const char* name, const std::vector<float>& temps, bool exchange) {
    const Head& h = p.head;
    const auto first = [&](int r) { return first_row(h.v, RANKS, r); };
    const int tiles = (rows + 15) / 16;
    std::vector<Out> y1, y2; // [vocabulary tile][tile of X]
    for (int tile = 0; tile < h.v / 8; ++tile) {
        std::array<const uint8_t*, 8> a, b;
        for (int c = 0; c < 8; ++c) {
            a[static_cast<size_t>(c)] = h.coarse.data() + static_cast<size_t>(tile) * g16::kTileBytes;
            b[static_cast<size_t>(c)] = h.residual.data() + static_cast<size_t>(tile * 8 + c) * g16::kRowBytes;
        }
        for (int j = 0; j < tiles; ++j) {
            const auto xf = fragments(p.x, std::min(16, rows - 16 * j), 16 * j);
            y1.push_back(scan(xf, a, true));
            y2.push_back(scan(xf, b, false));
        }
    }
    struct RowOf {
        double inv_t; bool greedy; uint64_t seed, pos; const float* x; float xn;
    };
    std::vector<RowOf> row;
    for (int m = 0; m < rows; ++m) {
        const float t = temps[static_cast<size_t>(m) % temps.size()];
        const float* x = p.x.data() + static_cast<size_t>(m) * K;
        row.push_back({t <= 0.0f ? 1.0 : 1.0 / static_cast<double>(t), t <= 0.0f, 31u + static_cast<uint64_t>(m / 4), 500u + static_cast<uint64_t>(m), x,
                       cert::f32_next_up(static_cast<float>(norm(x)))});
    }
    const auto exact = [&](int m, int v) {
        const RowOf& q = row[static_cast<size_t>(m)];
        const double l = exact_dot(q.x, h.w.data() + static_cast<size_t>(v) * K);
        return q.greedy ? l : std::fma(l, q.inv_t, cert::gumbel_exact_from_bits52(cert::philox_bits52(q.seed, q.pos, static_cast<uint32_t>(v))));
    };
    const auto upper = [&](int m, int v, bool both, float& mid) {
        const RowOf& q = row[static_cast<size_t>(m)];
        const size_t t = static_cast<size_t>(v / 8 * tiles + m / 16), c = static_cast<size_t>(v % 8), r = static_cast<size_t>(m % 16);
        const float y = both ? y1[t][r][c] + y2[t][r][c] : y1[t][r][c];
        float glb = 0.0f, gub = 0.0f, lb = 0.0f, ub = 0.0f;
        if (!q.greedy) cert::gumbel_bounds_from_bits52(cert::philox_bits52(q.seed, q.pos, static_cast<uint32_t>(v)), glb, gub);
        cert::certified_score_bounds_f32(y, (both ? h.bound2 : h.bound1)[static_cast<size_t>(v)], q.xn, q.greedy,
                                         q.greedy ? 1.0f : cert::d2f_rd(q.inv_t), q.greedy ? 1.0f : cert::d2f_ru(q.inv_t), glb, gub, lb, ub, mid);
        return ub;
    };

    std::vector<double> own(static_cast<size_t>(RANKS * rows), g16::kNoScore);
    std::vector<float> gathered(static_cast<size_t>(g16::kRanks * rows), 1e30f); // rows of missing ranks stay garbage
    for (int r = 0; r < RANKS; ++r) for (int m = 0; m < rows; ++m) {
        std::vector<Scored> mids;
        for (int v = first(r); v < first(r + 1); ++v) {
            float mid = 0.0f;
            upper(m, v, false, mid);
            mids.push_back({mid, v});
        }
        std::partial_sort(mids.begin(), mids.begin() + g16::kSeeds, mids.end(), better);
        double& best = own[static_cast<size_t>(r * rows + m)];
        for (int i = 0; i < g16::kSeeds; ++i) best = std::max(best, exact(m, mids[static_cast<size_t>(i)].second));
        gathered[static_cast<size_t>(r * rows + m)] = g16::wire_threshold(best);
    }

    int survivors = 0, empty = 0;
    for (int m = 0; m < rows; ++m) {
        Scored dense{g16::kNoScore, 0}, got = dense;
        for (int v = 0; v < h.v; ++v) if (const Scored s{exact(m, v), v}; v == 0 || better(s, dense)) dense = s;
        for (int r = 0; r < RANKS; ++r) {
            const double mine = own[static_cast<size_t>(r * rows + m)];
            const float cut = cert::d2f_rd(exchange ? g16::merge_threshold<RANKS>(mine, gathered.data(), rows, m) : mine);
            Scored local{g16::kNoScore, first(r)}; // what the final kernel writes without a survivor
            for (int v = first(r); v < first(r + 1); ++v) {
                float mid = 0.0f;
                if (!(upper(m, v, false, mid) >= cut) || !(upper(m, v, true, mid) >= cut)) continue;
                ++survivors;
                if (const Scored s{exact(m, v), v}; better(s, local)) local = s;
            }
            if (local.first == g16::kNoScore) ++empty;
            if (!exchange) { // then the result of every single rank is exact too
                Scored want{g16::kNoScore, 0};
                for (int v = first(r); v < first(r + 1); ++v) if (const Scored s{exact(m, v), v}; better(s, want)) want = s;
                CHECK(local == want);
            }
            if (r == 0 || better(local, got)) got = local;
        }
        CHECK(std::memcmp(&got.first, &dense.first, sizeof(double)) == 0 && got.second == dense.second);
        CHECK(!ds41::numeric_guard::score_faulted(got.first));
    }
    CHECK(exchange || empty == 0);
    std::printf("%d ranks: M=%-2d %-7s %s: exact, %.1f survivors per row, %d of %d rank rows without one\n", RANKS, rows, name,
                exchange ? "common threshold" : "own thresholds  ", static_cast<double>(survivors) / rows, empty, rows * RANKS);
}

void test_head_choice() {
    using g16::HeadPath;
    g16::HeadCaps on; // DS41_LMHEAD_G16=1 (default) after startup: no INT8 table
    on.bf16_head = on.certified = on.g16 = true;
    on.int8_max_m = 64;
    g16::HeadCaps on8 = on;
    on8.int8 = true;
    g16::HeadCaps off = on8;
    off.g16 = false;
    for (int rows = 0; rows <= 200; ++rows) {
        const bool g = rows >= 1 && rows <= 16, wide = rows > 16 && rows <= 64;
        CHECK(g16::select_head_path(rows, false, on) == (g ? HeadPath::kG16 : HeadPath::kDense));
        CHECK(g16::select_head_path(rows, false, on8) == (g ? HeadPath::kG16 : wide ? HeadPath::kInt8 : HeadPath::kDense));
        CHECK(g16::select_head_path(rows, false, off) == (g || wide ? HeadPath::kInt8 : HeadPath::kDense));
        // The INT8 table is fetched exactly for the passes that then use it.
        CHECK(g16::wants_int8_fallback(rows, false, on) == wide);
        CHECK(!g16::wants_int8_fallback(rows, false, on8) && !g16::wants_int8_fallback(rows, false, off));
        // logprobs, block verification, grammar masks: dense logits, whatever is resident
        for (const auto& c : {on, on8, off}) {
            CHECK(g16::select_head_path(rows, true, c) == HeadPath::kDense && !g16::wants_int8_fallback(rows, true, c));
            g16::HeadCaps no_bf16 = c, not_certified = c;
            no_bf16.bf16_head = false;
            not_certified.certified = false;
            for (const auto& d : {no_bf16, not_certified}) {
                CHECK(g16::select_head_path(rows, false, d) == HeadPath::kDense && !g16::wants_int8_fallback(rows, false, d));
            }
        }
    }
    // DS41_LMHEAD_G16_MAX_M: 64 by default, 16 unless it is a number from 17 to 64. Up to the limit the
    // INT8 table is not fetched.
    CHECK(g16::parse_max_rows(nullptr) == g16::kMaxWideRows && g16::parse_max_rows("") == g16::kMaxWideRows && g16::kMaxWideRows == 64);
    for (const char* v : {"0", "1", "15", "16", "65", "128", "-32", "+32", " 32", "32 ", "32x", "on"}) {
        CHECK(g16::parse_max_rows(v) == g16::kMaxRows);
    }
    CHECK(g16::parse_max_rows("17") == 17 && g16::parse_max_rows("32") == 32 && g16::parse_max_rows("64") == 64);
    for (int cap : {17, 32, 48, 64}) for (int rows = 1; rows <= 200; ++rows) {
        g16::HeadCaps c = on;
        c.int8_max_m = 96;
        c.g16_max_rows = cap;
        CHECK(g16::select_head_path(rows, false, c) == (rows <= cap ? HeadPath::kG16 : HeadPath::kDense));
        CHECK(g16::wants_int8_fallback(rows, false, c) == (rows > cap && rows <= 96));
        CHECK(g16::select_head_path(rows, true, c) == HeadPath::kDense);
    }
    CHECK(g16::parse_scan_warps(nullptr) == 16 && g16::parse_scan_warps("") == 16 && g16::parse_scan_warps("16") == 16);
    CHECK(g16::parse_scan_warps("24") == 24 && g16::parse_scan_warps("8") == 8 && g16::parse_scan_warps("12") == 16);
    for (int warps : {8, 16, 24}) CHECK(warps <= g16::kMaxScanWarps);
    // On by default, but only for the head of a cluster of three or four ranks. An explicit "1" is not dropped silently.
    for (const char* v : {static_cast<const char*>(nullptr), ""}) {
        CHECK(g16::parse_enabled(v) && g16::wants_planes(v, true) && !g16::wants_planes(v, false));
    }
    CHECK(g16::parse_enabled("1") && g16::wants_planes("1", true) && g16::wants_planes("1", false));
    for (const char* v : {"0", "2", "10", "on", " 1"}) {
        CHECK(!g16::parse_enabled(v) && !g16::wants_planes(v, true) && !g16::wants_planes(v, false));
    }
    std::puts("head choice: g16 for M <= 16, INT8 above, dense for logits, off = unchanged");
}

// Which head shards have kernels, and which one a rank must have across W in {1, 2, 3, 4}.
void test_shards() {
    CHECK(g16::kVocabLocal == 32320 && g16::kVocabRows2 == 64640 && g16::kVocabRows1 == 129280);
    CHECK(g16::vocab_rows3(0) == 43104 && g16::vocab_rows3(1) == 43104 && g16::vocab_rows3(2) == 43072);
    CHECK(g16::vocab_rows3(0) + g16::vocab_rows3(1) + g16::vocab_rows3(2) == ds41::kVocabSize);
    for (int v : {32320, 43104, 43072, 64640, 129280}) CHECK(g16::shard_supported(v) && v % g16::kTileRows == 0);
    for (int v : {0, -1, 8, 32312, 32328, 43064, 43080, 43096, 43112, 64632, 64648, 129272}) CHECK(!g16::shard_supported(v));
    for (int r = 0; r < 4; ++r) CHECK(g16::shard_fits(r, 4, 32320) && !g16::shard_fits(r, 4, 43104) && !g16::shard_fits(r, 4, 43072));
    for (int r = 0; r < 3; ++r) {
        CHECK(g16::shard_fits(r, 3, r == 2 ? 43072 : 43104) && !g16::shard_fits(r, 3, r == 2 ? 43104 : 43072)); // not the shard of another rank
        CHECK(!g16::shard_fits(r, 3, 129280));
    }
    CHECK(!g16::shard_fits(3, 3, 43072) && !g16::shard_fits(-1, 3, 43104));
    for (int r = 0; r < 2; ++r) CHECK(g16::shard_fits(r, 2, 64640) && !g16::shard_fits(r, 2, 43104) && !g16::shard_fits(r, 2, 32320));
    CHECK(!g16::shard_fits(2, 2, 64640));
    CHECK(g16::shard_fits(0, 1, 129280) && !g16::shard_fits(1, 1, 129280) && !g16::shard_fits(0, 1, 64640));
    std::puts("shards: canonical W=1 (129,280), W=2 (64,640), W=3 (43,104/43,072), W=4 (32,320) rows");
}

void test_memory(int rows) {
    const size_t v = static_cast<size_t>(rows);
    CHECK(g16::survivor_ints(rows) <= 16u * v);
    if (rows == 32320) CHECK(g16::table_bytes(rows) == 186421760u && g16::int8_table_bytes(rows) == 165866240u);
    if (rows == 43104) CHECK(g16::table_bytes(rows) == 248623872u && g16::int8_table_bytes(rows) == 221209728u);
    const size_t net = v * 648u;
    CHECK(g16::table_bytes(rows) - g16::int8_table_bytes(rows) + g16::draft_scale_bytes(rows) == net); // net per rank without the INT8 table
    CHECK(g16::table_bytes(rows) == net + v * g16::kHidden); // net once it is back
    for (int sms : {1, 20, 48, 132}) {
        const g16::ScratchLayout s = g16::scratch_layout(rows, sms);
        const size_t cells = 16u * v, ends[] = {s.cand, s.y1, s.ub1, s.bytes};
        const size_t begins[] = {s.scores, s.cand, s.y1, s.ub1};
        const size_t need[] = {cells * 8, 16u * static_cast<size_t>(sms) * 24u * 8u, cells * 4, cells * 4};
        for (int i = 0; i < 4; ++i) CHECK(begins[i] % 16 == 0 && ends[i] - begins[i] >= need[i]); // disjoint, in order
        CHECK(s.bytes <= 64u * v * 8u); // smallest scratch of the INT8 head
    }
    // 17 to 64 rows: y1 and ub1 fill the smallest scratch, the exact scores overlay both.
    for (int sms : {1, 20, 48, 100}) {
        const g16::WideLayout s = g16::wide_layout(rows, sms);
        const size_t cells = 64u * v;
        CHECK(s.y1 == 0 && s.ub1 == cells * 4 && s.scratch_bytes == cells * 8 && s.scores == 0);
        const size_t begins[] = {s.masks1, s.masks2, s.cand, s.ids1, s.ids2}, ends[] = {s.masks2, s.cand, s.ids1, s.ids2, s.survivor_bytes};
        const size_t need[] = {v * 8, v * 8, 64u * static_cast<size_t>(sms) * 24u * 8u, v * 4, v * 4};
        for (int i = 0; i < 5; ++i) CHECK(begins[i] % 8 == 0 && ends[i] - begins[i] >= need[i]);
        CHECK(g16::buffers_fit(rows, sms, 64, cells * 8, 16u * v * 4) && !g16::buffers_fit(rows, sms, 64, cells * 8 - 1, 16u * v * 4));
        CHECK(!g16::buffers_fit(rows, sms, 17, cells * 8, s.survivor_bytes - 1));
        const size_t narrow = g16::scratch_layout(rows, sms).bytes, ints = g16::survivor_ints(rows);
        CHECK(g16::buffers_fit(rows, sms, 16, narrow, ints * 4));
        CHECK(!g16::buffers_fit(rows, sms, 16, narrow - 1, ints * 4) && !g16::buffers_fit(rows, sms, 16, narrow, ints * 4 - 1));
    }
    if (rows == 32320) CHECK(!g16::buffers_fit(rows, 132, 64, 64u * v * 8u, 16u * v * 4u)); // a larger GPU is refused, not overrun
    // Buffers sized for the shard of four ranks must not pass for one of three.
    if (rows != 32320) CHECK(!g16::buffers_fit(rows, 48, 64, 64u * 32320u * 8u, 16u * 32320u * 4u));
    std::printf("memory, %d tokens: +%zu B per rank without the INT8 table, +%zu B with it, shared scratch\n", rows, net, g16::table_bytes(rows));
}

} // namespace

int main() {
    test_codec();
    test_layout();
    const Problem plain = make_problem(256, false), spiky = make_problem(64, true);
    test_bounds(plain);
    test_bounds(spiky);
    test_adversarial_bounds();
    for (float t : {0.0f, 0.7f, 1.0f}) {
        test_screen(plain, 4, t, 1);
        test_screen(plain, 4, t, 8);
        test_screen(spiky, 1, t, 1);
    }
    test_wire_thresholds();
    test_merge<4>();
    test_merge<3>();
    test_head_choice();
    test_shards();
    for (int rows : {32320, 43104, 43072}) test_memory(rows);
    for (int rows : {1, 4, 16}) for (bool exchange : {false, true}) {
        test_ranks(plain, rows, "T=0", {0.0f}, exchange);
        test_ranks(plain, rows, "T=1", {1.0f}, exchange);
        test_ranks(plain, rows, "mixed T", {0.0f, 1.0f, 0.3f, 2.0f}, exchange);
        test_ranks<3>(plain, rows, "mixed T", {0.0f, 1.0f, 0.3f, 2.0f}, exchange);
    }
    test_ranks(spiky, 16, "T=1", {1.0f}, true);
    test_ranks<3>(spiky, 16, "T=1", {1.0f}, true);
    const Problem wide = make_problem(64, false, 64);
    for (int rows : {17, 33, 64}) {
        test_ranks(wide, rows, "mixed T", {0.0f, 1.0f, 0.3f, 2.0f}, true);
        test_ranks<3>(wide, rows, "mixed T", {0.0f, 1.0f, 0.3f, 2.0f}, true);
    }
    std::puts("test_lmhead_g16_host: PASS");
}
