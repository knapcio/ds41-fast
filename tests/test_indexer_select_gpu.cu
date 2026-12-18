// GB10 / CUDA 13. Run with make test-indexer-select-gpu.
// The candidate and L20 block selectors against a CPU reference on adversarial ordinals:
// top-K by (score, lower index), ascending output, forced final block.
#include "ds41_csa2_longctx.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

using namespace ds41;
using namespace ds41::longctx;
namespace {
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
#define CUDA(x) CHECK((x) == cudaSuccess)
template<class T> T* buffer(size_t n) {
    T* p;
    CUDA(cudaMallocManaged(&p, n * sizeof(T)));
    std::memset(p, 0, n * sizeof(T));
    return p;
}
uint32_t ord(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return cand::ordinal(b);
}
float bits(uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

std::mt19937 rng(1214);
std::normal_distribution<float> normal;
using Score = std::function<float(int i, int n)>;
struct Case { const char* name; Score at; };
const std::vector<Case> cases{
    {"normal", [](int, int) { return normal(rng); }},
    {"lognormal", [](int, int) { return std::exp(normal(rng)); }},
    {"all zero, mixed sign", [](int i, int) { return i & 1 ? -0.f : 0.f; }},
    {"all -inf", [](int, int) { return -INFINITY; }},
    {"NaN and -inf", [](int i, int) { return i % 3 ? -INFINITY : NAN; }},
    {"all +inf", [](int, int) { return INFINITY; }},
    {"negative", [](int, int) { return -1.f - float(rng() % 9); }},
    {"few levels", [](int, int) { return float(int(rng() % 41) - 20); }},
    {"bf16-like ties", [](int, int) { return bits(uint32_t(0x3f80 + rng() % 64) << 16); }},
    {"one low digit", [](int, int) { return bits(0x3f800000u + rng() % 900); }},
    {"one middle digit", [](int, int) { return bits(0x3f800000u + (rng() % 1500 << 10)); }},
    {"511 above, rest tied", [](int i, int n) { return i >= n - 511 ? 2.f : 1.f; }},
    {"512 above, rest tied", [](int i, int) { return i < 512 ? 2.f : 1.f; }},
    {"513 tied at the end", [](int i, int n) { return i >= n - 513 ? 2.f : bits(0x3fffffffu); }},
    {"ties across the cut", [](int i, int) { return i % 37 == 0 ? 3.f : (i % 5 == 0 ? 2.f : 1.f); }},
    {"ascending", [](int i, int) { return float(i); }},
    {"descending", [](int i, int) { return -float(i); }},
    {"one hot stripe", [](int i, int) { return (i >> 8) % 4 == 1 ? 5.f + normal(rng) : normal(rng); }},
    {"cold sample stripes", [](int i, int) { return (i >> 8) % 4 == 1 ? -5.f : normal(rng); }},
    {"sparse finite", [](int i, int) { return i % 64 ? -INFINITY : normal(rng); }},
};

std::vector<int> best(const std::vector<uint32_t>& s, int k) {
    std::vector<int> o(s.size());
    std::iota(o.begin(), o.end(), 0);
    k = std::min<int>(k, o.size());
    std::partial_sort(o.begin(), o.begin() + k, o.end(), [&](int x, int y) { return s[x] != s[y] ? s[x] > s[y] : x < y; });
    o.resize(k);
    return o;
}

void candidates(cudaStream_t stream) {
    constexpr int R = cand::radix_rows;
    auto *a = buffer<uint32_t>(cand::plane_words + 1), *b = buffer<uint32_t>(cand::plane_words + 1);
    auto *blocks = buffer<int>(R * kCandidateTopKBlocks), *counts = buffer<int>(R), *pos = buffer<int>(R);
    auto *top = buffer<int>(R * kIndexTopK + 1), *n = buffer<int>(R + 1);
    const int lengths[] = {1, 511, 512, 513, 514, 768, 4096, 8191, 8193, 16383, 16384, 16385, 16391, 65536, 262139, kMaxCtx};
    int checked = 0;
    for (const auto& c : cases) for (int shift = 0; shift < 3; ++shift) {
        std::vector<std::vector<int>> want(R);
        // Stale scratch above the visible prefix must not matter.
        std::fill_n(a, cand::plane_words + 1, ~0u);
        std::fill_n(b, cand::plane_words + 1, ~0u);
        std::fill_n(top, R * kIndexTopK + 1, -7);
        for (int r = 0; r < R; ++r) {
            const int len = lengths[(r + shift * 5) % std::size(lengths)];
            int* row = blocks + r * kCandidateTopKBlocks;
            pos[r] = len - 1;
            counts[r] = 0;
            if (len >= cand::max_keys) {
                const int last = (len - 1) / 8;
                std::vector<int> o(last);
                std::iota(o.begin(), o.end(), 0);
                std::shuffle(o.begin(), o.end(), rng);
                // Fewer blocks survive when others are entirely -inf.
                const int keep = r % 7 == 3 ? 63 + r : kCandidateTopKBlocks - 1;
                o.resize(std::min<int>(keep, o.size()));
                std::sort(o.begin(), o.end());
                o.push_back(last);
                std::copy(o.begin(), o.end(), row);
                counts[r] = o.size();
            }
            const int visible = cand::visible(counts[r], len);
            std::vector<uint32_t> s(visible);
            for (int i = 0; i < visible; ++i) {
                s[i] = ord(c.at(i, visible));
                (i < cand::stride_a ? a[r * cand::stride_a + i] : b[r * cand::stride_b + i - cand::stride_a]) = s[i];
            }
            want[r] = best(s, kIndexTopK);
            for (int& i : want[r]) i = counts[r] ? row[i / 8] * 8 + i % 8 : i;
            std::sort(want[r].begin(), want[r].end());
        }
        for (int rows : {1, 2, 3, 4, 5, 6, 7, 8, R}) {
            std::fill_n(top, R * kIndexTopK + 1, -7);
            std::fill_n(n, R + 1, -7);
            launch_cand_select(a, b, blocks, counts, pos, 1, top, n, rows, stream);
            CUDA(cudaStreamSynchronize(stream));
            CHECK(n[rows] == -7 && top[rows * kIndexTopK] == -7);
            for (int r = 0; r < rows; ++r) {
                if (n[r] != int(want[r].size()) || !std::equal(want[r].begin(), want[r].end(), top + r * kIndexTopK)) {
                    std::fprintf(stderr, "candidate mismatch: %s, row %d, length %d\n", c.name, r, pos[r] + 1);
                    std::abort();
                }
                ++checked;
            }
        }
    }
    std::printf("candidate selector: %d rows, %zu score patterns PASS\n", checked, cases.size());
}

void l20(cudaStream_t stream) {
    constexpr int R = 8;
    LctxDecodeIndexerWorkspace ws{};
    ws.max_M = R;
    ws.max_c_len = kMaxCtx;
    ws.d_ord_scores = buffer<uint32_t>(size_t(R) * kMaxCtx);
    ws.d_hist0 = buffer<uint32_t>(R * kLctxRadixBins0);
    ws.d_out_cnt = buffer<int>(R);
    ws.d_blk_max = buffer<uint32_t>(size_t(R) * (kMaxCtx / kCandidateBlockSize));
    auto *pos = buffer<int>(R), *blocks = buffer<int>(R * kCandidateTopKBlocks + 1), *counts = buffer<int>(R + 1);
    const int lengths[] = {16383, 16384, 16385, 16392, 65536, 131072, 262139, 524289, kMaxCtx - 1, kMaxCtx};
    int checked = 0;
    for (size_t k = 0; k < cases.size(); ++k) {
        std::vector<std::vector<int>> want(R);
        for (int r = 0; r < R; ++r) {
            const int len = lengths[(k * 3 + r) % std::size(lengths)], last = (len - 1) / 8;
            pos[r] = len - 1;
            uint32_t* s = ws.d_ord_scores + size_t(r) * kMaxCtx;
            for (int i = 0; i < len; ++i) s[i] = ord(cases[k].at(i, len));
            std::fill(s + len, s + std::min(len + 64, kMaxCtx), ~0u);
            if (len < cand::max_keys) continue;
            std::vector<uint32_t> m(last + 1);
            for (int i = 0; i < len; ++i) m[i / 8] = std::max(m[i / 8], s[i]);
            m[last] = ~0u;
            want[r] = best(m, kCandidateTopKBlocks);
            want[r].erase(std::remove_if(want[r].begin(), want[r].end(), [&](int x) { return m[x] <= ord(-INFINITY); }), want[r].end());
            std::sort(want[r].begin(), want[r].end());
        }
        for (int rows : {1, 3, R}) {
            std::fill_n(blocks, R * kCandidateTopKBlocks + 1, -7);
            std::fill_n(counts, R + 1, -7);
            launch_l20_blocks(ws, pos, blocks, counts, rows, kCandidateSourceLayer, 1, stream);
            CUDA(cudaStreamSynchronize(stream));
            CHECK(counts[rows] == -7 && blocks[rows * kCandidateTopKBlocks] == -7);
            for (int r = 0; r < rows; ++r) {
                if (counts[r] != int(want[r].size()) || !std::equal(want[r].begin(), want[r].end(), blocks + r * kCandidateTopKBlocks)) {
                    std::fprintf(stderr, "L20 mismatch: %s, row %d, length %d\n", cases[k].name, r, pos[r] + 1);
                    std::abort();
                }
                ++checked;
            }
            for (int i = 0; i < R * kLctxRadixBins0; ++i) CHECK(ws.d_hist0[i] == 0);
            for (int i = 0; i < R; ++i) CHECK(ws.d_out_cnt[i] == 0);
        }
    }
    std::printf("L20 block selector: %d rows PASS\n", checked);
}
} // namespace

int main() {
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    candidates(stream);
    l20(stream);
}
