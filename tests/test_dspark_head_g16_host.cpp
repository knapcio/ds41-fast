// Host checks of include/ds41_dspark_head_g16.hpp: the switch, the sizes, the selection rule and the
// layout of the draft rows in the wide scan. The kernels run in tests/test_dspark_prep_g16_gpu.cu.
#include "ds41_dspark_head_g16.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace dg  = ds41::dspark_g16;
namespace g16 = ds41::lmhead_g16;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace {

void switch_and_sizes() {
    for (int w = 1; w <= 4; ++w) {
        for (const char* v : {"0", "2", "01", "1 ", "on", "true"}) CHECK(!dg::parse_enabled(v, w));
        for (const char* v : {static_cast<const char*>(nullptr), ""}) CHECK(dg::parse_enabled(v, w) == (w <= 2));
        CHECK(dg::parse_enabled("1", w));
        unsetenv("DS41_DSPARK_HEAD_G16");
        CHECK(dg::env_enabled(w) == (w <= 2));
        setenv("DS41_DSPARK_HEAD_G16", "0", 1);
        CHECK(!dg::env_enabled(w));
        setenv("DS41_DSPARK_HEAD_G16", "1", 1);
        CHECK(dg::env_enabled(w));
    }
    unsetenv("DS41_DSPARK_HEAD_G16");

    static_assert(dg::kMaxRows == 56, "64 rows and more did not pay on a GB10");
    CHECK(!dg::can_launch(0, g16::kVocabLocal, g16::kHidden) && !dg::can_launch(dg::kMaxRows + 1, g16::kVocabLocal, g16::kHidden));
    CHECK(!dg::use_for_draft(dg::kMaxRows + 1, g16::kVocabLocal, g16::kHidden, false));
    CHECK(dg::can_launch(5, g16::kVocabRows1, g16::kHidden) && dg::can_launch(5, g16::kVocabRows2, g16::kHidden));
    CHECK(!dg::can_launch(5, 16384, g16::kHidden) && !dg::can_launch(5, g16::kVocabLocal, 4096));
    for (int m = 1; m <= dg::kMaxRows; ++m) {
        CHECK(dg::can_launch(m, g16::kVocabLocal, g16::kHidden));
        // Exact Token/Block verification reads the draft logits, so it keeps the INT8 head at every size.
        CHECK(dg::use_for_draft(m, g16::kVocabLocal, g16::kHidden, false) && !dg::use_for_draft(m, g16::kVocabLocal, g16::kHidden, true));
        const int tile = dg::tile_rows(m), cap = dg::refine_cap(m);
        CHECK(tile >= m && (tile == 8 || tile % 16 == 0) && tile - m < 16);
        CHECK(dg::scan_smem(tile) <= 96 * 1024 && dg::scan_smem(tile) <= dg::kMaxSmem); // GB10 allows 99 KiB per CTA
        // The scan must see every row of X: 16 rows and less in one piece, more in parts of whole chunk pairs.
        CHECK(tile <= 16 || g16::kSupers % (2 * dg::wide_parts(tile)) == 0);
        CHECK(tile <= 16 || dg::scan_smem(tile) * dg::wide_parts(tile) == static_cast<size_t>(tile) * g16::kHidden * 2);
        CHECK(cap % 8 == 0 && cap >= 8 && cap <= dg::kMaxCap);
        CHECK(static_cast<size_t>(m) * cap * sizeof(int32_t) <= dg::kCandBytes);
        CHECK((m <= dg::kGemvRows) == (cap == dg::kCapSmall)); // the caps change with the arithmetic
    }
}

// Every BF16 pair of the draft rows lands where lane and k16 step of mma.m16n8k16 read it.
void wide_layout() {
    for (int tile = 32; tile <= dg::tile_rows(dg::kMaxRows); tile += 16) {
        const int tiles = tile / 16, per_row = g16::kHidden / 8 / dg::wide_parts(tile); // uint4 of one row and part
        std::vector<int> smem(dg::scan_smem(tile) / 4, -1);
        for (int m = 0; m < tile; ++m)
            for (int col = 0; col < per_row; ++col) // as load_x in g16d_scan_wide_kernel
                for (int p = 0; p < 4; ++p) {
                    const int at = g16::xfrag_index(4, m & 15, (col >> 1) * tiles + (m >> 4), col & 1, 0) + 4 * p;
                    CHECK(at >= 0 && at < static_cast<int>(smem.size()) && smem[at] == -1);
                    smem[at] = m * per_row * 4 + col * 4 + p;
                }
        for (int step = 0; step < per_row / 2; ++step)
            for (int k = 0; k < tiles; ++k)
                for (int lane = 0; lane < 32; ++lane)
                    for (int reg = 0; reg < 4; ++reg) { // a0..a3 of the PTX ISA
                        const int row = 16 * k + (lane >> 2) + 8 * (reg & 1), pair = 8 * step + (lane & 3) + 4 * (reg >> 1);
                        CHECK(smem[static_cast<size_t>((step * tiles + k) * 128 + lane * 4 + reg)] == row * per_row * 4 + pair);
                    }
    }
}

// The rule of g16d_select_kernel on the host.
std::vector<int> select(const std::vector<float>& y, int cap) {
    float hi = -std::numeric_limits<float>::infinity(), lo = -hi;
    for (float f : y) if (std::isfinite(f)) { hi = std::max(hi, f); lo = std::min(lo, f); }
    const float s = dg::bin_scale(hi, lo);
    std::vector<int> h(dg::kBins), out;
    for (float f : y) if (std::isfinite(f)) ++h[static_cast<size_t>(dg::bin_of(f, hi, s))];
    const int cut = dg::leading_bins(h.data(), cap);
    for (size_t v = 0; v < y.size(); ++v) if (std::isfinite(y[v]) && dg::bin_of(y[v], hi, s) < cut) out.push_back(static_cast<int>(v));
    return out;
}

void selection() {
    std::mt19937 rng(41);
    std::normal_distribution<float> gauss(0.0f, 2.5f);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    double kept = 0;
    int n = 0;
    for (int trial = 0; trial < 60; ++trial) {
        std::vector<float> y(g16::kVocabLocal);
        for (float& f : y) f = gauss(rng) - 4.0f;
        for (int i = 0; i < 12; ++i) y[rng() % y.size()] = 14.0f + 0.5f * static_cast<float>(i); // a head of clear winners
        if (trial % 3 == 1) { y[7] = nan; y[8] = inf; y[9] = -inf; }
        for (int cap : {dg::kCapWide, dg::kCapMid, dg::kCapSmall, dg::kMaxCap}) {
            const auto ids = select(y, cap);
            CHECK(!ids.empty() && static_cast<int>(ids.size()) <= cap);
            // A prefix of the ranking: nothing outside beats anything inside.
            float worst = inf, best_out = -inf;
            std::vector<char> in(y.size());
            for (int v : ids) { in[static_cast<size_t>(v)] = 1; worst = std::min(worst, y[static_cast<size_t>(v)]); }
            for (size_t v = 0; v < y.size(); ++v) if (!in[v] && std::isfinite(y[v])) best_out = std::max(best_out, y[v]);
            CHECK(best_out <= worst);
            kept += static_cast<double>(ids.size()) / cap;
            ++n;
        }
        // Same scores in another order: the same tokens.
        std::vector<int> perm(y.size());
        for (size_t v = 0; v < perm.size(); ++v) perm[v] = static_cast<int>(v);
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<float> z(y.size());
        for (size_t v = 0; v < z.size(); ++v) z[v] = y[static_cast<size_t>(perm[v])];
        std::vector<int> a = select(y, 128), b;
        for (int v : select(z, 128)) b.push_back(perm[static_cast<size_t>(v)]);
        std::sort(b.begin(), b.end());
        CHECK(a == b);
    }
    CHECK(kept / n > 0.75); // the bins are fine enough to use most of the capacity

    // Degenerate rows select nothing and do not overflow: the scan's scores stay as they are.
    CHECK(select(std::vector<float>(4096, 1.5f), 64).empty());
    CHECK(select(std::vector<float>(4096, nan), 64).empty());
    CHECK(dg::bin_scale(-inf, inf) == 0.0f && dg::bin_scale(3.0e38f, -3.0e38f) == 0.0f && dg::bin_scale(1.0f, 1.0f) == 0.0f);
    CHECK(dg::bin_of(nan, 1.0f, 10.0f) == dg::kBins - 1 && dg::bin_of(-3.0e38f, 3.0e38f, 1.0f) == dg::kBins - 1);
    // More ties at the top than fit: none of them, rather than an arbitrary part.
    std::vector<float> ties(4096, 0.0f);
    for (int i = 0; i < 100; ++i) ties[static_cast<size_t>(40 * i)] = 9.0f;
    CHECK(select(ties, 64).empty() && select(ties, 128).size() == 100);
}

} // namespace

int main() {
    switch_and_sizes();
    wide_layout();
    selection();
    std::printf("test_dspark_head_g16_host: PASS (plane %.2f MB, ids %.0f KB)\n", dg::kPlaneBytes * 1e-6, dg::kCandBytes / 1024.0);
    return 0;
}
