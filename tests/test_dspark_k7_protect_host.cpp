// tests/test_dspark_k7_protect_host.cpp — protected DSpark slots (`DS41_DSPARK_K7_PROTECT_MASK`)
//
// Checks the window word that carries the mask to rt_dspark_bidir_attn_kernel:
//   1. The flag is off by default and off means the exact v0.12.0 word.
//   2. Blocks of up to five rows never carry the mask.
//   3. For every block and per-request depth, the visible keys of each query are right.
//   4. A reference attention that walks keys like the kernel gives slots 0..4 of a K=6..8 block the
//      bits of a K=5 block, and leaves slots 5..7 unchanged.
//   5. The C1 pipeline seed writes the same word and nothing else depends on the flag.
//   6. The startup agreement changes only when the flag is on.
#include "ds41_c1_gpu_pipeline.cuh"
#include "ds41_predraft_compact.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ds41::predraft_p27d;

#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace {

constexpr const char* kFlag = "DS41_DSPARK_K7_PROTECT_MASK";
constexpr int kWindow = 128;
constexpr int kMaxK   = 8;

// v0.12.0 packing, kept here as the reference for "off".
int32_t legacy_pack(int count, int blk, int slot_k) {
    const int extent = std::max(5, slot_k);
    return slot_k > 0 && extent < blk ? count | (extent << 8) : count;
}

void test_flag() {
    unsetenv(kFlag);
    CHECK(env_dspark_k7_protect_mask()); // default since v0.13.0
    setenv(kFlag, "", 1);
    CHECK(env_dspark_k7_protect_mask());
    for (const char* v : {"0", "off", "false", "2", "10", "-1", " 1", "ON "}) {
        setenv(kFlag, v, 1);
        CHECK(!env_dspark_k7_protect_mask());
    }
    for (const char* v : {"1", "true", "yes", "on"}) {
        setenv(kFlag, v, 1);
        CHECK(env_dspark_k7_protect_mask());
    }
    unsetenv(kFlag);
}

void test_word() {
    for (int count = 1; count <= kWindow; ++count) {
        for (int blk = 1; blk <= kMaxK; ++blk) {
            for (int slot_k = 0; slot_k <= kMaxK; ++slot_k) {
                const int32_t off = pack_dspark_window(count, blk, slot_k);
                CHECK(off == legacy_pack(count, blk, slot_k));
                CHECK(off == pack_dspark_window(count, blk, slot_k, false));
                const int32_t on = pack_dspark_window(count, blk, slot_k, true);
                CHECK(on == (blk > 5 ? off | kDsparkWindowProtectBit : off));

                const DsparkWindow a = unpack_dspark_window(off, blk), b = unpack_dspark_window(on, blk);
                const int extent = slot_k > 0 && std::max(5, slot_k) < blk ? std::max(5, slot_k) : blk;
                CHECK(a.count == count && b.count == count);
                CHECK(a.extent == extent && b.extent == extent);
                CHECK(!a.protect && b.protect == (blk > 5));
                for (int q = 0; q < blk; ++q) {
                    CHECK(a.visible(q) == extent);
                    CHECK(b.visible(q) == (q < 5 ? std::min(extent, 5) : extent));
                    CHECK(b.visible(q) >= 1 && b.visible(q) <= blk);
                }
            }
        }
    }
}

// One head, float32, same key order as the kernel: window ring first, then the visible draft keys.
constexpr int kDim = 16;
using Vec = std::vector<float>;

Vec attend(const Vec& q, const Vec& win, int start, const Vec& draft, int32_t word, int blk, int q_stride) {
    const DsparkWindow w = unpack_dspark_window(word, blk);
    Vec out(static_cast<size_t>(q_stride) * kDim);
    for (int j = 0; j < q_stride; ++j) {
        const float* qj = q.data() + static_cast<size_t>(j) * kDim;
        float m = 0.25f, l = 1.0f, acc[kDim]{};
        const auto key = [&](const float* k) {
            float dot = 0.0f;
            for (int d = 0; d < kDim; ++d) dot = std::fma(qj[d], k[d], dot);
            const float mx = std::fmax(m, dot), eo = std::exp2(m - mx), en = std::exp2(dot - mx);
            l = std::fma(l, eo, en);
            for (int d = 0; d < kDim; ++d) acc[d] = std::fma(acc[d], eo, en * k[d]);
            m = mx;
        };
        for (int t = 0; t < w.count; ++t) key(win.data() + static_cast<size_t>((start + t) & (kWindow - 1)) * kDim);
        for (int t = 0; t < w.visible(j); ++t) key(draft.data() + static_cast<size_t>(t) * kDim);
        for (int d = 0; d < kDim; ++d) out[static_cast<size_t>(j) * kDim + static_cast<size_t>(d)] = acc[d] / l;
    }
    return out;
}

bool same(const Vec& a, const Vec& b, int from, int to) {
    const size_t off = static_cast<size_t>(from) * kDim, n = static_cast<size_t>(to - from) * kDim;
    return std::memcmp(a.data() + off, b.data() + off, n * sizeof(float)) == 0;
}

void test_attention() {
    std::mt19937 rng(7015);
    std::normal_distribution<float> g(0.0f, 0.5f);
    const auto fill = [&](int rows) { Vec v(static_cast<size_t>(rows) * kDim); for (float& x : v) x = g(rng); return v; };
    int moved = 0;
    for (int it = 0; it < 200; ++it) {
        const Vec q = fill(kMaxK), win = fill(kWindow), draft = fill(kMaxK);
        const int count = 1 + static_cast<int>(rng() % kWindow), start = static_cast<int>(rng() % kWindow);
        const Vec solo5 = attend(q, win, start, draft, pack_dspark_window(count, 5, 0, true), 5, 5);
        for (int blk = 6; blk <= kMaxK; ++blk) {
            const Vec off = attend(q, win, start, draft, pack_dspark_window(count, blk, 0, false), blk, blk);
            const Vec on  = attend(q, win, start, draft, pack_dspark_window(count, blk, 0, true), blk, blk);
            CHECK(same(on, solo5, 0, 5));  // slots 0..4 have their trained context
            CHECK(same(on, off, 5, blk));  // deeper slots are not touched
            moved += !same(on, off, 0, 5); // and the mask is not a no-op

            // A co-batched request of depth k keeps the bits of its own solo draft.
            for (int k = 1; k <= blk; ++k) {
                const int solo_blk = std::max(5, k);
                const Vec solo = attend(q, win, start, draft, pack_dspark_window(count, solo_blk, 0, true), solo_blk, solo_blk);
                const Vec mix  = attend(q, win, start, draft, pack_dspark_window(count, blk, k, true), blk, blk);
                CHECK(same(mix, solo, 0, solo_blk));
            }
            // mtp.2 demand pruning launches fewer queries per request. The query index does not change.
            for (int stride = 1; stride < blk; ++stride) {
                CHECK(same(attend(q, win, start, draft, pack_dspark_window(count, blk, 0, true), blk, stride), on, 0, stride));
            }
        }
    }
    CHECK(moved == 600);
}

void test_c1_pipeline_seed() {
    using namespace ds41::c1_pipe;
    for (int blk = 5; blk <= kMaxK; ++blk) {
        for (int valid : {1, 40, 127, 128}) {
            Plan p{};
            p.slot = 3;
            p.valid_window = valid;
            Packet r{};
            r.emitted = 1;
            r.tokens[0] = 77;
            r.kv_len = 1000;
            Slab off{}, on{};
            seed(p, r, blk, ds41::kDsparkNoiseTokenId, off);
            seed(p, r, blk, ds41::kDsparkNoiseTokenId, on, true);
            const int count = std::min(ds41::kSwaWindow, valid + 1);
            CHECK(off.win_count[0] == count);
            CHECK(on.win_count[0] == pack_dspark_window(count, blk, 0, true));
            on.win_count[0] = off.win_count[0];
            CHECK(std::memcmp(&on, &off, sizeof(Slab)) == 0); // nothing else depends on the flag
        }
    }
}

void test_startup_agreement() {
    const uint64_t d = 0x123456789ABCDEFULL;
    CHECK(fold_dspark_k7_protect_agreement(d, false) == d);
    CHECK(fold_dspark_k7_protect_agreement(d, true) != d);
    CHECK(fold_dspark_k7_protect_agreement(d, true) == fold_dspark_k7_protect_agreement(d, true));
}

} // namespace

int main() {
    test_flag();
    test_word();
    test_attention();
    test_c1_pipeline_seed();
    test_startup_agreement();
    std::printf("[PASS] test_dspark_k7_protect_host\n");
    return 0;
}
