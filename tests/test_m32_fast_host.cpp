// tests/test_m32_fast_host.cpp — DS41_DECODE_M32_FAST policy, dispatch and tile maps (host only).
// The GB10 byte comparison is tests/test_m32_fast_gpu.cu (`make test-m32-fast-gpu`).
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_decode_m32_fast.hpp"

#include <cstdio>
#include <cstdlib>
#include <utility>

using namespace ds41;
using decode_fused::DenseLoad;

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static void policy() {
    using namespace m32_fast;
    static_assert(kDefaultMask == 6u); // since v0.13.0: every bit except the per-expert MoE tile
    CHECK(parse(nullptr) == 6u && parse("") == 6u);
    for (int M = 1; M <= 64; ++M) {
        CHECK(!moe_tile8_on(kDefaultMask, M));
        CHECK(dense_wide_on(kDefaultMask, M) == (M >= 9 && M <= 32));
        CHECK(attn_pdl_on(kDefaultMask, M) == (M >= 17 && M <= 32));
    }
    for (char c = '0'; c <= '7'; ++c) {
        const char v[2] = {c, '\0'};
        CHECK(parse(v) == static_cast<unsigned>(c - '0') && recognised(v));
    }
    for (const char* v : {"8", "-1", "07", "7 ", " 7", "on", "0x7"}) CHECK(parse(v) == 0u && !recognised(v));
    CHECK(recognised(nullptr) && recognised(""));
    for (unsigned m = 0; m <= kAll; ++m) {
        for (int M = -1; M <= 200; ++M) {
            const bool mid = M >= 9 && M <= 32;
            CHECK(moe_tile8_on(m, M) == (mid && (m & 1u)));
            CHECK(dense_wide_on(m, M) == (mid && (m & 2u)));
            CHECK(attn_pdl_on(m, M) == (mid && M >= 17 && (m & 4u)));
        }
    }
}

// M <= 16 must not depend on the mask, and M >= 33 stays off.
static void pdl() {
    using namespace decode_fused;
    for (unsigned m = 0; m <= m32_fast::kAll; ++m) {
        for (int M = -1; M <= 64; ++M) {
            for (int over : {-1, 0, 1}) {
                const bool got = attn_pdl_enabled(M, over, m);
                if (M <= 16) CHECK(got == decode_pdl_enabled(M, over));
                else CHECK(got == (M <= 32 && (m & 4u) && over != 0 && (over > 0 || decode_pdl_env_enabled())));
            }
            CHECK(!(M > 16 && decode_pdl_enabled(M, 1)));
        }
    }
}

static void dense() {
    using namespace decode_fused;
    CHECK(dense_max_m(0) == 8 && dense_max_m(5) == 8 && dense_max_m(2) == 32 && dense_max_m(7) == 32);
    for (int M = 0; M <= 64; ++M) {
        for (auto mode : {DenseLoad::P12, DenseLoad::Async, DenseLoad::Wide}) {
            const auto off = dense_load_for(mode, M, 5120, 16, 16, 32, 8, dense_max_m(0));
            const auto on  = dense_load_for(mode, M, 5120, 16, 16, 32, 8, dense_max_m(2));
            CHECK(off == dense_load_for(mode, M, 5120, 16, 16, 32, 8));
            if (M <= 8 || M > 32) CHECK(on == off);
            else CHECK(off == DenseLoad::P12 && on == (mode == DenseLoad::Wide ? mode : DenseLoad::P12));
            // 16-byte aligned weights: Async exists only for M <= 8.
            if (M > 8) CHECK(dense_load_for(mode, M, 5120, 16, 16, 48, 8, 32) == DenseLoad::P12);
        }
    }
}

// Every MMA operand of the wide 9..32-row tile against the P12 form: A row and 16-byte
// column per lane, A scale row, and the weight bytes each lane ends up with.
static void dense_mma16_map() {
    using sharded::dense_vector_col;
    for (int step : {8, 16}) for (int rows16 : {1, 2}) for (int nwarps : {1, 4}) {
        for (int mw = 0; mw < rows16; ++mw) for (int nw = 0; nw < nwarps; ++nw) for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2, t = lane & 3;
            const int ar = mw * 16 + (lane & 15);
            CHECK(mw * 16 + (lane >> 2) + ((lane & 1) ? 8 : 0) == ((t & 1) ? mw * 16 + g + 8 : mw * 16 + g));
            for (int i = 0; i < step; ++i) {
                const int ac = dense_vector_col(ar, i * 2 + (lane >> 4), false);
                CHECK(ac == ((i * 2 + (lane >> 4)) ^ (ar & 7)) && ac < step * 2);
                // P12 reads word t of vectors (row nw*8+g, column 2i / 2i+1). ldmatrix.x2 returns
                // the same row and word from the lanes that address them.
                for (int half = 0; half < 2; ++half) {
                    const int provider = half * 8 + g;
                    CHECK(((provider >> 3) & 1) == half && (provider & 7) == g);
                    const int bc = dense_vector_col(nw * 8 + g, i * 2 + half, true);
                    CHECK(bc >= 0 && bc < step * 2);
                }
            }
        }
    }
}

// Which tiles each launch gets, for every M, mode of the switches, and I_rank.
template<int KD>
static std::pair<int, int> tiles(int M, int H, bool split, c1::Options o) {
    std::pair<int, int> r{-1, -1};
    decode_moe_lpt::dispatch_lpt_tile8<KD>(M, H, split, o, [&](auto a, auto b) {
        CHECK(r.first == -1);
        r = {decltype(a)::value, decltype(b)::value};
    });
    return r;
}

static void moe() {
    using namespace decode_moe_lpt;
    const std::pair<int, int> base{kLptTileM16, kLptTileM16};
    for (int M = 1; M <= 96; ++M) {
        for (int bits = 0; bits < 8; ++bits) {
            c1::Options o{(bits & 1) != 0, (bits & 2) != 0};
            CHECK(!o.tile8);
            o.tile8 = (bits & 4) != 0;
            const bool on = o.tile8 && M >= 9 && M <= 32;
            const std::pair<int, int> want{on && o.w1w3 ? kLptTileM8 : kLptTileM16, on && o.w2 ? kLptTileM8 : kLptTileM16};
            CHECK(tiles<576>(M, 5120, true, o) == want);
            CHECK(tiles<576>(M, 5120, false, o) == base);
            CHECK(tiles<576>(M, 4096, true, o) == base);
            CHECK(tiles<512>(M, 5120, true, o) == base);
        }
    }
    // The C1 W2 tile inside the 32-row grid: 36-vector rows swizzled within groups of four.
    using Shared = detail::LptComputeUnionT<false, true>;
    static_assert(Shared::W2_STRIDE == 36);
    for (int row = 0; row < 8; ++row) {
        unsigned long long seen = 0;
        for (int c = 0; c < 36; ++c) {
            const int d = c ^ (row & 3);
            CHECK(d < 36 && !(seen >> d & 1u));
            seen |= 1ull << d;
        }
        for (int kb = 0; kb < 18; ++kb)
            for (int lane : {row, row + 8})
                CHECK(((kb * 2 + c1::a_half(lane)) ^ (row & 3)) < 36);
    }
}

int main() {
    policy();
    pdl();
    dense();
    dense_mma16_map();
    moe();
    std::puts("PASS DS41_DECODE_M32_FAST parser, gates, dense load choice, 16-row MMA map, per-expert tiles");
}
