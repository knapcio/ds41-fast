// tests/test_m32_fast_host.cpp — DS41_DECODE_M32_FAST and DS41_DECODE_M64_FAST policy, dispatch and
// tile maps (host only). The GB10 byte comparison is tests/test_m32_fast_gpu.cu
// (`make test-m32-fast-gpu`, `make test-m64-fast-g16-gpu`).
#include "ds41_decode_fused.cuh"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_decode_m32_fast.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

using namespace ds41;
using decode_fused::DenseLoad;

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static void policy() {
    using namespace m32_fast;
    static_assert(kDefaultMask == 14u); // since v0.13.0: the three bits measured faster on a GB10
    CHECK(parse(nullptr) == 14u && parse("") == 14u);
    for (int M = 1; M <= 64; ++M) {
        CHECK(!moe_tile8_on(kDefaultMask, M));
        CHECK(dense_wide_on(kDefaultMask, M) == (M >= 9 && M <= 32));
        CHECK(attn_pdl_on(kDefaultMask, M) == (M >= 17 && M <= 32));
        CHECK(moe_redasync_on(kDefaultMask, M) == (M >= 9 && M <= 32));
    }
    for (unsigned m = 0; m <= kAll; ++m) {
        const std::string v = std::to_string(m);
        CHECK(parse(v.c_str()) == m && recognised(v.c_str()));
    }
    const std::string over = std::to_string(kAll + 1u);
    for (const char* v : {over.c_str(), "1000", "4294967302", "-1", "07", "00", "7 ", " 7", "+7", "6,8", "on", "0x7"})
        CHECK(parse(v) == 0u && !recognised(v));
    CHECK(recognised(nullptr) && recognised(""));
    for (unsigned m = 0; m <= kAll; ++m) {
        for (int M = -1; M <= 200; ++M) {
            const bool mid = M >= 9 && M <= 32;
            CHECK(moe_tile8_on(m, M) == (mid && (m & 1u)));
            CHECK(dense_wide_on(m, M) == (mid && (m & 2u)));
            CHECK(attn_pdl_on(m, M) == (mid && M >= 17 && (m & 4u)));
            CHECK(moe_redasync_on(m, M) == (mid && (m & 8u)));
        }
    }
}

// DS41_DECODE_M64_FAST: its own parser, 33..64 rows only, and no effect on the bits below.
static void policy64() {
    using namespace m32_fast;
    static_assert(kDefaultMask64 == 14u); // since v0.14.0
    CHECK(parse64(nullptr) == 14u && parse64("") == 14u && parse64("0") == 0u && parse64("1") == 14u);
    for (const char* v : {"", "0", "1", "2", "4", "6", "8", "10", "12", "14"}) CHECK(recognised64(v));
    CHECK(recognised64(nullptr));
    for (unsigned m = 2; m <= 14; m += 2) CHECK(parse64(std::to_string(m).c_str()) == m);
    for (const char* v : {"3", "5", "7", "9", "13", "15", "16", "64", "-1", "01", "1 ", " 1", "+1", "on", "0x2", "4294967298"})
        CHECK(parse64(v) == 0u && !recognised64(v));
    CHECK(join(kDefaultMask, 0) == kDefaultMask && startup_tag(join(kAll, 0)) == 0ULL);
    for (unsigned lo = 0; lo <= kAll; ++lo) for (unsigned hi = 0; hi <= kAll; ++hi) {
        const unsigned m = join(lo, hi);
        CHECK((startup_tag(m) != 0ULL) == ((hi & 8u) != 0u)); // only the bit that changes the ring protocol
        for (int M = -1; M <= 200; ++M) {
            const bool up = M >= 33 && M <= 64;
            CHECK(moe_tile8_on(m, M) == (!up && moe_tile8_on(lo, M)));
            CHECK(dense_wide_on(m, M) == (up ? (hi & 2u) != 0u : dense_wide_on(lo, M)));
            CHECK(attn_pdl_on(m, M) == (up ? (hi & 4u) != 0u : attn_pdl_on(lo, M)));
            CHECK(moe_redasync_on(m, M) == (up ? (hi & 8u) != 0u : moe_redasync_on(lo, M)));
            CHECK(moe_two_wave64_on(m, M) == (up && (hi & 8u)));
        }
    }
}

// M <= 16 must not depend on the mask, and M >= 33 stays off with DS41_DECODE_M64_FAST=0.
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
    for (unsigned hi : {0u, 2u, 4u, 14u}) for (int M = 33; M <= 80; ++M) for (int over : {-1, 0, 1})
        CHECK(attn_pdl_enabled(M, over, m32_fast::join(14, hi)) ==
              (M <= 64 && (hi & 4u) && over != 0 && (over > 0 || decode_pdl_env_enabled())));
}

static void dense() {
    using namespace decode_fused;
    for (unsigned lo : {0u, 2u, 5u, 7u}) for (unsigned hi : {0u, 2u, 12u}) for (int M = 0; M <= 80; ++M) {
        const unsigned mask = m32_fast::join(lo, hi);
        const bool ext = (M >= 9 && M <= 32 && (lo & 2u)) || (M >= 33 && M <= 64 && (hi & 2u));
        CHECK(dense_max_m(mask, M) == (ext ? M : 8));
        for (auto mode : {DenseLoad::P12, DenseLoad::Async, DenseLoad::Wide}) {
            const auto off = dense_load_for(mode, M, 5120, 16, 16, 32, 8);
            const auto got = dense_load_for(mode, M, 5120, 16, 16, 32, 8, dense_max_m(mask, M));
            if (!ext) CHECK(got == off);
            else CHECK(off == DenseLoad::P12 && got == (mode == DenseLoad::Wide ? mode : DenseLoad::P12));
            // 16-byte aligned weights: Async exists only for M <= 8.
            if (M > 8) CHECK(dense_load_for(mode, M, 5120, 16, 16, 48, 8, dense_max_m(mask, M)) == DenseLoad::P12);
        }
    }
}

// Which wo_a launch run_attention_sublayer takes, and what the launcher then runs. The launcher had a
// 64-row kernel that production never reached, because the caller stopped at 48 rows.
static void wo_a_dispatch() {
    using namespace decode_fused;
    alignas(64) static uint8_t buf[256];
    constexpr int R = kOLoraRank, K = 4096;
    for (unsigned lo : {0u, 2u, 14u, 15u}) for (unsigned hi : {0u, 2u, 4u, 8u, 12u, 14u})
    for (auto load : {DenseLoad::P12, DenseLoad::Async, DenseLoad::Wide})
    for (int w_off : {0, 8, 16, 32}) for (int a_off : {0, 8, 16}) for (int row_off : {0, R, 2 * R, 5 * R, 16})
    for (bool sp : {false, true}) for (int M = -1; M <= 200; ++M) {
        const unsigned mask = m32_fast::join(lo, hi);
        const auto mode = wo_a_load_for(load, mask, M, R, K, row_off, buf + a_off, buf, buf + w_off, buf);
        const bool aligned = a_off % 16 == 0 && w_off % 32 == 0 && row_off % 32 == 0;
        const bool wide64 = M >= 33 && M <= 64 && (hi & 2u) && load == DenseLoad::Wide && aligned;
        if (M > 32) CHECK(mode == (wide64 ? DenseLoad::Wide : DenseLoad::P12));
        // One pass over the weights, or not this launcher: above 48 rows its other form makes two.
        const bool want = M >= 1 && (M <= 48 || (wide64 && !sp));
        CHECK(wo_a_in_p12(M, sp, mode) == want);
        if (want && M > 48) CHECK(mode == DenseLoad::Wide && dense_max_m(mask, M) == M);
    }
    // The defaults reach it at every row count of a decode step on three and four ranks.
    CHECK(parse_dense_load(nullptr) == DenseLoad::Wide);
    const unsigned mask = m32_fast::join(m32_fast::parse(nullptr), m32_fast::parse64(nullptr));
    for (int world : {3, 4}) for (int rank = 0; rank < world; ++rank) for (int M = 1; M <= 64; ++M) {
        const int row_off = tp::attn_shard(rank, world).group_first * R;
        CHECK(wo_a_in_p12(M, false, wo_a_load_for(dense_load_mode(), mask, M, R, K, row_off, buf, buf, buf + 32, buf)));
    }

    // And the runtime asks exactly this.
    std::ifstream in("src/runtime/25_attention.cuh");
    std::string src{std::istreambuf_iterator<char>(in), {}};
    src.erase(std::remove_if(src.begin(), src.end(), [](unsigned char c) { return std::isspace(c) != 0; }), src.end());
    const std::string gate =
        "constboolp12_woa_ok=(!force_prefill_kernels)&&ds41::decode_fused::wo_a_in_p12(M_q,sp_active,"
        "ds41::decode_fused::wo_a_load_for(ds41::decode_fused::dense_load_mode(),ds41::m32_fast::mask(),M_q,kOLoraRank,4096,"
        "group_base*kOLoraRank,d_act_fp8_,d_act_scale_,lw.wo_a.weight,lw.wo_a.scale))&&";
    const std::string launch =
        "ds41::decode_fused::launch_wo_a_fp8_p12(d_act_fp8_,d_act_scale_,lw.wo_a.weight,lw.wo_a.scale,mid_fp8,mid_sc,M_q,"
        "kOLoraRank,4096,o_groups_local,group_base*kOLoraRank,stream_)";
    const size_t at = src.find(gate);
    CHECK(at != std::string::npos && src.find("p12_woa_ok=", at + gate.size()) == std::string::npos);
    CHECK(src.find("if(p12_woa_ok){", at) < src.find(launch, at) && src.find(launch, at) != std::string::npos);
}

// Every MMA operand of the wide 9..64-row tile against the P12 form: A row and 16-byte
// column per lane, A scale row, and the weight bytes each lane ends up with.
static void dense_mma16_map() {
    using sharded::dense_vector_col;
    for (int step : {8, 16}) for (int rows16 : {1, 2, 3, 4}) for (int nwarps : {1, 2, 4}) {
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

// Above 32 rows QKV reads A in halves of the 16-block weight step. Half h must find in its 8-block
// part of the W tile what the whole tile has there, and the schedule must never write a stage that
// the current half still reads.
static void split_a_map() {
    using sharded::dense_vector_col;
    for (int row = 0; row < 8; ++row) for (int h = 0; h < 2; ++h) for (int col = 0; col < 16; ++col)
        CHECK(dense_vector_col(row, col, true) + 16 * h == dense_vector_col(row, col + 16 * h, true));
    for (int k_blocks : {16, 32, 160}) {
        const int steps = k_blocks / 8;
        std::vector<int> a(2, -1), sf(2, -1);
        int smb = -1, pipe = 0; // weight step in the shared tile, and in the registers
        a[0] = 0; sf[0] = 0;
        for (int s = 0; s < steps; ++s) {
            const int half = s & 1, w = s >> 1;
            if (half == 0) {
                smb = pipe;
                if (s + 2 < steps) { pipe = w + 1; CHECK(((w + 1) & 1) != (w & 1)); sf[(w + 1) & 1] = w + 1; }
            }
            if (s + 1 < steps) { CHECK((half ^ 1) != half); a[half ^ 1] = s + 1; }
            CHECK(a[half] == s && smb == w && sf[w & 1] == w);
        }
        CHECK(smb == k_blocks / 16 - 1);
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
            CHECK(tiles<768>(M, 5120, true, o) == want && tiles<768>(M, 5120, false, o) == base);
        }
    }
    // Bit 8: only split launches of the two lock-free modes, for the shapes with a kernel. The
    // default options leave it off.
    CHECK(!c1::Options{}.redasync);
    for (int M = 0; M <= 96; ++M) for (int mode = -1; mode <= 5; ++mode) for (int bits = 0; bits < 8; ++bits) {
        const bool split = bits & 1, on = bits & 2, pdl = bits & 4;
        CHECK(m32_moe_redasync_supported(M, 5120, 576, split, mode, on, pdl) ==
              (split && on && pdl && M >= 9 && M <= 32 && (mode == 0 || mode == 5)));
        CHECK(!m32_moe_redasync_supported(M, 4096, 576, split, mode, on, pdl));
        CHECK(!m32_moe_redasync_supported(M, 5120, 512, split, mode, on, pdl));
        CHECK(m32_moe_redasync_supported(M, 5120, 768, split, mode, on, pdl) ==
              m32_moe_redasync_supported(M, 5120, 576, split, mode, on, pdl));
        if (M <= 8) CHECK(!m32_moe_redasync_supported(M, 5120, 576, true, mode, true, true));
        // 33..64 rows listen to their own switch only.
        CHECK(m32_moe_redasync_supported(M, 5120, 576, split, mode, false, pdl, on) ==
              (split && on && pdl && M >= 33 && M <= 64 && (mode == 0 || mode == 5)));
    }
    CHECK(!c1::Options{}.redasync64);
    CHECK(c1::Options{}.redasync_fast_m8 == 0u);
    {
        using namespace m32_fast;
        CHECK(MoeRedAsyncFastM8{}.mask == kFastM8All && MoeRedAsyncFastM8{}.known);
        unsigned out = 99u;
        CHECK(parse_moe_redasync_fast_m8_into(nullptr, out) && out == kFastM8All);
        CHECK(parse_moe_redasync_fast_m8_into("", out) && out == kFastM8All);
        for (unsigned m = 0u; m <= kFastM8All; ++m) {
            const std::string s = std::to_string(m);
            CHECK(parse_moe_redasync_fast_m8_into(s.c_str(), out) && out == m);
        }
        for (const char* bad : {"4", "7", "01", "1 ", " 1", "-1", "+1", "on", "true", "0x3"}) {
            out = 99u;
            CHECK(!parse_moe_redasync_fast_m8_into(bad, out) && out == 0u);
        }
        unsetenv("DS41_MOE_REDASYNC_FAST_M8");
        CHECK(moe_redasync_fast_m8_mask() == kFastM8All && moe_redasync_fast_m8_snapshot().known);
        CHECK(c1::options().redasync_fast_m8 == kFastM8All);
        // Output-neutral: does not affect startup agreement tags.
        CHECK(startup_tag(join(kDefaultMask, 0u)) == 0ULL);
    }
    // DS41_DECODE_M64_FAST bit 8: mode 5 and the 2560-column split at 33..64, nothing else moves.
    for (unsigned hi : {0u, 6u, 8u, 14u}) for (int M = 1; M <= 96; ++M) {
        const unsigned mask = m32_fast::join(14, hi);
        const bool on = (hi & 8u) && M >= 33 && M <= 64;
        for (bool two : {false, true})
            CHECK(select_decode_moe_lpt_fused_mode(M, -1, two, mask) ==
                  (on && two ? 5 : select_decode_moe_lpt_fused_mode(M, -1, two, 0)));
        for (int ov = 0; ov <= kLptFusedModeMax; ++ov) CHECK(select_decode_moe_lpt_fused_mode(M, ov, true, mask) == ov);
        CHECK(lpt_wormhole_w0_cols(M, mask) == (on ? 2560 : lpt_wormhole_w0_cols(M, 0u)));
        // Runtime: rows64 implies the two-wave ring, so LPT never replaces the four-wave path alone.
        const LptDispatch d{M, on || decode_moe_lpt_enabled(M), false, false, false, on};
        if (on) CHECK(d.allow_two_wave(2560) && d.use_pair(false, false) && !d.allow_two_wave(0));
        if (M > 32 && !on) CHECK(!d.allow_two_wave(2560) && !d.use_pair(false, false));
    }
    // With the two-wave sink, production reaches a lock-free mode at every M of the range.
    for (int M = 9; M <= 32; ++M) {
        const int mode = select_decode_moe_lpt_fused_mode(M, -1, true);
        CHECK(m32_moe_redasync_supported(M, 5120, 576, true, mode, true, true));
        CHECK((mode == 5) == (M > 12));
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
    policy64();
    pdl();
    dense();
    wo_a_dispatch();
    dense_mma16_map();
    split_a_map();
    moe();
    std::puts("PASS DS41_DECODE_M32_FAST and DS41_DECODE_M64_FAST parser, gates, dense load choice, wo_a dispatch, 16-row MMA map, per-expert tiles");
}
