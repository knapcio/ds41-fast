// Which kernel runs the routed W2 of a MoE pass, for every row count and expert width.
// `route` repeats the switches of run_moe_sublayer (src/runtime/26_moe.cuh) on top of the shared width
// rules, and tests/test_tp3_offsets_host.py checks that the runtime still uses those rules.
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_moe_w2_geom.hpp"

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

using namespace ds41;
namespace w2 = ds41::moe_w2;
namespace lpt = ds41::decode_moe_lpt;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

struct Switches {
    lpt::LptGateMode gate;
    int  p13c_max_m;
    bool moe_opt, decode_schedule, sp_active, prompt, profile, two_wave, four_wave, ttft_pair, replicated, c1, rows64, lpt_state;
    bool direct_mr = false; // the one-wave Direct-MR ring, only width 768 asks for it
};
constexpr int kNumBools = 12;

static Switches switches(lpt::LptGateMode gate, unsigned bits) {
    const auto b = [bits](int i) { return ((bits >> i) & 1u) != 0u; };
    return {gate, b(0) ? 2560 : 0, b(1), b(2), b(3), b(4), b(5), b(6), b(7), b(8), b(9), b(10), b(11), true, false};
}

struct Route {
    bool p13c = false, lpt_pair = false, wormhole = false, two_wave = false;
    bool operator==(const Route& o) const {
        return p13c == o.p13c && lpt_pair == o.lpt_pair && wormhole == o.wormhole && two_wave == o.two_wave;
    }
};

// The terms of 26_moe.cuh after the width rules. `lpt_ok`, `width_ok` and `waves_ok` are what the rules decide.
static Route finish(const Switches& s, int M, int width, bool p13c, bool lpt_ok, bool width_ok, bool waves_ok) {
    const bool extend = width_ok && s.prompt && lpt::extend_prompt_lpt(s.prompt, M, width, s.gate, s.profile);
    const bool two_wave = s.two_wave && waves_ok;
    const bool rows64 = lpt_ok && (two_wave || (w2::one_wave_only(width) && s.direct_mr)) && !extend && s.decode_schedule && s.rows64 && M >= 33 && M <= 64 &&
                        s.gate != lpt::LptGateMode::Off;
    const bool use_lpt = lpt_ok && (extend || rows64 || lpt::decode_moe_lpt_enabled(M, static_cast<int>(s.gate)));
    const lpt::LptDispatch d{M, use_lpt, extend, s.replicated, s.profile, rows64};
    Route r;
    r.p13c = p13c;
    r.two_wave = two_wave && d.allow_two_wave(static_cast<int>(comm::kRingWormhole2WaveSymW0Cols));
    r.wormhole = !p36a::prefer_prompt_lpt_pair(extend, use_lpt, s.ttft_pair) && !r.two_wave && s.decode_schedule &&
                 !s.sp_active && p13c && waves_ok && s.four_wave &&
                 M <= static_cast<int>(comm::kRingWormholeHighMMaxM);
    const bool c1_short = M < lpt::kLptMinM && s.c1 && p13c && width_ok && s.decode_schedule && !s.sp_active && s.lpt_state &&
                          s.gate != lpt::LptGateMode::Off && c1::supports(M, kHiddenSize, width, true, 0, 0);
    r.lpt_pair = d.use_pair(c1_short, r.wormhole);
    return r;
}

static Route route(const Switches& s, int M, int width) {
    const bool p13c = w2::p13c_pass(width, kHiddenSize, (M >= 1 && M <= s.p13c_max_m) && s.moe_opt);
    const bool lpt_ok = w2::lpt_pass(width, kHiddenSize, p13c, s.decode_schedule, s.sp_active) && s.lpt_state;
    return finish(s, M, width, p13c, lpt_ok, w2::lpt_width(width), w2::wormhole_width(width));
}

// v0.15.0, before the rules moved to ds41_moe_w2_geom.hpp: no width term outside p13c.
static Route route_v015(const Switches& s, int M, int width) {
    const int H = kHiddenSize;
    const bool p13c = (M >= 1 && M <= s.p13c_max_m) && s.moe_opt && (width == 576 || width == 512) && ((H & 63) == 0);
    const bool lpt_ok = p13c && s.decode_schedule && (!s.sp_active) && ((H & 1023) == 0) && s.lpt_state;
    return finish(s, M, width, p13c, lpt_ok, true, true);
}

struct Seen { long passes = 0, lpt = 0, wormhole = 0, plain = 0, tp3_lpt = 0, tp3_plain = 0, tp3_rows64 = 0; };

static void check_pass(const Switches& s, int M, int width, Seen& seen) {
    const Route r = route(s, M, width);
    ++seen.passes;
    // LPT and wormhole live inside the p13c schedule and exclude each other.
    CHECK(!(r.lpt_pair && r.wormhole) && !(r.two_wave && r.wormhole));
    CHECK(r.p13c || (!r.lpt_pair && !r.wormhole && !r.two_wave));
    const w2::W2Path path = w2::w2_path(r.lpt_pair, r.wormhole);
    int chosen = 0;
    for (const auto p : {w2::W2Path::P13c, w2::W2Path::Lpt, w2::W2Path::Wormhole}) chosen += path == p;
    CHECK(chosen == 1);
    CHECK(w2::has_w2_kernel(path, width));
    if (width != 768) {
        CHECK(r == route_v015(s, M, width));
        seen.lpt += r.lpt_pair;
        seen.wormhole += r.wormhole;
        seen.plain += r.p13c && path == w2::W2Path::P13c;
        return;
    }
    CHECK(r.p13c && !r.wormhole && !r.two_wave); // whatever the switches say
    if (r.lpt_pair) {
        const int mode = lpt::select_decode_moe_lpt_width_mode(M, width);
        CHECK(mode == (M <= 64 ? 0 : 1) && s.lpt_state && s.decode_schedule && !s.sp_active);
        CHECK(s.gate != lpt::LptGateMode::Off && !s.profile);
        // 33..64 rows: only on one Direct-MR wave, unless LPT is forced on.
        if (M > 32 && s.gate == lpt::LptGateMode::Auto) CHECK(M <= 64 && s.direct_mr && s.rows64);
        seen.tp3_rows64 += M > 32;
    }
    seen.tp3_lpt += r.lpt_pair;
    seen.tp3_plain += !r.lpt_pair;
}

static void test_one_path_per_pass() {
    Seen seen;
    for (const auto gate : {lpt::LptGateMode::Off, lpt::LptGateMode::ForceOn, lpt::LptGateMode::Auto}) {
        for (unsigned bits = 0; bits < (1u << kNumBools); ++bits) {
            for (const bool state : {false, true}) {
                Switches s = switches(gate, bits);
                s.lpt_state = state;
                for (int M = 1; M <= kMaxVerifyRows; ++M) {
                    for (const int width : {512, 576, 768}) check_pass(s, M, width, seen);
                    s.direct_mr = true;
                    check_pass(s, M, 768, seen);
                    s.direct_mr = false;
                }
            }
        }
    }
    CHECK(seen.lpt > 0 && seen.wormhole > 0 && seen.plain > 0); // the switches reach every path
    CHECK(seen.tp3_lpt > 0 && seen.tp3_plain > 0 && seen.tp3_rows64 > 0);
    std::printf("[PASS] test_one_path_per_pass: %ld passes, at 512 and 576: %ld LPT, %ld wormhole, %ld p13c, "
                "at 768: %ld LPT, %ld p13c\n",
                seen.passes, seen.lpt, seen.wormhole, seen.plain, seen.tp3_lpt, seen.tp3_plain);
}

// Three ranks with the defaults: LPT for 1..64 rows, with the RedAsync overlap at every one of them.
static void test_tp3_defaults() {
    Switches s{};
    s.gate = lpt::LptGateMode::Auto;
    s.p13c_max_m = 2560;
    s.moe_opt = s.decode_schedule = s.c1 = s.rows64 = s.lpt_state = s.direct_mr = true;
    for (int M = 1; M <= kMaxVerifyRows; ++M) {
        const Route r = route(s, M, 768);
        CHECK(r.lpt_pair == (M <= 64));
        const int mode = lpt::select_decode_moe_lpt_width_mode(M, 768);
        const bool c1 = lpt::c1_moe_pdl_redasync_supported(M, kHiddenSize, 768, true, mode, 1, true, true);
        const bool m32 = lpt::m32_moe_redasync_supported(M, kHiddenSize, 768, true, mode, true, true, true);
        CHECK(c1 == (M <= 8) && m32 == (M >= 9 && M <= 64) && !(c1 && m32));
    }
    std::printf("[PASS] test_tp3_defaults\n");
}

static void test_width_rules() {
    CHECK(w2::lpt_width(512) && w2::lpt_width(576));
    CHECK(w2::lpt_width(768) && w2::has_w2_kernel(w2::W2Path::Lpt, 768) && w2::lpt_pass(768, kHiddenSize, true, true, false));
    CHECK(!w2::has_w2_kernel(w2::W2Path::Wormhole, 768) && w2::has_w2_kernel(w2::W2Path::Wormhole, 576));
    CHECK(!w2::lpt_pass(768, kHiddenSize, true, true, true) && !w2::lpt_pass(768, kHiddenSize, true, false, false));
    for (const int width : {0, 21, 384, 1152, 2304}) {
        CHECK(!w2::lpt_width(width));
        CHECK(!w2::has_w2_kernel(w2::W2Path::Lpt, width) && !w2::has_w2_kernel(w2::W2Path::Wormhole, width));
        CHECK(!w2::lpt_pass(width, kHiddenSize, true, true, false));
    }
    CHECK(w2::has_w2_kernel(w2::W2Path::P13c, 768) && !w2::has_w2_kernel(w2::W2Path::P13c, 1152));
    // 768 keeps p13c above the row limit and with the switch off. 576 does not.
    CHECK(w2::p13c_pass(768, kHiddenSize, false) && w2::p13c_pass(768, kHiddenSize, true));
    CHECK(!w2::p13c_pass(576, kHiddenSize, false) && w2::p13c_pass(576, kHiddenSize, true));
    CHECK(!w2::p13c_pass(1152, kHiddenSize, true) && !w2::p13c_pass(768, 5000, true));
    std::printf("[PASS] test_width_rules\n");
}

static void test_g16_request() {
    using lmhead_g16::request_rejected;
    CHECK(request_rejected("1", 3));
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "2"}) CHECK(!request_rejected(v, 3));
    for (const uint32_t world : {1u, 2u, 4u}) CHECK(!request_rejected("1", world)); // unchanged there
    std::printf("[PASS] test_g16_request\n");
}

int main() {
    test_width_rules();
    test_one_path_per_pass();
    test_tp3_defaults();
    test_g16_request();
    std::printf("[ALL PASS] test_tp3_routing_host\n");
    return 0;
}
