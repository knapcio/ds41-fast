// Which kernel runs the routed W2 of a MoE pass, for every row count and expert width.
// `route` repeats the switches of run_moe_sublayer (src/runtime/26_moe.cuh) on top of the shared width
// rules, and tests/test_tp3_offsets_host.py checks that the runtime still uses those rules.
#include "ds41_decode_m192_fast.hpp"
#include "ds41_decode_moe_lpt.cuh"
#include "ds41_decode_stage_telemetry.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_tp_layout.hpp"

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
};
constexpr int kNumBools = 12;

static Switches switches(lpt::LptGateMode gate, unsigned bits) {
    const auto b = [bits](int i) { return ((bits >> i) & 1u) != 0u; };
    return {gate, b(0) ? 2560 : 0, b(1), b(2), b(3), b(4), b(5), b(6), b(7), b(8), b(9), b(10), b(11), true};
}

struct Route {
    bool p13c = false, lpt_pair = false, wormhole = false, two_wave = false;
    bool operator==(const Route& o) const {
        return p13c == o.p13c && lpt_pair == o.lpt_pair && wormhole == o.wormhole && two_wave == o.two_wave;
    }
};

// The terms of 26_moe.cuh after the width rules. `lpt_ok` and `width_ok` are what the rules decide.
static Route finish(const Switches& s, int M, int width, bool p13c, bool lpt_ok, bool width_ok) {
    const bool extend = width_ok && s.prompt && lpt::extend_prompt_lpt(s.prompt, M, width, s.gate, s.profile);
    const bool rows64 = lpt_ok && s.two_wave && !extend && s.decode_schedule && s.rows64 && M >= 33 && M <= 64 &&
                        s.gate != lpt::LptGateMode::Off;
    const bool use_lpt = lpt_ok && (extend || rows64 || lpt::decode_moe_lpt_enabled(M, static_cast<int>(s.gate)));
    const lpt::LptDispatch d{M, use_lpt, extend, s.replicated, s.profile, rows64};
    Route r;
    r.p13c = p13c;
    r.two_wave = s.two_wave && d.allow_two_wave(static_cast<int>(comm::kRingWormhole2WaveSymW0Cols));
    r.wormhole = !p36a::prefer_prompt_lpt_pair(extend, use_lpt, s.ttft_pair) && !r.two_wave && s.decode_schedule &&
                 !s.sp_active && p13c && width_ok && s.four_wave &&
                 M <= static_cast<int>(comm::kRingWormholeHighMMaxM);
    const bool c1_short = M < lpt::kLptMinM && s.c1 && p13c && width_ok && s.decode_schedule && !s.sp_active && s.lpt_state &&
                          s.gate != lpt::LptGateMode::Off && c1::supports(M, kHiddenSize, width, true, 0, 0);
    r.lpt_pair = d.use_pair(c1_short, r.wormhole);
    return r;
}

static Route route(const Switches& s, int M, int width) {
    const bool p13c = w2::p13c_pass(width, kHiddenSize, (M >= 1 && M <= s.p13c_max_m) && s.moe_opt);
    const bool lpt_ok = w2::lpt_pass(width, kHiddenSize, p13c, s.decode_schedule, s.sp_active) && s.lpt_state;
    return finish(s, M, width, p13c, lpt_ok, w2::lpt_width(width));
}

// v0.15.0, before the rules moved to ds41_moe_w2_geom.hpp: no width term outside p13c.
static Route route_v015(const Switches& s, int M, int width) {
    const int H = kHiddenSize;
    const bool p13c = (M >= 1 && M <= s.p13c_max_m) && s.moe_opt && (width == 576 || width == 512) && ((H & 63) == 0);
    const bool lpt_ok = p13c && s.decode_schedule && (!s.sp_active) && ((H & 1023) == 0) && s.lpt_state;
    return finish(s, M, width, p13c, lpt_ok, true);
}

static void test_one_path_per_pass() {
    long passes = 0, lpt_seen = 0, wormhole_seen = 0, plain_seen = 0;
    for (const auto gate : {lpt::LptGateMode::Off, lpt::LptGateMode::ForceOn, lpt::LptGateMode::Auto}) {
        for (unsigned bits = 0; bits < (1u << kNumBools); ++bits) {
            for (const bool state : {false, true}) {
                Switches s = switches(gate, bits);
                s.lpt_state = state;
                for (int M = 1; M <= kMaxVerifyRows; ++M) {
                    for (const int width : {512, 576, 768}) {
                        const Route r = route(s, M, width);
                        ++passes;
                        // LPT and wormhole live inside the p13c schedule and exclude each other.
                        CHECK(!(r.lpt_pair && r.wormhole) && !(r.two_wave && r.wormhole));
                        CHECK(r.p13c || (!r.lpt_pair && !r.wormhole && !r.two_wave));
                        const w2::W2Path path = w2::w2_path(r.lpt_pair, r.wormhole);
                        int chosen = 0;
                        for (const auto p : {w2::W2Path::P13c, w2::W2Path::Lpt, w2::W2Path::Wormhole}) chosen += path == p;
                        CHECK(chosen == 1);
                        CHECK(w2::has_w2_kernel(path, width));
                        if (width == 768) {
                            CHECK(r.p13c && path == w2::W2Path::P13c && !r.two_wave); // whatever the switches say
                        } else {
                            CHECK(r == route_v015(s, M, width));
                            lpt_seen += r.lpt_pair;
                            wormhole_seen += r.wormhole;
                            plain_seen += r.p13c && path == w2::W2Path::P13c;
                        }
                    }
                }
            }
        }
    }
    CHECK(lpt_seen > 0 && wormhole_seen > 0 && plain_seen > 0); // the switches reach every path
    std::printf("[PASS] test_one_path_per_pass: %ld passes, at 512 and 576: %ld LPT, %ld wormhole, %ld p13c\n",
                passes, lpt_seen, wormhole_seen, plain_seen);
}

static void test_width_rules() {
    CHECK(w2::lpt_width(512) && w2::lpt_width(576));
    for (const int width : {0, 21, 384, 768, 1152, 2304}) {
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

// The 4-bit LM head on three ranks: on by default and with "1", for the shard of this rank only, and with
// DS41_DECODE_M192_FAST bit 64 in parts above 64 rows. No rank depends on what a fourth one would send.
static void test_g16_head() {
    namespace g16 = lmhead_g16;
    namespace m192 = m192_fast;
    for (int r = 0; r < 3; ++r) {
        const int rows = static_cast<int>(tp::vocab_range(r, 3).size());
        const bool fits = g16::shard_fits(r, 3, rows);
        CHECK(fits && g16::shard_supported(rows));
        for (const char* v : {static_cast<const char*>(nullptr), "", "1"}) CHECK(g16::wants_planes(v, fits));
        for (const char* v : {"0", "2"}) CHECK(!g16::wants_planes(v, fits));
        // Same path on every rank for every pass, with the INT8 table of the pack or without.
        g16::HeadCaps c;
        c.bf16_head = c.certified = c.g16 = true;
        c.g16_max_rows  = g16::parse_max_rows(nullptr);
        c.g16_parts_max = m192::head_parts_max_rows(m192::parse(nullptr), c.g16_max_rows);
        c.int8_max_m    = 64;
        CHECK(c.g16_parts_max == m192::kMaxM);
        for (const bool int8 : {false, true}) for (int M = 1; M <= m192::kMaxM + 1; ++M) {
            c.int8 = int8;
            CHECK(g16::select_head_path(M, false, c) == (M <= m192::kMaxM ? g16::HeadPath::kG16 : g16::HeadPath::kDense));
            CHECK(M > m192::kMaxM || m192::head_part_rows(M, c.g16_max_rows) <= g16::kMaxWideRows);
        }
    }
    // An explicit "1" without a matching shard still stops the start, unset falls back to the other heads.
    CHECK(!g16::shard_fits(2, 3, 43104) && g16::wants_planes("1", false) && !g16::wants_planes(nullptr, false));
    const float gathered[4] = {1.0f, 3.0f, 2.0f, 9.0f};
    CHECK(g16::merge_threshold<3>(0.0, gathered, 1, 0) == 3.0 && g16::merge_threshold<4>(0.0, gathered, 1, 0) == 9.0);
    std::printf("[PASS] test_g16_head\n");
}

int main() {
    test_width_rules();
    test_one_path_per_pass();
    test_g16_head();
    std::printf("[ALL PASS] test_tp3_routing_host\n");
    return 0;
}
