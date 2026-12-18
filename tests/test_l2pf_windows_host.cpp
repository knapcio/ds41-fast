// tests/test_l2pf_windows_host.cpp — DS41_L2PF_WINDOWS policy (host only)
//
// Checks the env parser, the per-window M gates, the wq_b slice and the W4
// span order against the real TP4 shapes, and the stale-skip truth table.
// The decisions depend only on (mask, M), so they are rank-symmetric.
#include "ds41_l2pf_windows.hpp"
#include "ds41_config.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

using namespace ds41::l2pf_windows;

void test_parse() {
    // v0.7.9: unset/empty = all four windows; "0" = off.
    CHECK(kDefaultMask == kAll);
    CHECK(parse(nullptr) == kAll);
    CHECK(parse("") == kAll);
    CHECK(parse("0") == 0u);
    CHECK(parse("1") == kAgWqb);
    CHECK(parse("2") == kAttnArGate);
    CHECK(parse("4") == kW3EvictNormal);
    CHECK(parse("8") == kW1Qkv);
    CHECK(parse("15") == kAll);
    CHECK(parse("9") == (kAgWqb | kW1Qkv));
    CHECK(parse("16") == 0u);      // out of range: off, not truncated
    CHECK(parse("-1") == 0u);
    CHECK(parse("1 ") == 0u);
    CHECK(parse("0x3") == 0u);
    CHECK(parse("on") == 0u);
    CHECK(parse("99999999999999999999") == 0u);  // no overflow wrap
    // recognised(): only malformed set values warn.
    CHECK(recognised(nullptr) && recognised("") && recognised("0") && recognised("15") && recognised("9"));
    CHECK(!recognised("16") && !recognised("on") && !recognised("1 ") && !recognised("-1") && !recognised("00x"));
}

void test_gates() {
    for (int M = -1; M <= 64; ++M) {
        CHECK(!ag_wqb_on(0u, M) && !attn_ar_gate_on(0u, M) && !w1_qkv_on(0u, M));
        CHECK(ag_wqb_on(kAll, M) == (M >= 1 && M <= kAgWqbMaxM));
        CHECK(attn_ar_gate_on(kAll, M) == (M >= 1 && M <= kAttnArMaxM));
        CHECK(w1_qkv_on(kAll, M) == (M >= 1 && M <= kW1QkvMaxM));
        // Bits are independent.
        CHECK(!ag_wqb_on(kAll & ~kAgWqb, M));
        CHECK(!attn_ar_gate_on(kAll & ~kAttnArGate, M));
        CHECK(!w1_qkv_on(kAll & ~kW1Qkv, M));
    }
    CHECK(!w3_evict_normal_on(0u) && w3_evict_normal_on(kW3EvictNormal) && !w3_evict_normal_on(kAll & ~kW3EvictNormal));
    // C1 verify rows (1..8) are covered by every row-gated window.
    for (int M = 1; M <= 8; ++M) CHECK(ag_wqb_on(kAll, M) && attn_ar_gate_on(kAll, M) && w1_qkv_on(kAll, M));
}

void test_wqb_span() {
    using namespace ds41;
    constexpr int H_local = kNumHeads / 4;            // 16
    constexpr int rows_local = H_local * kHeadDim;    // 8192
    constexpr int cols = kQLoraRank;                  // 1280
    std::vector<uint8_t> fake(1);
    const uint8_t* base = fake.data();
    // Unsharded pack: [4 * 8192, 1280], rank R reads rows R*8192 .. +8192.
    for (int R = 0; R < 4; ++R) {
        const Span s = wq_b_raw_span(base, 4 * rows_local, cols, R * rows_local, rows_local);
        CHECK(s.ptr == base + static_cast<size_t>(R) * rows_local * cols);
        CHECK(s.bytes == kSpanCapBytes);  // 10.5 MB slice, capped like the ring-wait spans
    }
    // Sharded pack: [8192, 1280] at offset 0.
    const Span sh = wq_b_raw_span(base, rows_local, cols, 0, rows_local);
    CHECK(sh.ptr == base && sh.bytes == kSpanCapBytes);
    // Uncapped value and a small cap.
    CHECK(wq_b_raw_span(base, rows_local, cols, 0, rows_local, ~size_t{0}).bytes ==
          static_cast<size_t>(rows_local) * cols);
    CHECK(wq_b_raw_span(base, rows_local, cols, 0, rows_local, 4096).bytes == 4096);
    // Out of bounds or invalid: empty, never a pointer past the matrix.
    CHECK(!wq_b_raw_span(base, rows_local, cols, 1, rows_local).valid());
    CHECK(!wq_b_raw_span(base, 4 * rows_local, cols, 4 * rows_local, rows_local).valid());
    CHECK(!wq_b_raw_span(nullptr, rows_local, cols, 0, rows_local).valid());
    CHECK(!wq_b_raw_span(base, rows_local, 0, 0, rows_local).valid());
    CHECK(!wq_b_raw_span(base, rows_local, cols, -1, rows_local).valid());
    CHECK(!wq_b_raw_span(base, rows_local, cols, 0, 0).valid());
}

void test_attn_ar_spans() {
    using namespace ds41;
    int g = 0, a = 0, b = 0;
    const size_t gate_bytes = static_cast<size_t>(kNumRoutedExperts) * kHiddenSize * 2u;  // 3.93 MB bf16
    const size_t sh_bytes = static_cast<size_t>(kMoeInterPerRank) * kHiddenSize;         // 2.95 MB fp8
    // Off: today's pair.
    SpanPair p = attn_ar_spans(false, &g, gate_bytes, &a, sh_bytes, &b, sh_bytes);
    CHECK(p.s0.ptr == &a && p.s0.bytes == sh_bytes && p.s1.ptr == &b && p.s1.bytes == sh_bytes);
    // On: gate first, then shared_w1.
    p = attn_ar_spans(true, &g, gate_bytes, &a, sh_bytes, &b, sh_bytes);
    CHECK(p.s0.ptr == &g && p.s0.bytes == gate_bytes && p.s1.ptr == &a && p.s1.bytes == sh_bytes);
    // On without a gate: falls back to today's pair.
    p = attn_ar_spans(true, nullptr, 0, &a, sh_bytes, &b, sh_bytes);
    CHECK(p.s0.ptr == &a && p.s1.ptr == &b);
    // On without w1: gate + w3.
    p = attn_ar_spans(true, &g, gate_bytes, nullptr, 0, &b, sh_bytes);
    CHECK(p.s0.ptr == &g && p.s1.ptr == &b);
    // Cap applies to every span.
    p = attn_ar_spans(true, &g, 64u << 20, &a, 64u << 20, &b, sh_bytes);
    CHECK(p.s0.bytes == kSpanCapBytes && p.s1.bytes == kSpanCapBytes);
}

void test_stale_skip() {
    for (int k = 0; k < 16; ++k) {
        const bool knob = k & 1, deferred = k & 2, overlap = k & 4, side = k & 8;
        const bool want = knob && deferred && overlap && !side;
        CHECK(skip_ring_l2pf_for_deferred_mhc(knob, deferred, overlap, side) == want);
    }
    // The v0.7.8 default (side stream mode 1, knob on): prefetch stays armed in both windows.
    CHECK(!skip_ring_l2pf_for_deferred_mhc(true, true, true, true));
    // Side stream off: the knob keeps its old meaning.
    CHECK(skip_ring_l2pf_for_deferred_mhc(true, true, true, false));
}

void test_env_cached() {
    // mask() is read once; it must agree with parse() of the process env.
    CHECK(mask() == parse(std::getenv("DS41_L2PF_WINDOWS")));
}
}  // namespace

int main() {
    test_parse();
    test_gates();
    test_wqb_span();
    test_attn_ar_spans();
    test_stale_skip();
    test_env_cached();
    if (g_fail) {
        std::fprintf(stderr, "test_l2pf_windows_host: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("PASS DS41_L2PF_WINDOWS parser, gates, wq_b slice, W4 order, stale-skip fix");
    return 0;
}
