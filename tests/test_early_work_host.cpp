// tests/test_early_work_host.cpp — DS41_EARLY_WORK policy (host only)
//
// Parser and defaults, the gates, the staged-seed bookkeeping, the prefetch plan on the TP4 shapes,
// the startup tag and the graph key of the layer 14 segment. Every decision is a function of the
// mask, M and shapes that are equal on all ranks; the rank only picks which bytes are prefetched.
#include "ds41_early_work.hpp"
#include "ds41_decode_graph.hpp"

#include <cstdio>
#include <string>

namespace ew = ds41::early_work;
static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

int main() {
    // Parser: unset/empty = default, 0 = off, anything else unknown = off with a warning.
    CHECK(ew::parse(nullptr) == ew::kDefaultMask && ew::parse("") == ew::kDefaultMask);
    for (unsigned m = 0; m <= ew::kAll; ++m) CHECK(ew::parse(std::to_string(m).c_str()) == m && ew::recognised(std::to_string(m).c_str()));
    for (const char* bad : {"16", "99", "-1", "+1", "0x3", "3 ", "on", "001"}) CHECK(!ew::recognised(bad) && ew::parse(bad) == 0u);

    // Startup agreement: exactly the bits that move a collective.
    CHECK(ew::startup_tag(0) == 0 && ew::startup_tag(ew::kL1GapL2 | ew::kSeamL2) == 0);
    CHECK(ew::startup_tag(1) != 0 && ew::startup_tag(1) != ew::startup_tag(2) && ew::startup_tag(2) != ew::startup_tag(3));
    CHECK(ew::startup_tag(3) == ew::startup_tag(15));
    CHECK(ew::startup_tag(ew::with_wide_seed(15, true)) != ew::startup_tag(15) &&
          ew::startup_tag(ew::with_wide_seed(15, false)) == ew::startup_tag(15));

    // DS41_DSPARK_PREP_FAST: on by default, and only on top of the staged seed.
    CHECK(ew::parse_prep_fast(nullptr) && ew::parse_prep_fast("") && ew::parse_prep_fast("1"));
    for (const char* off : {"0", "2", "on", "11", " 1"}) CHECK(!ew::parse_prep_fast(off));
    CHECK(ew::with_wide_seed(15, false) == 15u && ew::with_wide_seed(15, true) == 31u);
    CHECK(ew::with_wide_seed(13, true) == 13u && ew::with_wide_seed(0, true) == 0u && ew::with_wide_seed(31, false) == 15u);
    CHECK(ew::seed_row_limit(13) == 0 && ew::seed_row_limit(15) == 16 && ew::seed_row_limit(31) == 64);

    // Gates.
    CHECK(ew::engram_l14_on(1, 1, true, true, true) && ew::engram_l14_on(1, 16, true, true, true));
    CHECK(!ew::engram_l14_on(1, 17, true, true, true) && !ew::engram_l14_on(1, 4, false, true, true));
    CHECK(!ew::engram_l14_on(1, 4, true, true, false) && ew::engram_l14_on(1, 4, true, false, false) && !ew::engram_l14_on(14, 4, true, true, true));
    CHECK(ew::seed_on(2, 2, true, false, false, 64) && ew::seed_on(2, 16, true, false, false, 64));
    CHECK(!ew::seed_on(2, 1, true, false, false, 64) && !ew::seed_on(2, 17, true, false, false, 64));
    CHECK(ew::seed_on(18, 17, true, false, false, 64) && ew::seed_on(18, 64, true, false, false, 64));
    CHECK(!ew::seed_on(18, 65, true, false, false, 128) && !ew::seed_on(18, 1, true, false, false, 64));
    CHECK(!ew::seed_on(18, 40, true, false, false, 32) && !ew::seed_on(18, 40, true, true, false, 64) && !ew::seed_on(16, 40, true, false, false, 64));
    CHECK(!ew::engram_l14_on(31, 17, true, true, true)); // the layer 14 hoist keeps its 16 rows
    CHECK(!ew::seed_on(2, 4, false, false, false, 64) && !ew::seed_on(2, 4, true, true, false, 64));
    CHECK(!ew::seed_on(2, 4, true, false, true, 64) && !ew::seed_on(2, 4, true, false, false, 3) && !ew::seed_on(13, 4, true, false, false, 64));

    // Staged seed: primary rows 0..3 and a fork sibling in row 4 that shares row 2's position.
    ew::StagedSeed st;
    const int32_t pos[5] = {100, 101, 102, 103, 102};
    const int32_t prim[3] = {0, 1, 2}, pp[3] = {100, 101, 102}, fork[3] = {0, 1, 4}, off[3] = {100, 101, 103}, out[1] = {5}, neg[1] = {-1};
    CHECK(!st.covers(prim, pp, 1));
    st.arm(pos, 5);
    CHECK(st.covers(prim, pp, 3) && st.covers(fork, pp, 3));
    CHECK(!st.covers(fork, off, 3) && !st.covers(out, pp, 1) && !st.covers(neg, pp, 1) && !st.covers(prim, pp, 0));
    const int32_t slots[3] = {7, 7, 7}, wrap[3] = {127, 128, 129};
    const auto c = ew::make_commit(slots, fork, wrap, 3, 128);
    CHECK(c.n == 3 && c.row[2] == 4 && c.slot[1] == 7 && c.ring[0] == 127 && c.ring[1] == 0 && c.ring[2] == 1);
    st.arm(pos, ew::kSeedMaxRows + 1); CHECK(st.M == 0);
    {   // 64 rows: eight slots with eight rows each, every other row accepted.
        int32_t p64[64], sl[32], ro[32], po[32];
        for (int i = 0; i < 64; ++i) p64[i] = 1000 * (i / 8) + i % 8;
        for (int i = 0; i < 32; ++i) { ro[i] = 2 * i; sl[i] = ro[i] / 8; po[i] = p64[ro[i]]; }
        st.arm(p64, 64);
        CHECK(st.M == 64 && st.covers(ro, po, 32));
        ++po[31]; CHECK(!st.covers(ro, po, 32)); --po[31];
        const auto w = ew::make_commit(sl, ro, po, 32, 128);
        CHECK(w.n == 32 && w.row[31] == 62 && w.slot[31] == 7 && w.ring[31] == 7006 % 128);
    }
    st.arm(pos, 5); st.clear(); CHECK(!st.covers(prim, pp, 1));

    // Prefetch plan: inside the rank's shard, line-sized head, within the cap.
    const auto* base = reinterpret_cast<const uint8_t*>(uintptr_t(1) << 20);
    for (int r = 0; r < 4; ++r) {
        const auto s = ew::pf_span(base, r * 6400, 6400, 6144, ew::kL1GapBytes);
        CHECK(s.ptr == base + size_t(r) * 6400 * 6144 && s.rows == 6400 && s.stride == 6144);
        CHECK(s.head % 128 == 0 && s.head > 0 && s.head <= 6144 && size_t(s.head) * s.rows <= ew::kL1GapBytes);
    }
    CHECK(ew::pf_span(base, 0, 320, 5120, SIZE_MAX).head == 5120 && ew::pf_span(nullptr, 0, 1, 1, 1).ptr == nullptr);
    CHECK(ew::pf_span(base, 0, 6400, 6144, 100).ptr == nullptr);

    // The layer 14 segment must not reuse a graph that still contains the projection.
    using namespace ds41::runtime;
    DecodeGraphKey k{}; k.M = 4;
    const auto serial = make_decode_graph_segment_key(k, kDecodeGraphSegmentC, 0x03u);
    const auto ahead = make_decode_graph_segment_key(k, kDecodeGraphSegmentC, 0x43u);
    CHECK(!(serial == ahead) && serial.engram_mask == 0x02u && ahead.engram_mask == 0x42u);
    CHECK(make_decode_graph_segment_key(k, kDecodeGraphSegmentB, 0x43u) == make_decode_graph_segment_key(k, kDecodeGraphSegmentB, 0x03u));

    if (g_fail) { std::fprintf(stderr, "%d failures\n", g_fail); return 1; }
    std::puts("test_early_work_host: PASS");
    return 0;
}
