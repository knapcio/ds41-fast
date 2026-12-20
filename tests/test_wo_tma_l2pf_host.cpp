// tests/test_wo_tma_l2pf_host.cpp — DS41_WO_STATEFUL_L2PF policy, alignment & epoch invariants (host)
#include "ds41_wo_tma_l2pf.hpp"
#include "ds41_config.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

using namespace ds41::wo_tma_l2pf;

void test_env_parsers() {
    // Opt-in default OFF.
    CHECK(!parse_enabled(nullptr));
    CHECK(!parse_enabled(""));
    CHECK(!parse_enabled("0"));
    CHECK(parse_enabled("1"));
    CHECK(!parse_enabled("2"));
    CHECK(!parse_enabled("true"));
    CHECK(!parse_enabled("1 "));
    CHECK(!parse_enabled("-1"));

    CHECK(recognised_enabled(nullptr));
    CHECK(recognised_enabled(""));
    CHECK(recognised_enabled("0"));
    CHECK(recognised_enabled("1"));
    CHECK(!recognised_enabled("2"));
    CHECK(!recognised_enabled("on"));
    CHECK(!recognised_enabled("1 "));

    // Optional W2 skip_wqb flag: default OFF.
    CHECK(!parse_skip_wqb(nullptr));
    CHECK(!parse_skip_wqb(""));
    CHECK(!parse_skip_wqb("0"));
    CHECK(parse_skip_wqb("1"));
    CHECK(!parse_skip_wqb("2"));

    // Budget in MiB: default 8 MiB, clamped to 16 MiB, 8 KiB aligned.
    constexpr size_t kMiB = 1024u * 1024u;
    CHECK(parse_budget_bytes(nullptr) == 8u * kMiB);
    CHECK(parse_budget_bytes("") == 8u * kMiB);
    CHECK(parse_budget_bytes("0") == 0u);
    CHECK(parse_budget_bytes("4") == 4u * kMiB);
    CHECK(parse_budget_bytes("6") == 6u * kMiB);
    CHECK(parse_budget_bytes("8") == 8u * kMiB);
    CHECK(parse_budget_bytes("10") == 10u * kMiB);
    CHECK(parse_budget_bytes("16") == 16u * kMiB);
    CHECK(parse_budget_bytes("24") == 16u * kMiB); // hard clamp below GB10 24 MiB L2
    CHECK(parse_budget_bytes("-1") == 0u);
    // Malformed falls back cleanly to default 8 MiB.
    CHECK(parse_budget_bytes("abc") == 8u * kMiB);
    CHECK(parse_budget_bytes("8abc") == 8u * kMiB);
    CHECK(parse_budget_bytes("nan") == 8u * kMiB);
    CHECK(parse_budget_bytes("inf") == 8u * kMiB);
    // Recognised check.
    CHECK(recognised_budget_mb(nullptr));
    CHECK(recognised_budget_mb(""));
    CHECK(recognised_budget_mb("0"));
    CHECK(recognised_budget_mb("8.5"));
    CHECK(!recognised_budget_mb("-1"));
    CHECK(!recognised_budget_mb("8x"));
    CHECK(!recognised_budget_mb("nan"));

    // Max M: default 8, hard cap 16.
    CHECK(parse_max_m(nullptr) == 8);
    CHECK(parse_max_m("") == 8);
    CHECK(parse_max_m("0") == 0);
    CHECK(parse_max_m("-2") == 0);
    CHECK(parse_max_m("6") == 6);
    CHECK(parse_max_m("16") == 16);
    CHECK(parse_max_m("64") == 16);
    CHECK(parse_max_m("bad") == 8);

    // Pace (GB/s -> ns per 8 KiB chunk): default 200 GB/s -> 41 ns.
    CHECK(parse_ns_per_chunk(nullptr) == 41u);
    CHECK(parse_ns_per_chunk("") == 41u);
    CHECK(parse_ns_per_chunk("200") == 41u);
    CHECK(parse_ns_per_chunk("240") == 34u);
    CHECK(parse_ns_per_chunk("500") == 34u); // clamped to 240 GB/s
    CHECK(parse_ns_per_chunk("50") == 164u);
    CHECK(parse_ns_per_chunk("10") == 164u); // clamped to 50 GB/s
    CHECK(parse_ns_per_chunk("0") == 41u);
    CHECK(parse_ns_per_chunk("bad") == 41u);
}

void test_should_run_gate() {
    const size_t b8 = 8u << 20;
    CHECK(should_run(true, false, false, false, true, 2, 8, true, b8));
    CHECK(should_run(true, false, false, false, true, 8, 8, true, b8));
    CHECK(!should_run(false, false, false, false, true, 2, 8, true, b8));  // disabled
    CHECK(!should_run(true, true, false, false, true, 2, 8, true, b8));    // prefill
    CHECK(!should_run(true, false, true, false, true, 2, 8, true, b8));    // SP
    CHECK(!should_run(true, false, false, true, true, 2, 8, true, b8));    // enc cqsp64
    CHECK(!should_run(true, false, false, false, false, 2, 8, true, b8));  // non-lctx flash
    CHECK(!should_run(true, false, false, false, true, 0, 8, true, b8));   // M <= 0
    CHECK(!should_run(true, false, false, false, true, 9, 8, true, b8));   // M > max_m
    CHECK(!should_run(true, false, false, false, true, 2, 8, false, b8));  // no resources
    CHECK(!should_run(true, false, false, false, true, 2, 8, true, 0u));   // zero budget
    CHECK(!should_run(true, false, false, false, true, 2, 8, true, 4096u));// < 1 chunk
}

void test_queue_production_tp4_shapes() {
    // Production TP4 shapes:
    //   wo_a: 2048 x 4096 = 8,388,608 B (1024 chunks), scale = 64 x 128 = 8,192 B (1 chunk)
    //   wo_b Z2B: ~8,800,000 B (1075 chunks, tail 1792 B)
    const auto* woa    = reinterpret_cast<const uint8_t*>(0x10000000ull);
    const auto* woa_sc = reinterpret_cast<const uint8_t*>(0x20000000ull);
    const auto* wob    = reinterpret_cast<const uint8_t*>(0x30000000ull);
    constexpr size_t kWoaBytes   = 2048u * 4096u;
    constexpr size_t kWoaScBytes = 64u * 128u;
    constexpr size_t kWobBytes   = 8800000u; // multiple of 16, not multiple of 8192

    for (size_t mb : {size_t{4}, size_t{6}, size_t{8}, size_t{10}, size_t{16}}) {
        const WoTmaQueue q = plan_queue(
            woa, kWoaBytes, woa_sc, kWoaScBytes, wob, kWobBytes, nullptr, 0u, mb << 20);
        CHECK(q.valid());
        CHECK(q.count == 3);
        CHECK(q.end_chunk[0] == 1024u);
        CHECK(q.end_chunk[1] == 1025u);
        CHECK(q.total_chunks == 1025u + ((kWobBytes + kChunkBytes - 1u) / kChunkBytes));
        CHECK(q.budget_chunks == (mb << 20) / kChunkBytes);

        // Verify every single chunk in [0, total_chunks) is 16B aligned & in-bounds.
        uint64_t total_b = 0;
        for (uint32_t c = 0; c < q.total_chunks; ++c) {
            const uint8_t* addr = nullptr;
            uint32_t len = 0u;
            CHECK(lookup_chunk(q, c, addr, len));
            CHECK(chunk_legal(reinterpret_cast<uintptr_t>(addr), len));
            total_b += len;
        }
        CHECK(total_b == kWoaBytes + kWoaScBytes + kWobBytes);
        const uint8_t* oob_p = nullptr;
        uint32_t oob_n = 0u;
        CHECK(!lookup_chunk(q, q.total_chunks, oob_p, oob_n));
        CHECK(oob_p == nullptr && oob_n == 0u);
    }
}

void test_alignment_and_bounds_exhaustive() {
    size_t checked = 0;
    for (uintptr_t off = 0; off < 32; ++off) {
        const uintptr_t base = 0x100000ull + off;
        for (size_t sz : {size_t{0}, size_t{1}, size_t{15}, size_t{16}, size_t{17}, size_t{31},
                          size_t{32}, size_t{8191}, size_t{8192}, size_t{8193}, size_t{8208},
                          size_t{20000}, size_t{1u << 20} + 7u}) {
            WoTmaQueue q{};
            append_aligned_span(q, reinterpret_cast<const void*>(base), sz);
            uint64_t sum = 0;
            for (uint32_t c = 0; c < q.total_chunks; ++c) {
                const uint8_t* p = nullptr;
                uint32_t n = 0u;
                CHECK(lookup_chunk(q, c, p, n));
                const uintptr_t a = reinterpret_cast<uintptr_t>(p);
                CHECK(chunk_legal(a, n));
                CHECK(a >= base && a + n <= base + sz);
                sum += n;
                ++checked;
            }
            if (q.count == 1) {
                CHECK(sum == q.bytes[0]);
                CHECK(q.bytes[0] + 30u >= sz); // trims < 16B on each end
            } else {
                // Only valid to drop when fewer than 16 aligned bytes fit.
                const uintptr_t ab = (base + 15u) & ~uintptr_t{15u};
                CHECK(sz < (ab - base) + 16u);
            }
        }
    }
    CHECK(checked > 4000);

    // Null, tiny, wrap-around, and zero budget.
    WoTmaQueue bad{};
    append_aligned_span(bad, nullptr, 65536u);
    append_aligned_span(bad, reinterpret_cast<const void*>(UINTPTR_MAX - 8u), 64u);
    CHECK(bad.count == 0 && !bad.valid());
    CHECK(!plan_queue(reinterpret_cast<const void*>(0x10000ull), 65536u,
                      nullptr, 0u, nullptr, 0u, nullptr, 0u, 0u).valid());
    CHECK(!chunk_legal(0u, 16u));
    CHECK(!chunk_legal(0x10u, 0u));
    CHECK(!chunk_legal(0x11u, 16u));
    CHECK(!chunk_legal(0x10u, 24u));
    CHECK(!chunk_legal(0x10u, kChunkBytes + 16u));
}

void test_w3_pace_cap_and_epoch_wrap() {
    // 48000 ns / 41 ns = 1170 chunks (~9.14 MiB max inside W3 alone).
    CHECK(w3_max_chunks_for_pace(41u, 1024u) == 1024u);
    CHECK(w3_max_chunks_for_pace(41u, 2048u) == 1170u);
    CHECK(w3_max_chunks_for_pace(164u, 1024u) == 292u);
    CHECK(w3_max_chunks_for_pace(0u, 1024u) == 0u);
    CHECK(w3_max_chunks_for_pace(41u, 0u) == 0u);

    // Simulate monotonic W3 seen/done epoch across normal, late-start, early-finish,
    // and uint32_t wraparound (0xFFFFFFFD -> 0x00000002).
    WoTmaState st{};
    st.w3_seen_epoch = 0xFFFFFFFDu;
    st.w3_done_epoch = 0xFFFFFFFDu;
    for (int step = 0; step < 6; ++step) {
        const uint32_t my_ep = st.w3_seen_epoch;
        st.w3_seen_epoch = my_ep + 1u;
        if (step % 3 == 0) {
            // Normal: W3 runs while done == my_ep, then flash bumps done.
            CHECK(st.w3_done_epoch == my_ep);
            st.w3_done_epoch = st.w3_done_epoch + 1u;
            CHECK(st.w3_done_epoch != my_ep);
        } else if (step % 3 == 1) {
            // Late start: flash already bumped done BEFORE W3 entered loop!
            st.w3_done_epoch = st.w3_done_epoch + 1u;
            CHECK(st.w3_done_epoch != my_ep); // W3 exits immediately on iter 0!
        } else {
            // Early finish: W3 finished budget before flash bumped done.
            CHECK(st.w3_done_epoch == my_ep);
            st.w3_done_epoch = st.w3_done_epoch + 1u;
        }
        // End of segment join: both equal my_ep + 1.
        CHECK(st.w3_seen_epoch == st.w3_done_epoch);
    }
    CHECK(st.w3_seen_epoch == 3u);
    CHECK(st.w3_done_epoch == 3u);

    // Unsigned globaltimer wraparound safety: now < start across UINT64_MAX -> 0.
    CHECK(elapsed_ns_wrap_safe(1000ull, 1000ull) == 0ull);
    CHECK(elapsed_ns_wrap_safe(1500ull, 1000ull) == 500ull);
    CHECK(elapsed_ns_wrap_safe(400ull, UINT64_MAX - 99ull) == 500ull);
    CHECK(elapsed_ns_wrap_safe(kW3MaxDurationNs - 10ull, UINT64_MAX - 9ull) == kW3MaxDurationNs);
    CHECK(elapsed_ns_wrap_safe(kW3MaxDurationNs - 10ull, UINT64_MAX - 9ull) >= kW3MaxDurationNs);
}

} // namespace

int main() {
    test_env_parsers();
    test_should_run_gate();
    test_queue_production_tp4_shapes();
    test_alignment_and_bounds_exhaustive();
    test_w3_pace_cap_and_epoch_wrap();
    if (g_fail != 0) {
        std::fprintf(stderr, "FAIL: %d checks failed\n", g_fail);
        return 1;
    }
    std::puts("PASS DS41_WO_STATEFUL_L2PF host parsers, gates, alignment, TP4 shapes, pace cap, epoch wrap");
    return 0;
}
