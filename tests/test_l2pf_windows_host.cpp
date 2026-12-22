// tests/test_l2pf_windows_host.cpp — DS41_L2PF_WINDOWS policy (host only)
//
// Checks the env parser, the per-window M gates, the wq_b slice and the W4
// span order against the real TP4 shapes, and the stale-skip truth table.
// The decisions depend only on (mask, M), so they are rank-symmetric.
#include "ds41_l2pf_windows.hpp"
#include "ds41_config.h"
#include "ds41_router_l2_prefetch.hpp"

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
    // Unset/empty = every window; "0" = off.
    CHECK(kDefaultMask == kAll);
    CHECK(parse(nullptr) == kAll);
    CHECK(parse("") == kAll);
    CHECK(parse("0") == 0u);
    CHECK(parse("1") == kAgWqb);
    CHECK(parse("2") == kAttnArGate);
    CHECK(parse("4") == kW3EvictNormal);
    CHECK(parse("8") == kW1Qkv);
    CHECK(parse("15") == (kAll & ~kW1Post));  // the v0.7.9 default
    CHECK(parse("16") == kW1Post);
    CHECK(parse("31") == kAll);
    CHECK(parse("9") == (kAgWqb | kW1Qkv));
    CHECK(parse("32") == 0u);      // out of range: off, not truncated
    CHECK(parse("-1") == 0u);
    CHECK(parse("1 ") == 0u);
    CHECK(parse("0x3") == 0u);
    CHECK(parse("on") == 0u);
    CHECK(parse("99999999999999999999") == 0u);  // no overflow wrap
    // recognised(): only malformed set values warn.
    CHECK(recognised(nullptr) && recognised("") && recognised("0") && recognised("31") && recognised("9"));
    CHECK(!recognised("32") && !recognised("on") && !recognised("1 ") && !recognised("-1") && !recognised("00x"));
}

void test_gates() {
    for (int M = -1; M <= 64; ++M) {
        CHECK(!ag_wqb_on(0u, M) && !attn_ar_gate_on(0u, M) && !w1_qkv_on(0u, M));
        CHECK(ag_wqb_on(kAll, M) == (M >= 1 && M <= kAgWqbMaxM));
        CHECK(attn_ar_gate_on(kAll, M) == (M >= 1 && M <= kAttnArMaxM));
        CHECK(w1_qkv_on(kAll, M) == (M >= 1 && M <= kW1QkvMaxM));
        CHECK(w1_post_on(kAll, M) == (M >= 17 && M <= 32));
        CHECK(!w1_post_on(0u, M) && !w1_post_on(kAll & ~kW1Post, M));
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

// P2-4: every bulk chunk is 16-byte aligned, a non-zero multiple of 16 and inside the span.
void test_bulk_chunks() {
    using namespace ds41::p20bd;
    size_t checked = 0;
    for (uintptr_t base = 0x10000; base < 0x10000 + 32; ++base) {
        for (size_t bytes : {size_t{0}, size_t{1}, size_t{15}, size_t{16}, size_t{17}, size_t{31}, size_t{4095},
                             kZ2bBulkChunkBytes - 1, kZ2bBulkChunkBytes, kZ2bBulkChunkBytes + 1,
                             kZ2bBulkChunkBytes + 17, size_t{2} << 20, (size_t{2} << 20) + 7, (size_t{9} << 20) - 3}) {
            const Z2bBulkSpan sp = plan_z2b_bulk_span(base, bytes);
            uint64_t sum = 0;
            for (size_t i = 0; i < sp.chunk_count(); ++i) {
                const uintptr_t a = base + sp.offset + i * kZ2bBulkChunkBytes;
                const uint32_t n = sp.chunk_bytes(i);
                CHECK(z2b_bulk_chunk_ok(a, n));
                CHECK(a >= base && a + n <= base + bytes);
                sum += n;
                ++checked;
            }
            CHECK(sum == sp.bytes && sp.bytes % 16 == 0 && sp.bytes + 30 >= bytes);  // loses < 16 B each end
            CHECK(sp.chunk_bytes(sp.chunk_count()) == 0u);
        }
    }
    CHECK(checked > 1000);
    CHECK(!z2b_bulk_chunk_ok(0x10, 0) && !z2b_bulk_chunk_ok(0x11, 16) && !z2b_bulk_chunk_ok(0x10, 24));
    CHECK(!plan_z2b_bulk_span(0, 64).bytes);                  // null base
    CHECK(!plan_z2b_bulk_span(UINTPTR_MAX - 8, 64).bytes);    // wrap
}

// P2-2: the attention-core prefetch duration cap.
void test_attn_l2pf_clamp() {
    using namespace ds41::p20bd;
    const size_t MiB = size_t{1} << 20;
    // The v0.7.9 default (2 MiB, 1 CTA, 128 ns) is 16.4 us and is not touched.
    CHECK(attn_l2pf_nominal_ns(2 * MiB, 1, 128) == 16384u);
    CHECK(clamp_attn_l2pf_cap_bytes(2 * MiB, 1, 128) == 2 * MiB);
    // Unpaced: DRAM-bound estimate. 9 MiB at 200 GB/s = 47.2 us -> kept; 20 MiB -> clamped to 48 us.
    CHECK(clamp_attn_l2pf_cap_bytes(9 * MiB, 2, 0) == 9 * MiB);
    const size_t c20 = clamp_attn_l2pf_cap_bytes(20 * MiB, 2, 0);
    CHECK(c20 < 20 * MiB && c20 % 128 == 0 && attn_l2pf_nominal_ns(c20, 2, 0) <= kAttnL2pfMaxNs);
    // Slow pace: 20 MiB, 1 CTA, 256 ns = 328 us nominal -> clamped.
    CHECK(attn_l2pf_nominal_ns(20 * MiB, 1, 256) > kAttnL2pfMaxNs);
    const size_t c = clamp_attn_l2pf_cap_bytes(20 * MiB, 1, 256);
    CHECK(c > 0 && c % 128 == 0 && attn_l2pf_nominal_ns(c, 1, 256) <= kAttnL2pfMaxNs);
    // More CTAs allow more bytes at the same pace.
    CHECK(clamp_attn_l2pf_cap_bytes(20 * MiB, 4, 256) > c);
    // Monotone and never above the request.
    for (int ctas = 1; ctas <= 8; ++ctas)
        for (uint32_t pace : {0u, 16u, 64u, 128u, 200u, 256u})
            for (size_t mb = 0; mb <= 20; ++mb) {
                const size_t r = clamp_attn_l2pf_cap_bytes(mb * MiB, ctas, pace);
                CHECK(r <= mb * MiB && attn_l2pf_nominal_ns(r, ctas, pace) <= kAttnL2pfMaxNs);
            }
}

// Bit 16: each warp stops wherever it was when the collective landed and the post-arrival
// kernel resumes there. Every byte of both spans is hinted exactly once, whatever the cursors.
void test_post_cursor() {
    std::vector<uint8_t> a(1), b(1);
    uint32_t rnd = 12345u;
    for (uint64_t b0 : {uint64_t{0}, uint64_t{1}, uint64_t{4096}, uint64_t{28672}, uint64_t{28673}, uint64_t{1638400}}) {
        for (uint64_t b1 : {uint64_t{0}, uint64_t{130}, uint64_t{8} << 20, (uint64_t{3} << 20) + 77}) {
            PostSpans s{};
            s.ptr[0] = b0 ? a.data() : nullptr; s.bytes[0] = b0;
            s.ptr[1] = b1 ? b.data() : nullptr; s.bytes[1] = b1;
            const uint32_t total = pf_total_iters(s);
            CHECK((total == 0u) == (b0 + b1 == 0u));
            std::vector<uint8_t> seen[2] = {std::vector<uint8_t>((b0 + 4095) / 4096), std::vector<uint8_t>((b1 + 4095) / 4096)};
            uint64_t sum = 0;
            for (uint32_t w = 0; w < kPfWarps; ++w) {
                rnd = rnd * 1664525u + 1013904223u;
                const uint32_t stop = total ? (rnd >> 8) % (total + 1) : 0u;  // this warp's cursor
                for (int phase = 0; phase < 2; ++phase) {
                    for (uint32_t k = phase ? stop : 0u; k < (phase ? total : stop); ++k) {
                        const PfChunk c = pf_chunk(s, k, w);
                        if (c.bytes == 0u) continue;
                        CHECK(c.span == 0 || c.span == 1);
                        CHECK(c.off % 4096 == 0 && c.off + c.bytes <= s.bytes[c.span] && c.bytes <= 4096u);
                        CHECK(seen[c.span][c.off / 4096]++ == 0);
                        sum += c.bytes;
                    }
                }
            }
            CHECK(sum == b0 + b1);
            // Past the end (a stale cursor): nothing is issued, never out of bounds.
            for (uint32_t w = 0; w < 8; ++w) CHECK(pf_chunk(s, total, w).bytes == 0u && pf_chunk(s, total + 1000u, w).bytes == 0u);
        }
    }
}

// DS41_L2PF_W1_WQB_TAIL: gate, spans and their order, on the TP4 shapes.
void test_w1_tail() {
    for (int M = -1; M <= 64; ++M) {
        CHECK(!w1_tail_on(false, kAll, M));
        CHECK(w1_tail_on(true, kAll, M) == (M >= 4 && M <= 8));
        CHECK(!w1_tail_on(true, kAll & ~kAgWqb, M));  // without W2 the wq_b head stays in this window
        CHECK(!w1_tail_on(true, kAll & ~kW1Qkv, M));
    }
    const uint8_t* const base = reinterpret_cast<const uint8_t*>(uintptr_t(1) << 30);
    CHECK(kW1TailBytes == size_t(6) << 20 && kW1TailBytes <= kSpanCapBytes);
    constexpr size_t rows = 8192, cols = 1280, slice = rows * cols;
    for (int rank = 0; rank < 4; ++rank) {
        const Span all = wq_b_raw_span(base, 32768, 1280, rank * 8192, 8192, SIZE_MAX);
        const uint8_t* const begin = base + rank * slice;
        CHECK(all.ptr == begin && all.bytes == slice);
        const Span tail = span_tail(all, cols, kW1TailBytes);
        CHECK(tail.bytes % cols == 0u && tail.bytes <= kW1TailBytes && tail.bytes + cols > kW1TailBytes);
        CHECK(static_cast<const uint8_t*>(tail.ptr) + tail.bytes == begin + slice);
        // W2 starts at the head. In its ~7 us it reads about 1.7 MB, far from the tail.
        CHECK(static_cast<const uint8_t*>(tail.ptr) - begin >= (4 << 20));
    }
    // A slice shorter than the cap is taken whole, a short last unit is dropped at the far end only.
    CHECK(span_tail({base, 2560u}, 1280u, kW1TailBytes).ptr == base);
    CHECK(span_tail({base, 1000u}, 128u, 512u).bytes == 512u);
    CHECK(span_tail({base, 1000u}, 128u, 512u).ptr == base + 488);
    CHECK(span_head({base, 1000u}, 128u, 4096u).bytes == 896u);
    CHECK(!span_head({base, 100u}, 128u, 4096u).valid() && !span_tail({base, 100u}, 128u, 4096u).valid());
    CHECK(!span_head({nullptr, 4096u}, 128u, 4096u).valid() && !span_head({base, 4096u}, 0u, 4096u).valid());
    // LM head: INT8 rows of 5,120 B, g16 tiles of 23,040 B, both within 5 MB.
    for (size_t unit : {size_t(5120), size_t(2560), size_t(23040)}) {
        const Span h = span_head({base, size_t(90) << 20}, unit, kHeadHintBytes);
        CHECK(h.ptr == base && h.bytes % unit == 0u && h.bytes <= 5000000u && h.bytes + unit > 5000000u);
    }
    // One contiguous row; nothing the wait kernel would clamp.
    const auto r = as_rows({base, 4096u});
    CHECK(r.ptr == base && r.rows == 1u && r.head == 4096u && r.stride == 4096u);
    CHECK(as_rows({}).ptr == nullptr && as_rows({base, kSpanCapBytes + 1u}).ptr == nullptr);

    const Span qa{base, 1638400u}, kv{base + 8192, 655360u}, tail{base + 65536, 4096u}, engram{base + 131072, 8192u};
    const W1Plan layer = w1_tail_plan(qa, kv, tail, {});
    CHECK(layer.s0.ptr == qa.ptr && layer.s1.ptr == kv.ptr && layer.s2.ptr == tail.ptr && layer.s2.head == tail.bytes);
    const W1Plan l1 = w1_tail_plan(qa, kv, tail, engram);
    CHECK(l1.s0.ptr == engram.ptr && l1.s1.ptr == qa.ptr && l1.s2.ptr == kv.ptr && l1.s2.head == kv.bytes);
    CHECK(w1_tail_plan(qa, kv, {}, {}).s2.ptr == nullptr);
}

void test_env_cached() {
    CHECK(w1_tail_enabled() == ds41::parse_bool_with_default(std::getenv("DS41_L2PF_W1_WQB_TAIL"), false));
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
    test_bulk_chunks();
    test_attn_l2pf_clamp();
    test_post_cursor();
    test_w1_tail();
    test_env_cached();
    if (g_fail) {
        std::fprintf(stderr, "test_l2pf_windows_host: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("PASS DS41_L2PF_WINDOWS parser, gates, wq_b slice, W4 order, stale-skip fix, bulk chunks, W3 clamp, post cursor, W1 tail");
    return 0;
}
