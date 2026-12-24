// tests/test_l2pf_windows_host.cpp — DS41_L2PF_WINDOWS policy (host only)
//
// Checks the env parser, the per-window M gates, the wq_b slice and the W4
// span order against the real TP4 shapes, and the stale-skip truth table.
// The decisions depend only on (mask, M), so they are rank-symmetric.
#include "ds41_l2pf_windows.hpp"
#include "ds41_config.h"
#include "ds41_dspark_wait_l2pf.hpp"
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
        // DS41_L2PF_W1_TAIL_MIN_M moves the lower end only.
        for (int min_m = 1; min_m <= 8; ++min_m) CHECK(w1_tail_on(true, kAll, M, min_m) == (M >= min_m && M <= 8));
    }
    for (const char* v : {(const char*)nullptr, "", "0", "9", "02", "2 ", " 2", "-1", "x", "10"}) {
        CHECK(parse_w1_tail_min_m(v) == 4 && w1_tail_min_m_recognised(v) == (v == nullptr || v[0] == '\0'));
    }
    for (int m = 1; m <= 8; ++m) {
        const char v[2] = {char('0' + m), '\0'};
        CHECK(parse_w1_tail_min_m(v) == m && w1_tail_min_m_recognised(v));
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
    const auto same = [](const Span& a, const Span& b) { return a.ptr == b.ptr && a.bytes == b.bytes; };
    const auto third = [](const ds41::early_work::PfSpan& a, const Span& b) {
        return a.ptr == b.ptr && a.rows == 1u && a.head == b.bytes && a.stride == b.bytes;
    };
    const W1Plan layer = w1_tail_plan(qa, kv, tail, {}, 4);
    CHECK(same(layer.s0, qa) && same(layer.s1, kv) && third(layer.s2, tail));
    // Three ranks: the tail first, wkv last.
    const W1Plan layer3 = w1_tail_plan(qa, kv, tail, {}, 3);
    CHECK(same(layer3.s0, tail) && same(layer3.s1, qa) && third(layer3.s2, kv));
    for (int world : {3, 4}) {
        const W1Plan l1 = w1_tail_plan(qa, kv, tail, engram, world);
        CHECK(same(l1.s0, engram) && same(l1.s1, qa) && third(l1.s2, kv));
        // No tail: the order of the plain window.
        const W1Plan none = w1_tail_plan(qa, kv, {}, {}, world);
        CHECK(same(none.s0, qa) && same(none.s1, kv) && none.s2.ptr == nullptr);
    }
    // The real slices of three ranks: 24, 24 and 16 heads. The tail is the end of the rank's own rows.
    for (int rank = 0; rank < 3; ++rank) {
        const Span all = wq_b_shard_span(base, 32768, 1280, rank, 3, false, SIZE_MAX);
        const Span t = span_tail(all, cols, kW1TailBytes);
        const int first_head = rank * 24, heads = rank == 2 ? 16 : 24;
        CHECK(all.ptr == base + size_t(first_head) * 512 * cols && all.bytes == size_t(heads) * 512 * cols);
        CHECK(static_cast<const uint8_t*>(t.ptr) + t.bytes == base + size_t(first_head + heads) * 512 * cols);
        CHECK(same(w1_tail_plan(qa, kv, t, {}, 3).s0, t));
    }
}

// DS41_TP3_WQB_FULL_L2PF against the real slices of three ranks: 24, 24 and 16 heads of 512 x 1280 bytes.
void test_wqb_full() {
    for (int M = -1; M <= 200; ++M) {
        CHECK(wqb_full_on(true, 3, M) == (M >= 9 && M <= 42));
        CHECK(!wqb_full_on(false, 3, M));
        for (int world : {1, 2, 4}) CHECK(!wqb_full_on(true, world, M) && !wqb_full(world, M));
        // Never in the rows of the older wq_b tail, so the two cannot both apply.
        CHECK(!(wqb_full_on(true, 3, M) && w1_tail_on(true, kAll, M, 1)));
    }
    CHECK(wqb_full_enabled() == ds41::parse_bool_with_default(std::getenv("DS41_TP3_WQB_FULL_L2PF"), true));

    const uint8_t* const base = reinterpret_cast<const uint8_t*>(uintptr_t(1) << 30);
    const uint8_t* const qa_w = base + (size_t(1) << 28);
    const uint8_t* const kv_w = qa_w + (size_t(1) << 24);
    constexpr size_t cols = 1280, cap = kSpanCapBytes, head_bytes = cap / cols * cols;
    const auto at = [](const void* p) { return static_cast<const uint8_t*>(p); };
    for (int rank = 0; rank < 3; ++rank) {
        const size_t bytes = size_t(rank == 2 ? 16 : 24) * 512 * cols;
        CHECK(bytes == (rank == 2 ? 10485760u : 15728640u));
        for (bool in_pack : {false, true}) {
            const Span wqb = wq_b_shard_span(base, in_pack ? int(bytes / cols) : 32768, 1280, rank, 3, in_pack, SIZE_MAX);
            const uint8_t* const begin = base + (in_pack ? 0u : size_t(rank) * 24 * 512 * cols);
            CHECK(wqb.ptr == begin && wqb.bytes == bytes);
            const auto q = ds41::sharded::qkv_weight_span(rank, 1280, 5120, 1280, 3);
            const auto k = ds41::sharded::qkv_weight_span(rank, 512, 5120, 512, 3);
            const Span qa{qa_w + q.offset, q.bytes}, kv{kv_w + k.offset, k.bytes};
            for (int M = kWqbFullMinM; M <= kWqbFullMaxM; ++M) {
                const W1Plan p = wqb_full_plan(M, qa, kv, wqb, cols);
                // The wait kernels take at most 8 MiB per span.
                CHECK(p.s0.valid() && p.s1.valid() && p.s2.ptr != nullptr);
                CHECK(p.s0.bytes <= cap && p.s1.bytes <= cap && p.s2.head <= cap && p.s2.rows == 1u);
                if (M <= kAgWqbMaxM) {
                    CHECK(p.s0.ptr == qa.ptr && p.s0.bytes == qa.bytes);
                    CHECK(at(p.s1.ptr) + p.s1.bytes == begin + bytes && p.s1.bytes == head_bytes);
                    CHECK(p.s2.ptr == kv.ptr && p.s2.head == kv.bytes);
                    // W2 takes the first 8 MiB: no gap between the two.
                    const Span w2 = wq_b_shard_span(base, in_pack ? int(bytes / cols) : 32768, 1280, rank, 3, in_pack);
                    CHECK(w2.ptr == begin && at(p.s1.ptr) <= at(w2.ptr) + w2.bytes);
                } else {
                    // Every byte of the slice once, in order, then wq_a.
                    CHECK(p.s0.ptr == begin && p.s0.bytes == head_bytes);
                    CHECK(at(p.s1.ptr) == begin + p.s0.bytes && at(p.s1.ptr) + p.s1.bytes == begin + bytes);
                    CHECK(p.s1.bytes == (rank == 2 ? 2097920u : 7340800u));
                    CHECK(p.s2.ptr == qa.ptr && p.s2.head == qa.bytes);
                }
            }
        }
    }
    // A slice of at most one cap (a Z2B blob can be that short) leaves the second span empty.
    const SpanPair one = span_split({base, 4096u}, 128u);
    CHECK(one.s0.ptr == base && one.s0.bytes == 4096u && !one.s1.valid());
    CHECK(!span_split({base, 100u}, 128u).s0.valid() && !span_split({}, 128u).s0.valid());
    // Longer than two caps: capped, not wrapped.
    const SpanPair two = span_split({base, 3 * cap}, 128u);
    CHECK(two.s0.bytes == cap && two.s1.ptr == base + cap && two.s1.bytes == cap);
}

// DS41_DSPARK_WAIT_L2PF.
void test_dspark_wait() {
    namespace dw = ds41::dspark_wait_l2pf;
    // Unset: two or three ranks only. An explicit value wins on every cluster, a malformed one is off.
    for (const char* v : {(const char*)nullptr, ""}) CHECK(dw::enabled(v, 2) && dw::enabled(v, 3) && !dw::enabled(v, 4) && !dw::enabled(v, 1));
    for (int world : {2, 3, 4}) {
        CHECK(dw::enabled("1", world) && dw::enabled("on", world));
        CHECK(!dw::enabled("0", world) && !dw::enabled("off", world) && !dw::enabled("2", world));
    }
    CHECK(!dw::enabled("1", 1)); // no AllReduce, no wait

    const uint8_t* const base = reinterpret_cast<const uint8_t*>(uintptr_t(1) << 30);
    const Span a{base, 1500000u}, b{base + (1 << 24), 1500000u}, big{base, size_t(1) << 26};
    const auto same = [](const Span& x, const void* p, size_t n) { return x.ptr == p && x.bytes == n; };
    const auto none = [](const SpanPair& p) { return !p.s0.valid() && !p.s1.valid(); };
    constexpr size_t cap = 2u << 20;
    CHECK(dw::kCapBytes == cap);
    for (int M : {-1, 0, 9, 16, 128}) {
        CHECK(none(dw::attention_wait(M, a, b, true)) && none(dw::next_qkv_wait(M, a, b)) && none(dw::draft_head_wait(M, a)));
    }
    for (int M = 1; M <= 8; ++M) {
        // Gate first, the rest of the cap for shared_w1, which only some ranks read.
        const SpanPair at = dw::attention_wait(M, a, b, true);
        CHECK(same(at.s0, a.ptr, a.bytes) && same(at.s1, b.ptr, cap - a.bytes));
        const SpanPair no_shared = dw::attention_wait(M, a, b, false);
        CHECK(same(no_shared.s0, a.ptr, a.bytes) && !no_shared.s1.valid());
        const SpanPair no_gate = dw::attention_wait(M, {}, big, true);
        CHECK(!no_gate.s0.valid() && same(no_gate.s1, base, cap));
        CHECK(same(dw::draft_head_wait(M, big).s0, base, cap) && !dw::draft_head_wait(M, big).s1.valid());
        CHECK(same(dw::draft_head_wait(M, a).s0, a.ptr, a.bytes) && none(dw::draft_head_wait(M, {})));

        // The next block's rows, for the ranks of both clusters. wq_a has 1280 rows of 5120 bytes, wkv 512.
        const uint8_t* const qw = base;
        const uint8_t* const kw = base + (size_t(1) << 25);
        for (int world : {3, 4}) {
            size_t q_sum = 0u, k_sum = 0u;
            for (int rank = 0; rank < world; ++rank) {
                const Span q = dw::projection_rows(qw, 1280, 5120, 1280, rank, world, true);
                const Span k = dw::projection_rows(kw, 512, 5120, 512, rank, world, true);
                CHECK(q.ptr == qw + q_sum && k.ptr == kw + k_sum); // ranks follow each other without a gap
                q_sum += q.bytes;
                k_sum += k.bytes;
                const SpanPair p = dw::next_qkv_wait(M, q, k);
                CHECK(p.s0.ptr == q.ptr && p.s0.bytes + p.s1.bytes <= cap);
                if (world == 4) {
                    CHECK(q.bytes == 1638400u && same(p.s0, q.ptr, 1638400u) && same(p.s1, k.ptr, cap - 1638400u));
                } else {
                    // 448, 416, 416 rows: wq_a alone fills the cap.
                    CHECK(q.bytes == (rank == 0 ? 448u : 416u) * 5120u && same(p.s0, q.ptr, cap) && !p.s1.valid());
                }
            }
            CHECK(q_sum == 1280u * 5120u && k_sum == 512u * 5120u);
        }
    }
    // Unsharded reads take the whole matrix. A matrix of another shape has no shard.
    CHECK(same(dw::projection_rows(base, 1280, 5120, 1280, 2, 3, false), base, 1280u * 5120u));
    CHECK(!dw::projection_rows(base, 1280, 4096, 1280, 0, 3, true).valid());
    CHECK(!dw::projection_rows(nullptr, 1280, 5120, 1280, 0, 3, false).valid() && !dw::projection_rows(base, 0, 5120, 1280, 0, 3, false).valid());
}

void test_env_cached() {
    CHECK(w1_tail_enabled() == ds41::parse_bool_with_default(std::getenv("DS41_L2PF_W1_WQB_TAIL"), true));
    CHECK(w1_tail_min_m() == parse_w1_tail_min_m(std::getenv("DS41_L2PF_W1_TAIL_MIN_M")));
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
    test_wqb_full();
    test_dspark_wait();
    test_env_cached();
    if (g_fail) {
        std::fprintf(stderr, "test_l2pf_windows_host: %d failure(s)\n", g_fail);
        return 1;
    }
    std::puts("PASS DS41_L2PF_WINDOWS parser, gates, wq_b slice, W4 order, stale-skip fix, bulk chunks, W3 clamp, post cursor, W1 tail, whole wq_b at three ranks, DSpark waits");
    return 0;
}
