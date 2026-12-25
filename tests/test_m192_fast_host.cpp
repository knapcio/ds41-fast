// tests/test_m192_fast_host.cpp — DS41_DECODE_M192_FAST: parser, gates, LM head parts and planner prices
// (host only). The byte comparison on a GB10 is tests/test_m192_fast_gpu.cu (`make test-m192-fast-gpu`).
#include "ds41_conc_unify.hpp"
#include "ds41_decode_m192_fast.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_sharded_reads.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace m192 = ds41::m192_fast;
namespace g16 = ds41::lmhead_g16;
namespace pb = ds41::profiled_budget;

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static_assert(m192::kMaxM == pb::kExtMaxRows && m192::kMinM == m192::kBaseMaxM + 1);
// The default (and "1") is the set that was faster on a GB10. One W1/W3 kernel was 10 to 12 ms slower from
// 160 rows on, and the planner prices were measured without the other bits, so both need their own bit.
static_assert(m192::kAll == (2 | 4 | 8 | 16 | 64) && (m192::kAll & (m192::kOneW1W3 | m192::kCostKnots)) == 0);
static_assert(m192::kDefaultMask == m192::kAll); // since v0.15.0

static void parser() {
    CHECK(m192::parse(nullptr) == 94u && m192::parse("") == 94u && m192::parse("0") == 0u);
    CHECK(m192::recognised(nullptr) && m192::recognised("") && m192::recognised("0"));
    CHECK(m192::parse("1") == 94u && m192::parse("94") == 94u && m192::recognised("1"));
    CHECK(!m192::kernel_on(m192::parse("1"), m192::kOneW1W3, 160, true, true));
    CHECK(m192::kernel_on(m192::parse("32"), m192::kOneW1W3, 160, true, true));
    for (unsigned m = 2; m <= 300; ++m) {
        const std::string v = std::to_string(m);
        const bool ok = m <= m192::kKnown && m % 2 == 0;
        CHECK(m192::parse(v.c_str()) == (ok ? m : 0u) && m192::recognised(v.c_str()) == ok);
    }
    for (const char* v : {"-2", "+2", " 2", "2 ", "02", "00", "2,4", "0x2", "on", "4294967298", "18446744073709551618"})
        CHECK(m192::parse(v) == 0u && !m192::recognised(v));
}

// "0" is the way back to v0.14.0: no gate opens, the buffers and the startup digest are the old ones.
static void off_path() {
    setenv("DS41_DECODE_M192_FAST", "0", 1);
    const unsigned off = m192::from_env();
    unsetenv("DS41_DECODE_M192_FAST");
    CHECK(off == 0u && m192::from_env() == m192::kDefaultMask);
    for (unsigned b = 2; b <= m192::kCostKnots; b *= 2) for (int M = 0; M <= 260; ++M)
        CHECK(!m192::kernel_on(off, b, M, true, true));
    CHECK(m192::shard_scratch_rows(off, 128) == 128 && m192::head_parts_max_rows(off, 64) == 0);
    CHECK(m192::startup_tag(off) == 0u && m192::fold_startup_agreement(12345u, off) == 12345u);
    CHECK(!pb::Config::from_env(off).cost.wide && pb::Config::from_env(off).table_digest() == 0u);
}

static void gates() {
    const unsigned bits[] = {m192::kQkv, m192::kEngramWkv, m192::kSharedSide, m192::kRouter, m192::kOneW1W3,
                             m192::kHeadParts, m192::kCostKnots};
    unsigned all = 0;
    for (unsigned b : bits) { CHECK((all & b) == 0u); all |= b; }
    CHECK(all == m192::kKnown);
    for (unsigned m = 0; m <= m192::kKnown; m += 2) for (unsigned b : bits) for (int M = 0; M <= 260; ++M) {
        // Head parts and planner prices are not kernel gates: they do not depend on BINV or on the pass.
        const bool want = (m & b) && b < m192::kHeadParts && M >= 129 && M <= 192;
        CHECK(m192::kernel_on(m, b, M, true, true) == want);
        CHECK(!m192::kernel_on(m, b, M, false, true)); // a prefill chunk of the same size
        CHECK(!m192::kernel_on(m, b, M, true, false)); // BINV=0
    }
    CHECK(m192::max_m(false) == 128 && m192::max_m(true) == 192);

    // Off, or only bits without a sharded read: the buffers of v0.14.0.
    for (unsigned m = 0; m <= m192::kKnown; m += 2)
        CHECK(m192::shard_scratch_rows(m, 128) == ((m & 6u) ? 192 : 128));
    CHECK(m192::shard_scratch_rows(6, 256) == 256);

    for (unsigned m = 0; m <= m192::kKnown; m += 2) {
        const auto d = m192::fold_startup_agreement(12345u, m);
        CHECK((d == 12345u) == (m == 0u));
        for (unsigned o = 0; o < m; o += 2) CHECK(m192::fold_startup_agreement(12345u, o) != d);
    }
}

static void sharded_reads() {
    namespace sh = ds41::sharded;
    for (const char* k : {"DS41_SHARD_QKV", "DS41_SHARD_ENGRAM_WKV", "DS41_SHARD_QKV_MAX_M"}) unsetenv(k);
    const auto qkv = [](int M, bool wide, int world = 4, bool gather = true, bool sp = false) {
        return sh::should_shard_qkv(world, M, 1280, 512, gather, true, sp, wide);
    };
    const auto wkv = [](int M, bool wide, int world = 4, bool gather = true, bool sp = false) {
        return sh::should_shard_engram_wkv(world, M, 25600, gather, true, sp, wide);
    };
    for (int M = 0; M <= 260; ++M) {
        CHECK(sh::should_shard_qkv(4, M, 1280, 512, true, true, false) == (M >= 1 && M <= 128)); // as before
        CHECK(sh::should_shard_engram_wkv(4, M, 25600, true, true, false) == (M >= 1 && M <= 128));
        CHECK(qkv(M, false) == (M >= 1 && M <= 128) && wkv(M, false) == (M >= 1 && M <= 128));
        CHECK(qkv(M, true) == (M >= 1 && M <= 192) && wkv(M, true) == (M >= 1 && M <= 192));
        CHECK(!qkv(M, true, 1) && !qkv(M, true, 4, false) && !qkv(M, true, 4, true, true));
        CHECK(!wkv(M, true, 1) && !wkv(M, true, 4, false) && !wkv(M, true, 4, true, true));
        // Two and three ranks shard at the same row counts as four; one rank never shards.
        for (bool wide : {false, true}) {
            CHECK(qkv(M, wide, 3) == qkv(M, wide) && wkv(M, wide, 3) == wkv(M, wide));
            CHECK(qkv(M, wide, 2) == qkv(M, wide) && wkv(M, wide, 2) == wkv(M, wide));
            CHECK(sh::should_shard_main_proj(3, M, 5120, true, true) == sh::should_shard_main_proj(4, M, 5120, true, true));
            CHECK(sh::should_shard_main_proj(2, M, 5120, true, true) == sh::should_shard_main_proj(4, M, 5120, true, true));
            CHECK(!qkv(M, wide, 3, false) && !wkv(M, wide, 3, false) &&
                  !qkv(M, wide, 2, false) && !wkv(M, wide, 2, false));
        }
    }
    setenv("DS41_SHARD_QKV_MAX_M", "64", 1); // an explicit lower limit wins
    for (int M : {64, 65, 128, 160}) CHECK(qkv(M, true) == (M <= 64) && qkv(M, false) == (M <= 64));
    unsetenv("DS41_SHARD_QKV_MAX_M");
    setenv("DS41_SHARD_QKV", "0", 1);
    setenv("DS41_SHARD_ENGRAM_WKV", "0", 1);
    CHECK(!qkv(160, true) && !wkv(160, true));
    unsetenv("DS41_SHARD_QKV");
    unsetenv("DS41_SHARD_ENGRAM_WKV");
}

static void head_parts() {
    CHECK(m192::head_parts_max_rows(0, 64) == 0 && m192::head_parts_max_rows(m192::kAll & ~64u, 64) == 0);
    CHECK(m192::head_parts_max_rows(64, 64) == 192 && m192::head_parts_max_rows(64, 63) == 0 &&
          m192::head_parts_max_rows(m192::kAll, 16) == 0);
    for (int widest : {16, 32, 64}) for (int rows = 1; rows <= 192; ++rows) {
        const int part = m192::head_part_rows(rows, widest);
        int seen = 0, n = 0;
        for (int m0 = 0; m0 < rows; m0 += part, ++n) seen += std::min(part, rows - m0);
        CHECK(part >= 1 && part <= widest && seen == rows && n == (rows + widest - 1) / widest);
        if (rows <= widest) CHECK(part == rows);
    }
    CHECK(m192::head_part_rows(80, 64) == 40 && m192::head_part_rows(160, 64) == 54 && m192::head_part_rows(192, 64) == 64);

    using g16::HeadPath;
    for (bool int8 : {false, true}) for (int rows = 1; rows <= 260; ++rows) {
        g16::HeadCaps off;
        off.bf16_head = off.certified = off.g16 = true;
        off.g16_max_rows = 64;
        off.int8 = int8;
        off.int8_max_m = 96;
        g16::HeadCaps on = off;
        on.g16_parts_max = m192::head_parts_max_rows(m192::kAll, on.g16_max_rows);
        CHECK(g16::select_head_path(rows, false, off) == (rows <= 64 ? HeadPath::kG16 :
              int8 && rows <= 96 ? HeadPath::kInt8 : HeadPath::kDense));
        // The same answer with and without the INT8 table: ranks may differ in it, but not in the exchanges.
        CHECK(g16::select_head_path(rows, false, on) == (rows <= 192 ? HeadPath::kG16 : HeadPath::kDense));
        CHECK(!g16::wants_int8_fallback(rows, false, on));
        CHECK(g16::select_head_path(rows, true, on) == HeadPath::kDense);
        on.certified = false;
        CHECK(g16::select_head_path(rows, false, on) == HeadPath::kDense);
    }
}

static void prices() {
    // A GB10 SM has room for 99 KiB of shared memory. The router keeps 192 row masks per expert.
    constexpr size_t router = 6u * 4u * 384u + 4u * 384u + 192u * 6u * (2u + 4u);
    static_assert(router < 18u * 1024u);

    const pb::CostTable flat;
    pb::CostTable wide;
    wide.wide = true;
    CHECK(!flat.wide && flat.digest() != wide.digest() && !wide.equals(flat));
    for (int c = 2; c <= 64; ++c) {
        for (int m = 1; m <= 64; ++m) CHECK(wide.forward_ms(m, c) == flat.forward_ms(m, c));
        for (int m = 65; m <= 260; ++m) {
            const float tail = 0.8f * static_cast<float>(std::min(m, 192) - 64);
            CHECK(std::fabs(flat.forward_ms(m, c) - flat.forward_ms(64, c) - tail) < 1e-3f);
            CHECK(wide.forward_ms(m, c) >= wide.forward_ms(m - 1, c));
        }
        for (size_t k = 0; k < pb::kWideKnotRows.size(); ++k)
            CHECK(std::fabs(wide.forward_ms(pb::kWideKnotRows[k], c) - wide.forward_ms(64, c) - wide.wide_ms[k]) < 1e-3f);
        // 192 rows keep their price, 128 rows are cheap and 160 are dear against the flat tail.
        CHECK(std::fabs(wide.forward_ms(192, c) - flat.forward_ms(192, c)) < 1e-3f);
        CHECK(wide.forward_ms(128, c) < flat.forward_ms(128, c) && wide.forward_ms(160, c) > flat.forward_ms(160, c) + 8.0f);
        CHECK(wide.forward_ms(193, c) == wide.forward_ms(192, c));
    }

    // "wide:" is read only with the bit, replaces the five prices, and is all or nothing.
    pb::CostTable t = flat;
    CHECK(!t.parse("wide:1,2,3,4,5") && t.equals(flat));
    t = wide;
    CHECK(t.parse("tail:0.7;wide:10,20,40,60,70;16:40,50,52,60,64,70,80,95,110"));
    CHECK(t.wide_ms[0] == 10.0f && t.wide_ms[4] == 70.0f && t.tail_ms_per_row == 0.7f && t.forward_ms(64, 16) == 110.0f);
    CHECK(t.forward_ms(160, 16) == 170.0f && t.forward_ms(144, 16) == 160.0f && t.digest() != wide.digest());
    const pb::CostTable before = t;
    for (const char* bad : {"wide:", "wide:1,2,3,4", "wide:1,2,3,4,5,6", "wide:2,1,3,4,5", "wide:0,1,2,3,4", "wide:1,2,3,4,x",
                            "wide:1,2,3,4,5x", "wid:1,2,3,4,5"})
        CHECK(!t.parse(bad) && t.equals(before));

    // 64 streams with a good first and a fair second draft, at most 160 rows: at the flat price 160 rows
    // look best, with the real shape the planner stops before the cliff. A larger gain still crosses it.
    const auto rows = [](float second, const pb::CostTable& t) {
        return pb::plan(std::vector<std::vector<float>>(64, {0.8f, second}), 2, 160, 0.0f, 0, t).rows;
    };
    CHECK(rows(0.6f, flat) == 160 && rows(0.6f, wide) == 128);
    CHECK(rows(0.8f, flat) == 160 && rows(0.8f, wide) == 160);

    for (const char* k : {"DS41_CONC_UNIFY", "DS41_PROFILED_BUDGET_TABLE", "DS41_DECODE_M192_FAST"}) unsetenv(k);
    CHECK(!pb::Config::from_env().cost.wide && pb::Config::from_env().table_digest() == 0u);
    for (const char* v : {"0", "1", "2", "94", "126", "129", "on"}) {
        const auto c = pb::Config::from_env(m192::parse(v));
        CHECK(!c.cost.wide && c.table_digest() == 0u);
    }
    for (const char* v : {"128", "222", "254"}) {
        const auto c = pb::Config::from_env(m192::parse(v));
        CHECK(c.cost.wide && c.table_digest() != 0u);
    }
    setenv("DS41_PROFILED_BUDGET_TABLE", "wide:10,20,40,60,70", 1);
    CHECK(!pb::Config::from_env(128u).table_rejected && pb::Config::from_env(128u).cost.wide_ms[2] == 40.0f);
    CHECK(pb::Config::from_env(0u).table_rejected && pb::Config::from_env(0u).table_digest() == 0u);
    unsetenv("DS41_PROFILED_BUDGET_TABLE");

    // main() has read the default mask. A later change must reach neither the kernels nor the planner: a
    // second engine would otherwise price rows for kernels it does not run.
    setenv("DS41_DECODE_M192_FAST", "254", 1);
    CHECK(m192::from_env() == 254u && m192::mask() == m192::kDefaultMask && m192::snapshot().known);
    CHECK(!pb::Config::from_env().cost.wide && pb::Config::from_env().table_digest() == 0u);
    unsetenv("DS41_DECODE_M192_FAST");
}

int main() {
    unsetenv("DS41_DECODE_M192_FAST");
    CHECK(m192::from_env() == 94u && m192::mask() == 94u && m192::snapshot().known);
    CHECK(ds41::conc_unify::decode_max_m(nullptr) == m192::kMaxM);
    parser();
    off_path();
    gates();
    sharded_reads();
    head_parts();
    prices();
    std::puts("test_m192_fast_host: OK");
    return 0;
}
