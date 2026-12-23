// tests/test_force_prefill_fast_host.cpp: DS41_FORCE_PREFILL_FAST parsing, gates, SP threshold, row
// tiles and page-certificate bookkeeping (host only). The GB10 byte comparison and the timings are
// `make test-micro-ttft-fast-gpu`.
#include "ds41_csa2_cert_tracker.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_force_prefill_fast.hpp"
#include "ds41_prefix_resume.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <tuple>
#include <vector>

using namespace ds41;
using runtime::for_each_lctx_launch;
using runtime::for_each_lctx_tile;

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static void policy() {
    using namespace force_prefill_fast;
    // Default: the bit-identical parts. Sharding from 256 rows changes image chunks and stays opt-in.
    static_assert(kDefaultMask == 15u && kSp256MinRows == 256);
    static_assert(parse(nullptr) == 15u && parse("") == 15u && parse("0") == 0u && parse("1") == 15u);
    static_assert(startup_mask(15u) == startup_mask(14u) && startup_mask(15u) != startup_mask(31u) && startup_mask(0u) == 0u);
    CHECK(recognised(nullptr) && recognised("") && recognised("0"));
    for (unsigned m = 1; m <= 31; ++m) {
        const std::string v = std::to_string(m);
        CHECK(recognised(v.c_str()) && parse(v.c_str()) == ((m & 1u) ? (m | 14u) : m));
        CHECK((parse(v.c_str()) & kSp256) == (m & 16u)); // only its own bit
    }
    for (const char* v : {"32", "1000", "4294967298", "18446744073709551618", "-1", "01", "00", "2 ", " 2", "+2", "2,4", "on", "0x2"})
        CHECK(parse(v) == 0u && !recognised(v));

    for (unsigned m = 0; m <= 31; ++m) {
        for (int rows = -1; rows <= 700; ++rows) {
            for (int sp = 0; sp < 2; ++sp) {
                // Nothing outside the small prefill class, and nothing with the flag off.
                CHECK(!indexer_on(m, false, rows) && !moe_on(m, false, sp != 0) && !mhc_on(m, false, sp != 0, rows, rows));
                CHECK(indexer_on(m, true, rows) == ((m & 2u) != 0u && rows >= 1 && rows <= kIndexerMaxRows));
                CHECK(moe_on(m, true, sp != 0) == ((m & 4u) != 0u && sp == 0));
                CHECK(mhc_on(m, true, sp != 0, rows, rows) == ((m & 8u) != 0u && sp == 0 && rows >= 1 && rows <= kMhcMaxRows));
                CHECK(!mhc_on(m, true, sp != 0, rows, rows - 1)); // rows trimmed by the CED trapezoid
            }
        }
    }
}

// DS41_SP_MIN_M and the flag together, for both settings of BINV. Three ranks differ in one point: with the flag
// unset or empty they have bit 16. A flag that is set, the rollback values 15 and 0 too, gives them the numbers of four.
static void sp_threshold() {
    namespace fast = ds41::force_prefill_fast;
    struct Case { const char* fast; const char* sp_min; int binv0, binv1; };
    for (const Case& c : {Case{nullptr, nullptr, 640, 640}, Case{nullptr, "300", 300, 640}, Case{"0", nullptr, 640, 640},
                          Case{"0", "300", 300, 640}, Case{"1", nullptr, 640, 640}, Case{"15", nullptr, 640, 640},
                          Case{"14", nullptr, 640, 640}, Case{"15", "256", 256, 640},
                          Case{"16", nullptr, 640, 256}, Case{"16", "", 640, 256}, Case{"17", nullptr, 640, 256},
                          Case{"31", "0", 256, 256}, Case{"31", "300", 300, 300}, Case{"31", "640", 640, 640},
                          Case{"31", "1025", 1025, 1025}, Case{"99", nullptr, 640, 640}}) {
        if (c.fast) setenv("DS41_FORCE_PREFILL_FAST", c.fast, 1); else unsetenv("DS41_FORCE_PREFILL_FAST");
        if (c.sp_min) setenv("DS41_SP_MIN_M", c.sp_min, 1);       else unsetenv("DS41_SP_MIN_M");
        CHECK(prefix_resume::sp_min_rows_from_env(false, 4) == c.binv0);
        CHECK(prefix_resume::sp_min_rows_from_env(true, 4) == c.binv1);
        CHECK(prefix_resume::sp_min_rows_from_env(false, 3) == c.binv0);
        if (c.fast) CHECK(prefix_resume::sp_min_rows_from_env(true, 3) == c.binv1);
        if (c.fast) CHECK(fast::sp256_on(3) == fast::sp256_on(4) && fast::sp256_on(4) == ((fast::mask() & fast::kSp256) != 0u));
    }
    unsetenv("DS41_FORCE_PREFILL_FAST");
    for (const char* empty : {static_cast<const char*>(nullptr), ""}) {
        if (empty) setenv("DS41_FORCE_PREFILL_FAST", empty, 1);
        CHECK(fast::sp256_on(3) && !fast::sp256_on(4) && !fast::sp256_on(2) && !fast::sp256_on(1) && fast::mask() == 15u);
        for (const auto& [text, want] : {std::pair<const char*, int>{nullptr, 256}, {"", 256}, {"0", 256}, {"300", 300}, {"640", 640}, {"1025", 1025}}) {
            if (text) setenv("DS41_SP_MIN_M", text, 1); else unsetenv("DS41_SP_MIN_M");
            CHECK(prefix_resume::sp_min_rows_from_env(true, 3) == want);
            CHECK(prefix_resume::sp_min_rows_from_env(true, 4) == std::max(640, want));
        }
    }
    unsetenv("DS41_FORCE_PREFILL_FAST");
    unsetenv("DS41_SP_MIN_M");
}

// The indexer's row tiles cover every row once, fit the workspace, and are the launches decode makes
// for the same rows of one slot.
static void tiles() {
    for (const int cap : {1, 2, 3, 16, 32, 128}) {
        for (int rows = 0; rows <= 260; ++rows) {
            std::vector<std::tuple<int, int, int>> a, b;
            int next = 0;
            for_each_lctx_tile(rows, cap, [&](int first, int count, int qgrp) {
                CHECK(first == next && count >= 1 && count <= cap && qgrp >= 1);
                next += count;
                a.emplace_back(first, count, qgrp);
            });
            CHECK(next == rows);
            const std::vector<int32_t> slots(static_cast<size_t>(rows) + 1u, 3);
            for_each_lctx_launch(slots.data(), rows, cap, [&](int first, int count, int qgrp) { b.emplace_back(first, count, qgrp); });
            CHECK(a == b);
        }
    }
    int calls = 0;
    for_each_lctx_tile(5, 0, [&](int, int, int) { ++calls; });
    CHECK(calls == 0);
}

// Page certificates in device memory, one region per KV source. Large chunks keep them and the
// tracker says which are valid. The four-query kernel rebuilds region 0 for whatever source it runs,
// and the radix indexer writes none. A large chunk must never prune with another source's bytes.
struct CertModel {
    static constexpr int kPages = 1024;
    csa2_prune::CertTracker tr;
    std::array<std::vector<int>, kNumKvSources> region; // source whose keys a page certifies
    int stale = 0;
    CertModel() { for (auto& r : region) r.assign(kPages, -1); }
    void large(int slot, int src, int entries) {
        const auto r = tr.plan(slot, src, entries);
        for (int p = r.first_page; p < r.end_page; ++p) region[static_cast<size_t>(src)][static_cast<size_t>(p)] = src;
        tr.commit(slot, src, entries);
        for (int p = 0; p < r.end_page; ++p) stale += region[static_cast<size_t>(src)][static_cast<size_t>(p)] != src;
    }
    void small_q4(int src, int entries, bool shipped) { // shipped: the bookkeeping of the runtime
        const auto r = shipped ? csa2_prune::begin_cert_launch(tr, /*q8=*/false, 0, src, entries, kPages).build
                               : csa2_prune::CertTracker{}.plan(0, src, entries);
        for (int p = r.first_page; p < r.end_page; ++p) region[0][static_cast<size_t>(p)] = src;
    }
};

static void certificates() {
    // 0: four-query kernel as shipped. 1: flag bit 2, no four-query kernel. 2: the defect of v0.13.0.
    for (const int mode : {0, 1, 2}) {
        CertModel m;
        int len = 0;
        for (const int add : {16384, 64, 16384, 270, 640, 1, 5000}) {
            len += add;
            for (int src = 0; src < 3; ++src) {
                if (add >= 384)     m.large(0, src, len / 2);
                else if (mode != 1) m.small_q4(src, len / 2, /*shipped=*/mode == 0);
            }
        }
        CHECK((m.stale > 0) == (mode == 2)); // the model must see the defect when nothing resets
    }
}

static std::string slurp(const char* path) {
    std::ifstream in(path);
    CHECK(in.good());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// The radix branch comes before the pruned launch, which owns the certificate bookkeeping for both
// kernels (begin_cert_launch). A reset in the runtime would drop the certificates of every large chunk.
static void runtime_order() {
    const std::string s = slurp("src/runtime/23_cqsp_comm.cuh");
    const size_t fn = s.find("::launch_prefill_mxf4_full_indexer(");
    CHECK(fn != std::string::npos);
    const size_t small = s.find("if (small_class", fn);
    const size_t q4 = s.find("\n    if (use_csa2_prune) {", fn);
    CHECK(small != std::string::npos && q4 != std::string::npos && small < q4);
    CHECK(s.find("launch_prefill_indexer_mxf4_pruned_tracked(", q4) != std::string::npos);
    CHECK(s.find("csa2_certs().reset()", fn) == std::string::npos);
}

int main() {
    policy();
    sp_threshold();
    tiles();
    certificates();
    runtime_order();
    std::printf("test_force_prefill_fast_host: OK\n");
    return 0;
}
