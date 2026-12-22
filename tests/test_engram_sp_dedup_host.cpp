// tests/test_engram_sp_dedup_host.cpp: Engram dedup under sequence-parallel prefill only reuses
// rows the rank fetched.
//
// Seen on four nodes: a 4,077-row chunk has quarters of 1,020 rows, so rank 2 owns the last 8 rows of the
// first 2,048-row Engram block. The whole block was projected, and dedup took rows 2042-2044 from
// block rows 3-5, which belong to rank 0 and are zero on rank 2: three rows got no Engram vector.
// This replays run_engram_layer's planning for every chunk size and checks every row the gate reads.
#include "ds41_decode_graph.hpp"
#include "ds41_engram_dedup.hpp"
#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace dd = ds41::engram_dedup_p24d;

// Rows of chunk M whose Engram vector would come from a row another rank owns.
static int foreign_rows(int M, bool guard, const std::vector<int32_t>& tok) {
    static const std::vector<int32_t> slot(16384, 0);
    static const std::vector<int32_t> pos = [] { std::vector<int32_t> p(16384); for (int i = 0; i < 16384; ++i) p[i] = 26166 + i; return p; }();
    const int stride = (M + 3) / 4;
    int bad = 0;
    for (int rank = 0; rank < 4; ++rank) {
        const int off = rank * stride, rows = std::max(0, std::min(stride, M - off));
        for (int m0 = 0; m0 < M; m0 += dd::kMaxEngramDedupChunk) {
            const int mc = std::min<int>(dd::kMaxEngramDedupChunk, M - m0);
            const auto p = ds41::runtime::plan_sp_engram_chunk(m0, mc, true, off, rows);
            if (p.skip) continue;
            static dd::EngramDedupPlan d;
            d.active = false;
            if (!guard || p.dedup_sources_owned())
                dd::build_exact_4gram_dedup_plan(slot.data(), tok.data(), pos.data(), M, m0 + p.proj_row_off, p.proj_m, 1, true, d);
            for (int i = 0; i < p.run_mc; ++i) {
                const int proj = p.kv_gate_off + i; // row of the projection the gate reads
                const int src = m0 + p.proj_row_off + (d.active ? d.unique_src[d.row_to_unique[proj]] : proj);
                bad += src < off || src >= off + rows;
            }
        }
    }
    return bad;
}

int main() {
    std::vector<int32_t> tok(16384);
    // Numbered lines: a fixed head (repeated 4-grams) and nine words (mostly new ones). Dedup turns
    // itself off when a block has 1,024 unique rows or fewer, so fully periodic text tests nothing.
    uint32_t x = 1u;
    for (int i = 0; i < 16384; ++i) {
        x = x * 1103515245u + 12345u;
        tok[i] = i % 21 < 12 ? 100 + i % 21 : 200 + static_cast<int32_t>((x >> 16) % 5000u);
    }
    REQUIRE(foreign_rows(4077, false, tok) > 0); // the chunk seen on four nodes fails without the guard
    int exposed = 0, exposed_from_4096 = 0;
    const int first = ds41::prefix_resume::kSpMinRows;
    for (int M = first; M <= 16384; ++M) {
        const bool old_bad = M % 4 == 1 || (M >= 4060 && M <= 4120) ? foreign_rows(M, false, tok) > 0 : false;
        exposed += old_bad;
        exposed_from_4096 += old_bad && M >= 4096;
        REQUIRE(foreign_rows(M, true, tok) == 0);
    }
    REQUIRE(exposed_from_4096 > 0); // not only small continuations: cold final chunks too
    std::printf("engram SP dedup: every gate row comes from its own rank for M=%d..16384 (%d sampled sizes failed without the guard)\n", first, exposed);
    return 0;
}
