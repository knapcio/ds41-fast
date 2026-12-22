// tests/test_engram_sp_dedup_host.cpp: Engram blocks of a sharded prefill, and dedup inside them.
//
// Two things went wrong here before:
//   1. Dedup reused rows of another rank. Seen on four nodes: a 4,077-row chunk has quarters of 1,020
//      rows, so rank 2 owns the last 8 rows of the first 2,048-row Engram block. The whole block was
//      projected, and dedup took rows 2042-2044 from block rows 3-5, which belong to rank 0 and are zero
//      on rank 2: three rows got no Engram vector.
//   2. Blocks of 2,048 rows cut across the rank quarters. For a 9,216 + 7,168 split, rank 3 projected
//      2,816 of its 4,096 rows in calls of up to 1,024 rows, which never reach the fast kernels.
// This replays run_engram_layer's loop on four ranks for every chunk size.
#include "ds41_decode_graph.hpp"
#include "ds41_engram_dedup.hpp"
#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
#define REQUIRE_M(c, M) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s (M=%d)\n", __FILE__, __LINE__, #c, (M)); std::exit(1); } } while (0)

namespace dd = ds41::engram_dedup_p24d;
using ds41::runtime::engram_block_rows;
using ds41::runtime::plan_sp_engram_chunk;

static constexpr int kMaxM = 16384;
static constexpr int kCap = dd::kMaxEngramDedupChunk;

struct Slice { int off, rows; };
static Slice rank_slice(int M, int rank) {
    const int stride = (M + 3) / 4;
    return {rank * stride, std::max(0, std::min(stride, M - rank * stride))};
}

// Rows of chunk M whose Engram vector would come from a row another rank owns.
static int foreign_rows(int M, bool rank_aligned, bool guard, const std::vector<int32_t>& tok) {
    static const std::vector<int32_t> slot(kMaxM, 0);
    static const std::vector<int32_t> pos = [] { std::vector<int32_t> p(kMaxM); for (int i = 0; i < kMaxM; ++i) p[i] = 26166 + i; return p; }();
    int bad = 0;
    for (int rank = 0; rank < 4; ++rank) {
        const auto [off, rows] = rank_slice(M, rank);
        for (int m0 = 0, mc = 0; m0 < M; m0 += mc) {
            mc = engram_block_rows(m0, M, kCap, rank_aligned);
            const auto p = plan_sp_engram_chunk(m0, mc, true, off, rows);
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

// Four ranks walk one microbatch side by side. fetch_rows is a lockstep call: rank r may only make its
// k-th call with the same (m0, rows) as the others, and the store starts the next chunk when the
// fetched rows add up to exactly M. `cap` is min(max_batch_tokens, kMaxEngramDedupChunk).
static void walk_ranks(int M, int cap, bool rank_aligned) {
    struct Rank { int m0 = 0, fetched = 0, gated = 0; Slice s{}; } r[4];
    for (int k = 0; k < 4; ++k) r[k].s = rank_slice(M, k);
    while (r[0].m0 < M) {
        int m0 = 0, mc = 0;
        for (int k = 0; k < 4; ++k) {
            REQUIRE_M(r[k].m0 < M, M);
            const int rows = engram_block_rows(r[k].m0, M, cap, rank_aligned);
            if (k == 0) { m0 = r[k].m0; mc = rows; }
            REQUIRE_M(r[k].m0 == m0 && rows == mc, M);                    // lockstep
            REQUIRE_M(rows >= 1 && rows <= cap && rows <= M - m0, M);     // d_engram_rows_, stays inside M
            const auto p = plan_sp_engram_chunk(m0, rows, true, r[k].s.off, r[k].s.rows);
            if (!p.skip) {
                REQUIRE_M(p.proj_row_off >= 0 && p.proj_m >= 1 && p.proj_row_off + p.proj_m <= rows, M);
                REQUIRE_M(p.proj_m <= cap, M);                            // d_engram_kv_, dedup src and map
                REQUIRE_M(p.kv_gate_off + p.run_mc <= p.proj_m, M);
                REQUIRE_M(p.run_lo == r[k].s.off + r[k].gated, M);        // every own row once, in order
                r[k].gated += p.run_mc;
            }
            r[k].fetched += rows;
            r[k].m0 += rows;
        }
    }
    for (int k = 0; k < 4; ++k) {
        REQUIRE_M(r[k].m0 == M && r[k].fetched == M, M);
        REQUIRE_M(r[k].gated == r[k].s.rows, M);
    }
}

// Rows of each projection call of one rank.
static std::vector<int> calls(int M, int rank, bool rank_aligned) {
    const auto [off, rows] = rank_slice(M, rank);
    std::vector<int> out;
    for (int m0 = 0, mc = 0; m0 < M; m0 += mc) {
        mc = engram_block_rows(m0, M, kCap, rank_aligned);
        const auto p = plan_sp_engram_chunk(m0, mc, true, off, rows);
        if (!p.skip) out.push_back(p.proj_m);
    }
    return out;
}

static void test_grid() {
    using V = std::vector<int>;
    // A 16K chunk runs as microbatches of 9,216 and 7,168 rows: one call per rank for each.
    for (int rank = 0; rank < 4; ++rank) {
        REQUIRE(calls(9216, rank, true) == V{2304});
        REQUIRE(calls(7168, rank, true) == V{1792});
        REQUIRE(calls(8192, rank, true) == V{2048});
        REQUIRE(calls(4096, rank, true) == V{1024});
        REQUIRE(calls(5000, rank, true) == V{1250});
        REQUIRE((calls(16384, rank, true) == V{2048, 2048}));
        REQUIRE((calls(9344, rank, true) == V{1168, 1168})); // DS41_H16_MA_TOKENS=9344
    }
    // DS41_ENGRAM_SP_GRID=0: the grid of v0.14.0 and before.
    const V a[4] = {{2048, 256}, {1792, 512}, {1536, 768}, {1280, 1024}};
    const V b[4] = {{1792}, {256, 1536}, {512, 1280}, {768, 1024}};
    for (int rank = 0; rank < 4; ++rank) {
        REQUIRE(calls(9216, rank, false) == a[rank]);
        REQUIRE(calls(7168, rank, false) == b[rank]);
    }

    for (int M = 1; M <= kMaxM; ++M) {
        for (const int cap : {kCap, 2048, 1024, 640, 64}) {
            walk_ranks(M, cap, true);
            walk_ranks(M, cap, false);
        }
        // Without sharding, and with the grid off, the blocks are those of v0.14.0.
        for (int m0 = 0; m0 < M; m0 += 2048) REQUIRE_M(engram_block_rows(m0, M, kCap, false) == std::min(2048, M - m0), M);

        const int quarter = (M + 3) / 4;
        for (int rank = 0; rank < 4; ++rank) {
            const int rows = rank_slice(M, rank).rows;
            const auto c = calls(M, rank, true);
            // A rank that owns more than 1,024 rows never makes a call of 1,024 rows or fewer.
            if (rows > 1024) for (const int n : c) REQUIRE_M(n > 1024, M);
            // One call per rank whenever a quarter fits the buffers.
            if (rows > 0 && quarter <= kCap) REQUIRE_M(c.size() == 1u, M);
        }
        // Above one block, no block holds rows of two ranks.
        if (M > 2048) for (int m0 = 0, mc = 0; m0 < M; m0 += mc) {
            mc = engram_block_rows(m0, M, kCap, true);
            REQUIRE_M(m0 / quarter == (m0 + mc - 1) / quarter, M);
        }
    }
    for (const int rows : ds41::runtime::kEngramWkvWarmRows) REQUIRE(rows > 1024 && rows <= kCap);
}

static void test_toggle() {
    using ds41::runtime::parse_engram_sp_grid;
    REQUIRE(parse_engram_sp_grid(nullptr) && parse_engram_sp_grid("") && parse_engram_sp_grid("1"));
    REQUIRE(!parse_engram_sp_grid("0"));
}

// The plan of a full block against a search over all earlier rows.
static void test_dedup_full_block(const std::vector<int32_t>& tok) {
    const std::vector<int32_t> slot(kCap + 8, 0);
    std::vector<int32_t> pos(kCap + 8);
    for (size_t i = 0; i < pos.size(); ++i) pos[i] = static_cast<int32_t>(i);
    static dd::EngramDedupPlan d;
    auto same = [&](int x, int y) {
        for (int s = 0; s < 4; ++s) {
            const int32_t tx = x >= s ? tok[x - s] : ds41::kEngramPadTokenId, ty = y >= s ? tok[y - s] : ds41::kEngramPadTokenId;
            if (tx != ty) return false;
        }
        return true;
    };
    for (const int m : {2048, 2049, 2303, kCap}) {
        dd::build_exact_4gram_dedup_plan(slot.data(), tok.data(), pos.data(), m, 0, m, 1, true, d);
        REQUIRE(d.active && d.orig_m == m && d.unique_m > 1024 && d.unique_m < m);
        int uniq = 0;
        for (int r = 0; r < m; ++r) {
            int first = 0;
            while (!same(first, r)) ++first;
            REQUIRE(d.unique_src[d.row_to_unique[r]] == first);
            uniq += first == r;
        }
        REQUIRE(uniq == d.unique_m);
    }
    // One row more than the plan arrays hold is refused, not written.
    dd::build_exact_4gram_dedup_plan(slot.data(), tok.data(), pos.data(), kCap + 1, 0, kCap + 1, 1, true, d);
    REQUIRE(!d.active);
    // A block without repeats fills the hash table as far as it gets.
    std::vector<int32_t> distinct(kCap);
    for (int i = 0; i < kCap; ++i) distinct[i] = 1000 + i;
    dd::build_exact_4gram_dedup_plan(slot.data(), distinct.data(), pos.data(), kCap, 0, kCap, 1, true, d);
    REQUIRE(!d.active && d.unique_m == kCap);
}

int main() {
    std::vector<int32_t> tok(kMaxM);
    // Numbered lines: a fixed head (repeated 4-grams) and nine words (mostly new ones). Dedup turns
    // itself off when a block has 1,024 unique rows or fewer, so fully periodic text tests nothing.
    uint32_t x = 1u;
    for (int i = 0; i < kMaxM; ++i) {
        x = x * 1103515245u + 12345u;
        tok[i] = i % 21 < 12 ? 100 + i % 21 : 200 + static_cast<int32_t>((x >> 16) % 5000u);
    }
    test_toggle();
    test_grid();
    test_dedup_full_block(tok);

    REQUIRE(foreign_rows(4077, false, false, tok) > 0); // the chunk seen on four nodes fails without the guard
    REQUIRE(foreign_rows(4077, true, false, tok) == 0); // its rank-aligned blocks hold one rank's rows only
    int exposed = 0, exposed_from_4096 = 0;
    const int first = ds41::prefix_resume::kSpMinRows;
    for (int M = first; M <= kMaxM; ++M) {
        const bool old_bad = M % 4 == 1 || (M >= 4060 && M <= 4120) ? foreign_rows(M, false, false, tok) > 0 : false;
        exposed += old_bad;
        exposed_from_4096 += old_bad && M >= 4096;
        REQUIRE_M(foreign_rows(M, false, true, tok) == 0, M);
        REQUIRE_M(foreign_rows(M, true, true, tok) == 0, M);
    }
    REQUIRE(exposed_from_4096 > 0); // not only small continuations: cold final chunks too
    std::printf("engram SP grid: 4 ranks in lockstep, no block over %d rows, own rows gated once for M=1..%d\n", kCap, kMaxM);
    std::printf("engram SP dedup: every gate row comes from its own rank for M=%d..%d (%d sampled sizes failed without the guard)\n", first, kMaxM, exposed);
    return 0;
}
