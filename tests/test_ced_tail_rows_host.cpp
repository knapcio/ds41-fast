// DS41_CED_TAIL_ROWS: which rows of the decoder tail the experts, the guess of the next layer and the row exchange of
// two nodes handle. Checked against a backward walk over what every layer really reads.
#include "ds41_ced_tail_rows.hpp"
#include "ds41_config.h"
#include "ds41_tp_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(c) do { ++checks; if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace {
namespace ct = ds41::ced_tail;
long checks = 0;

using ds41::kNumLayers;
using ds41::kSwaWindow;
#include "ced_tail_rows_host.inc" // ced_exact_win_tail_for_layer(), ced_exact_compute_tail_for_layer() as shipped
constexpr int kLayers = kNumLayers, kWindow = kSwaWindow;

// Oldest row, counted from the end of the prompt, that some layer behind the experts of layer L still reads. The last
// layer gives one row to the head; attention reads 127 rows before each of its rows; the draft model takes 128 rows in
// front of layers 37 to 39.
std::vector<int> needed_behind_experts() {
    std::vector<int> need(kLayers);
    need[kLayers - 1] = 1;
    for (int l = kLayers - 2; l >= 20; --l) need[l] = std::max(need[l + 1] + kWindow - 1, kWindow);
    return need;
}

// What forward_tokens() does with a chunk whose first row is `before` rows ahead of the end of the prompt.
int offset(int tail, int before, int rows, int cur) {
    if (tail <= 0) return cur;
    const int raw = std::max(0, before - tail);
    return raw <= cur ? cur : std::min(raw, rows);
}

void test_live_rows() {
    const auto need = needed_behind_experts();
    for (int l = 20; l < kLayers; ++l) CHECK(ced_exact_compute_tail_for_layer(l) == need[l]);

    // The last chunk of a long prompt: 5,080 of 28,464 rows go away.
    for (const int M : {2541, 4096, 8192, 16384}) {
        int off = 0, all = 0, dead = 0;
        for (int l = 20; l < 36; ++l) {
            if (l % 4 == 0) off = offset(ced_exact_win_tail_for_layer(l), M, M, off);
            const int rows = M - off;
            const int live = M - offset(ced_exact_compute_tail_for_layer(l), M, M, off);
            const int d    = ct::dead_rows(rows, live);
            CHECK(d == 127 * (l % 4 + 1));
            CHECK(rows - d == need[l]);
            all += rows;
            dead += d;
        }
        CHECK(all == 28464 && dead == 5080);
    }

    // Every length of prompt and every place of a chunk in it: no row that a later layer reads is skipped.
    for (int M = 1; M <= 3000; M += M < 1100 ? 1 : 37) {
        for (int after = 0; after <= 2700; after += after < 4 ? 1 : 111) { // rows of the prompt behind this chunk
            int off = 0;
            for (int l = 20; l < 36; ++l) {
                if (l % 4 == 0) off = offset(ced_exact_win_tail_for_layer(l), M + after, M, off);
                if (off >= M) break;
                const int rows = M - off;
                const int live = M - offset(ced_exact_compute_tail_for_layer(l), M + after, M, off);
                const int d    = ct::dead_rows(rows, live);
                CHECK(d >= 0 && d < rows);
                const int needed = std::min(rows, std::max(0, need[l] - after));
                CHECK(rows - d >= needed);
                CHECK(rows - d == std::max(1, needed)); // and nothing else is kept
            }
        }
    }
    CHECK(ct::dead_rows(100, ct::Rows{}.live) == 0);
    CHECK(ct::dead_rows(100, 100) == 0);
    CHECK(ct::dead_rows(100, 0) == 99);
    CHECK(ct::dead_rows(1, 0) == 0);
    CHECK(ct::dead_rows(0, 0) == 0);
}

struct Range { int lo[4]; int cnt[4]; };

// The ranks keep their rows at the row number of the view. Runs the exchange on row numbers and looks at the result.
int run_exchange(int W, int rows, int drop, bool moved_only) {
    const int old_stride = static_cast<int>(ds41::tp::sp_stride(rows, W));
    const int new_stride = static_cast<int>(ds41::tp::sp_stride(rows - drop, W));
    std::vector<Range> send(W), recv(W);
    int cap = -1;
    for (int r = 0; r < W; ++r) {
        const int c = ct::reshard_plan(W, r, rows, drop, old_stride, new_stride, moved_only, send[r], recv[r]);
        CHECK(cap < 0 || c == cap); // the ranks agree on the size of the message
        cap = c;
    }
    std::vector<std::vector<int>> mem(W, std::vector<int>(rows, -1));
    for (int r = 0; r < W; ++r) {
        for (int m = r * old_stride; m < std::min(rows, (r + 1) * old_stride); ++m) mem[r][m] = m;
    }
    auto got = moved_only ? mem : std::vector<std::vector<int>>(W, std::vector<int>(rows, -1));
    for (int s = 0; s < W; ++s) {
        for (int d = 0; d < W; ++d) {
            CHECK(send[s].cnt[d] == recv[d].cnt[s] && send[s].cnt[d] <= cap);
            CHECK(send[s].cnt[d] == 0 || send[s].lo[d] == recv[d].lo[s]);
            if (moved_only && s == d) CHECK(send[s].cnt[d] == 0);
            for (int i = 0; i < send[s].cnt[d]; ++i) got[d][recv[d].lo[s] + i] = mem[s][send[s].lo[d] + i];
        }
    }
    for (int r = 0; r < W; ++r) {
        for (int m = drop + r * new_stride; m < std::min(rows, drop + (r + 1) * new_stride); ++m) CHECK(got[r][m] == m);
    }
    return cap;
}

void test_reshard() {
    // The cuts at layers 24, 28 and 32 of a long prompt.
    int before = 0, after = 0;
    for (const int rows : {2541, 2033, 1525}) {
        before += run_exchange(2, rows, 508, false);
        after += run_exchange(2, rows, 508, true);
    }
    CHECK(after == 3 * 254 && before > 2 * after);
    for (int W = 2; W <= 4; ++W) {
        for (int rows = 2; rows <= 2600; rows += rows < 80 ? 1 : 61) {
            for (int drop = 1; drop < rows; drop += drop < 40 ? 1 : 53) {
                const int all = run_exchange(W, rows, drop, false);
                CHECK(run_exchange(W, rows, drop, true) <= all);
            }
        }
    }
}

constexpr size_t kPackedRow = 40976, kScratchRow = 40960; // four hidden states of 5120 x 2 bytes; packed with four floats

// What the ranks send each other for one cut must give every row of every new block exactly one source, and the source
// must have owned the row before the cut.
void check_sources(int W, int rows, int drop, bool moved_only, ct::Exchange want, size_t scratch) {
    const int old_stride = static_cast<int>(ds41::tp::sp_stride(rows, W));
    const int new_stride = static_cast<int>(ds41::tp::sp_stride(rows - drop, W));
    Range send[4], recv[4];
    int cap = -1;
    for (int r = 0; r < W; ++r) {
        int c = 0;
        CHECK(ct::plan_exchange(W, r, rows, drop, old_stride, new_stride, moved_only, kPackedRow, scratch, send[r], recv[r], c) == want);
        CHECK(cap < 0 || c == cap);
        cap = c;
    }
    if (want == ct::Exchange::Gather) return; // it does not use the plan, see check_gather()
    CHECK(static_cast<size_t>((want == ct::Exchange::Moved ? 2 : 1) * W) * static_cast<size_t>(cap) * kPackedRow <= scratch);
    for (int d = 0; d < W; ++d) {
        const int lo = std::min(rows, drop + d * new_stride), hi = std::min(rows, lo + new_stride);
        // With Moved, a row that is in the old and in the new block of a rank is there already.
        int have = want == ct::Exchange::Moved
            ? std::max(0, std::min(hi, (d + 1) * old_stride) - std::max(lo, d * old_stride)) : 0;
        for (int r = 0; r < W; ++r) {
            const int n = recv[d].cnt[r], at = recv[d].lo[r];
            CHECK(n >= 0 && n <= cap && n == send[r].cnt[d]);
            if (n == 0) continue;
            CHECK(at == send[r].lo[d]);
            CHECK(want != ct::Exchange::Moved || r != d);
            // The old blocks do not overlap, so rows from two ranks are never the same one.
            CHECK(at >= std::max(lo, r * old_stride) && at + n <= std::min(hi, (r + 1) * old_stride));
            have += n;
        }
        CHECK(have == std::max(0, hi - lo));
    }
}

// The third way, with the lines of exit_sp_gather_h4() as shipped: every rank gets all rows that are left.
void check_gather(int W, int m_cur, int drop_rows) {
    using SpCedRange4 = Range;
    const int m_sp_stride = static_cast<int>(ds41::tp::sp_stride(m_cur, W));
#include "ced_survivors_host.inc"
    int have = 0;
    for (int r = 0; r < W; ++r) {
        CHECK(surv.cnt[r] <= max_surv);
        if (surv.cnt[r] == 0) continue;
        CHECK(surv.lo[r] >= std::max(drop_rows, r * m_sp_stride));
        CHECK(surv.lo[r] + surv.cnt[r] <= std::min(m_cur, (r + 1) * m_sp_stride));
        have += surv.cnt[r];
    }
    CHECK(have == m_cur - drop_rows);
}

// The smallest chunk size, in rows, whose scratch buffer holds `buffers` packed buffers.
int chunk_for(int buffers, int cap) {
    return static_cast<int>((static_cast<size_t>(buffers) * static_cast<size_t>(cap) * kPackedRow + kScratchRow - 1u) / kScratchRow);
}

// Two nodes, every chunk of every prompt with every chunk size (DS41_PREFILL_CHUNK, 64 to 16,384 rows): what a cut does
// depends only on the rows in front of it, the rows that are left and the chunk size. For given rows the way changes at
// two chunk sizes, so it is enough to look at both sides of them.
void test_ways() {
    constexpr int kMaxChunk = 16384, kMinChunk = 64, kFallback = 8192;
    constexpr int kSplit = 256; // no cut stays split with fewer rows left
    constexpr int kTail  = 2560; // DS41_CED_EXACT_TRIM=0 keeps this many in layer 20, by default it is 2,541
    static_assert(kTail >= ced_exact_win_tail_for_layer(20));
    long ways[3] = {0, 0, 0};
    int last_unfit = 0; // the largest chunk size without room for Moved
    for (int rows = 2; rows <= kMaxChunk; ++rows) {
        const int old_stride = static_cast<int>(ds41::tp::sp_stride(rows, 2));
        for (int keep = 1; keep <= std::min(rows - 1, kTail); ++keep) {
            const int drop = rows - keep;
            const int new_stride = static_cast<int>(ds41::tp::sp_stride(keep, 2));
            Range a, b;
            const int moved = ct::reshard_plan(2, 0, rows, drop, old_stride, new_stride, true, a, b);
            const int all   = ct::reshard_plan(2, 0, rows, drop, old_stride, new_stride, false, a, b);
            const int lo    = std::max(rows, kMinChunk); // a chunk size below the rows of the chunk does not exist
            const int need_moved = moved < old_stride ? chunk_for(4, moved) : kMaxChunk + 1;
            const int need_all   = all < old_stride ? chunk_for(2, all) : kMaxChunk + 1;
            int seen = 0;
            for (const int chunk : {lo, need_moved - 1, need_moved, need_all - 1, need_all, kFallback, kMaxChunk}) {
                if (chunk < lo || chunk > kMaxChunk || chunk == seen) continue;
                seen = chunk;
                const auto want = chunk >= need_moved ? ct::Exchange::Moved : chunk >= need_all ? ct::Exchange::All : ct::Exchange::Gather;
                check_sources(2, rows, drop, true, want, static_cast<size_t>(chunk) * kScratchRow);
                ++ways[static_cast<int>(want)];
                // The sizes that the engine picks by itself always have room.
                if (keep >= kSplit && (chunk == kFallback || chunk == kMaxChunk)) CHECK(want == ct::Exchange::Moved);
                if (keep >= kSplit && want != ct::Exchange::Moved) last_unfit = std::max(last_unfit, chunk);
            }
            check_gather(2, rows, drop);
        }
    }
    CHECK(ways[0] > 0 && ways[1] > 0);
    std::printf("two nodes: Moved %ld, All %ld, Gather %ld cuts; Moved has no room up to chunks of %d rows\n",
                ways[0], ways[1], ways[2], last_unfit);

    // 4,589 tokens in chunks of 4,096: the first cut needs 167,837,696 bytes for Moved and has 167,772,160.
    check_sources(2, 4096, 2048, true, ct::Exchange::All, size_t{4096} * kScratchRow);
    Range send, recv;
    int cap = 0;
    (void)ct::plan_exchange(2, 1, 4096, 2048, 2048, 1024, true, kPackedRow, size_t{4096} * kScratchRow, send, recv, cap);
    CHECK(cap == 1024 && recv.cnt[1] == 1024 && recv.lo[1] == 3072); // rank 1 keeps its own rows

    // Without the switch, and so with three and four nodes: the plan and the condition that shipped before it.
    for (int W = 2; W <= 4; ++W) {
        for (int rows = 2; rows <= kMaxChunk; rows += rows < 80 ? 1 : 61) {
            const int old_stride = static_cast<int>(ds41::tp::sp_stride(rows, W));
            for (int drop = 1; drop < rows; drop += drop < 40 ? 1 : 53) {
                const int new_stride = static_cast<int>(ds41::tp::sp_stride(rows - drop, W));
                const int all = ct::reshard_plan(W, 0, rows, drop, old_stride, new_stride, false, send, recv);
                for (const int chunk : {rows, kMaxChunk}) {
                    const size_t scratch = static_cast<size_t>(chunk) * kScratchRow;
                    const bool fits = all > 0 && all < old_stride && static_cast<size_t>(W) * static_cast<size_t>(all) * kPackedRow <= scratch;
                    check_sources(W, rows, drop, false, fits ? ct::Exchange::All : ct::Exchange::Gather, scratch);
                }
                check_gather(W, rows, drop);
            }
        }
    }
}

void test_env() {
    CHECK(unsetenv("DS41_CED_TAIL_ROWS") == 0);
    CHECK(ct::mask_from_env(1) == 0 && ct::mask_from_env(2) == ct::kAll && ct::mask_from_env(2, true) == 0);
    CHECK(ct::mask_from_env(3) == 0 && ct::mask_from_env(4) == 0);
    for (int v = -1; v <= 9; ++v) {
        CHECK(setenv("DS41_CED_TAIL_ROWS", std::to_string(v).c_str(), 1) == 0);
        const bool ok = v >= 0 && v <= ct::kAll;
        CHECK(ct::mask_from_env(1) == (ok ? v : 0) && ct::mask_from_env(2) == (ok ? v : ct::kAll));
        CHECK(ct::mask_from_env(3) == 0 && ct::mask_from_env(4) == 0); // three and four nodes never change
        CHECK(ct::mask_from_env(2, true) == 0 && ct::mask_from_env(1, true) == ct::mask_from_env(1)); // DS41_PREFILL_SHARED
    }
    CHECK(unsetenv("DS41_CED_TAIL_ROWS") == 0);
}
} // namespace

int main() {
    test_live_rows();
    test_reshard();
    test_ways();
    test_env();
    std::printf("[PASS] decoder tail rows of one and two nodes, %ld checks\n", checks);
    return 0;
}
