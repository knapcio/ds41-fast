// DS41_CED_TAIL_ROWS: which rows of the decoder tail the experts, the guess of the next layer and the row exchange of
// two nodes handle. Checked against a backward walk over what every layer really reads.
#include "ds41_ced_tail_rows.hpp"
#include "ds41_config.h"
#include "ds41_tp_layout.hpp"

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
    test_env();
    std::printf("[PASS] decoder tail rows of one and two nodes, %ld checks\n", checks);
    return 0;
}
