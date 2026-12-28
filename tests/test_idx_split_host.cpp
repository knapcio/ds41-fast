// DS41_IDX_SPLIT host checks: the planner finds the cheapest cut whose parts fit the exchange
// (against every contiguous cut), the four ranks agree on one cover of the rows, and each
// rank's row groups are groups of the full batch.
#include "ds41_decode_graph.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>
#include <utility>
#include <vector>

using namespace ds41::runtime;
namespace {
int failures = 0;
#define CHECK(cond, ...)                                       \
    do {                                                       \
        if (!(cond)) {                                         \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);   \
            std::printf(__VA_ARGS__);                          \
            std::printf("\n");                                 \
            ++failures;                                        \
        }                                                      \
    } while (0)

struct Batch {
    std::vector<int> rows, len; // per request: verify rows, history length
    std::vector<int32_t> slots, pos;
    void build() {
        slots.clear();
        pos.clear();
        for (size_t r = 0; r < rows.size(); ++r)
            for (int i = 0; i < rows[r]; ++i) {
                slots.push_back(static_cast<int32_t>(r) * 3 + 1);
                pos.push_back(len[r] - rows[r] + i);
            }
    }
};

// Smallest largest part over all contiguous cuts into four parts (empty ones allowed) that fit.
std::pair<bool, double> best_cut(const Batch& b, int cap) {
    const int n = static_cast<int>(b.rows.size());
    double best = 1e300;
    bool found = false;
    for (int c1 = 0; c1 <= n; ++c1)
        for (int c2 = c1; c2 <= n; ++c2)
            for (int c3 = c2; c3 <= n; ++c3) {
                const int cuts[5] = {0, c1, c2, c3, n};
                double worst = 0;
                bool fits = true;
                for (int k = 0; k < 4; ++k) {
                    double cost = 0;
                    int rows = 0;
                    for (int i = cuts[k]; i < cuts[k + 1]; ++i) {
                        cost += idx_split_cost(b.len[i], b.rows[i]);
                        rows += b.rows[i];
                    }
                    fits = fits && rows <= cap;
                    worst = std::max(worst, cost);
                }
                if (fits) {
                    found = true;
                    best = std::min(best, worst);
                }
            }
    return {found, best};
}

using Groups = std::set<std::pair<int, int>>; // [first, end) rows of each group, batch-relative

Groups groups_of(const LctxQueryGroups* tiles, int n_tiles, int capacity) {
    Groups out;
    for (int t = 0; t < n_tiles; ++t)
        for (int g = 0; g < tiles[t].count; ++g)
            out.insert({t * capacity + tiles[t].first[g], t * capacity + tiles[t].first[g + 1]});
    return out;
}

void check(Batch& b, const char* what) {
    b.build();
    const int M = static_cast<int>(b.slots.size());
    if (M < IdxSplit::min_rows || M > IdxSplit::max_rows) return;
    const int longest = *std::max_element(b.len.begin(), b.len.end());
    auto [feasible, best] = best_cut(b, (M + 1) / 2);
    const bool want = feasible && longest >= IdxSplit::min_ctx && b.rows.size() >= 2;

    IdxSplit plan[4];
    bool active = true;
    for (int k = 0; k < 4; ++k) {
        plan[k] = plan_idx_split(b.slots.data(), b.pos.data(), M, 4, k);
        active = active && plan[k].active;
    }
    CHECK(active == want, "%s: M=%d active=%d, a cut that fits %s", what, M, active, want ? "exists" : "does not exist");
    if (!active) return;

    std::vector<int> request_start{0};
    for (int r : b.rows) request_start.push_back(request_start.back() + r);
    int covered = 0;
    double worst = 0;
    for (int k = 0; k < 4; ++k) {
        const IdxSplit& p = plan[k];
        CHECK(p.total == M && p.first == covered && p.count <= p.cap(), "%s: rank %d owns [%d, +%d) of %d",
              what, k, p.first, p.count, M);
        CHECK(std::count(request_start.begin(), request_start.end(), p.first) == 1, "%s: rank %d starts inside a request", what, k);
        double cost = 0;
        for (size_t r = 0; r < b.rows.size(); ++r)
            if (request_start[r] >= p.first && request_start[r] < p.first + p.count)
                cost += idx_split_cost(b.len[r], b.rows[r]);
        worst = std::max(worst, cost);
        covered += p.count;
    }
    CHECK(covered == M, "%s: the ranks cover %d of %d rows", what, covered, M);
    CHECK(worst <= best * (1 + 1e-12), "%s: largest part %.0f, best %.0f", what, worst, best);

    constexpr int capacity = LctxQueryGroups::max_rows, max_tiles = 4;
    LctxQueryGroups full[max_tiles], part[max_tiles];
    const int n_full = pack_lctx_query_groups(b.slots.data(), M, capacity, full, max_tiles);
    const Groups all = groups_of(full, n_full, capacity);
    Groups joined;
    for (int k = 0; k < 4; ++k) {
        const int n = pack_idx_split_groups(b.slots.data(), M, capacity, plan[k].first, plan[k].first + plan[k].count, part, max_tiles);
        CHECK(n == n_full, "%s: rank %d packs %d tiles, the batch %d", what, k, n, n_full);
        for (const auto& g : groups_of(part, n, capacity)) {
            CHECK(all.count(g) == 1, "%s: rank %d group [%d, %d) is not a group of the batch", what, k, g.first, g.second);
            CHECK(g.first >= plan[k].first && g.second <= plan[k].first + plan[k].count, "%s: rank %d group outside its rows", what, k);
            joined.insert(g);
        }
    }
    CHECK(joined == all, "%s: the ranks' groups are not those of the batch", what);
}
} // namespace

int main() {
    // Four requests of four rows: one request per rank fits, although a cheaper-looking
    // cut puts three of them, 12 rows, on one rank (more than the 8 a part may hold).
    std::vector<int> lens = {58000, 97000, 145000, 319000};
    int orders = 0;
    do {
        Batch b{{4, 4, 4, 4}, lens, {}, {}};
        check(b, "four requests of four rows");
        ++orders;
    } while (std::next_permutation(lens.begin(), lens.end()));

    std::mt19937 rng(7);
    int cases = 0;
    for (; cases < 30000; ++cases) {
        Batch b;
        const int n = 2 + static_cast<int>(rng() % 9);
        for (int i = 0; i < n; ++i) {
            b.rows.push_back(1 + static_cast<int>(rng() % 8));
            b.len.push_back(rng() % 4 == 0 ? 1000 + static_cast<int>(rng() % 20000) : 20000 + static_cast<int>(rng() % 320000));
        }
        if (rng() % 5 == 0) std::fill(b.len.begin(), b.len.end(), b.len[0]); // ties
        check(b, "random batch");
    }
    if (failures) {
        std::printf("test_idx_split_host: %d failures\n", failures);
        return 1;
    }
    std::printf("test_idx_split_host: %d orders and %d random batches OK\n", orders, cases);
    return 0;
}
