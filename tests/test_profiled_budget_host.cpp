#include "ds41_profiled_budget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace pb = ds41::profiled_budget;

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

using Surv = std::vector<std::vector<float>>;

Surv random_batch(std::mt19937_64& rng, int B, int K) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    Surv s(static_cast<size_t>(B));
    for (auto& r : s) {
        const int k = static_cast<int>(rng() % static_cast<uint64_t>(K + 1));
        float cum = 1.0f;
        for (int d = 0; d < k; ++d) r.push_back(cum *= std::sqrt(u(rng)));
    }
    return s;
}

float prefix_sum(const Surv& s, const std::vector<int>& k) {
    float e = static_cast<float>(s.size());
    for (size_t b = 0; b < s.size(); ++b)
        for (int d = 0; d < k[b]; ++d) e += s[b][static_cast<size_t>(d)];
    return e;
}

// Reference: try every prefix allocation.
double best_rate(const Surv& s, const pb::CostTable& cost, int cap, float ctx) {
    int drafting = 0;
    for (const auto& r : s) drafting += !r.empty();
    const int B = static_cast<int>(s.size());
    std::vector<int> k(s.size(), 0);
    double best = 0.0;
    while (true) {
        const int rows = B + std::accumulate(k.begin(), k.end(), 0);
        if (rows == B || (rows <= cap && pb::feasible_rows(rows)))
            best = std::max(best, double(prefix_sum(s, k)) / cost.step_ms(rows, B, drafting, ctx));
        size_t b = 0;
        while (b < k.size() && k[b] == static_cast<int>(s[b].size())) k[b++] = 0;
        if (b == k.size()) return best;
        ++k[b];
    }
}

void test_matches_exhaustive_search() {
    std::mt19937_64 rng(7);
    const pb::CostTable cost;
    for (int it = 0; it < 400; ++it) {
        const int B = 2 + static_cast<int>(rng() % 4);
        const Surv s = random_batch(rng, B, 5);
        const int cap = it % 3 == 0 ? B + static_cast<int>(rng() % 12) : 64;
        const auto p = pb::plan(s, 5, cap, 1000.0f, rng(), cost);
        REQUIRE(p.rows == B + std::accumulate(p.drafts.begin(), p.drafts.end(), 0));
        REQUIRE(p.rows <= cap && pb::feasible_rows(p.rows));
        for (size_t b = 0; b < s.size(); ++b) REQUIRE(p.drafts[b] >= 0 && p.drafts[b] <= int(s[b].size()));
        REQUIRE(std::fabs(p.expected - prefix_sum(s, p.drafts)) < 1e-3f);
        REQUIRE(double(p.expected) / p.step_ms >= best_rate(s, cost, cap, 1000.0f) * (1.0 - 1e-5));
    }
}

void test_deterministic_and_fair() {
    std::mt19937_64 rng(11);
    const pb::CostTable cost;
    for (int it = 0; it < 200; ++it) {
        const Surv s = random_batch(rng, 2 + static_cast<int>(rng() % 15), 5);
        const auto a = pb::plan(s, 5, 64, 500.0f, 42, cost);
        const auto b = pb::plan(s, 5, 64, 500.0f, 42, cost);
        REQUIRE(a.drafts == b.drafts && a.rows == b.rows);
        // The rotation only breaks ties, so the chosen size and value do not depend on it.
        const auto c = pb::plan(s, 5, 64, 500.0f, 43, cost);
        REQUIRE(c.rows == a.rows && std::fabs(c.expected - a.expected) < 1e-3f);
    }
    // Equal requests that cannot all get a row take turns.
    const Surv even(8, std::vector<float>{0.9f});
    REQUIRE(pb::plan(even, 5, 9, 0.0f, 0, cost).drafts != pb::plan(even, 5, 9, 0.0f, 1, cost).drafts);
}

void test_edges() {
    const pb::CostTable cost;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    REQUIRE(pb::plan({}, 5, 64, 0.0f, 0, cost).drafts.empty());
    REQUIRE(pb::plan(Surv(4), 5, 64, 0.0f, 3, cost).rows == 4);
    REQUIRE(pb::plan({{nan, 1.0f}, {0.0f, 1.0f}}, 5, 64, nan, 0, cost).rows == 2);
    // Roots are never dropped, even under a cap below the batch size.
    REQUIRE(pb::plan(Surv(6, {0.99f, 0.98f}), 5, 3, 0.0f, 0, cost).rows == 6);
    // Certain drafts fill every request; hopeless ones are not verified.
    const auto all = pb::plan(Surv(4, std::vector<float>(5, 1.0f)), 5, 64, 0.0f, 0, cost);
    REQUIRE(all.rows == 24);
    REQUIRE(pb::plan(Surv(4, std::vector<float>(5, 0.02f)), 5, 64, 0.0f, 0, cost).rows == 4);
    REQUIRE(pb::plan(Surv(4, std::vector<float>(5, 1.0f)), 2, 64, 0.0f, 0, cost).rows <= 12);
}

void test_step_at_17_rows() {
    // A row worth its usual ~2.2 ms is taken up to M=16 but does not pay for the M=17 step alone.
    Surv s(8, std::vector<float>{0.75f});
    s[0].push_back(0.45f);
    const pb::CostTable cost;
    REQUIRE(pb::plan(s, 5, 64, 0.0f, 0, cost).rows == 16);
    REQUIRE(cost.forward_ms(17, 8) - cost.forward_ms(16, 8) > 4.0f);
}

void test_cost_table() {
    pb::CostTable cost;
    for (int c = 2; c <= 16; ++c)
        for (int m = c; m < 64; ++m) {
            REQUIRE(cost.forward_ms(m + 1, c) > cost.forward_ms(m, c));
        }
    REQUIRE(cost.forward_ms(64, 2) == 120.3f);
    // C=4 and C=8: measured on four nodes for v0.13.0, not a blend of their neighbours.
    const std::array<float, pb::kNumKnots> c4 = {21.2f, 40.0f, 44.7f, 60.8f, 65.5f, 78.5f, 88.2f, 105.1f, 122.5f};
    const std::array<float, pb::kNumKnots> c8 = {28.6f, 44.2f, 48.7f, 65.0f, 69.3f, 83.7f, 98.0f, 114.9f, 132.3f};
    for (size_t k = 0; k < c4.size(); ++k) {
        REQUIRE(cost.forward_ms(pb::kKnotRows[k], 4) == c4[k]);
        REQUIRE(cost.forward_ms(pb::kKnotRows[k], 8) == c8[k]);
    }
    REQUIRE(cost.forward_ms(48, 16) == 99.9f);
    REQUIRE(cost.step_ms(12, 8, 8, 1e9f) == cost.step_ms(12, 8, 8, cost.ctx_max_tokens));

    REQUIRE(cost.parse("16:40,50,52,60,64,70,80,95,110"));
    REQUIRE(cost.forward_ms(16, 16) == 60.0f);
    REQUIRE(std::fabs(cost.forward_ms(16, 8) - 65.0f) < 1e-4f);
    const pb::CostTable before = cost;
    for (const char* bad : {"", "3:1,2,3,4,5,6,7,8,9", "8:1,2,3", "8:1,2,3,4,5,6,7,8,7", "8:1,2,3,4,5,6,7,8,nan",
                            "8:1,2,3,4,5,6,7,8,9,10", "8:0,2,3,4,5,6,7,8,9", "4:1,2,3,4,5,6,7,8,9;8:x"}) {
        REQUIRE(!cost.parse(bad));
        REQUIRE(cost.ms == before.ms);
    }
}

// Reference above M=64: survivals never rise within a request, so the best Q rows are the B roots and
// the Q - B largest survivals of the whole batch.
double best_rate_wide(const Surv& s, const pb::CostTable& cost, int cap) {
    int drafting = 0;
    std::vector<float> all;
    for (const auto& r : s) {
        drafting += !r.empty();
        all.insert(all.end(), r.begin(), r.end());
    }
    std::sort(all.rbegin(), all.rend());
    const int B = static_cast<int>(s.size());
    double expected = B, best = expected / cost.step_ms(B, B, drafting, 0.0f);
    for (int rows = B + 1; rows <= std::min(cap, B + static_cast<int>(all.size())); ++rows) {
        expected += all[static_cast<size_t>(rows - B - 1)];
        if (pb::feasible_rows_ext(rows, cap)) best = std::max(best, expected / cost.step_ms(rows, B, drafting, 0.0f));
    }
    return best;
}

void test_tail_slope() {
    const pb::CostTable cost;
    REQUIRE(cost.tail_ms_per_row == 0.8f);
    for (int c : {2, 4, 8, 16, 32, 48, 64}) {
        // The tail starts at the last knot, costs the same per row at every concurrency and stops at 192.
        for (int m : {65, 80, 96, 128, 160, 192}) {
            const float want = cost.forward_ms(64, c) + 0.8f * static_cast<float>(m - 64);
            REQUIRE(std::fabs(cost.forward_ms(m, c) - want) < 1e-3f);
        }
        REQUIRE(cost.forward_ms(193, c) == cost.forward_ms(192, c));
    }
    REQUIRE(std::fabs(cost.forward_ms(192, 64) - 222.0f) < 1e-2f); // 277 ms with the M=48..64 slope

    // "tail" alone, before and after an anchor, and absent.
    pb::CostTable t;
    REQUIRE(t.parse("tail:1.23125") && t.tail_ms_per_row == 1.23125f && t.ms == cost.ms);
    REQUIRE(std::fabs(t.forward_ms(192, 16) - 277.2f) < 1e-2f);
    REQUIRE(!t.equals(cost) && t.digest() != cost.digest());
    REQUIRE(t.parse("tail:0.8") && t.equals(cost) && t.digest() == cost.digest());
    REQUIRE(t.parse("tail:0.7;16:40,50,52,60,64,70,80,95,110"));
    REQUIRE(t.tail_ms_per_row == 0.7f && t.forward_ms(64, 16) == 110.0f);
    REQUIRE(t.parse("16:21.9,37.5,41.9,57.5,61.9,72.3,82.9,111.6,119.6;tail:0.6"));
    REQUIRE(t.tail_ms_per_row == 0.6f && t.forward_ms(48, 16) == 111.6f);
    pb::CostTable kept;
    REQUIRE(kept.parse("16:40,50,52,60,64,70,80,95,110") && kept.tail_ms_per_row == 0.8f);
    const pb::CostTable before = t;
    for (const char* bad : {"tail:", "tail:0", "tail:-0.5", "tail:nan", "tail:inf", "tail:0.5,0.6", "tail:0.5x",
                            "tail", "tai:0.5", "tail:0.9;8:1,2", "8:1,2,3,4,5,6,7,8,9;tail:x"}) {
        REQUIRE(!t.parse(bad));
        REQUIRE(t.equals(before));
    }
}

void test_wide_batches() {
    pb::CostTable steep;
    REQUIRE(steep.parse("tail:1.23125"));
    const pb::CostTable cost;
    std::mt19937_64 rng(64);
    int wider = 0;
    for (int it = 0; it < 300; ++it) {
        const int B = std::array<int, 3>{32, 48, 64}[static_cast<size_t>(it % 3)];
        const int cap = std::array<int, 4>{96, 128, 160, 192}[static_cast<size_t>(it % 4)];
        const Surv s = random_batch(rng, B, 7);
        const auto p = pb::plan(s, 7, cap, 0.0f, rng(), cost);
        REQUIRE(p.rows == B + std::accumulate(p.drafts.begin(), p.drafts.end(), 0));
        REQUIRE(p.rows <= cap && (p.rows == B || pb::feasible_rows_ext(p.rows, cap)));
        REQUIRE(double(p.expected) / p.step_ms >= best_rate_wide(s, cost, cap) * (1.0 - 1e-5));
        // A cheaper tail never shrinks the batch.
        const auto q = pb::plan(s, 7, cap, 0.0f, 0, steep);
        REQUIRE(p.rows >= q.rows);
        wider += p.rows > q.rows;
    }
    REQUIRE(wider > 0);
    // Prose-like drafts at C=48: the M=48..64 slope refused rows that pay at 0.8 ms.
    const Surv prose(48, std::vector<float>{0.72f, 0.50f, 0.34f});
    REQUIRE(pb::plan(prose, 3, 192, 0.0f, 0, cost).rows > pb::plan(prose, 3, 192, 0.0f, 0, steep).rows);
}

void test_accept_probability() {
    for (float t : {0.0f, 0.7f, 1.0f})
        for (int d : {0, 3}) {
            float last = 0.0f;
            for (float p = 0.0f; p <= 1.0f; p += 0.05f) {
                const float q = pb::accept_probability(p, 0.5f, t, d);
                REQUIRE(q >= last && q > 0.0f && q < 1.0f);
                last = q;
            }
        }
    REQUIRE(pb::accept_probability(0.8f, 0.6f, 0.7f, 1) < 0.75f); // pi is overconfident at T=0.7
    REQUIRE(pb::accept_probability(-1.0f, 0.6f, 0.7f, 1) == 0.6f);
    REQUIRE(pb::accept_probability(0.6f, -1.0f, 0.7f, 1) == 0.6f);
    REQUIRE(pb::accept_probability(-1.0f, -1.0f, 0.7f, 1) == 0.0f);
}

void test_sweep_covers_sizes() {
    const pb::CostTable cost;
    const Surv s(8, std::vector<float>(5, 0.01f));
    std::vector<int> seen(65, 0);
    for (uint64_t e = 0; e < 400; ++e) ++seen[static_cast<size_t>(pb::plan(s, 5, 64, 0.0f, e, cost, true).rows)];
    for (int m = 8; m <= 48; ++m) REQUIRE((seen[static_cast<size_t>(m)] > 0) == pb::feasible_rows(m));
}

void test_env() {
    for (const char* k : {"DS41_CONC_UNIFY", "DS41_PROFILED_BUDGET", "DS41_PROFILED_BUDGET_MAX_C",
                          "DS41_PROFILED_BUDGET_MAX_M", "DS41_PROFILED_BUDGET_TABLE",
                          "DS41_PROFILED_BUDGET_SWEEP"}) unsetenv(k);
    // Promoted v0.11.0 default (DS41_CONC_UNIFY defaults to 1)
    auto c = pb::Config::from_env();
    REQUIRE(c.enabled && !c.applies(1) && c.applies(2) && c.applies(8) && c.applies(64) &&
            !c.sweep && c.max_batch == 64 && c.max_rows == 192 && !c.table_rejected);

    // Explicit legacy parity fixture (DS41_CONC_UNIFY=0)
    setenv("DS41_CONC_UNIFY", "0", 1);
    c = pb::Config::from_env();
    REQUIRE(!c.enabled && !c.applies(8) && !c.sweep && c.max_batch == 16 && c.max_rows == 64 && !c.table_rejected);
    setenv("DS41_PROFILED_BUDGET", "1", 1);
    c = pb::Config::from_env();
    REQUIRE(c.enabled && !c.applies(1) && c.applies(2) && c.applies(16) && !c.applies(17));
    setenv("DS41_PROFILED_BUDGET", "0", 1);
    setenv("DS41_PROFILED_BUDGET_MAX_M", "65", 1);
    setenv("DS41_PROFILED_BUDGET_TABLE", "8:1,2", 1);
    c = pb::Config::from_env();
    REQUIRE(!c.enabled && !c.applies(8) && c.max_rows == 64 && c.table_rejected);
    for (const char* k : {"DS41_CONC_UNIFY", "DS41_PROFILED_BUDGET", "DS41_PROFILED_BUDGET_MAX_M"}) unsetenv(k);

    // The built-in table keeps digest 0; an override of the tail alone changes it.
    setenv("DS41_PROFILED_BUDGET_TABLE", "tail:0.8", 1);
    c = pb::Config::from_env();
    REQUIRE(!c.table_rejected && c.table_digest() == 0u);
    setenv("DS41_PROFILED_BUDGET_TABLE", "tail:0.5", 1);
    c = pb::Config::from_env();
    REQUIRE(!c.table_rejected && c.cost.tail_ms_per_row == 0.5f && c.table_digest() != 0u);
    setenv("DS41_PROFILED_BUDGET_TABLE", "tail:0", 1);
    c = pb::Config::from_env();
    REQUIRE(c.table_rejected && c.table_digest() == 0u);
    unsetenv("DS41_PROFILED_BUDGET_TABLE");
}

// DS41_TP3_COST_SCALE: every anchor keeps its shape, and a listed measured row replaces the scaled one.
void test_three_rank_prices() {
    const auto s = ds41::tp3_cost::kThreeRanks;
    const pb::CostTable four{};
    REQUIRE(pb::Config::from_env(0u, ds41::tp3_cost::Scale{}).cost.equals(four));
    auto c = pb::Config::from_env(0u, s);
    REQUIRE(c.table_digest() != 0u);
    for (int conc : {2, 4, 8, 16}) {
        const float one = four.forward_ms(1, conc);
        for (int rows : {1, 8, 17, 48, 64, 96}) {
            const double want = one * s.first_row + (four.forward_ms(rows, conc) - one) * s.more_rows;
            REQUIRE(std::abs(c.cost.forward_ms(rows, conc) - want) < 1e-3);
        }
    }
    REQUIRE(c.cost.overhead_ms == four.overhead_ms && c.cost.ctx_ms_per_1k > four.ctx_ms_per_1k);
    setenv("DS41_PROFILED_BUDGET_TABLE", "8:30,50,60,70,80,90,100,120,140", 1);
    c = pb::Config::from_env(0u, s);
    REQUIRE(!c.table_rejected && c.cost.forward_ms(1, 8) == 30.0f && c.cost.forward_ms(64, 8) == 140.0f);
    REQUIRE(c.cost.forward_ms(64, 4) > four.forward_ms(64, 4));
    unsetenv("DS41_PROFILED_BUDGET_TABLE");
}

} // namespace

int main() {
    test_matches_exhaustive_search();
    test_deterministic_and_fair();
    test_edges();
    test_step_at_17_rows();
    test_cost_table();
    test_tail_slope();
    test_wide_batches();
    test_accept_probability();
    test_sweep_covers_sizes();
    test_env();
    test_three_rank_prices();
    std::puts("test_profiled_budget_host: OK");
    return 0;
}
