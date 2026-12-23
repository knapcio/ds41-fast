#include "ds41_profiled_budget.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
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

// pb::plan() as it was before the finish weight, kept word for word: beta = 0 must not change a bit.
pb::Plan plan_without_weights(const Surv& survival, int max_depth, int row_cap, float mean_ctx, uint64_t epoch,
                              const pb::CostTable& cost, bool sweep) {
    const int B = static_cast<int>(survival.size());
    pb::Plan best;
    best.drafts.assign(static_cast<size_t>(B), 0);
    if (B <= 0) return best;

    int available = B;
    int drafting  = 0;
    for (const auto& s : survival) {
        const int n = std::min(static_cast<int>(s.size()), std::max(0, max_depth));
        available += n;
        drafting  += n > 0;
    }
    const int cap   = std::max(B, std::min({available, row_cap, pb::kExtMaxRows}));
    const int first = static_cast<int>(epoch % static_cast<uint64_t>(B));

    best.rows     = B;
    best.expected = static_cast<float>(B);
    best.step_ms  = cost.step_ms(B, B, drafting, mean_ctx);
    int target = 0;
    if (sweep) {
        int sweep_buckets[pb::kExtMaxRows + 1];
        int n_sweep = 0;
        for (int r = B; r <= cap; ++r) {
            if (r == B || pb::feasible_rows_ext(r, cap)) {
                sweep_buckets[n_sweep++] = r;
            }
        }
        target = (n_sweep > 0) ? sweep_buckets[epoch % static_cast<uint64_t>(n_sweep)] : B;
    }

    std::vector<int>   cur(static_cast<size_t>(B), 0);
    std::vector<float> prev(static_cast<size_t>(B), 1.0f);
    double expected = B;
    for (int rows = B + 1; rows <= cap; ++rows) {
        int   win   = -1;
        float win_p = 0.0f;
        for (int i = 0; i < B; ++i) {
            const size_t b = static_cast<size_t>((i + first) % B);
            const int    d = cur[b];
            if (d >= max_depth || d >= static_cast<int>(survival[b].size())) continue;
            const float raw = survival[b][static_cast<size_t>(d)];
            const float p   = std::isfinite(raw) ? std::max(0.0f, std::min(raw, prev[b])) : 0.0f;
            if (win < 0 || p > win_p || (p == win_p && d < cur[static_cast<size_t>(win)])) {
                win   = static_cast<int>(b);
                win_p = p;
            }
        }
        if (win < 0 || (win_p <= 0.0f && !sweep)) break;
        ++cur[static_cast<size_t>(win)];
        prev[static_cast<size_t>(win)] = win_p;
        expected += win_p;
        if (sweep) {
            if (rows > target) break;
            if (!pb::feasible_rows_ext(rows, cap)) continue;
        } else if (!pb::feasible_rows_ext(rows, cap)) {
            continue;
        }
        const float ms = cost.step_ms(rows, B, drafting, mean_ctx);
        if (sweep || expected * best.step_ms > static_cast<double>(best.expected) * ms) {
            best.drafts   = cur;
            best.rows     = rows;
            best.expected = static_cast<float>(expected);
            best.step_ms  = ms;
        }
    }
    return best;
}

bool same_bits(const pb::Plan& a, const pb::Plan& b) {
    return a.drafts == b.drafts && a.rows == b.rows && std::memcmp(&a.expected, &b.expected, sizeof(float)) == 0 &&
           std::memcmp(&a.step_ms, &b.step_ms, sizeof(float)) == 0;
}

void test_no_finish_weight_is_the_old_plan() {
    std::mt19937_64 rng(2026);
    pb::CostTable steep;
    REQUIRE(steep.parse("tail:1.23125"));
    const pb::CostTable cost;
    int drafted = 0;
    for (int it = 0; it < 20000; ++it) {
        const int B = 1 + static_cast<int>(rng() % 64);
        Surv s = random_batch(rng, B, 8);
        if (it % 5 == 0) // ties
            for (auto& r : s) for (float& p : r) p = std::round(p * 4.0f) / 4.0f;
        if (it % 7 == 0 && !s[0].empty()) s[0][0] = std::numeric_limits<float>::quiet_NaN();
        if (it % 11 == 0) std::reverse(s[0].begin(), s[0].end()); // rising survival: the clamp acts
        const int   depth = static_cast<int>(rng() % 9);
        const int   cap   = static_cast<int>(rng() % 200);
        const float ctx   = static_cast<float>(rng() % 20000);
        const auto  epoch = rng();
        const bool  sweep = it % 9 == 0;
        const auto& table = it % 2 ? cost : steep;
        const auto  old   = plan_without_weights(s, depth, cap, ctx, epoch, table, sweep);
        REQUIRE(same_bits(pb::plan(s, depth, cap, ctx, epoch, table, sweep), old));
        // Equal requests all weigh 1, which is the same plan again.
        const std::vector<float> ones(static_cast<size_t>(B), 1.0f);
        REQUIRE(same_bits(pb::plan(s, depth, cap, ctx, epoch, table, sweep, &ones), old));
        drafted += old.rows > B;
    }
    REQUIRE(drafted > 10000);
}

void test_finish_weights() {
    const auto near = [](float a, float b) { return std::fabs(a - b) < 1e-5f; };
    // 100, 50 and 0 steps left.
    const std::vector<int32_t> left = {200, 200, 0};
    const std::vector<pb::EmitRate> rate = {{2.0f}, {4.0f}, {3.0f}};
    for (float beta : {0.0f, 1.0f, 1.5f, 3.0f}) {
        const auto w = pb::finish_weights(left, rate, beta);
        REQUIRE(w.size() == 3 && w[0] == 1.0f && near(w[1], std::exp(-0.5f * beta)) && near(w[2], std::exp(-beta)));
    }
    // Equal requests, nothing left, a negative count and an unusable rate.
    for (float w : pb::finish_weights({64, 64}, {{2.5f}, {2.5f}}, 2.0f)) REQUIRE(w == 1.0f);
    for (float w : pb::finish_weights({0, -5}, {{2.5f}, {2.5f}}, 2.0f)) REQUIRE(w == 1.0f);
    REQUIRE(pb::finish_weights({10, 10}, {{0.0f}, {1.0f}}, 2.0f) == std::vector<float>({1.0f, 1.0f}));
    REQUIRE(pb::finish_weights({}, {}, 1.0f).empty());

    pb::EmitRate v;
    REQUIRE(v.value == 2.5f);
    v.observe(6);
    REQUIRE(near(v.value, 2.85f));
    for (int i = 0; i < 200; ++i) v.observe(1);
    REQUIRE(near(v.value, 1.0f) && v.value >= 1.0f);
    v.observe(0);
    REQUIRE(v.value == 1.0f);
}

void test_straggler_gets_the_rows() {
    const pb::CostTable cost;
    const std::vector<float> w = pb::finish_weights({30, 200}, {{2.5f}, {2.5f}}, 1.0f);
    // Equal drafts, room for one row: without weights the two take turns, with them the straggler always wins.
    const Surv even(2, std::vector<float>{0.9f, 0.8f});
    REQUIRE(pb::plan(even, 5, 3, 0.0f, 0, cost).drafts != pb::plan(even, 5, 3, 0.0f, 1, cost).drafts);
    for (uint64_t epoch : {0u, 1u}) {
        REQUIRE((pb::plan(even, 5, 3, 0.0f, epoch, cost, false, &w).drafts == std::vector<int>{0, 1}));
    }
    // Also when the leader's drafts are more likely to be accepted.
    const Surv leader_better = {{0.95f, 0.90f, 0.85f}, {0.70f, 0.60f, 0.50f}};
    REQUIRE((pb::plan(leader_better, 5, 4, 0.0f, 0, cost).drafts == std::vector<int>{2, 0}));
    REQUIRE((pb::plan(leader_better, 5, 4, 0.0f, 0, cost, false, &w).drafts == std::vector<int>{0, 2}));
    // A leader keeps its root, and its drafts where they still pay.
    const auto p = pb::plan({{0.99f, 0.98f}, {0.99f, 0.98f}}, 5, 64, 0.0f, 0, cost, false, &w);
    REQUIRE(p.rows == 6 && p.drafts[0] == 2);

    // The weight ranks rows but does not enter the clamp: the rising survival of request 0 is cut to 0.5, not to
    // 0.5 times the weight.
    pb::CostTable flat;
    REQUIRE(flat.parse("2:20,20,20,20,20,20,20,20,20"));
    const std::vector<float> half = {0.5f, 1.0f};
    const auto c = pb::plan({{0.5f, 0.9f}, {}}, 5, 64, 0.0f, 0, flat, false, &half);
    REQUIRE((c.drafts == std::vector<int>{2, 0}) && c.expected == 1.5f + 0.25f + 0.25f);
}

// Reference: every prefix allocation, with weighted tokens.
void test_weighted_plan_matches_exhaustive_search() {
    std::mt19937_64 rng(17);
    std::uniform_real_distribution<float> u(0.05f, 1.0f);
    const pb::CostTable cost;
    int other_plan = 0;
    for (int it = 0; it < 300; ++it) {
        const int B = 2 + static_cast<int>(rng() % 3);
        const Surv s = random_batch(rng, B, 5);
        std::vector<float> w;
        for (int b = 0; b < B; ++b) w.push_back(u(rng));
        int drafting = 0;
        for (const auto& r : s) drafting += !r.empty();
        const auto value = [&](const std::vector<int>& k) {
            double e = 0.0;
            for (size_t b = 0; b < s.size(); ++b) {
                e += w[b];
                for (int d = 0; d < k[b]; ++d) e += double(w[b]) * s[b][static_cast<size_t>(d)];
            }
            return e;
        };
        double best = 0.0;
        std::vector<int> k(s.size(), 0);
        for (bool more = true; more;) {
            const int rows = B + std::accumulate(k.begin(), k.end(), 0);
            if (rows == B || pb::feasible_rows(rows)) best = std::max(best, value(k) / cost.step_ms(rows, B, drafting, 0.0f));
            size_t b = 0;
            while (b < k.size() && k[b] == static_cast<int>(s[b].size())) k[b++] = 0;
            more = b < k.size();
            if (more) ++k[b];
        }
        const auto p = pb::plan(s, 5, 64, 0.0f, rng(), cost, false, &w);
        REQUIRE(std::fabs(p.expected - value(p.drafts)) < 1e-3);
        REQUIRE(value(p.drafts) / p.step_ms >= best * (1.0 - 1e-5));
        other_plan += p.drafts != pb::plan(s, 5, 64, 0.0f, 0, cost).drafts;
    }
    REQUIRE(other_plan > 50);
}

// Streams of unequal acceptance that start together: the round is over when the last one is. Every step
// commits what the drafts are worth on average, so the result does not depend on a random draw.
double round_ms(const std::vector<float>& accept, float beta) {
    const pb::CostTable cost;
    const size_t C = accept.size();
    std::vector<double> done(C, 1.0);
    std::vector<pb::EmitRate> rate(C);
    double ms = 0.0;
    for (uint64_t step = 0; step < 4000; ++step) {
        std::vector<size_t> live;
        for (size_t c = 0; c < C; ++c) if (done[c] < 256.0) live.push_back(c);
        if (live.empty()) return ms;
        Surv s;
        std::vector<int32_t> left;
        std::vector<pb::EmitRate> live_rate;
        for (size_t c : live) {
            float cum = 1.0f;
            s.emplace_back();
            for (int d = 0; d < 5; ++d) s.back().push_back(cum *= accept[c]);
            left.push_back(static_cast<int32_t>(256.0 - done[c]));
            live_rate.push_back(rate[c]);
        }
        const auto w = pb::finish_weights(left, live_rate, beta);
        const auto p = pb::plan(s, 5, 64, 500.0f, step, cost, false, beta > 0.0f ? &w : nullptr);
        ms += p.step_ms;
        for (size_t i = 0; i < live.size(); ++i) {
            double out = 1.0;
            for (int d = 0; d < p.drafts[i]; ++d) out += s[i][static_cast<size_t>(d)];
            done[live[i]] += out;
            rate[live[i]].value += 0.1f * (static_cast<float>(out) - rate[live[i]].value);
        }
    }
    REQUIRE(false);
    return 0.0;
}

void test_uneven_round_ends_sooner() {
    const std::vector<float> four = {0.92f, 0.85f, 0.80f, 0.60f};
    const std::vector<float> eight = {0.92f, 0.90f, 0.85f, 0.85f, 0.80f, 0.75f, 0.70f, 0.60f};
    for (const auto& accept : {four, eight}) {
        const double off = round_ms(accept, 0.0f);
        for (float beta : {1.0f, 1.5f, 2.0f}) {
            const double on = round_ms(accept, beta);
            std::printf("  uneven round, C=%zu, beta=%.1f: %.0f -> %.0f ms (%+.1f%%)\n", accept.size(),
                        static_cast<double>(beta), off, on, 100.0 * (on / off - 1.0));
            REQUIRE(on < off);
        }
    }
}

void test_finish_weight_env() {
    const auto read = [](int world) { return pb::Config::from_env(0u, {}, world).finish_weight; };
    unsetenv("DS41_BUDGET_FINISH_WEIGHT");
    REQUIRE(read(3) == 1.5f && read(4) == 0.0f && read(2) == 0.0f && read(1) == 0.0f);
    REQUIRE(pb::Config::from_env().finish_weight == 0.0f && pb::Config{}.finish_weight == 0.0f);
    const std::array<std::pair<const char*, float>, 7> good = {{
        {"0", 0.0f}, {"0.0", 0.0f}, {"1.0", 1.0f}, {"1.5", 1.5f}, {"2", 2.0f}, {"9", 3.0f}, {"-1", 0.0f}}};
    for (const auto& [text, want] : good) {
        setenv("DS41_BUDGET_FINISH_WEIGHT", text, 1);
        REQUIRE(read(3) == want && read(4) == want);
        REQUIRE(pb::Config::from_env(0u, {}, 3).table_digest() == 0u); // the cost table is not touched
    }
    for (const char* bad : {"", "x", "1,5", "1.5x", "nan", "inf"}) {
        setenv("DS41_BUDGET_FINISH_WEIGHT", bad, 1);
        REQUIRE(read(3) == 1.5f && read(4) == 0.0f);
    }
    unsetenv("DS41_BUDGET_FINISH_WEIGHT");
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
    test_no_finish_weight_is_the_old_plan();
    test_finish_weights();
    test_straggler_gets_the_rows();
    test_weighted_plan_matches_exhaustive_search();
    test_uneven_round_ends_sooner();
    test_finish_weight_env();
    std::puts("test_profiled_budget_host: OK");
    return 0;
}
