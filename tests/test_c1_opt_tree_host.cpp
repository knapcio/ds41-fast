// ============================================================================
// tests/test_c1_opt_tree_host.cpp — joint T=0 depth + sibling planner
//   (DS41_C1_OPT_TREE, include/ds41_c1_opt_tree.hpp)
//
//   1. Flag parsing, startup digest, mismatch rejection between ranks.
//   2. Exact optimum: every plan is compared with enumeration of all (K, forks).
//   3. Row, fork and token limits; unusable inputs fall back to the shipped plan.
//   4. BINV=1: a plan is a pure function of request-local inputs, and the renewal
//      state it feeds back does not depend on other requests.
//   5. Lossless at T=0: a greedy chain decoded through the planned trees emits the
//      same tokens as plain decoding.
//   6. Monte Carlo: when outcomes follow the frozen model, the planner is faster
//      than the shipped depth rule + fixed fork gate.
// ============================================================================
#include "ds41_c1_adaptive_depth.hpp"
#include "ds41_c1_opt_tree.hpp"
#include "ds41_spec.hpp"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

using ds41::c1::OptTreeConfig;
using ds41::c1::OptTreePlan;
using ds41::c1::plan_opt_tree;
using ds41::c1::TreeCostV2Config;
using ds41::c1::TreeRenewalState;

static int g_failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
    } \
} while (0)

namespace {

constexpr int kN = OptTreePlan::kMaxK;

struct Draft {
    int    k = 0;
    float  conf[kN]{};
    double p1[kN]{}, p2[kN]{};
    bool   ok[kN]{};
};

TreeCostV2Config cost_on() {
    TreeCostV2Config c{};
    c.enabled = true;
    c.canonicalize();
    return c;
}

Draft random_draft(std::mt19937_64& g) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Draft d;
    d.k = 1 + static_cast<int>(g() % kN);
    for (int j = 0; j < d.k; ++j) {
        const double r = u(g);
        d.p1[j] = r < 0.4 ? 1.0 - 0.05 * u(g) : 0.15 + 0.80 * u(g);
        d.p2[j] = (1.0 - d.p1[j]) * u(g);
        d.conf[j] = static_cast<float>(std::clamp(d.p1[j] + 0.4 * (u(g) - 0.5), 0.0, 1.0));
        d.ok[j] = g() % 8u != 0u;
    }
    return d;
}

bool same(const OptTreePlan& a, const OptTreePlan& b) {
    bool eq = a.valid == b.valid && a.k == b.k && a.num_forks == b.num_forks &&
        a.expected_emit == b.expected_emit && a.expected_ms == b.expected_ms;
    for (int i = 0; i < OptTreePlan::kMaxForks; ++i) eq = eq && a.fork_depth[i] == b.fork_depth[i];
    return eq;
}

void test_flag_and_digest() {
    unsetenv("DS41_C1_OPT_TREE");
    CHECK(!OptTreeConfig::from_env().enabled, "default is off");
    CHECK(OptTreeConfig::from_env().digest_u64() == 0ULL, "off leaves the startup digest unchanged");
    for (const char* v : {"", "0", "2", "10", "true", "garbage"}) {
        setenv("DS41_C1_OPT_TREE", v, 1);
        CHECK(!OptTreeConfig::from_env().enabled, "only \"1\" enables the planner");
    }
    setenv("DS41_C1_OPT_TREE", "1", 1);
    const OptTreeConfig on = OptTreeConfig::from_env();
    unsetenv("DS41_C1_OPT_TREE");
    CHECK(on.enabled && on.digest_u64() != 0ULL, "enabled digest is nonzero");
    CHECK(on.digest_u64() == OptTreeConfig{true}.digest_u64(), "digest is stable");

    const auto rank = [](uint64_t digest) {
        ds41::StartupAgreement a{};
        a.abi_version        = 1u;
        a.world_size         = 4u;
        a.max_slots          = 64u;
        a.max_graph_m        = 64u;
        a.max_model_len      = 1048576u;
        a.kv_pool_tokens     = 20971520u;
        a.flags              = ds41::STARTUP_FLAG_BATCH_INVARIANT | ds41::STARTUP_FLAG_EMBED_REPLICATED;
        a.engram_meta_digest = 1u;
        a.pack_digest_u64    = 2u;
        a.engram_digest_u64  = 3u;
        a.binary_digest_u64  = digest;
        return a;
    };
    const uint64_t base = 0x1234ULL, tagged = base ^ on.digest_u64();
    std::string err;
    const ds41::StartupAgreement equal[4] = {rank(tagged), rank(tagged), rank(tagged), rank(tagged)};
    CHECK(ds41::verify_cluster_agreement(equal, 4, &err), err.c_str());
    const ds41::StartupAgreement mixed[4] = {rank(tagged), rank(tagged), rank(base), rank(tagged)};
    CHECK(!ds41::verify_cluster_agreement(mixed, 4, &err) && err.find("binary_digest") != std::string::npos,
          "one rank without the planner is rejected by the digest");
}

void test_exact_against_enumeration() {
    const TreeCostV2Config cost = cost_on();
    std::mt19937_64 g(20261222u);
    int with_forks = 0, multi = 0;
    for (int it = 0; it < 20000; ++it) {
        const Draft d = random_draft(g);
        const int max_forks = static_cast<int>(g() % 5u);
        const int max_rows = 1 + static_cast<int>(g() % 9u);
        const double tps = 20.0 + static_cast<double>(g() % 1600u) * 0.1;
        const double kv = static_cast<double>(g() % 5u);
        const OptTreePlan p = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, max_forks, max_rows, tps, cost, kv);
        if (!p.valid) { CHECK(false, "valid inputs give a plan"); return; }
        const double lam = tps * 0.001;
        double best = -1e300;
        const int rows = std::min(max_rows, OptTreePlan::kMaxM);
        for (int k = 0; k <= std::min(d.k, OptTreePlan::kMaxTreeK); ++k) {
            for (unsigned mask = 0; mask < (1u << k); ++mask) {
                double reach = 1.0, e = 1.0;
                int f = 0;
                bool legal = true;
                for (int j = 0; j < k; ++j) {
                    if (mask & (1u << j)) { e += reach * p.s[j]; ++f; legal = legal && d.ok[j]; }
                    reach *= p.q[j];
                    e += reach;
                }
                if (!legal || f > max_forks || 1 + k + f > rows) continue;
                best = std::max(best, e - lam * (cost.step_ms[1 + k] + kv + f * cost.sibling_ms));
            }
        }
        const double got = p.expected_emit - lam * p.expected_ms;
        if (std::fabs(got - best) > 1e-9) {
            std::fprintf(stderr, "case %d: plan %.12f, enumeration %.12f\n", it, got, best);
            CHECK(false, "plan is the enumerated optimum");
            return;
        }
        // The reported value must belong to the reported tree.
        double reach = 1.0, e = 1.0;
        for (int j = 0; j < p.k; ++j) {
            for (int f = 0; f < p.num_forks; ++f) if (p.fork_depth[f] == j) e += reach * p.s[j];
            reach *= p.q[j];
            e += reach;
        }
        CHECK(std::fabs(e - p.expected_emit) < 1e-9, "expected_emit describes the returned tree");
        CHECK(1 + p.k + p.num_forks <= rows && p.num_forks <= max_forks, "row and fork limits hold");
        for (int f = 0; f < p.num_forks; ++f) {
            CHECK(p.fork_depth[f] >= 0 && p.fork_depth[f] < p.k && d.ok[p.fork_depth[f]], "fork sits on a usable primary depth");
            for (int h = 0; h < f; ++h) CHECK(p.fork_depth[f] != p.fork_depth[h], "one sibling per depth");
        }
        with_forks += p.num_forks > 0;
        multi += p.num_forks > 1;
    }
    CHECK(with_forks > 1000 && multi > 100, "the random cases exercise single and multiple forks");
}

void test_limits_and_invalid_inputs() {
    const TreeCostV2Config cost = cost_on();
    Draft d;
    d.k = kN;
    for (int j = 0; j < kN; ++j) { d.conf[j] = 0.999f; d.p1[j] = 0.999; d.p2[j] = 0.0005; d.ok[j] = true; }
    const auto plan = [&](const Draft& x, int forks, int rows, double tps) {
        return plan_opt_tree(x.k, x.conf, x.p1, x.p2, x.ok, forks, rows, tps, cost);
    };
    CHECK(plan(d, 4, 192, 90.0).k == OptTreePlan::kMaxTreeK, "a certain chain uses all seven positions, M=8");
    CHECK(plan(d, 4, 1, 90.0).k == 0, "one row leaves only the bonus token");

    Draft flat = d; // an uncertain first token with a strong runner-up
    for (int j = 0; j < kN; ++j) { flat.conf[j] = 0.45f; flat.p1[j] = 0.50; flat.p2[j] = 0.45; }
    const OptTreePlan forked = plan(flat, 1, 8, 60.0);
    CHECK(forked.num_forks == 1 && forked.fork_depth[0] == 0, "the runner-up of an uncertain first token is verified");
    CHECK(plan(flat, 0, 8, 60.0).num_forks == 0, "no fork slot, no fork");
    CHECK(plan(flat, 1, 2, 60.0).num_forks == 0, "no row left for a sibling");
    Draft blocked = flat;
    for (bool& ok : blocked.ok) ok = false;
    CHECK(plan(blocked, 4, 8, 60.0).num_forks == 0, "unusable runner-ups are never planned");
    CHECK(!plan_opt_tree(4, flat.conf, flat.p1, flat.p2, nullptr, 4, 8, 60.0, cost).num_forks, "no mask, no forks");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const double bad : {nan, inf, -0.1, 1.5}) {
        Draft x = flat; x.conf[2] = static_cast<float>(bad);
        CHECK(!plan(x, 1, 8, 90.0).valid, "bad conf keeps the shipped planner");
        x = flat; x.p1[0] = bad;
        CHECK(!plan(x, 1, 8, 90.0).valid, "bad p1 keeps the shipped planner");
        x = flat; x.p2[1] = bad;
        CHECK(!plan(x, 1, 8, 90.0).valid, "bad p2 keeps the shipped planner");
    }
    for (const double bad : {nan, inf, 0.0, -5.0}) CHECK(!plan(flat, 1, 8, bad).valid, "bad hurdle keeps the shipped planner");
    CHECK(!plan(flat, 1, 0, 90.0).valid, "no rows");
    CHECK(!plan_opt_tree(0, flat.conf, flat.p1, flat.p2, flat.ok, 1, 8, 90.0, cost).valid, "no draft");
    CHECK(!plan_opt_tree(3, nullptr, flat.p1, flat.p2, flat.ok, 1, 8, 90.0, cost).valid, "no conf");
    Draft edge = flat; // exact 0 and 1 are legal probabilities
    edge.conf[0] = 1.0f; edge.p1[0] = 1.0; edge.p2[0] = 0.0; edge.conf[1] = 0.0f; edge.p1[1] = 0.0; edge.p2[1] = 1.0;
    const OptTreePlan e = plan(edge, 1, 8, 90.0);
    CHECK(e.valid && std::isfinite(e.expected_emit) && e.s[0] == 0.0, "0 and 1 stay finite");
}

// Greedy target: the next token is a hash of the position and the previous token.
int32_t target_next(uint64_t seed, int pos, int32_t prev) {
    uint64_t x = seed ^ (static_cast<uint64_t>(pos) * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(prev) << 32);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27; x *= 0x94D049BB133111EBULL; x ^= x >> 31;
    return static_cast<int32_t>(x % 50000u);
}

void test_lossless_and_request_local() {
    const TreeCostV2Config cost = cost_on();
    std::mt19937_64 g(7u);
    int sibling_hits = 0, longest = 0;
    for (uint64_t req = 0; req < 40; ++req) {
        std::vector<int32_t> plain;
        for (int i = 0, prev = 1; i < 400; ++i) plain.push_back(prev = target_next(req, i, prev));

        TreeRenewalState st{}, twin{};
        st.reset(cost);
        twin.reset(cost);
        std::vector<int32_t> out;
        int32_t last = 1;
        while (out.size() < plain.size()) {
            Draft d = random_draft(g);
            const int base = static_cast<int>(out.size());
            int32_t prim[kN], sib[kN];
            int32_t prev = last;
            for (int j = 0; j < d.k; ++j) { // primary follows its own prefix; the runner-up is sometimes the target
                const int32_t t = target_next(req, base + j, prev);
                const unsigned r = static_cast<unsigned>(g() % 10u);
                prim[j] = r < 6u ? t : (t + 1) % 50000;
                sib[j] = r < 6u ? (t + 2) % 50000 : (r < 9u ? t : (t + 3) % 50000);
                prev = prim[j];
            }
            const OptTreePlan p = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 1 + static_cast<int>(req % 4u), 8,
                                                st.current_hurdle_tps(cost), cost);
            // Unrelated work between two calls must not change the plan.
            (void)plan_opt_tree(d.k, d.conf, d.p2, d.p1, d.ok, 4, 8, 150.0, cost);
            CHECK(same(p, plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 1 + static_cast<int>(req % 4u), 8,
                                        twin.current_hurdle_tps(cost), cost)), "same request history, same plan");
            // Verify walk: each row's argmax depends only on its accepted prefix.
            int emitted = 0;
            bool stop = false;
            for (int j = 0; j <= p.k && !stop; ++j) {
                const int32_t t = target_next(req, base + j, last);
                out.push_back(t);
                ++emitted;
                last = t;
                stop = j == p.k || prim[j] != t;
                if (stop && j < p.k) {
                    for (int f = 0; f < p.num_forks; ++f) {
                        if (p.fork_depth[f] == j && sib[j] == t) { // sibling row yields one bonus token
                            last = target_next(req, base + j + 1, t);
                            out.push_back(last);
                            ++emitted;
                            ++sibling_hits;
                        }
                    }
                }
            }
            longest = std::max(longest, emitted);
            st.observe_step(cost, emitted, p.expected_emit, p.expected_ms, false);
            twin.observe_step(cost, emitted, p.expected_emit, p.expected_ms, false);
        }
        out.resize(plain.size());
        CHECK(out == plain, "planned trees emit the plain greedy tokens");
        CHECK(st.digest_u64() == twin.digest_u64() && st.current_bias_ratio(cost) == 1.0,
              "greedy steps leave the T>0 bias estimate alone");
    }
    CHECK(sibling_hits > 100 && longest > 4, "the walk used siblings and deep chains");
}

void test_monte_carlo_gain() {
    const TreeCostV2Config cost = cost_on();
    const auto curve = ds41::MeasuredStepCurve::gb10_default(2.0f);
    std::mt19937_64 g(99u);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    TreeRenewalState st{};
    st.reset(cost);
    double e_new = 0, t_new = 0, e_old = 0, t_old = 0, pred = 0;
    int steps = 0;
    for (; steps < 200000; ++steps) {
        Draft d = random_draft(g);
        d.k = std::min(d.k + 2, 5);
        for (int j = 0; j < d.k; ++j) { // prose-like: about 0.7 at the first position
            d.p1[j] = u(g) < 0.45 ? 0.90 + 0.099 * u(g) : 0.20 + 0.60 * u(g);
            d.p2[j] = (1.0 - d.p1[j]) * (0.3 + 0.6 * u(g));
            d.conf[j] = static_cast<float>(std::clamp(d.p1[j] + 0.2 * (u(g) - 0.5), 0.01, 0.999));
            d.ok[j] = true;
        }
        const OptTreePlan p = plan_opt_tree(d.k, d.conf, d.p1, d.p2, d.ok, 1, 8, st.current_hurdle_tps(cost), cost);
        int acc = 0;
        bool runner_up = false;
        for (; acc < d.k; ++acc) {
            const double x = u(g);
            if (x < p.q[acc]) continue;
            runner_up = x < p.q[acc] + p.s[acc];
            break;
        }
        const int got = 1 + std::min(acc, p.k) + (runner_up && p.num_forks == 1 && p.fork_depth[0] == acc && acc < p.k);
        e_new += got;
        t_new += p.expected_ms;
        pred += p.expected_emit;
        st.observe_step(cost, got, p.expected_emit, p.expected_ms, false);

        const int k = ds41::c1::select_verify_k_linear(d.k, d.conf, cost);
        ds41::spec_fork::SelectiveForkConfig gate{};
        gate.max_extra_rows = 1;
        gate.base_step_ms = curve.total_step_ms_for_batch(1 + k, 1, d.k);
        gate.extra_row1_ms = std::clamp(static_cast<double>(curve.marginal_row_ms(1 + k)) * 0.72, 0.80, 2.20);
        const auto fp = ds41::spec_fork::plan_selective_fork(d.k, d.p1, d.p2, nullptr, gate);
        const bool fork = d.k >= 2 && fp.should_fork && fp.fork_depth < k;
        e_old += 1 + std::min(acc, k) + (runner_up && fork && fp.fork_depth == acc);
        t_old += cost.step_ms[1 + k] + (fork ? cost.sibling_ms : 0.0);
    }
    const double gain = (e_new / t_new) / (e_old / t_old) - 1.0;
    std::printf("  Monte Carlo (%d steps): shipped %.2f tok/s, joint %.2f tok/s (%+.2f%%)\n",
                steps, 1e3 * e_old / t_old, 1e3 * e_new / t_new, 100.0 * gain);
    CHECK(std::fabs(pred / e_new - 1.0) < 0.01, "predicted yield matches the simulated yield");
    CHECK(gain > 0.005, "the joint plan beats depth-then-gate when its model holds");
}

} // namespace

int main() {
    test_flag_and_digest();
    test_exact_against_enumeration();
    test_limits_and_invalid_inputs();
    test_lossless_and_request_local();
    test_monte_carlo_gain();
    if (g_failures) {
        std::fprintf(stderr, "test_c1_opt_tree_host: %d FAILED\n", g_failures);
        return 1;
    }
    std::puts("test_c1_opt_tree_host: all passed");
    return 0;
}
