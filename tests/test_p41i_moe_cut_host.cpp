#include "ds41_c1_routing_tree.hpp"
#include <chrono>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "41I line %d failed: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#include "trc2_trace_fixture.hpp"

namespace {
using namespace ds41;
using namespace ds41::routing;
constexpr auto prose = c1_dink::ProseCost::prices(1200);

using Mode = bverify::SpecVerifyMode;

Routes synthetic(int offset) {
    Routes r;
    for (int l = 0; l < taps; ++l)
        for (int j = 0; j < kTopK; ++j)
            r.ids[l][j] = (offset + 59*l + j) % kNumRoutedExperts;
    return r;
}

void test_routing_settings() {
    const char* key = "DS41_C1_ROUTING_HURDLE_TPS";
    const auto global = Rate::from(95.f, 1000000);
    unsetenv(key);
    unsetenv("DS41_C1_TREE_GLOBAL_TPS");
    unsetenv("DS41_C1_TREE_MAX_FORKS");
    CHECK(env_hurdle({}).emit_q24 == Rate::from(90.f, 1000000).emit_q24);
    CHECK(env_hurdle(global).emit_q24 == global.emit_q24);
    CHECK(gumbel_top8::env_c1_tree_max_forks() == 1);
    Planner t;
    double p[]{.7}, q[]{.115};
    t.prepare(1, p, q, nullptr, {});
    CHECK(t.plan().F == 1);
    t.hurdle = Rate::from(120.f, 1000000);
    CHECK(t.plan().F == 0);
    setenv(key, "100.5", 1);
    t.hurdle = env_hurdle(global);
    CHECK(t.hurdle.emit_q24 == Rate::from(100.5f, 1000000).emit_q24 && t.plan().F == 1);
    for (const char* value : {"0", "-1", "auto"}) {
        setenv(key, value, 1);
        CHECK(!env_hurdle({}).cost_us && env_hurdle(global).emit_q24 == global.emit_q24);
    }
    for (const char* value : {"", "nan", "90oops"}) {
        setenv(key, value, 1);
        CHECK(env_hurdle({}).emit_q24 == Rate::from(90.f, 1000000).emit_q24);
    }
    unsetenv(key);

    const double a[]{.6,.3,.2}, b[]{.22,.36,.4}, c[]{.18,.34,.4};
    t.prepare(3, a, b, c, {});
    t.budget.min_k = 2;
    for (int cap = 0; cap <= 5; ++cap) {
        setenv("DS41_C1_TREE_MAX_FORKS", std::to_string(cap).c_str(), 1);
        t.budget.forks = gumbel_top8::env_c1_tree_max_forks();
        const auto plan = t.plan();
        CHECK(plan.F == std::min(cap, 4) && plan.total_m <= 8);
    }
    unsetenv("DS41_C1_TREE_MAX_FORKS");
    // Reserve a non-leading rank-two root for Y, even at full capacity.
    t.hurdle = Rate::from(60.f, 1000000);
    const auto full = t.plan({1, 1, {1,0}, 80});
    CHECK(full.F == 4 && full.total_m == 8 && full.fork_len[0] == 2);
    CHECK(full.fork_depth[0] == 1 && full.fork_rank[0] == 1);
    for (int i = 1; i < full.F; ++i) CHECK(full.fork_len[i] == 1);
}

void test_cost_and_forks() {
    CHECK(!eligible(false, true, Mode::Gumbel) && !eligible(true, false, Mode::Gumbel));
    CHECK(!eligible(true, true, Mode::Block) && !eligible(true, true, Mode::Token));
    CHECK(eligible(true, true, Mode::Gumbel));
    CHECK(!c1::opt_in(nullptr) && !c1::opt_in("10") && c1::opt_in("1"));
    CHECK(step_us(prose, prior(5, 0)) == prose.step_us(5, 0));
    // 14.287 experts at four rows against 18.25 at six.
    CHECK(std::abs(1-prior(3, 0)/prior(5, 0)-.2172) < .0001);
    CHECK(std::abs((prior(5, 0)-prior(3, 0))*expert_us - 2985.) < 2.);
    Planner t;
    t.prices = prose;
    double p[]{.95,.95,.95,.14,.95}, q[]{0.,0.,0.,.04}, r[]{0.,0.,0.,.03};
    t.prepare(5, p, nullptr, nullptr, {});
    CHECK(t.plan().K == 3);
    p[3] = 1.;
    t.prepare(5, p, nullptr, nullptr, {});
    CHECK(t.plan().K == 5);
    p[0] = .45;
    q[0] = .27;
    r[0] = .25;
    t.prepare(3, p, q, r, {});
    const auto both = t.plan();
    CHECK(both.F == 2 && !both.fork_depth[0] && !both.fork_depth[1]);
    t.budget.forks = 1;
    CHECK(t.plan().fork_rank[0] == 1);

    // Rank 3 shares all routes with a deeper row, rank 2 shares none.
    History h;
    const auto a = synthetic(0), b = synthetic(12);
    h.commit(3, a.ids, 7);
    CHECK(!h.find(3));
    h.commit(3, a.ids, 15);
    h.commit(4, b.ids, 15);
    t.chain[2] = t.alt[1] = h.find(3);
    t.alt[0] = h.find(4);
    CHECK(t.plan().fork_rank[0] == 2);
    h.commit(67, b.ids, 15);
    CHECK(!h.find(3) && h.find(67));
    auto bad = a;
    bad.ids[0][0] = bad.ids[0][1];
    h.commit(5, bad.ids, 15);
    CHECK(!h.find(5));

    t = {};
    t.prices = prose;
    p[0] = .38;
    q[0] = .42;
    r[0] = .20;
    t.prepare(3, p, q, r, {});
    const int ids[]{7, 8, 9};
    uint8_t pure[]{1,1,1};
    const auto trigger = t.preflight(3, pure, ids, {});
    CHECK(trigger.should_run && trigger.fork_depth == 0 && trigger.num_cont == 2);
    const auto y = t.plan({0, 2, {1,1}, 80});
    CHECK(y.F == 2 && y.fork_len[0] == 3 && y.fork_len[1] == 1 && y.total_m <= 8);
    CHECK(y.expected_ms == float(step_us(prose, prior(y.K, 2, 2)) + 80)/1000);
    const auto cached = t.plan({0, 2, {1,1}, 80}, nullptr, true);
    CHECK(cached.fork_len[0] == 3 && cached.expected_ms == float(step_us(prose, prior(cached.K, 2, 2)))/1000);
    CHECK(t.plan({0, 2, {0,0}, 80}, nullptr, true).expected_ms == t.plan().expected_ms);
    ytree_p28a::YTreeForkContConfig expensive{};
    expensive.cont_overhead_ms = 8.f;
    CHECK(!t.preflight(3, pure, ids, expensive).should_run);
    CHECK(t.preflight(3, pure, ids, expensive, 1).num_cont == 1);
    CHECK(t.preflight(3, pure, ids, expensive, 2).num_cont == 2);
    pure[1] = 0;
    CHECK(!t.preflight(3, pure, ids, {}).should_run);
    CHECK(t.plan({0, 2, {0,0}, 80}).expected_ms == float(std::lround(t.plan().expected_ms*1000)+80)/1000);
    t.budget = {1, 2, 7};
    CHECK(t.plan().K == 0 && t.plan().total_m == 1);
}

// Exhaustive subset oracle for cold and partial route history, displacing
// either rank with a Y continuation, and empty or constrained budgets.
void test_oracle() {
    std::mt19937 rng(4109);
    for (int trial = 0; trial < 1200; ++trial) {
        Planner t;
        t.prices = prose;
        if (trial%2) t.hurdle = {};
        const int n = 1 + rng()%5;
        int d = rng()%n;
        t.budget = {1+int(rng()%8), int(rng()%5), int(rng()%6)};
        double p[5], q[5], r[5];
        float reach[6]{1.f}, gain[10]{};
        for (int i = 0; i < n; ++i) {
            const int a = rng()%9, b = rng()%(9-a);
            p[i] = a/8.;
            q[i] = b/8.;
            r[i] = (8-a-b)/8.;
            reach[i+1] = reach[i]*p[i];
            gain[2*i] = reach[i]*q[i];
            gain[2*i+1] = reach[i]*r[i];
        }
        t.prepare(n, p, q, r, {});
        const int count = std::min(n-1-d, int(rng()%3));
        const Routes routes[]{synthetic(0), synthetic(3), synthetic(20)};
        if (trial & 2) {
            auto pick = [&]() -> const Routes* { return rng()%3 ? &routes[rng()%3] : nullptr; };
            for (auto& row : t.chain) row = pick();
            for (auto& row : t.alt) row = pick();
            for (auto& row : t.continuation) row = pick();
        }
        const bool cached = d == 0 && (trial & 4);
        auto cost = [&](int k, int mask, int length) {
            Union u;
            for (int j = 0; j <= k; ++j) u.add(t.chain[j]);
            for (int i = 0; i < 2*k; ++i) if (mask & (1<<i)) u.add(t.alt[i], true);
            for (int j = 0; j < length; ++j) u.add(t.continuation[j]);
            return step_us(prose, prior(k, __builtin_popcount(unsigned(mask)), length) + u.correction())
                + (count && !cached ? 80 : 0);
        };
        Rate best;
        const auto plan = t.plan({d, count, {.75f, .5f}, 80}, &best, cached);
        const auto cap = t.budget.bounded(n);
        CHECK(plan.K >= cap.min_k && plan.K <= n && plan.F <= cap.forks && plan.total_m <= cap.rows);
        int used = 0, c = 0;
        float actual = 1.f;
        for (int j = 1; j <= plan.K; ++j) actual += reach[j];
        for (int f = 0; f < plan.F; ++f) {
            const int i = 2*plan.fork_depth[f]+plan.fork_rank[f]-1;
            CHECK(i >= 0 && i < 2*plan.K && !(used & (1<<i)));
            used |= 1<<i;
            actual += gain[i];
            if (plan.fork_len[f] > 1) {
                c = plan.fork_len[f]-1;
                CHECK(f == 0 && i == 2*d && c <= count);
                actual += gain[i]*(c == 2 ? 1.125f : .75f);
            }
        }
        CHECK(actual == plan.expected_emit && plan.total_m == 1+plan.K+plan.F+c);
        CHECK(best.cost_us == cost(plan.K, used, c));
        for (int k = cap.min_k; k <= n && k < cap.rows; ++k) {
            for (int m = 0; m < (1<<(2*k)); ++m) {
                const int f = __builtin_popcount(unsigned(m));
                if (f > cap.forks) continue;
                float emit = 1.f;
                for (int j = 1; j <= k; ++j) emit += reach[j];
                for (int i = 0; i < 2*k; ++i) if (m & (1<<i)) emit += gain[i];
                for (int l = 0; l <= count && 1+k+f+l <= cap.rows; ++l) {
                    if (l && !(m & (1<<(2*d)))) continue;
                    const float add = gain[2*d]*(l == 2 ? 1.125f : l == 1 ? .75f : 0.f);
                    const auto us = cost(k, m, l);
                    CHECK(!c1_dink::better_tree(Rate::from(emit+add, us), best, t.hurdle));
                }
            }
        }
    }
}

void test_l4() {
    using namespace l4;
    constexpr int one = 1<<24;
    Row rows[] = {{-1,0,20,7,one}, {0,1,21,7,one/2}, {1,2,22,7,one/16},
                  {2,1,23,7,one/32}, {0,2,21,8,one/4}, {4,1,22,8,one/5},
                  {5,2,23,8,one/8}, {1,0,22,9,one/8}};
    Routes early[8]{};
    for (int i = 0; i < 8; ++i) early[i] = synthetic(i*10);
    early[4] = early[5] = early[6] = early[7] = early[0];
    const auto selected = decide(rows, 8, early, true, Mode::Gumbel, 120);
    CHECK(selected.mask == 0xf3 && selected.count == 6 && selected.parent[3] == 2);
    CHECK(decide(rows, 8, early, false, Mode::Gumbel, 120).count == 8);
    CHECK(decide(rows, 8, early, true, Mode::Token, 120).count == 8);
    CHECK(decide(rows, 8, early, true, Mode::Block, 120).count == 8);
    early[0].ids[0][1] = 384;
    CHECK(decide(rows, 8, early, true, Mode::Gumbel, 120).count == 8);
    int stale[8]{};
    CHECK(!verify(rows, 8, 5, stale, 3, 8, -1).count);
    CHECK(!verify(rows, 8, 255, stale, 127, 8, -1).count);
    rows[1].parent = 1;
    CHECK(!compact(rows, 8, 255).count);
    rows[1].parent = 0;

    // Real prefix-dependent logits with shared absolute-position Philox.
    // Compare every compacted topology against target-only, including
    // termination mid-Y, noncontiguous remapping and pruned sibling hits.
    int tokens = 0, paths[8]{}, histogram[2][5][81]{};
    for (int seed = 0; seed < 512; ++seed) {
        const SampleParams sp{uint64_t(seed), 1.f, seed%2 ? 1.f : .95f, 0};
        auto draw = [&](int prefix, int pos) {
            const float z[]{.125f*(prefix%5), .25f*(prefix%3), .125f*(prefix%7)};
            return sample_token_exact(z, 3, pos, sp);
        };
        int prefix[8]{}, full[8]{};
        for (int i = 0; i < 8; ++i) {
            if (i) prefix[i] = 3*prefix[rows[i].parent]+rows[i].token;
            full[i] = draw(prefix[i], rows[i].position);
        }
        for (unsigned wanted = 0; wanted < 256; ++wanted) {
            const auto cut = compact(rows, 8, wanted);
            int dense[8]{};
            for (int i = 0; i < cut.count; ++i) dense[i] = full[cut.original[i]];
            const int eos = seed%5 ? -1 : 2, budget = 1 + seed%8;
            const auto out = verify(rows, 8, cut.mask, dense, (1u<<cut.count)-1, budget, eos);
            int h = 0, ref = 0;
            CHECK(out.count > 0 && out.count <= budget);
            for (int j = 0; j < out.count; ++j) {
                const int row = out.original[j];
                CHECK((cut.mask & (1u<<row)) && prefix[row] == ref && rows[row].position == 20+j);
                const int target = draw(ref, 20+j);
                CHECK(out.tokens[j] == target && (target != eos || j+1 == out.count));
                ref = 3*ref + target;
                h = 3*h + out.tokens[j];
                ++paths[row];
                ++tokens;
            }
            if (out.count < budget && out.tokens[out.count-1] != eos) {
                for (int i = 1; i < 8; ++i)
                    CHECK(!(cut.mask & (1u<<i)) || rows[i].parent != out.original[out.count-1] ||
                          rows[i].token != out.tokens[out.count-1]);
            }
            ++histogram[0][out.count][h];
            ++histogram[1][out.count][ref];
        }
    }
    for (int count : paths) CHECK(count > 0);
    CHECK(!std::memcmp(histogram[0], histogram[1], sizeof histogram[0]));
    std::printf("P41I L4 all masks, %d target draws, seeded mismatches=0 empirical TVD=0.0\n", tokens);
}

// Replan at each new absolute position. The reference advances one token
// at a time, independent of the tree and its scratch slots.
void test_stream() {
    int hits[4]{}, y = 0, tokens = 0;
    for (uint64_t seed = 0; seed < 256; ++seed) {
        const SampleParams sp{seed, 1.f, 1.f, 0};
        auto append = [](uint32_t h, int tok) { return 16777619u*(h ^ unsigned(tok+1)); };
        auto draw = [&](uint32_t h, int pos) {
            float z[3];
            for (int i = 0; i < 3; ++i) z[i] = .25f*((h >> (i*3)) & 7);
            return sample_token_exact(z, 3, pos, sp);
        };
        constexpr int length = 64;
        int ref[length];
        uint32_t state = 42;
        for (int j = 0; j < length; ++j) {
            ref[j] = draw(state, j);
            state = append(state, ref[j]);
        }
        for (int slots : {0, 1, 2, 3, 4}) {
            state = 42;
            History history;
            int pos = 0;
            while (pos < length) {
                Planner t;
                t.budget.forks = slots;
                t.budget.min_k = 2;
                t.hurdle = Rate::from(60.f, 1000000);
                const double p[]{.55,.3,.1,.12}, q[]{.25,.4,0,0}, r[]{.2,.3,0,0};
                t.prepare(4, p, q, r, {});
                const int primary[]{0,1,2,0}, cont[]{1,2};
                const int prev = pos ? ref[pos-1] : 0;
                t.chain[0] = history.find(prev);
                for (int j = 0; j < 4; ++j) t.chain[j+1] = history.find(primary[j]);
                for (int j = 0; j < 2; ++j) t.continuation[j] = history.find(cont[j]);
                for (int i = 0; i < 4; ++i) t.alt[i] = history.find((primary[i/2] + i%2 + 1) % 3);
                const auto plan = t.plan({0, pos%3, {1,1}, 80});
                int m = 0, sampled[8], inputs[8], starts[4]{}, alt[4]{};
                uint32_t prefix[8]{state};
                for (int j = 0; j <= plan.K; ++j) {
                    inputs[m] = j ? primary[j-1] : prev;
                    sampled[m++] = draw(prefix[j], pos+j);
                    if (j < plan.K) prefix[j+1] = append(prefix[j], primary[j]);
                }
                for (int i = 0; i < plan.F; ++i) {
                    const int d = plan.fork_depth[i];
                    alt[i] = (primary[d] + plan.fork_rank[i]) % 3;
                    starts[i] = m;
                    auto h = prefix[d];
                    for (int j = 0; j < plan.fork_len[i]; ++j) {
                        inputs[m] = j ? cont[j-1] : alt[i];
                        h = append(h, inputs[m]);
                        sampled[m++] = draw(h, pos+d+j+1);
                    }
                }
                CHECK(m == plan.total_m);
                const auto out = ytree_p28a::verify_ytree_step_from_sampled(sampled, m, pos, plan.K,
                    primary, plan.F, plan.fork_depth, alt, plan.fork_len, starts, cont, length-pos, -1);
                CHECK(out.emitted_count && out.final_kv_len <= length);
                if (out.took_sibling) ++hits[out.hit_fork_idx];
                y += out.win_fork_kv_len == 3;
                for (int j = 0; j < out.emitted_count; ++j) {
                    const int index = j <= out.accepted_primary ? j :
                        starts[out.hit_fork_idx] + j - out.accepted_primary - 1;
                    CHECK(inputs[index] == (pos ? ref[pos-1] : 0));
                    history.commit(inputs[index], synthetic(inputs[index]*4).ids, 15);
                    CHECK(out.emitted_tokens[j] == ref[pos]);
                    state = append(state, out.emitted_tokens[j]);
                    ++pos;
                    ++tokens;
                }
                CHECK(pos == out.final_kv_len);
            }
        }
    }
    CHECK(hits[0] && hits[1] && hits[2] && hits[3] && y);
    std::printf("P42G 0..4 fork slots, %d tokens, seeded mismatches=0 hits=%d/%d/%d/%d full Y=%d\n",
                tokens, hits[0], hits[1], hits[2], hits[3], y);
}

struct Step {
    int k = 0, start = 0;
    bool changed = false;
    double p[7]{}, q[7]{}, r[7]{};
    int primary[7]{}, second[7]{}, third[7]{}, target[7]{}, recomputed[7]{};

    void push(const res16::TraceRecordHeaderV2& row, const gumbel_top8::Top16PickResult& pick, int winner) {
        if (changed) return;
        CHECK(k == row.depth_j && k < kDsparkBlockSize);
        if (!k) start = row.seq_pos;
        recomputed[k] = winner;
        primary[k] = pick.primary_id;
        second[k] = pick.fork_alt_id;
        third[k] = pick.fork2_alt_id;
        p[k] = pick.pi_primary;
        q[k] = pick.pi_alt;
        r[k] = pick.pi_alt2;
        target[k] = row.target_tok;
        changed = primary[k] != row.draft_tok;
        ++k;
    }
};

// Exercise the production host verifier on the prefix whose target IDs can
// be independently reconstructed. Unknown bonus and sibling draws are poison.
// The matching correction is observable even if the sibling's own draw isn't.
int check_visible(const Step& s, const Plan& plan) {
    int samples[max_rows], starts[4]{}, alt[4]{};
    std::fill_n(samples, max_rows, -1);
    int known = 0;
    while (known < s.k && known <= plan.K && s.recomputed[known] >= 0) {
        samples[known] = s.recomputed[known];
        ++known;
        if (s.primary[known-1] != samples[known-1]) break;
    }
    if (!known) return 0;
    for (int i = 0; i < plan.F; ++i) {
        starts[i] = 1+plan.K+i;
        const int d = plan.fork_depth[i];
        alt[i] = plan.fork_rank[i] == 1 ? s.second[d] : s.third[d];
    }
    const auto out = ytree_p28a::verify_ytree_step_from_sampled(samples, plan.total_m, s.start,
        plan.K, s.primary, plan.F, plan.fork_depth, alt, plan.fork_len, starts, nullptr, known, -1);
    CHECK(out.emitted_count == known && out.final_kv_len == s.start+known);
    CHECK(out.final_tap_row == known-1 && !out.win_fork_kv_len);
    for (int j = 0; j < known; ++j) CHECK(out.emitted_tokens[j] == s.target[j]);
    return known;
}

struct Totals {
    int steps = 0, emit = 0, forks = 0, two = 0, three = 0, four = 0, catches = 0, k = 0;
    int64_t us = 0, linear_us = 0;
    double experts = 0.;

    void score(const Step& s, const Plan& plan) {
        CHECK(plan.K <= s.k && plan.total_fork_rows == plan.F);
        int d = 0;
        while (d < plan.K && s.primary[d] == s.target[d]) ++d;
        ++steps;
        k += plan.K;
        forks += plan.F;
        two += plan.F == 2;
        three += plan.F == 3;
        four += plan.F == 4;
        emit += 1 + d;
        for (int i = 0; i < plan.F; ++i) {
            if (plan.fork_depth[i] == d &&
                (plan.fork_rank[i] == 1 ? s.second[d] : s.third[d]) == s.target[d]) {
                ++catches;
                ++emit;
                break;
            }
        }
        const double u = prior(plan.K, plan.F);
        experts += u;
        us += step_us(prose, u);
        linear_us += prose.step_us(plan.K, plan.F);
    }

    double rate() const { return 1000.*emit/us; }
    double gb() const { return experts * kNumLayers * expert_bytes / emit / 1e9; }
    void print(const char* label, const Totals& base) const {
        if (!steps) return;
        std::printf("%s steps=%d K=%.3f F=%.3f F2=%d hits=%d emit=%d U=%.3f modeled GB/tok=%.5f "
                    "(%+.3f%%) tok/ms=%.8f (%+.3f%%) P36C tok/ms=%.8f\n", label,
                    steps, double(k)/steps, double(forks)/steps, two, catches, emit, experts/steps,
                    gb(), 100*(gb()/base.gb()-1), rate(), 100*(rate()/base.rate()-1), 1000.*emit/linear_us);
    }
};

// Time just plan() on prepared inputs. Keep scoring, trace I/O and target
// verification outside the timing loop. No history or Y scores exist in TRC2.
void sweep(const std::vector<Step>& steps) {
    CHECK(!steps.empty());
    std::vector<Planner> planners(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto& s = steps[i];
        planners[i].prepare(s.k, s.p, s.q, s.r, {});
    }
    for (int cap : {2, 3, 4}) {
        for (int tps : {90, 100, 110, 120, 0}) {
            Totals total;
            int checked = 0;
            for (size_t i = 0; i < steps.size(); ++i) {
                auto& t = planners[i];
                t.budget.forks = cap;
                t.hurdle = tps ? Rate::from(float(tps), 1000000) : Rate{};
                const auto plan = t.plan();
                CHECK(plan.F <= cap && plan.total_m <= max_rows);
                total.score(steps[i], plan);
                checked += check_visible(steps[i], plan);
            }
            constexpr int repeats = 32;
            int sum = 0;
            const auto start = std::chrono::steady_clock::now();
            for (int j = 0; j < repeats; ++j)
                for (const auto& t : planners) sum += t.plan().total_m;
            const auto elapsed = std::chrono::steady_clock::now() - start;
            CHECK(sum == repeats * (total.steps + total.k + total.forks));
            std::printf("F<=%d hurdle=%s steps=%d F3=%d F4=%d emit=%d checked=%d "
                        "union_tps=%.4f linear_tps=%.4f GB/tok=%.5f plan_us=%.3f\n",
                        cap, tps ? std::to_string(tps).c_str() : "auto", total.steps, total.three,
                        total.four, total.emit, checked, 1000.*total.rate(), 1e6*total.emit/total.linear_us,
                        total.gb(), std::chrono::duration<double, std::micro>(elapsed).count() / (repeats*steps.size()));
        }
    }
}

// Fixed logged starts. No alternate-prefix logits, router IDs or new step
// starts are inferred. A caught sibling earns one more target sample, but
// its identity is unknown. Use M=6 comparisons only where K=5 is supported.
void replay(const char* path, uint64_t seed, int first, int end) {
    std::vector<Step> steps;
    int episode = 0;
    Step s;
    Totals baseline, routed, fixed, subset, moderate;
    int lower = 0, upper = 0, censored = 0, visible = 0;
    gumbel_top8::C1BayesRenewalTreeController ctrl;
    ctrl.joint.enabled = false;
    test::read_trc2(path, seed, [&](const auto& row, auto pick, int winner) {
        s.push(row, pick({}), winner);
    }, [&] {
        CHECK(s.k > 0);
        if (episode < first || episode >= end) {
            s = {};
            return;
        }
        steps.push_back(s);
        const auto legacy = ctrl.plan_ytree(s.k, s.p, s.q, s.r, -1, 0, nullptr,
                                            nullptr, 2, 8, 1, .84f, 1.2f, &prose);
        Planner tree;
        tree.prices = prose;
        tree.prepare(s.k, s.p, s.q, s.r, ctrl.joint);
        const auto selected = tree.plan();
        baseline.score(s, legacy);
        routed.score(s, selected);
        visible += check_visible(s, selected);
        tree.hurdle = Rate::from(100.f, 1000000);
        moderate.score(s, tree.plan());

        // Bound the *fixed* five-draft chain even on censored steps. An
        // observed rejection ends acceptance regardless of any unseen tail.
        int d = 0;
        while (d < s.k && s.primary[d] == s.target[d]) ++d;
        lower += 1+d;
        upper += 1+(d == s.k ? 5 : d);
        censored += d == s.k && d < 5;
        if (s.k == 5) {
            Plan chain{};
            chain.K = 5;
            chain.total_m = 6;
            fixed.score(s, chain);
            subset.score(s, selected);
        }
        s = {};
    }, [&] { ++episode; });
    CHECK(first >= 0 && first < episode && first < end);
    std::printf("Selected episodes [%d,%d) steps=%zu\n", first, std::min(end, episode), steps.size());
    sweep(steps);
    std::printf("P41I-120 independently checked prefix tokens=%d mismatches=0\n", visible);
    baseline.print("P36C", baseline);
    moderate.print("P41I-100", baseline);
    routed.print("P41I-120", baseline);
    const double fixed_gb = routed.steps * prior(5, 0) * kNumLayers * expert_bytes / 1e9;
    std::printf("Fixed M=6 all starts censored=%d emit=[%d,%d] GB/tok=[%.5f,%.5f] "
                "P41I-120 minimum modeled savings=%.3f%%\n", censored, lower, upper,
                fixed_gb/upper, fixed_gb/lower, 100*(1-routed.gb()*upper/fixed_gb));
    fixed.print("M=6 ", fixed);
    subset.print("P41I", fixed);
}

} // namespace

int main(int argc, char** argv) {
    test_routing_settings();
    // Bug #1: DS41_C1_ROUTING_SAM_CHAIN defaults OFF (0); opt-in (=1) requires unpruned + reach >= 0.22.
    unsetenv("DS41_C1_ROUTING_SAM_CHAIN");
    CHECK(!ds41::routing::routing_sam_chain_enabled());
    setenv("DS41_C1_ROUTING_SAM_CHAIN", "1", 1);
    CHECK(ds41::routing::routing_sam_chain_enabled());
    unsetenv("DS41_C1_ROUTING_SAM_CHAIN");
    CHECK(ds41::routing::sam_chain_k_limit(5, 5, 8, 0, false, 0.90) == 5); // default OFF -> keeps btree.K
    CHECK(ds41::routing::sam_chain_k_limit(5, 5, 8, 0, true,  0.15) == 5); // reach 0.15 < 0.22 -> blocked
    CHECK(ds41::routing::sam_chain_k_limit(5, 5, 8, 0, true,  0.25) == 7); // opt-in + reach >= 0.22 -> 2 SAM rows
    CHECK(ds41::routing::sam_chain_k_limit(5, 5, 8, 1, true,  0.50) == 6); // 1 fork -> 1 free SAM row
    CHECK(ds41::routing::sam_chain_k_limit(5, 5, 8, 2, true,  0.90) == 5); // 2 forks -> 0 free SAM rows (m_max=8)
    CHECK(ds41::routing::sam_chain_k_limit(4, 5, 8, 0, true,  0.90) == 4); // pruned 5->4 -> no refill
    CHECK(ds41::routing::sam_chain_k_limit(6, 5, 8, 0, true,  0.90) == 6); // corpus tail -> preserve planned K
    // T=0.0 greedy C1 adaptive-K survival ratio pruner (DS41_C1_GREEDY_ADAPT_K default ON).
    unsetenv("DS41_C1_GREEDY_ADAPT_K");
    CHECK(ds41::routing::greedy_adapt_k_enabled());
    setenv("DS41_C1_GREEDY_ADAPT_K", "0", 1);
    CHECK(!ds41::routing::greedy_adapt_k_enabled());
    unsetenv("DS41_C1_GREEDY_ADAPT_K");
    {
        const float dead[5]{0.05f, 0.90f, 0.90f, 0.90f, 0.90f};
        const float drop1[5]{0.90f, 0.10f, 0.90f, 0.90f, 0.90f};
        const float mid3[5]{0.90f, 0.85f, 0.80f, 0.10f, 0.90f};
        const float high5[5]{0.95f, 0.95f, 0.95f, 0.95f, 0.95f};
        CHECK(ds41::routing::plan_greedy_adapt_k(5, dead)  == 0);
        CHECK(ds41::routing::plan_greedy_adapt_k(5, drop1) == 1);
        CHECK(ds41::routing::plan_greedy_adapt_k(5, mid3)  == 3);
        CHECK(ds41::routing::plan_greedy_adapt_k(5, high5) == 5);
    }
    test_cost_and_forks();
    test_oracle();
    test_l4();
    test_stream();
    CHECK(argc == 1 || argc == 3 || argc == 5);
    if (argc >= 3) replay(argv[1], std::strtoull(argv[2], nullptr, 10),
                          argc == 5 ? std::atoi(argv[3]) : 0,
                          argc == 5 ? std::atoi(argv[4]) : std::numeric_limits<int>::max());
}
