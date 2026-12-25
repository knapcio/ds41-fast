#include "ds41_dspark_b2_adapter.hpp"
#include "ds41_spec_tree_budget.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_ytree_markov.hpp"
#include "ds41_res16_adapter.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "36C failed line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

using namespace ds41;
using Pick = gumbel_top8::Top16PickResult;
using Controller = gumbel_top8::C1BayesRenewalTreeController;
using Row = res16::TraceRecordHeaderV2;

static int hit(const Pick& p, int token) {
    return token == p.primary_id ? 1 : token == p.fork_alt_id ? 2 : token == p.fork2_alt_id ? 3 : 0;
}

// Keep the planner causal. Stop the replay at the first *changed draft*
// inclusive, even on a hit. TRC2 cannot supply a different continuation.
struct Replay {
    p36c::PrimaryBudget budget;
    double p[5]{}, q[5]{}, t[5]{};
    int ranks[5]{}, n = 0;
    int primary[5]{}, alt[5]{};
    int triggers = 0, pruned = 0;
    bool stopped = false;
    int steps = 0, k = 0, forks = 0, accepted = 0, reached = 0;
    double brier = 0, bias = 0;
    int catches = 0, available = 0;
    int64_t priced_us = 0;

    void push(const Row& r, const Pick& pick, bool calibrated) {
        if (stopped) return;
        b2::TreeProbs v{pick.pi_primary, pick.pi_alt, pick.pi_alt2};
        if (calibrated) v = b2::tree_probs(n, r.conf_raw, v.primary, v.second, v.third);
        p[n] = v.primary;
        q[n] = v.second;
        t[n] = v.third;
        primary[n] = pick.primary_id;
        alt[n] = pick.fork_alt_id;
        ranks[n++] = hit(pick, r.target_tok);
        stopped = pick.primary_id != r.draft_tok;
    }

    // Bound the usefulness of the Markov call without inventing target
    // labels. Even a perfect continuation must beat the best no-Y tree.
    void audit_trigger(const Controller& ctrl, const StaticSpecCostTable& cost) {
        if (n < 2) return;
        const ytree_p28a::YTreeForkContConfig cfg{};
        const float row = cfg.effective_cont_row_ms(cost.fork_row_ms);
        const auto us = cost.renewal_cost_us(0, row);
        const auto base = ctrl.plan(n, p, q, t, nullptr, 2, 8, 1, cost.fork_row_ms, &us);
        const auto rate = top16_bayes::RenewalRate::from(base.expected_emit, us.step_us(base.K, base.F));
        const auto trig = ytree_p28a::check_ytree_cont_trigger(n, p, q, primary, alt, 0.f, row,
            8, cfg, nullptr, rate, us.continuation_us);
        if (!trig.should_run) return;
        ++triggers;
        const auto filtered = ytree_p28a::prune_unselectable_continuation(
            trig, ctrl, n, p, q, t, 2, 8, 1, us);
        pruned += !filtered.should_run;
    }

    void finish(const Controller& ctrl, const StaticSpecCostTable& cost, bool cap,
                int min_k = 1, int max_f = 2) {
        if (!n) return;
        const auto us = cost.renewal_cost_us(0, cost.fork_row_ms);
        const auto plan = ctrl.plan_ytree(cap ? std::min(n, budget.limit()) : n, p, q, t,
            -1, 0, nullptr, nullptr, max_f, 8, min_k, cost.fork_row_ms, cost.fork_row_ms, &us);
        CHECK(plan.K <= n && plan.F <= max_f && plan.total_m == 1 + plan.K + plan.F);
        CHECK(runtime::next_canonical_decode_bucket(plan.total_m) == plan.total_m);
        priced_us += us.step_us(plan.K, plan.F);
        available += n;
        if (cap) budget.commit(plan.K);
        ++steps;
        k += plan.K;
        forks += plan.F;
        for (int j = 0; j < n; ++j) {
            const double error = p[j] - (ranks[j] == 1);
            ++reached;
            bias += error;
            brier += error * error;
            if (ranks[j] != 1) {
                for (int f = 0; f < plan.F; ++f) {
                    if (plan.fork_depth[f] == j && plan.fork_rank[f]+1 == ranks[j]) {
                        ++accepted;
                        ++catches;
                        break;
                    }
                }
                break;
            }
            accepted += j < plan.K;
        }
        n = 0;
        stopped = false;
    }

    void print(const char* label) const {
        CHECK(steps && reached && priced_us > 0);
        std::fprintf(stderr, "%s steps=%d reached=%d bias=%.5f Brier=%.5f K=%.4f F=%.4f acc=%.4f "
            "available=%.4f sibling_hits=%d priced_ms=%.4f\n",
            label, steps, reached, bias/reached, brier/reached, double(k)/steps,
            double(forks)/steps, double(accepted)/steps, double(available)/steps,
            catches, priced_us/(1000.*steps));
    }
};

// Sequential, single-slot T=1 capture with seed_base + episode. Reconstruct
// only shard candidates present in the global Top-32, missing mass stays OTHER.
static void replay(const char* trace, const char* bin, uint64_t seed_base) {
    b2::Adapter a;
    CHECK(b2::load(bin, a));
    b2::prepare_host(a);
    std::ifstream in(trace, std::ios::binary);
    res16::TraceFileHeaderV2 h;
    CHECK(in.read(reinterpret_cast<char*>(&h), sizeof(h)));
    CHECK(!std::memcmp(h.magic, "DS41TRC2", 8) && h.version == 2 && h.topk == 32 &&
          h.hidden_size == b2::H && h.vocab_size == b2::V && h.world_size == 4);
    int ep = -1, prev = -1, depth = 0, expected = 0, slot = -1, last = -1;
    uint64_t step = 0;
    Row r{};
    const StaticSpecCostTable old{};
    const auto live = p36c::prose_cost_from_env();
    const Controller ctrl{};
    Replay frozen, frozen_live, raw_old, raw_live, cal_old, cal_live, capped;
    // Paired policies see the same reconstructed Bayes inputs. These are
    // logged step starts only. A floor cannot recover unrecorded depths,
    // and TRC2 has no alternate-path logits for Markov continuation labels.
    Replay no_fork, one_fork, floor4, floor5;
    auto finish = [&]() {
        frozen_live.audit_trigger(ctrl, live);
        no_fork.finish(ctrl, live, false, 1, 0);
        one_fork.finish(ctrl, live, false, 1, 1);
        floor4.finish(ctrl, live, false, 4);
        floor5.finish(ctrl, live, false, 5);
        frozen.finish(ctrl, old, false);
        frozen_live.finish(ctrl, live, false);
        raw_old.finish(ctrl, old, false);
        raw_live.finish(ctrl, live, false);
        cal_old.finish(ctrl, old, false);
        cal_live.finish(ctrl, live, false);
        capped.finish(ctrl, live, true);
    };
    bool reached = false;
    while (in.peek() != EOF) {
        uint16_t bits[b2::H];
        CHECK(in.read(reinterpret_cast<char*>(&r), sizeof(r)));
        CHECK(in.read(reinterpret_cast<char*>(bits), sizeof(bits)));
        CHECK(r.temperature == 1 && r.slot_id >= 0 && r.k_actual > 0 && r.k_actual <= 8);
        CHECK(r.depth_j >= 0 && r.depth_j < r.k_actual && std::isfinite(r.draft_lse));
        if (!r.depth_j) {
            CHECK(depth >= std::min(expected, 5));
            finish();
            expected = r.k_actual;
            step = r.step_id;
            slot = r.slot_id;
            if (prev < 0 || int(r.seq_pos) <= prev) {
                ++ep;
                capped.budget = {};
            }
            reached = true;
            prev = int(r.seq_pos);
            depth = 0;
        }
        CHECK(r.depth_j == depth && int(r.seq_pos) == prev + depth);
        CHECK(r.k_actual == expected && r.step_id == step && r.slot_id == slot);
        CHECK(depth == 0 || last == r.prev_tok);
        last = r.draft_tok;
        if (++depth > 5) continue;
        CHECK(r.target_tok >= 0 && r.target_tok < b2::V && std::isfinite(r.target_y_logit));
        const uint64_t seed = seed_base + ep;
        auto noise = [&](int id) { return gumbel_top8::philox_ds41_gumbel_f64(seed, r.seq_pos, id); };
        const double winner = r.target_y_logit + noise(r.target_tok);
        gumbel_top8::RankTop12LseCand ranks[4];
        int counts[4]{};
        double sum = 0;
        for (int i = 0; i < 32; ++i) {
            CHECK(r.target_top_logits[i] + noise(r.target_top_ids[i]) <= winner);
            const int id = r.draft_top_ids[i];
            CHECK(id >= 0 && id < b2::V);
            const int shard = id / (b2::V/4);
            const int quota[] = {12,2,1,1};
            if (counts[shard] >= quota[shard]) continue;
            const int j = counts[shard]++;
            ranks[shard].id[j] = id;
            ranks[shard].v[j] = r.draft_top_logits[i];
            sum += std::exp(double(r.draft_top_logits[i]) - r.draft_lse);
        }
        ranks[0].res_lse = r.draft_lse + std::log(std::max(1e-7, 1.-sum));
        float x[b2::H], ctx[b2::C];
        for (int i = 0; i < b2::H; ++i) x[i] = (h.flags & res16::kTraceFlagHiddenFp16)
            ? res16::f16_bits_to_f32(bits[i]) : b2::unpack(bits[i]);
        b2::project_host(a, x, ctx);
        const auto raw = b2::pick(a, ctx, ranks, 4, seed, r.seq_pos, r.depth_j);
        SampleParams sp{seed, 1.f, 1.f, 0};
        const auto bayes = gumbel_top8::pick_top16_lse(ranks, 4, seed, r.seq_pos, sp, {},
            bverify::SpecVerifyMode::Gumbel, r.conf_raw, r.depth_j);
        frozen.push(r, bayes, false);
        frozen_live.push(r, bayes, false);
        no_fork.push(r, bayes, false);
        one_fork.push(r, bayes, false);
        floor4.push(r, bayes, false);
        floor5.push(r, bayes, false);
        raw_old.push(r, raw, false);
        raw_live.push(r, raw, false);
        cal_old.push(r, raw, true);
        cal_live.push(r, raw, true);
        capped.push(r, raw, true);
        if (reached) {
            std::printf("%d %d %.9g %.9g %.9g %.9g %d\n", ep, r.depth_j, r.conf_raw,
                raw.pi_primary, raw.pi_alt, raw.pi_alt2, hit(raw, r.target_tok));
            reached = raw.primary_id == r.target_tok && raw.primary_id == r.draft_tok;
        }
    }
    CHECK(depth >= std::min(expected, 5));
    finish();
    frozen.print("Bayes old");
    frozen_live.print("Bayes live");
    std::fprintf(stderr, "Bayes Y triggers=%d no_selection_even_if_perfect=%d\n",
        frozen_live.triggers, frozen_live.pruned);
    no_fork.print("Bayes F=0");
    one_fork.print("Bayes F<=1");
    floor4.print("Bayes min(4,available)");
    floor5.print("Bayes min(5,available)");
    raw_old.print("raw old");
    raw_live.print("raw live");
    cal_old.print("cal old");
    cal_live.print("cal live");
    capped.print("cal live budget");
}

static void policy_tests() {
    unsetenv("DS41_C1_TREE_FLOOR_MS");
    unsetenv("DS41_C1_TREE_ROW_MS");
    unsetenv("DS41_C1_TREE_FORK_MS");
    unsetenv("DS41_B2_TREE_CAL");
    unsetenv("DS41_B2_TREE_BUDGET");
    unsetenv("DS41_C1_TREE_PROSE_COST");
    unsetenv("DS41_JOINT_PREFIX_SURVIVAL");
    const auto policy = p36c::TreePolicy::from_env();
    CHECK(policy.calibrate && policy.prose && policy.use_budget(true, 1));
    CHECK(!policy.use_budget(false, 1) && !policy.use_budget(true, 4));
    const auto us = policy.cost.renewal_cost_us(0, 1.2);
    CHECK(us.step_us(3, 0) == 31540 && us.step_us(4, 0) == 33550);
    CHECK(us.step_us(5, 2, 1) == 38440);
    CHECK(std::abs(23500 + 4.64*us.primary_us + 1.46*us.fork_us - 34050) < 5);
    for (const char* key : {"DS41_B2_TREE_CAL", "DS41_B2_TREE_BUDGET", "DS41_C1_TREE_PROSE_COST"}) {
        setenv(key, "0", 1);
        CHECK(p36c::TreePolicy::from_env().digest(0, 1.) != policy.digest(0, 1.));
        unsetenv(key);
    }
    setenv("DS41_C1_TREE_ROW_MS", "1.875", 1);
    const auto changed = p36c::TreePolicy::from_env();
    CHECK(changed.cost.renewal_cost_us(0, 1.).primary_us == 1875);
    CHECK(changed.digest(0, 1.) != policy.digest(0, 1.));
    unsetenv("DS41_C1_TREE_ROW_MS");

    // Two and three ranks scale these prices like the static table: one row, each further row, a fork, a long context.
    {
        CHECK(p36c::TreePolicy::from_env(tp3_cost::Scale{}).digest(0, 1.) == policy.digest(0, 1.));
        const tp3_cost::Scale two = tp3_cost::tp2_scale_for_p_cold(0.02);
        const auto cost = p36c::TreePolicy::from_env(two).cost;
        CHECK(std::abs(cost.step_ms(1, 0, 0) - 25.51 * two.first_row) < 2e-3);
        CHECK(std::abs(cost.step_ms(6, 0, 0) - cost.step_ms(1, 0, 0) - 5 * 2.01 * two.more_rows) < 4e-3);
        CHECK(std::abs(cost.fork_row_ms - 0.84 * two.expert) < 1e-9);
        const auto table = StaticSpecCostTable::from_env(two);
        CHECK(std::equal(std::begin(cost.long_floor_us), std::end(cost.long_floor_us), std::begin(table.long_floor_us)));
        setenv("DS41_C1_TREE_FORK_MS", "2.5", 1); // a measured price wins over a scaled one
        CHECK(p36c::TreePolicy::from_env(two).cost.fork_row_ms == 2.5);
        unsetenv("DS41_C1_TREE_FORK_MS");
    }

    p36c::PrimaryBudget full, mixed;
    int total = 0, sum = 0, count = 0;
    for (int i = 1; i <= 10000; ++i) {
        const int cap = full.limit();
        total += cap;
        full.commit(cap);
        CHECK(total == i*37/10);
        const int k = std::min(i%9, mixed.limit());
        mixed.commit(k);
        sum += k;
        count += k > 0;
        CHECK(10*sum <= 37*count && mixed.credit == 37*count - 10*sum);
    }
    CHECK(mixed.limit() >= 3 && mixed.limit() <= 7);

    // With no forks, an extra primary is profitable iff its survival
    // exceeds E * dt / T. These numbers distinguish the two denominators.
    const double margin[] = {.9, .8, .7, .34};
    const auto old = StaticSpecCostTable{}.renewal_cost_us(0, 1.2);
    Controller ctrl;
    CHECK(ctrl.plan(4, margin, nullptr, nullptr, nullptr, 0, 8, 1, 0.f, &old).K == 4);
    CHECK(ctrl.plan(4, margin, nullptr, nullptr, nullptr, 0, 8, 1, 0.f, &us).K == 3);

    const double p[5] = {.81,.79,.79,.79,.79};
    const double q[5] = {.10,.10,.10,.10,.10};
    const double r[5] = {.04,.04,.04,.04,.04};
    double x[5], y[5], z[5];
    for (int i = 0; i < 5; ++i) {
        const auto v = b2::tree_probs(i, .6f-.1f*i, p[i], q[i], r[i]);
        x[i] = v.primary;
        y[i] = v.second;
        z[i] = v.third;
    }
    const auto before = ctrl.plan(5, p, q, r, nullptr, 2, 8, 1, .84f, &us);
    const auto after = ctrl.plan(5, x, y, z, nullptr, 2, 8, 1, .84f, &us);
    CHECK(before.K == 5 && after.K < before.K && after.F == 2);
    for (int i = 0; i < 100; ++i) {
        ctrl.observe_step(1+i%6, i%2 ? 80. : 3., 1+i%7, i%3);
        const auto plan = ctrl.plan_ytree(5, x, y, z, -1, 0, nullptr, nullptr, 2, 8, 1, .84f, .84f, &us);
        CHECK(plan.K == after.K && plan.F == after.F && plan.expected_emit == after.expected_emit);
        for (int f = 0; f < plan.F; ++f)
            CHECK(plan.fork_depth[f] == after.fork_depth[f] && plan.fork_rank[f] == after.fork_rank[f]);
    }
    std::printf("36C stressed budget K=%.2f, fixed-price K=%d -> %d F=%d\n",
                total/10000., before.K, after.K, after.F);
}

// Compare the preflight with the actual Y planner over varying row
// pressure, including cases where a continuation displaces another fork.
static void test_markov_preflight() {
    const auto prices = p36c::prose_cost_from_env().renewal_cost_us(0, .84);
    int skipped = 0, used = 0;
    for (bool joint : {false, true}) {
        Controller ctrl;
        ctrl.joint.enabled = joint;
        for (int rows = 4; rows <= 8; ++rows)
        for (int forks : {1, 2})
        for (int d = 0; d < 4; ++d)
        for (double mass : {.02, .10, .25, .48}) {
            const double p[5] = {.50, .50, .50, .50, .50};
            const double q[5] = {mass, mass, mass, mass, mass};
            const double r[5] = {.01, .01, .01, .01, .01};
            const ytree_p28a::YTreeContTrigger trig{true, d, 42, std::min(2, 4-d), .1f};
            const auto filtered = ytree_p28a::prune_unselectable_continuation(
                trig, ctrl, 5, p, q, r, forks, rows, 1, prices);
            skipped += !filtered.should_run;
            if (filtered.should_run) {
                CHECK(filtered.fork_depth == d && filtered.alt_tok == 42 && filtered.num_cont == trig.num_cont);
            }
            for (double a : {0., .25, .75, 1.})
            for (double b : {0., .25, .75, 1.}) {
                const double cont[] = {a, b};
                const auto plan = ctrl.plan_ytree(5, p, q, r, d, trig.num_cont, cont, nullptr,
                    forks, rows, 1, .84f, .84f, &prices);
                CHECK(plan.total_m <= rows);
                if (plan.fork_len[0] > 1) {
                    ++used;
                    CHECK(filtered.should_run);
                }
            }
        }
    }
    CHECK(skipped && used);
}

// Prefix-dependent toy target. At each position the target-only path and
// every speculative row use the exact same FP64 Philox sampler.
static int target(int prev, int pos, uint64_t seed) {
    float z[16];
    for (int i = 0; i < 16; ++i) z[i] = ((prev*13 + pos*5 + i*7)%17)*.25f;
    return sample_token_exact(z, 16, pos, {seed, 1.f, 1.f, 0});
}

static void exact_streams() {
    b2::Adapter adapter;
    adapter.weights.resize(b2::Count);
    adapter.weights[b2::Bias] = 0x3f80;
    adapter.weights[b2::Output] = 0x3f80;
    adapter.weights[b2::Hidden + b2::C + 2] = 0xbf80;
    float ctx[b2::C]{};
    const Controller ctrl{};
    const auto us = p36c::prose_cost_from_env().renewal_cost_us(0, .84);
    std::array<int, 256> reference[8]{};
    int catches = 0, rejects = 0, continuations = 0;
    for (int i = 0; i < 8; ++i)
        for (int pos = 0; pos < 256; ++pos)
            reference[i][pos] = target(pos ? reference[i][pos-1] : 0, pos, 3600+i);
    for (int mode = 0; mode < 3; ++mode) {
        const bool solo = mode != 0;
        p36c::PrimaryBudget budgets[8];
        int positions[8]{};
        for (int round = 0; round < 256; ++round) {
            for (int i = 0; i < 8; ++i) {
                int& pos = positions[i];
                if (pos == 256) continue;
                const int prev = pos ? reference[i][pos-1] : 0;
                const uint64_t seed = 3600+i;
                int primary[5], alt[5][2];
                double p[5], q[5], r[5];
                for (int d = 0; d < 5; ++d) {
                    gumbel_top8::RankTop12LseCand ranks[4];
                    for (int j = 0; j < 16; ++j) {
                        auto& packet = ranks[j < 12 ? 0 : j < 14 ? 1 : j-12];
                        const int l = j < 12 ? j : j < 14 ? j-12 : 0;
                        packet.id[l] = j;
                        packet.v[l] = ((prev*11 + pos*5 + d + j*7)%17)*.25f;
                    }
                    const auto pick = b2::pick(adapter, ctx, ranks, 4, seed, pos+d, d);
                    CHECK(!pick.used_bayes && pick.is_gumbel_posterior);
                    primary[d] = pick.primary_id;
                    alt[d][0] = pick.fork_alt_id;
                    alt[d][1] = pick.fork2_alt_id;
                    const auto v = b2::tree_probs(d, .65f, pick.pi_primary, pick.pi_alt, pick.pi_alt2);
                    p[d] = v.primary;
                    q[d] = v.second;
                    r[d] = v.third;
                }
                // Compare C1 calibrated trees with a different, fork-free batch policy.
                const int k = solo ? std::min(5, budgets[i].limit()) : 5;
                // Stress an optimistic Y-tree, including wrong continuations.
                // Neither the planner nor continuation drafts see target labels.
                const double pc[] = {.95, .9};
                const int cont[] = {primary[1], primary[2]};
                const auto plan = ctrl.plan_ytree(k, p, q, r, mode == 2 ? 0 : -1,
                    mode == 2 ? 2 : 0, pc, nullptr, solo ? 2 : 0, 8, solo ? 1 : 5, .84f, .84f, &us);
                CHECK(plan.total_m <= 8 && plan.K <= k);
                CHECK(runtime::next_canonical_decode_bucket(plan.total_m) == plan.total_m);
                int sampled[8], siblings[2]{}, rows[2]{};
                for (int j = 0; j <= plan.K; ++j)
                    sampled[j] = target(j ? primary[j-1] : prev, pos+j, seed);
                int row = 1 + plan.K;
                for (int f = 0; f < plan.F; ++f) {
                    const int d = plan.fork_depth[f];
                    siblings[f] = alt[d][plan.fork_rank[f]-1];
                    rows[f] = row;
                    for (int j = 0; j < plan.fork_len[f]; ++j) {
                        CHECK(row < plan.total_m);
                        sampled[row++] = target(j ? cont[j-1] : siblings[f], pos+d+1+j, seed);
                    }
                }
                CHECK(row == plan.total_m);
                const auto out = ytree_p28a::verify_ytree_step_from_sampled(sampled, plan.total_m, pos,
                    plan.K, primary, plan.F, plan.fork_depth, siblings, plan.fork_len, rows, cont, 256-pos, -1);
                if (solo) budgets[i].commit(plan.K);
                CHECK(out.emitted_count > 0);
                CHECK(out.final_kv_len == pos + out.emitted_count);
                CHECK(out.final_tap_row >= 0 && out.final_tap_row < row);
                continuations += out.win_fork_kv_len > 1;
                catches += out.took_sibling;
                rejects += out.accepted_primary < plan.K && !out.took_sibling;
                for (int j = 0; j < out.emitted_count; ++j) {
                    CHECK(out.emitted_tokens[j] == reference[i][pos]);
                    ++pos;
                }
            }
        }
        for (int pos : positions) CHECK(pos == 256);
    }
    CHECK(catches && rejects && continuations);
    std::printf("36C host 8/8 x 256 target tokens exact, sibling catches=%d other rejects=%d "
                "multirow catches=%d\n", catches, rejects, continuations);
}

int main(int argc, char** argv) {
    if (argc == 3 || argc == 4) {
        replay(argv[1], argv[2], argc == 4 ? std::stoull(argv[3]) : 20261216);
        return 0;
    }
    CHECK(argc == 1);
    policy_tests();
    test_markov_preflight();
    exact_streams();
}
