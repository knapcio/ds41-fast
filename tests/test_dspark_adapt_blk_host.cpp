// Adaptive draft depth (DS41_DSPARK_C8_ADAPT_BLK, DS41_DSPARK_C2_ADAPT_K7): flags, controller, buffer
// bounds at C=1..64, losslessness, and a closed-loop replay of recorded acceptance.

#include "ds41_conc_unify.hpp"
#include "ds41_decode_graph.hpp"
#include "ds41_dspark_adapt_blk.hpp"
#include "ds41_predraft_compact.hpp"
#include "ds41_profiled_budget.hpp"
#include "ds41_prompt_lookup.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace ds41::adapt_blk;
namespace cu = ds41::conc_unify;
namespace pb = ds41::profiled_budget;
namespace p27 = ds41::predraft_p27d;
using RowBudget = ds41::GlobalScoredPrefixBudget;

#define REQUIRE(c)                                                             \
    do {                                                                       \
        if (!(c)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

bool near(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) <= eps; }

// Deterministic uniform in (0, 1) from up to four indices; the same on every platform.
double uniform(uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
    uint64_t x = 0x9E3779B97F4A7C15ULL;
    for (const uint64_t v : {a, b, c, d}) {
        x ^= v + 0x9E3779B97F4A7C15ULL + (x << 6) + (x >> 2);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x ^= x >> 31;
    }
    return (static_cast<double>(x >> 11) + 0.5) / 9007199254740992.0;
}

void test_flags() {
    const char* names[] = {"DS41_DSPARK_C8_ADAPT_BLK", "DS41_DSPARK_C2_ADAPT_K7"};
    unsetenv("DS41_CONC_UNIFY");
    for (const char* n : names) unsetenv(n);
    const auto both = cu::EffectiveConfig::from_env(); // default since v0.13.0
    REQUIRE(both.dspark_c8_adapt_blk && both.dspark_c2_adapt_k7);
    for (const char* on : {"", "1"}) {
        for (const char* n : names) setenv(n, on, 1);
        REQUIRE(cu::startup_tag(cu::EffectiveConfig::from_env()) == cu::startup_tag(both));
    }
    for (const char* n : names) setenv(n, "0", 1);
    const auto base = cu::EffectiveConfig::from_env();
    REQUIRE(!base.dspark_c8_adapt_blk && !base.dspark_c2_adapt_k7);
    for (const char* n : names) {
        for (const char* off : {"0", "2", "on", "10", " 1"}) {
            setenv(n, off, 1);
            const auto c = cu::EffectiveConfig::from_env();
            REQUIRE(!c.dspark_c8_adapt_blk && !c.dspark_c2_adapt_k7);
            REQUIRE(cu::startup_tag(c) == cu::startup_tag(base));
        }
        setenv(n, "0", 1);
    }
    setenv(names[0], "1", 1);
    const auto wide = cu::EffectiveConfig::from_env();
    setenv(names[0], "0", 1);
    setenv(names[1], "1", 1);
    const auto narrow = cu::EffectiveConfig::from_env();
    // DS41_CONC_UNIFY=0 turns the defaults off; an explicit "1" still wins.
    setenv("DS41_CONC_UNIFY", "0", 1);
    REQUIRE(cu::EffectiveConfig::from_env().dspark_c2_adapt_k7);
    for (const char* n : names) unsetenv(n);
    const auto legacy = cu::EffectiveConfig::from_env();
    REQUIRE(!legacy.dspark_c8_adapt_blk && !legacy.dspark_c2_adapt_k7 && cu::startup_tag(legacy) == 0ULL);
    unsetenv("DS41_CONC_UNIFY");
    REQUIRE(wide.dspark_c8_adapt_blk && !wide.dspark_c2_adapt_k7);
    REQUIRE(!narrow.dspark_c8_adapt_blk && narrow.dspark_c2_adapt_k7);
    const uint64_t tags[] = {cu::startup_tag(base), cu::startup_tag(wide), cu::startup_tag(narrow), cu::startup_tag(both)};
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) REQUIRE(tags[i] != tags[j]);
    }
    std::printf("[PASS] flags on by default, off for 0 and under DS41_CONC_UNIFY=0, each part of the startup agreement\n");
}

void test_expected_run() {
    const float s[8] = {0.9f, 0.8f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f};
    // A rejection ends the run: the count is exact, whatever was predicted.
    for (int k = 1; k <= 8; ++k) {
        for (int n = 1; n <= k; ++n) {
            for (int a = 0; a < n; ++a) REQUIRE(near(expected_run(s, k, n, a), static_cast<float>(std::min(a, 5))));
        }
    }
    REQUIRE(near(expected_run(s, 5, 5, 5), 5.0f));
    REQUIRE(near(expected_run(s, 7, 7, 7), 5.0f));
    // Cut off by the row budget: the unverified depths count with their probability given the prefix.
    REQUIRE(near(expected_run(s, 5, 2, 2), 2.0f + (0.6f + 0.5f + 0.4f) / 0.8f));
    REQUIRE(near(expected_run(s, 5, 0, 0), 0.9f + 0.8f + 0.6f + 0.5f + 0.4f));
    // Cut off by the block: depths 4 and 5 continue at the mean per-token rate.
    const float r = std::pow(0.6f, 1.0f / 3.0f);
    REQUIRE(near(expected_run(s, 3, 3, 3), 3.0f + r + r * r));
    // Bad inputs stay finite and inside [0, 5].
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const float bad[8] = {nan, inf, -1.0f, 2.0f, 0.0f, nan, -inf, 1.0f};
    for (int k = -1; k <= 9; ++k) {
        for (int n = -1; n <= 9; ++n) {
            for (int a = -1; a <= 9; ++a) {
                for (const float* p : {s, bad}) {
                    const float v = expected_run(p, k, n, a);
                    REQUIRE(std::isfinite(v) && v >= 0.0f && v <= 5.0001f);
                }
            }
        }
    }
    REQUIRE(expected_run(nullptr, 5, 5, 5) == 0.0f);
    RunScore idle;
    idle.observe(nullptr, 5, 5, 5);
    idle.observe(s, 0, 0, 0);
    REQUIRE(idle.value == kStartScore);
    std::printf("[PASS] expected run: exact on rejection, imputed when cut off, finite on bad input\n");
}

// A batch at block 3 must be able to climb to 7, and come back down when acceptance drops.
void test_leaves_short_block_and_returns() {
    const float good[8] = {0.97f, 0.94f, 0.91f, 0.88f, 0.86f, 0.83f, 0.81f, 0.78f};
    const float poor[8] = {0.50f, 0.25f, 0.12f, 0.06f, 0.03f, 0.01f, 0.01f, 0.01f};
    RunScore s;
    int blk = 3, to5 = 0, to7 = 0, back = 0;
    REQUIRE(wide_block(s.value, 3, 7, 8, 192, 2048) == 3); // a new batch starts at the configured block
    for (int t = 1; t <= 40 && !to7; ++t) {
        s.observe(good, blk, blk, blk);
        blk = wide_block(s.value, 3, 7, 8, 192, 2048);
        if (blk >= 5 && !to5) to5 = t;
        if (blk == 7) to7 = t;
    }
    REQUIRE(to5 >= 1 && to5 <= 3 && to7 > to5 && to7 <= 8);
    for (int t = 1; t <= 40 && !back; ++t) {
        s.observe(poor, blk, 1, 0);
        blk = wide_block(s.value, 3, 7, 8, 192, 2048);
        if (blk == 3) back = t;
    }
    REQUIRE(back >= 1 && back <= 6);
    std::printf("[PASS] block 3 -> 5 after %d full steps, -> 7 after %d, back to 3 after %d rejected\n", to5, to7, back);
}

// Walks one step the way the engine does: depth plan, compaction plan, then neural or copy drafts per
// request, for every batch size and row limit. Checks every fixed size a deeper draft could exceed.
void test_bounds_every_batch() {
    constexpr int kSpecK = 8;         // runtime::kMaxSpecK: per-slot arrays, KV snapshots, draft command
    constexpr int kForeignRows = 640; // rows a draft may use while a prefill slice is suspended
    static_assert(kLongBlk <= kSpecK && kMaxCopy <= kSpecK && kMaxCopy <= ds41::pld::PldResult::kMaxDraft);
    std::array<bool, 17 * 9> shapes{};
    long steps = 0;
    int max_body = 0, max_rows = 0;
    for (int B = 1; B <= ds41::kMaxActiveRequests; ++B) {
        for (const int max_m : {96, 128, 160, 192}) {
            for (const int chunk : {64, 256, 2048}) {
                for (const int c16 : {0, 2, 3}) {
                    for (int trial = 0; trial < 12; ++trial) {
                        const auto u = [&](int i, int salt) {
                            return uniform(static_cast<uint64_t>(B * 1000 + max_m), static_cast<uint64_t>(chunk * 10 + c16),
                                           static_cast<uint64_t>(trial * 100 + salt), static_cast<uint64_t>(i));
                        };
                        int verify_limit = std::min(max_m, chunk);
                        if (verify_limit < B) continue; // the engine rejects this configuration
                        std::vector<int> caps(static_cast<size_t>(B), 5);
                        const int b18 = B >= 2 ? RowBudget::max_proposals_per_slot(B, RowBudget::kPolicyScored) : 5;
                        for (int& c : caps) c = std::min(c, b18);
                        const std::vector<int> before = caps;
                        const float level = static_cast<float>(trial) * 0.5f;
                        const StepLimits lim{B, std::min(5, b18), 7, c16, verify_limit, chunk};
                        const int short_blk = plan_depths(
                            lim, [&](int i) { return level * static_cast<float>(0.5 + u(i, 1)); }, caps.data());
                        if (B == 1 || B > kWideMaxBatch) REQUIRE(caps == before && short_blk == c16);
                        if (B > 16) {
                            const int budget = cu::resolve_conc_b18_row_cap(
                                B, true, RowBudget::row_budget(B, RowBudget::kPolicyScored));
                            for (int i = 0; i < B; ++i) {
                                caps[static_cast<size_t>(i)] = RowBudget::predraft_slot_cap(
                                    B, i, caps[static_cast<size_t>(i)], std::min(verify_limit, budget), 7u);
                            }
                        }
                        std::vector<p27::PreDraftSlotInput> in(static_cast<size_t>(B));
                        for (int i = 0; i < B; ++i) {
                            const int left = u(i, 2) < 0.2 ? 1 + static_cast<int>(u(i, 3) * 6) : 400;
                            in[static_cast<size_t>(i)] = {100, 4096, left, 512, caps[static_cast<size_t>(i)]};
                        }
                        p27::PreDraftCompactionPlan plan;
                        p27::compute_predraft_compaction_plan(in.data(), B, 7, true, false, false, short_blk,
                                                              p27::StragglerLeadParams{}, plan);
                        int reserved = 0, used = 0, max_k = 0, neural = 0;
                        for (const int32_t k : plan.effective_k_cap) reserved += k + 1;
                        const bool raised = B >= kWideMinBatch && B <= kWideMaxBatch && short_blk != c16;
                        for (int i = 0; i < B; ++i) {
                            const int cap = plan.effective_k_cap[static_cast<size_t>(i)];
                            const int room = verify_limit - used - (B - i);
                            REQUIRE(room >= 0);
                            reserved -= cap + 1;
                            const int k_slot = std::min(cap, room);
                            if (raised) REQUIRE(k_slot == cap); // a deeper block starves nobody
                            const int left = in[static_cast<size_t>(i)].remaining_tokens;
                            int k = k_slot;
                            if (B >= kWideMinBatch && u(i, 4) < 0.4) {
                                k = std::min(left - 1, copy_cap(k_slot, verify_limit, used, reserved));
                                REQUIRE(k >= k_slot && k <= kMaxCopy);
                            } else if (k > 0) {
                                ++neural;
                                max_k = std::max(max_k, k);
                            }
                            REQUIRE(k >= 0 && k <= kSpecK && k <= std::max(0, left - 1));
                            used += k + 1;
                        }
                        REQUIRE(reserved == 0 && used <= verify_limit && used <= ds41::kMaxVerifyRows);
                        max_rows = std::max(max_rows, used);
                        ++steps;
                        if (max_k == 0) continue;
                        const int runtime_short = p27::resolve_c16_short_blk(neural, c16, false);
                        const int blk = p27::resolve_dspark_body_blk(neural, max_k, false, runtime_short, chunk);
                        REQUIRE(blk >= max_k && blk <= kSpecK);
                        const int body = neural * blk;
                        REQUIRE(body <= ds41::kDsparkRouterRows && neural * kSpecK <= kForeignRows);
                        if (raised || (B < kWideMinBatch && B > 1)) REQUIRE(body <= kMaxBodyRows && body <= chunk);
                        if (raised) REQUIRE(max_k <= kMidBlk ? blk <= kMidBlk : blk == max_k);
                        max_body = std::max(max_body, body);
                        if (neural <= 16) shapes[static_cast<size_t>(neural * 9 + max_k)] = true;
                        // Each request keeps its own attention extent inside the deeper rectangle.
                        for (int k = 1; k <= max_k; ++k) {
                            const auto w = p27::unpack_dspark_window(p27::pack_dspark_window(127, blk, k), blk);
                            REQUIRE(w.count == 127 && w.extent == std::min(blk, std::max(kMidBlk, k)));
                        }
                    }
                }
            }
        }
    }
    const long n_shapes = std::count(shapes.begin(), shapes.end(), true);
    using Cache = ds41::runtime::DsparkFullGraphCacheT<int, std::hash<int>, int, void (*)(int)>;
    REQUIRE(n_shapes <= static_cast<long>(Cache::kCompactCapacity));
    std::printf("[PASS] bounds: %ld steps, C=1..64, verify rows <= %d, body rows <= %d, %ld draft shapes\n",
                steps, max_rows, max_body, n_shapes);
}

void test_limits_are_respected() {
    const auto depths = [](StepLimits l, float score) {
        std::vector<int> caps(static_cast<size_t>(l.batch), std::min(5, l.depth_cap));
        const int s = plan_depths(l, [&](int) { return score; }, caps.data());
        return std::pair<int, int>(caps[0], s);
    };
    using P = std::pair<int, int>;
    REQUIRE((depths({8, 5, 7, 3, 192, 2048}, 1.0f) == P{5, 3})); // low score: the compaction plan clips to 3
    REQUIRE((depths({8, 5, 7, 3, 192, 2048}, 2.5f) == P{5, 0}));
    REQUIRE((depths({8, 5, 7, 3, 192, 2048}, 4.0f) == P{7, 0}));
    REQUIRE((depths({8, 5, 5, 3, 192, 2048}, 4.0f) == P{5, 0})); // DS41_DRAFT_MAX=5
    REQUIRE((depths({8, 3, 7, 3, 192, 2048}, 4.0f) == P{3, 3})); // DS41_SPEC_K or B18 cap of 3
    REQUIRE((depths({16, 5, 7, 3, 96, 2048}, 4.0f) == P{5, 0})); // 16*8 > 96 rows
    REQUIRE((depths({16, 5, 7, 3, 64, 2048}, 4.0f) == P{5, 3})); // 16*6 > 64 rows
    REQUIRE((depths({8, 5, 7, 0, 192, 2048}, 1.0f) == P{5, 0})); // DS41_DSPARK_C16_BLK=0: 5 is the floor
    REQUIRE((depths({17, 5, 7, 3, 192, 2048}, 5.0f) == P{5, 3}));
    REQUIRE((depths({7, 5, 7, 3, 192, 2048}, 3.0f) == P{5, 3}));
    REQUIRE((depths({7, 5, 7, 3, 192, 2048}, 3.1f) == P{7, 3}));
    REQUIRE((depths({4, 5, 5, 3, 192, 2048}, 4.0f) == P{5, 3})); // DS41_DRAFT_MAX=5
    REQUIRE((depths({4, 3, 7, 3, 192, 2048}, 4.0f) == P{3, 3})); // DS41_SPEC_K or B18 cap of 3
    REQUIRE((depths({7, 5, 7, 3, 55, 2048}, 4.0f) == P{5, 3}));  // 7*8 > 55 rows
    REQUIRE((depths({7, 5, 7, 3, 192, 48}, 4.0f) == P{5, 3}));   // 7*7 > 48 draft rows
    // C=2..7 is per request: one streak does not deepen the others.
    std::vector<int> caps(4, 5);
    const float score[4] = {4.0f, 1.0f, 3.5f, 2.9f};
    plan_depths({4, 5, 7, 3, 192, 2048}, [&](int i) { return score[i]; }, caps.data());
    REQUIRE((caps == std::vector<int>{7, 5, 7, 5}));
    std::printf("[PASS] explicit depth and row limits stay in force\n");
}

void test_copy_pricing() {
    REQUIRE(copy_cap(0, 192, 0, 0) == 0);
    REQUIRE(copy_cap(3, 192, 20, 40) == 8);
    REQUIRE(copy_cap(3, 64, 30, 28) == 5);
    REQUIRE(copy_cap(3, 64, 32, 28) == 3); // no spare rows: the neural cap, as before
    REQUIRE(near(copy_survival(1, 4, 1.0, 0), kCopyPriorShort) && near(copy_survival(1, 8, 1.0, 0), kCopyPriorLong));
    ds41::AdaptiveWideCopyPolicy good, bad;
    for (int i = 0; i < 8; ++i) {
        good.observe_wide(8, 8);
        bad.observe_wide(8, 1);
    }
    const auto run = [](const ds41::AdaptiveWideCopyPolicy& p, int match) {
        float e = 0.0f, prev = 1.0f;
        for (int d = 1; d <= kMaxCopy; ++d) {
            const float s = std::min(prev, copy_survival(d, match, p.km_survival(d), p.history_size()));
            REQUIRE(s >= 0.0f && s <= prev);
            e += s;
            prev = s;
        }
        return e;
    };
    const float fresh = run(ds41::AdaptiveWideCopyPolicy{}, 6);
    REQUIRE(run(good, 6) > 6.0f && run(bad, 6) < 1.5f && fresh > 1.4f && fresh < 1.8f);
    // The planner spends rows on copies that hold and not on copies that fail.
    const auto rows = [](const ds41::AdaptiveWideCopyPolicy& p) {
        std::vector<std::vector<float>> s(8, {0.7f, 0.45f, 0.25f});
        s[0].clear();
        float prev = 1.0f;
        for (int d = 1; d <= kMaxCopy; ++d) {
            prev = std::min(prev, copy_survival(d, 6, p.km_survival(d), p.history_size()));
            s[0].push_back(prev);
        }
        return pb::plan(s, kMaxCopy, 192, 1000.0f, 1u, pb::CostTable{}).drafts[0];
    };
    REQUIRE(rows(good) == kMaxCopy && rows(bad) <= 1);
    std::printf("[PASS] copies: up to 8 tokens when they hold (%d rows), %d when they fail\n", rows(good), rows(bad));
}

// ---- closed loop ------------------------------------------------------------------------------------

// Fixed3 and Fixed5 are v0.12.0 at C=8..16 and C=2..7. At C=2 it drafts 6 after a fully accepted step.
enum class Policy { Fixed3, Fixed5, Wide, Narrow };

float draft_ms_scale(int blk) { return static_cast<float>(blk) / 5.0f; }

struct Batch {
    std::vector<RunScore> score;
    std::vector<int> caps;
    std::vector<int> accepted;
    explicit Batch(int n)
        : score(static_cast<size_t>(n)), caps(static_cast<size_t>(n)), accepted(static_cast<size_t>(n)) {}

    void observe(int i, const std::vector<float>& surv, int verified, int acc) {
        score[static_cast<size_t>(i)].observe(surv.data(), static_cast<int>(surv.size()), verified, acc);
        accepted[static_cast<size_t>(i)] = acc;
    }

    int choose(Policy p) {
        const int n = static_cast<int>(score.size());
        for (int i = 0; i < n; ++i) {
            caps[static_cast<size_t>(i)] = n == 2 && accepted[static_cast<size_t>(i)] >= 5 ? 6 : 5;
        }
        int short_blk = p == Policy::Fixed3 ? 3 : 0;
        if (p == Policy::Wide || p == Policy::Narrow) {
            short_blk = plan_depths({n, 5, 7, n >= kWideMinBatch ? 3 : 0, 192, 2048},
                                    [&](int i) { return score[static_cast<size_t>(i)].value; }, caps.data());
        }
        if (short_blk > 0) {
            for (int& c : caps) c = std::min(c, short_blk);
        }
        return *std::max_element(caps.begin(), caps.end());
    }
};

pb::Plan plan_rows(const std::vector<std::vector<float>>& surv, int blk, uint64_t epoch) {
    pb::CostTable cost;
    cost.overhead_per_draft_ms *= draft_cost_scale(blk, true);
    return pb::plan(surv, blk, 192, 2000.0f, epoch, cost);
}

// Shared-Gumbel verify on a small synthetic target: each token is argmax(logit + gumbel(seed, position)),
// a function of the committed prefix only. The output must not depend on the depth policy.
void test_lossless() {
    constexpr int kVocab = 24, kTokens = 160;
    const auto target = [](uint64_t seed, const std::vector<int>& prefix, bool greedy) {
        const int a = prefix.back();
        const int b = prefix.size() > 1 ? prefix[prefix.size() - 2] : 0;
        int best = 0;
        double top = -1e30;
        for (int v = 0; v < kVocab; ++v) {
            const double logit = 4.0 * uniform(77u, static_cast<uint64_t>(a), static_cast<uint64_t>(b), static_cast<uint64_t>(v));
            const double g = greedy ? 0.0 : -std::log(-std::log(uniform(seed, prefix.size(), static_cast<uint64_t>(v), 5u)));
            if (logit + g > top) { top = logit + g; best = v; }
        }
        return best;
    };
    int differing_steps = 0;
    for (const bool greedy : {false, true}) {
        for (const int B : {2, 4, 8, 16}) {
            std::vector<std::vector<int>> want;
            std::vector<int> steps_seen;
            for (const Policy p : {Policy::Fixed5, Policy::Fixed3, Policy::Wide, Policy::Narrow}) {
                std::vector<std::vector<int>> out(static_cast<size_t>(B), std::vector<int>{1});
                Batch batch(B);
                int steps = 0;
                for (; steps < 4 * kTokens; ++steps) {
                    const int blk = batch.choose(p);
                    std::vector<std::vector<int>> drafts(static_cast<size_t>(B));
                    std::vector<std::vector<float>> surv(static_cast<size_t>(B));
                    for (int i = 0; i < B; ++i) {
                        auto tmp = out[static_cast<size_t>(i)];
                        const double hit = i % 3 == 0 ? 0.55 : 0.93; // a good drafter for most requests
                        for (int d = 0; d < batch.caps[static_cast<size_t>(i)]; ++d) {
                            const int t = target(static_cast<uint64_t>(i), tmp, greedy);
                            const bool ok = uniform(3u, static_cast<uint64_t>(i), tmp.size(), 9u) < hit;
                            tmp.push_back(ok ? t : (t + 1) % kVocab);
                            drafts[static_cast<size_t>(i)].push_back(tmp.back());
                            surv[static_cast<size_t>(i)].push_back(static_cast<float>(std::pow(hit, d + 1)));
                        }
                    }
                    const auto plan = plan_rows(surv, blk, static_cast<uint64_t>(steps));
                    bool done = true;
                    for (int i = 0; i < B; ++i) {
                        auto& o = out[static_cast<size_t>(i)];
                        const int k = plan.drafts[static_cast<size_t>(i)];
                        int a = 0;
                        for (;; ++a) {
                            const int t = target(static_cast<uint64_t>(i), o, greedy);
                            o.push_back(t); // the target's own draw is what gets committed
                            if (a >= k || t != drafts[static_cast<size_t>(i)][static_cast<size_t>(a)]) break;
                        }
                        batch.observe(i, surv[static_cast<size_t>(i)], k, a);
                        done = done && static_cast<int>(o.size()) >= kTokens;
                    }
                    if (done) break;
                }
                for (auto& o : out) { REQUIRE(static_cast<int>(o.size()) >= kTokens); o.resize(kTokens); }
                if (want.empty()) want = out;
                REQUIRE(out == want);
                steps_seen.push_back(steps);
            }
            differing_steps += *std::max_element(steps_seen.begin(), steps_seen.end()) !=
                               *std::min_element(steps_seen.begin(), steps_seen.end());
        }
    }
    REQUIRE(differing_steps > 0); // the policies really took different paths
    std::printf("[PASS] lossless: same tokens for every depth policy, sampled and greedy, C=2/4/8/16\n");
}

const char* const kReplay[] = {
#include "dspark_accept_replay.inc"
};
constexpr int kReplayRequests = 12, kReplaySteps = 48, kReplayChars = 12;

float digit(char c) {
    const int v = c <= '9' ? c - '0' : (c <= 'Z' ? c - 'A' + 10 : c - 'a' + 36);
    return static_cast<float>(v) / 61.0f;
}

struct Result {
    double tok_s = 0.0;
    std::array<double, 8> blocks{};
};

// `slot_ms`: true draft cost per request at block 5. The planner always assumes its built-in 0.5.
Result replay(int B, std::vector<int> classes, Policy policy, float slot_ms = 0.5f) {
    const pb::CostTable truth_cost;
    Result r;
    double tokens = 0.0, ms = 0.0, steps = 0.0;
    for (int b = 0; b < 16; ++b) {
        Batch batch(B);
        std::vector<const char*> req(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            const auto cls = static_cast<int>(uniform(11u, static_cast<uint64_t>(b), static_cast<uint64_t>(i), 1u) *
                                              static_cast<double>(classes.size()));
            const auto n = static_cast<int>(uniform(11u, static_cast<uint64_t>(b), static_cast<uint64_t>(i), 2u) * kReplayRequests);
            req[static_cast<size_t>(i)] = kReplay[classes[static_cast<size_t>(cls)] * kReplayRequests + n];
        }
        for (int t = 0; t < 2 * kReplaySteps; ++t) {
            const int blk = batch.choose(policy);
            std::vector<std::vector<float>> surv(static_cast<size_t>(B));
            std::vector<int> run(static_cast<size_t>(B), 0);
            for (int i = 0; i < B; ++i) {
                const char* s = req[static_cast<size_t>(i)] + (t % kReplaySteps) * kReplayChars;
                float cum = 1.0f;
                bool alive = true;
                for (int d = 0; d < batch.caps[static_cast<size_t>(i)]; ++d) {
                    cum *= digit(s[d < 5 ? d : d + 5]);
                    surv[static_cast<size_t>(i)].push_back(cum);
                    alive = alive && uniform(static_cast<uint64_t>(b * 100 + i), static_cast<uint64_t>(t),
                                             static_cast<uint64_t>(d), 3u) < static_cast<double>(digit(s[5 + d]));
                    run[static_cast<size_t>(i)] += alive;
                }
            }
            const auto plan = plan_rows(surv, blk, static_cast<uint64_t>(t));
            double out = 0.0;
            for (int i = 0; i < B; ++i) {
                const int k = plan.drafts[static_cast<size_t>(i)];
                const int a = std::min(k, run[static_cast<size_t>(i)]);
                out += 1 + a;
                batch.observe(i, surv[static_cast<size_t>(i)], k, a);
            }
            tokens += out;
            ms += static_cast<double>(truth_cost.step_ms(plan.rows, B, 0, 2000.0f) +
                                      slot_ms * static_cast<float>(B) * draft_ms_scale(blk));
            r.blocks[static_cast<size_t>(blk)] += 1.0;
            steps += 1.0;
        }
    }
    for (double& x : r.blocks) x /= steps;
    r.tok_s = 1000.0 * tokens / ms;
    return r;
}

// Cost model and fitted acceptance, not a hardware measurement. The limits only catch a controller that
// stops doing its job; docs/tuning.md has the A/B to run.
void test_replay() {
    static_assert(sizeof(kReplay) / sizeof(kReplay[0]) == 3 * kReplayRequests);
    for (const char* s : kReplay) REQUIRE(std::strlen(s) == static_cast<size_t>(kReplaySteps * kReplayChars));
    const std::vector<int> prose{0}, think{1}, code{2}, mixed{0, 1, 2};
    const auto gain = [](int B, const std::vector<int>& c, Policy p, const char* name) {
        const Result base = replay(B, c, B >= kWideMinBatch ? Policy::Fixed3 : Policy::Fixed5);
        const Result r = replay(B, c, p);
        const double g = 100.0 * (r.tok_s / base.tok_s - 1.0);
        std::printf("  replay C=%-2d %-8s %+6.2f%%  block 3/5/6/7: %3.0f/%3.0f/%3.0f/%3.0f%%\n", B, name, g,
                    100.0 * r.blocks[3], 100.0 * r.blocks[5], 100.0 * r.blocks[6], 100.0 * r.blocks[7]);
        return g;
    };
    REQUIRE(gain(8, code, Policy::Wide, "code") > 10.0);
    REQUIRE(gain(8, think, Policy::Wide, "thinking") > 1.0);
    REQUIRE(gain(8, mixed, Policy::Wide, "mixed") > 3.0);
    REQUIRE(std::fabs(gain(8, prose, Policy::Wide, "prose")) < 0.5);
    REQUIRE(gain(16, code, Policy::Wide, "code") > 4.0);
    REQUIRE(gain(16, think, Policy::Wide, "thinking") > 0.0);
    REQUIRE(gain(16, mixed, Policy::Wide, "mixed") > 1.5);
    REQUIRE(std::fabs(gain(16, prose, Policy::Wide, "prose")) < 0.5);
    REQUIRE(gain(2, code, Policy::Narrow, "code") > 0.8);
    REQUIRE(gain(4, code, Policy::Narrow, "code") > 1.5);
    REQUIRE(gain(4, think, Policy::Narrow, "thinking") > -0.3);
    REQUIRE(gain(2, prose, Policy::Narrow, "prose") > -0.1);
    REQUIRE(gain(4, prose, Policy::Narrow, "prose") > -0.1);
    // Kill criterion: how much dearer than modelled a draft may get before code stops gaining at C=8.
    for (const float ms : {0.5f, 1.0f, 1.5f, 2.0f}) {
        std::printf("  replay C=8 code, draft %.1f ms per request at block 5: %+.2f%%\n", static_cast<double>(ms),
                    100.0 * (replay(8, code, Policy::Wide, ms).tok_s / replay(8, code, Policy::Fixed3, ms).tok_s - 1.0));
    }
    std::printf("[PASS] replay: gains on code and thinking, prose unchanged\n");
}

} // namespace

int main() {
    test_flags();
    test_expected_run();
    test_leaves_short_block_and_returns();
    test_bounds_every_batch();
    test_limits_are_respected();
    test_copy_pricing();
    test_lossless();
    test_replay();
    std::printf("ALL PASS: test_dspark_adapt_blk_host\n");
    return 0;
}
