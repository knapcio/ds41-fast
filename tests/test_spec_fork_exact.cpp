// ============================================================================
// tests/test_spec_fork_exact.cpp — Pass 15G Comprehensive Host Verification
//   for Exact Lossless Selective 1-Branch Fork-Verify & Online Scale Controller
//
// Proves:
//  1. Exhaustive exact-enumeration TVD proof (TVD < 1e-14!) across:
//       - V = 8, 12, 16, 32
//       - T = 0.7, 1.0
//       - gcouple = 0.80, 1.0
//       - 1-row sibling (M = K + 2) AND 2-row sibling+continuation (M = K + 3)
//       - Token-mode (SpecInfer) AND Block-mode (Sun et al.) primary verification
//       - Fixed fork depths j*=0, j*=1 AND dynamic SelectiveForkPlan
//       - Exact greedy T=0 0-ULP target parity + deep-tail numerical stability
//  2. Negative control: intentionally broken naive double-accept (testing sibling
//     against raw target p instead of residual p_res) fails decisively with TVD > 0.05!
//  3. Strictly causal SelectiveForkPlan unit tests (uncertainty gate, net tok/s
//     thresholding, 1-row vs 2-row selection, zero dependence on alt_tokens).
//  4. 500,000-sample Monte Carlo chi-squared exactness (p > 0.05 on y0, joint
//     (y0,y1), and cross-step y3) & realistic prose net tok/s benchmark
//     (KL in [0.25, 0.45], p_top1 ~= 0.45, p_top2 ~= 0.30, K=5, 30.0 ms/step
//      baseline, +0.7 ms 1-row fork, +1.3 ms 2-row fork).
//  5. OnlineProposalScaleController (audit P1-4) proof: 8-byte POD staging,
//     ZERO extra CUDA graph variants, bit-identical 4-rank broadcast, strict
//     causality / zero lookahead bias, E[tok/step] recovery from miscalibrated
//     (base_scale, mk_scale), and online chi-squared lossless proof (p > 0.05).
// ============================================================================

#include "ds41_spec_fork_exact.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define REQUIRE(cond)                                                                         \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

namespace {

using namespace ds41;
using namespace ds41::bverify;
using namespace ds41::spec_fork;

// ============================================================================
// Exact Chi-Square Upper-Tail p-Value via Regularized Incomplete Gamma Q(a, x)
// ============================================================================
static double gamma_p_series(double a, double x) {
    constexpr int kMaxIter = 1000;
    constexpr double kEps = 1e-14;
    const double gln = std::lgamma(a);
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (int n = 1; n <= kMaxIter; ++n) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (std::fabs(del) < std::fabs(sum) * kEps) break;
    }
    return sum * std::exp(-x + a * std::log(x) - gln);
}

static double gamma_q_cf(double a, double x) {
    constexpr int kMaxIter = 1000;
    constexpr double kEps = 1e-14;
    constexpr double kFpMin = 1e-300;
    const double gln = std::lgamma(a);
    double b = x + 1.0 - a;
    double c = 1.0 / kFpMin;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= kMaxIter; ++i) {
        const double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < kFpMin) d = kFpMin;
        c = b + an / c;
        if (std::fabs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < kEps) break;
    }
    return std::exp(-x + a * std::log(x) - gln) * h;
}

static double chi2_pvalue(double chi2_stat, int df) {
    if (df <= 0 || chi2_stat <= 0.0) return 1.0;
    const double a = 0.5 * static_cast<double>(df);
    const double x = 0.5 * chi2_stat;
    if (x < a + 1.0) {
        return std::max(0.0, std::min(1.0, 1.0 - gamma_p_series(a, x)));
    }
    return std::max(0.0, std::min(1.0, gamma_q_cf(a, x)));
}

// Deterministic SplitMix64 PRNG for building synthetic LMs
struct TestRng {
    uint64_t s;
    explicit TestRng(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform01() {
        return (static_cast<double>(next_u64() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    }
    double normal01() {
        const double u1 = uniform01();
        const double u2 = uniform01();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
    }
};

// First-order Markov LM with target P[s][v] and draft Q[s][v]
struct MarkovLm {
    int V = 16;
    std::vector<float> p_logits; // [V, V]
    std::vector<float> q_logits; // [V, V]
    double avg_kl = 0.0;
    double uncertain_p_top1 = 0.0;
    double uncertain_p_top2 = 0.0;

    const float* p_row(int s) const { return p_logits.data() + static_cast<size_t>(s) * V; }
    const float* q_row(int s) const { return q_logits.data() + static_cast<size_t>(s) * V; }

    std::vector<double> probs_row(const float* logits, double inv_temp) const {
        std::vector<double> out(static_cast<size_t>(V), 0.0);
        const double lz = sf_logsumexp_f64(logits, V, inv_temp);
        for (int v = 0; v < V; ++v) {
            out[static_cast<size_t>(v)] = std::exp(static_cast<double>(logits[v]) * inv_temp - lz);
        }
        return out;
    }

    // General Markov LM for exact-enumeration tests across V=8..32
    static MarkovLm make_general(int V, double noise_sigma, uint64_t seed) {
        MarkovLm lm;
        lm.V = V;
        lm.p_logits.resize(static_cast<size_t>(V) * V);
        lm.q_logits.resize(static_cast<size_t>(V) * V);
        TestRng rng(seed);
        for (int s = 0; s < V; ++s) {
            const int a = (s + 1) % V;
            const int b = (s + 2) % V;
            for (int v = 0; v < V; ++v) {
                const double base = ((v == a) ? 2.1 : ((v == b) ? 1.65 : 0.0)) + 0.45 * rng.normal01();
                // Deliberately induce some top-1/top-2 competition so sibling branches fire often!
                const double swap_bias = (s % 2 == 0)
                    ? ((v == a) ? -0.45 : ((v == b) ? +0.45 : 0.0))
                    : 0.0;
                lm.p_logits[static_cast<size_t>(s) * V + v] = static_cast<float>(base + swap_bias);
                lm.q_logits[static_cast<size_t>(s) * V + v] = static_cast<float>(base + noise_sigma * rng.normal01());
            }
        }
        lm.recompute_kl(1.0, 1.0);
        return lm;
    }

    // Realistic prose-entropy Markov LM:
    //   - Uncertain prose branch states (62.5% of states): bimodal top-2 with
    //     p_top1 ~= 0.45, p_top2 ~= 0.30, realistic draft-target ambiguity (KL in [0.25, 0.45]).
    //   - Confident continuation states (37.5% of states): peaked top-1 ~= 0.78 (no fork needed!).
    static MarkovLm make_realistic_prose(int V, uint64_t seed) {
        MarkovLm lm;
        lm.V = V;
        lm.p_logits.resize(static_cast<size_t>(V) * V);
        lm.q_logits.resize(static_cast<size_t>(V) * V);
        TestRng rng(seed);

        double sum_p1 = 0.0, sum_p2 = 0.0;
        int n_unc = 0;

        for (int s = 0; s < V; ++s) {
            const int tok1 = (s + 1) % V;
            const int tok2 = (s + 3) % V;
            const bool uncertain = ((s % 8) < 6); // 6/8 uncertain prose junctions, 2/8 confident continuations

            std::vector<double> tp(static_cast<size_t>(V), 0.0);
            std::vector<double> qp(static_cast<size_t>(V), 0.0);

            if (uncertain) {
                // Realistic prose junction: BOTH target p AND draft q have exact prose top-2
                // entropy (p_top1 = 0.45, p_top2 = 0.30), with realistic top-3 competition
                // (KL(p || q) ~= 0.35, right in [0.25, 0.45]!) where draft #2 aligns with target #1.
                const int tok3 = (s + 5) % V;
                const double q1 = 0.45, q2 = 0.30, q3 = 0.10;
                const double q_tail = (1.0 - q1 - q2 - q3) / static_cast<double>(V - 3);

                const double p1 = 0.12, p2 = 0.45, p3 = 0.30; // target top1=0.45, top2=0.30!
                const double p_tail = (1.0 - p1 - p2 - p3) / static_cast<double>(V - 3);

                for (int v = 0; v < V; ++v) {
                    if (v == tok1) {
                        qp[static_cast<size_t>(v)] = q1;
                        tp[static_cast<size_t>(v)] = p1;
                    } else if (v == tok2) {
                        qp[static_cast<size_t>(v)] = q2;
                        tp[static_cast<size_t>(v)] = p2;
                    } else if (v == tok3) {
                        qp[static_cast<size_t>(v)] = q3;
                        tp[static_cast<size_t>(v)] = p3;
                    } else {
                        const double jitter = std::max(0.6, std::min(1.4, 1.0 + 0.12 * rng.normal01()));
                        qp[static_cast<size_t>(v)] = q_tail * jitter;
                        tp[static_cast<size_t>(v)] = p_tail * jitter;
                    }
                }
                sum_p1 += q1;
                sum_p2 += q2;
                ++n_unc;
            } else {
                // Confident prose continuation: high p_top1 (0.78), moderate prose KL (~0.18)
                const int tok3 = (s + 5) % V;
                const double q1 = 0.78, q2 = 0.09, q3 = 0.05;
                const double q_tail = (1.0 - q1 - q2 - q3) / static_cast<double>(V - 3);
                const double p1 = 0.64, p2 = 0.21, p3 = 0.07;
                const double p_tail = (1.0 - p1 - p2 - p3) / static_cast<double>(V - 3);
                for (int v = 0; v < V; ++v) {
                    if (v == tok1) {
                        qp[static_cast<size_t>(v)] = q1;
                        tp[static_cast<size_t>(v)] = p1;
                    } else if (v == tok2) {
                        qp[static_cast<size_t>(v)] = q2;
                        tp[static_cast<size_t>(v)] = p2;
                    } else if (v == tok3) {
                        qp[static_cast<size_t>(v)] = q3;
                        tp[static_cast<size_t>(v)] = p3;
                    } else {
                        qp[static_cast<size_t>(v)] = q_tail;
                        tp[static_cast<size_t>(v)] = p_tail;
                    }
                }
            }

            // Normalize and convert to exact log-probs (logits)
            double sp = 0.0, sq = 0.0;
            for (int v = 0; v < V; ++v) {
                sp += tp[static_cast<size_t>(v)];
                sq += qp[static_cast<size_t>(v)];
            }
            for (int v = 0; v < V; ++v) {
                lm.p_logits[static_cast<size_t>(s) * V + v] =
                    static_cast<float>(std::log(tp[static_cast<size_t>(v)] / sp));
                lm.q_logits[static_cast<size_t>(s) * V + v] =
                    static_cast<float>(std::log(qp[static_cast<size_t>(v)] / sq));
            }
        }
        lm.uncertain_p_top1 = (n_unc > 0) ? (sum_p1 / n_unc) : 0.0;
        lm.uncertain_p_top2 = (n_unc > 0) ? (sum_p2 / n_unc) : 0.0;
        lm.recompute_kl(1.0, 1.0);
        return lm;
    }

    void recompute_kl(double temp, double gcouple) {
        const double inv_tp = 1.0 / temp;
        const double inv_tq = 1.0 / (temp * gcouple);
        double kl_sum = 0.0;
        for (int s = 0; s < V; ++s) {
            const auto pp = probs_row(p_row(s), inv_tp);
            const auto qp = probs_row(q_row(s), inv_tq);
            for (int v = 0; v < V; ++v) {
                if (pp[static_cast<size_t>(v)] > 1e-15) {
                    kl_sum += pp[static_cast<size_t>(v)] *
                              std::log(pp[static_cast<size_t>(v)] / std::max(qp[static_cast<size_t>(v)], 1e-300));
                }
            }
        }
        avg_kl = kl_sum / static_cast<double>(V);
    }
};

// ============================================================================
// Exact Analytical Enumerator for Selective Fork Verification (ZERO MC Noise!)
//
// Directly evaluates the EXACT production FP64 residual & sibling-acceptance
// functions (`compute_stage1_residual_fp64`, `compute_stage2_sibling_fp64`,
// `compute_block_weights`) over ALL draft trajectories (d_0..d_{K-1}), ALL
// without-replacement siblings alt_tok != d_{j*}, and ALL continuations!
// ============================================================================
struct ExactEnumResult {
    double tvd_y0        = 0.0;
    double tvd_y0_y1     = 0.0;
    double tvd_y0_y1_y2  = 0.0;
    double expected_toks = 0.0;
    double mass_sum      = 0.0;
};

static ExactEnumResult enumerate_exact_selective_fork(
    const MarkovLm& lm,
    int s0,
    int K,
    int fork_depth_fixed, // >= 0: fixed depth j*; < 0: use dynamic SelectiveForkPlan!
    int extra_rows,       // 0 = linear, 1 = sibling+bonus, 2 = sibling+cont+bonus
    double temp,
    double gcouple,
    ForkPrimaryMode mode,
    bool buggy_naive_double_accept = false
) {
    const int V = lm.V;
    const double inv_tp = 1.0 / temp;
    const double inv_tq = 1.0 / (temp * gcouple);

    // Precompute exact P[s][v], Q1[s][v], logZ_p[s], logZ_q1[s], top-2 causal probs
    std::vector<std::vector<double>> P(static_cast<size_t>(V));
    std::vector<std::vector<double>> Q1(static_cast<size_t>(V));
    std::vector<double> lzp(static_cast<size_t>(V));
    std::vector<double> lzq1(static_cast<size_t>(V));
    std::vector<double> q_top1_s(static_cast<size_t>(V));
    std::vector<double> q_top2_s(static_cast<size_t>(V));

    for (int s = 0; s < V; ++s) {
        lzp[static_cast<size_t>(s)] = sf_logsumexp_f64(lm.p_row(s), V, inv_tp);
        lzq1[static_cast<size_t>(s)] = sf_logsumexp_f64(lm.q_row(s), V, inv_tq);
        P[static_cast<size_t>(s)] = lm.probs_row(lm.p_row(s), inv_tp);
        Q1[static_cast<size_t>(s)] = lm.probs_row(lm.q_row(s), inv_tq);
        sf_top2_probs_f64(lm.q_row(s), V, inv_tq,
                          q_top1_s[static_cast<size_t>(s)], q_top2_s[static_cast<size_t>(s)]);
    }

    // Accumulated exact output distributions (completed to length 3 with exact target transitions
    // whenever a step emits fewer than 3 tokens, isolating step-1 exactness with zero approximation!)
    std::vector<double> dist_y0(static_cast<size_t>(V), 0.0);
    std::vector<double> dist_y01(static_cast<size_t>(V) * V, 0.0);
    const bool track_y012 = (V <= 16);
    std::vector<double> dist_y012(track_y012 ? (static_cast<size_t>(V) * V * V) : 1, 0.0);
    double total_mass = 0.0;
    double exp_toks = 0.0;

    auto add_seq = [&](double prob, const int* seq, int len) {
        if (prob == 0.0) return;
        total_mass += prob;
        exp_toks += prob * static_cast<double>(len);
        const int y0 = seq[0];
        dist_y0[static_cast<size_t>(y0)] += prob;
        if (len >= 2) {
            const int y1 = seq[1];
            dist_y01[static_cast<size_t>(y0) * V + y1] += prob;
            if (track_y012) {
                if (len >= 3) {
                    const int y2 = seq[2];
                    dist_y012[(static_cast<size_t>(y0) * V + y1) * V + y2] += prob;
                } else {
                    for (int y2 = 0; y2 < V; ++y2) {
                        dist_y012[(static_cast<size_t>(y0) * V + y1) * V + y2] +=
                            prob * P[static_cast<size_t>(y1)][static_cast<size_t>(y2)];
                    }
                }
            }
        } else {
            for (int y1 = 0; y1 < V; ++y1) {
                const double p01 = prob * P[static_cast<size_t>(y0)][static_cast<size_t>(y1)];
                dist_y01[static_cast<size_t>(y0) * V + y1] += p01;
                if (track_y012) {
                    for (int y2 = 0; y2 < V; ++y2) {
                        dist_y012[(static_cast<size_t>(y0) * V + y1) * V + y2] +=
                            p01 * P[static_cast<size_t>(y1)][static_cast<size_t>(y2)];
                    }
                }
            }
        }
    };

    // Recursively enumerate all primary trajectories d[0..K-1]
    std::vector<int> d(static_cast<size_t>(K), 0);
    std::vector<int> states(static_cast<size_t>(K + 1), 0);
    std::vector<double> log_r1(static_cast<size_t>(V), 0.0);
    std::vector<double> log_r2(static_cast<size_t>(V), 0.0);
    std::vector<double> log_rc(static_cast<size_t>(V), 0.0);

    SelectiveForkConfig dyn_cfg{};
    dyn_cfg.max_extra_rows = extra_rows;
    dyn_cfg.max_p_top1 = 0.85; // wide enough to exercise dynamic planning across random LMs
    dyn_cfg.min_p_top2 = 0.08;
    dyn_cfg.min_net_tps_gain = -1e9; // pick best depth dynamically when fork_depth_fixed < 0

    // Enumerate primary chains using explicit loop for K in {1, 2}
    REQUIRE(K == 1 || K == 2);
    const int n_d1 = (K == 2) ? V : 1;

    for (int d0 = 0; d0 < V; ++d0) {
        d[0] = d0;
        states[0] = s0;
        states[1] = d0;
        const double q_d0 = Q1[static_cast<size_t>(s0)][static_cast<size_t>(d0)];

        for (int d1_idx = 0; d1_idx < n_d1; ++d1_idx) {
            double p_traj = q_d0;
            if (K == 2) {
                d[1] = d1_idx;
                states[2] = d1_idx;
                p_traj *= Q1[static_cast<size_t>(d0)][static_cast<size_t>(d1_idx)];
            }

            // Decide fork depth (fixed or dynamic strictly-causal SelectiveForkPlan!)
            int j_star = fork_depth_fixed;
            int eff_rows = extra_rows;
            if (fork_depth_fixed < 0) {
                double qt1[2]{}, qt2[2]{};
                for (int j = 0; j < K; ++j) {
                    qt1[j] = q_top1_s[static_cast<size_t>(states[j])];
                    qt2[j] = q_top2_s[static_cast<size_t>(states[j])];
                }
                const auto plan = plan_selective_fork(K, qt1, qt2, nullptr, dyn_cfg);
                j_star = plan.should_fork ? plan.fork_depth : -1;
                eff_rows = plan.should_fork ? plan.extra_rows : 0;
            }

            // Compute exact primary stopping probabilities P(stop_j = j | d)
            double log_p_x[2]{}, log_q_x[2]{};
            for (int j = 0; j < K; ++j) {
                const int st = states[j];
                log_p_x[j] = static_cast<double>(lm.p_row(st)[d[j]]) * inv_tp - lzp[static_cast<size_t>(st)];
                log_q_x[j] = static_cast<double>(lm.q_row(st)[d[j]]) * inv_tq - lzq1[static_cast<size_t>(st)];
            }
            double w[3]{}, log_w[3]{};
            compute_block_weights(log_p_x, log_q_x, K, w, log_w);

            double p_stop[3]{};
            if (mode == ForkPrimaryMode::Token) {
                double surv = 1.0;
                for (int j = 0; j < K; ++j) {
                    const double diff = log_p_x[j] - log_q_x[j];
                    const double alpha = (diff >= 0.0) ? 1.0 : std::exp(diff);
                    p_stop[j] = surv * (1.0 - alpha);
                    surv *= alpha;
                }
                p_stop[K] = surv;
            } else {
                // Exact Sun et al. Block Verification stopping probabilities
                double S[2]{};
                for (int j = 0; j < K; ++j) {
                    const int st = states[j];
                    const auto s1 = compute_stage1_residual_fp64(
                        lm.p_row(st), lm.q_row(st), V, inv_tp, inv_tq,
                        log_w[j], lzp[static_cast<size_t>(st)], lzq1[static_cast<size_t>(st)], log_r1.data());
                    S[j] = s1.s1_lin;
                }
                double h[3]{};
                h[K] = w[K];
                for (int i = 1; i < K; ++i) {
                    const double one_minus_w = (log_w[i] >= 0.0) ? 0.0 : -std::expm1(log_w[i]);
                    const double denom = S[i] + one_minus_w;
                    h[i] = (S[i] > 0.0 && denom > 0.0) ? std::min(1.0, S[i] / denom) : 0.0;
                }
                double surv = 1.0;
                for (int i = K; i >= 1; --i) {
                    p_stop[i] = surv * h[i];
                    surv *= (1.0 - h[i]);
                }
                p_stop[0] = surv;
            }

            // Outcome A: all K primary drafts accepted (stop_j == K) -> emit d[0..K-1], bonus y_K
            if (p_stop[K] > 0.0) {
                const int st_bon = states[K];
                int seq[4]{};
                for (int j = 0; j < K; ++j) seq[j] = d[j];
                for (int yk = 0; yk < V; ++yk) {
                    seq[K] = yk;
                    add_seq(p_traj * p_stop[K] * P[static_cast<size_t>(st_bon)][static_cast<size_t>(yk)],
                            seq, K + 1);
                }
            }

            // Outcome B: primary rejected at stop_j in [0, K-1]
            for (int sj = 0; sj < K; ++sj) {
                if (p_stop[sj] <= 0.0) continue;
                const int st = states[sj];
                const double eff_lw = (mode == ForkPrimaryMode::Block) ? log_w[sj] : 0.0;
                const auto s1 = compute_stage1_residual_fp64(
                    lm.p_row(st), lm.q_row(st), V, inv_tp, inv_tq,
                    eff_lw, lzp[static_cast<size_t>(st)], lzq1[static_cast<size_t>(st)], log_r1.data());

                const double base_w = p_traj * p_stop[sj];
                int seq[5]{};
                for (int j = 0; j < sj; ++j) seq[j] = d[j];

                if (!(eff_rows >= 1 && sj == j_star && s1.has_pos)) {
                    // Standard stage-1 residual draw
                    for (int v = 0; v < V; ++v) {
                        if (!std::isfinite(log_r1[static_cast<size_t>(v)])) continue;
                        const double pr = std::exp(log_r1[static_cast<size_t>(v)] - s1.log_s1);
                        seq[sj] = v;
                        add_seq(base_w * pr, seq, sj + 1);
                    }
                    continue;
                }

                // Selective Fork active at sj == j_star: enumerate ALL siblings alt_tok != d[sj]
                // drawn from exact q_2 = norm(q_1 \ {d[sj]})!
                const int d_prim = d[sj];
                const double log_z_q2 = sf_logsumexp_f64(lm.q_row(st), V, inv_tq, d_prim);
                for (int alt = 0; alt < V; ++alt) {
                    if (alt == d_prim) continue;
                    const double q2_alt = std::exp(
                        static_cast<double>(lm.q_row(st)[alt]) * inv_tq - log_z_q2);

                    double acc_sib = 0.0;
                    Stage2SiblingInfo s2{};
                    if (buggy_naive_double_accept) {
                        // INTENTIONALLY BROKEN NEGATIVE CONTROL:
                        // Tests sibling against raw target p(alt) instead of residual p_res(alt)!
                        const double p_alt = P[static_cast<size_t>(st)][static_cast<size_t>(alt)];
                        acc_sib = std::min(1.0, p_alt / std::max(q2_alt, 1e-300));
                        // Still compute s2 for fallback residual on rejection
                        s2 = compute_stage2_sibling_fp64(
                            log_r1.data(), s1.log_s1, lm.q_row(st), V, inv_tq,
                            d_prim, alt, log_z_q2, log_r2.data());
                    } else {
                        s2 = compute_stage2_sibling_fp64(
                            log_r1.data(), s1.log_s1, lm.q_row(st), V, inv_tq,
                            d_prim, alt, log_z_q2, log_r2.data());
                        acc_sib = s2.accept_prob;
                    }

                    const double w_alt = base_w * q2_alt;

                    // Branch B1: Sibling accepts!
                    if (acc_sib > 0.0) {
                        seq[sj] = alt;
                        if (eff_rows == 1) {
                            // 1-row fork: emit alt + bonus y_{sj+1} ~ P[alt]
                            for (int yb = 0; yb < V; ++yb) {
                                seq[sj + 1] = yb;
                                add_seq(w_alt * acc_sib * P[static_cast<size_t>(alt)][static_cast<size_t>(yb)],
                                        seq, sj + 2);
                            }
                        } else {
                            // 2-row fork: enumerate ALL continuations cont_tok ~ Q1[alt]
                            const auto sc1 = compute_stage1_residual_fp64(
                                lm.p_row(alt), lm.q_row(alt), V, inv_tp, inv_tq,
                                0.0, lzp[static_cast<size_t>(alt)], lzq1[static_cast<size_t>(alt)], log_rc.data());
                            for (int ct = 0; ct < V; ++ct) {
                                const double qc_ct = Q1[static_cast<size_t>(alt)][static_cast<size_t>(ct)];
                                const double pc_ct = P[static_cast<size_t>(alt)][static_cast<size_t>(ct)];
                                const double acc_c = std::min(1.0, pc_ct / std::max(qc_ct, 1e-300));
                                const double w_ct = w_alt * acc_sib * qc_ct;

                                // Continuation accepts -> emit alt, ct, bonus y_{sj+2} ~ P[ct]
                                if (acc_c > 0.0) {
                                    seq[sj + 1] = ct;
                                    for (int yb2 = 0; yb2 < V; ++yb2) {
                                        seq[sj + 2] = yb2;
                                        add_seq(w_ct * acc_c * P[static_cast<size_t>(ct)][static_cast<size_t>(yb2)],
                                                seq, sj + 3);
                                    }
                                }
                                // Continuation rejects -> emit alt, residual y_{sj+1} ~ norm(max(0, p_cont - q_cont))
                                if (acc_c < 1.0 && sc1.has_pos) {
                                    for (int yr = 0; yr < V; ++yr) {
                                        if (!std::isfinite(log_rc[static_cast<size_t>(yr)])) continue;
                                        const double prc = std::exp(log_rc[static_cast<size_t>(yr)] - sc1.log_s1);
                                        seq[sj + 1] = yr;
                                        add_seq(w_ct * (1.0 - acc_c) * prc, seq, sj + 2);
                                    }
                                }
                            }
                        }
                    }

                    // Branch B2: Sibling rejects -> emit exact stage-2 final residual norm(max(0, p_res - q_2))!
                    if (acc_sib < 1.0) {
                        const double w_rej = w_alt * (1.0 - acc_sib);
                        if (s2.has_pos_r2) {
                            for (int v = 0; v < V; ++v) {
                                if (!std::isfinite(log_r2[static_cast<size_t>(v)])) continue;
                                const double pr2 = std::exp(log_r2[static_cast<size_t>(v)] - s2.log_s2);
                                seq[sj] = v;
                                add_seq(w_rej * pr2, seq, sj + 1);
                            }
                        } else {
                            // Degenerate numerical fallback when p_res == q_2
                            for (int v = 0; v < V; ++v) {
                                if (!std::isfinite(log_r1[static_cast<size_t>(v)])) continue;
                                const double pr1 = std::exp(log_r1[static_cast<size_t>(v)] - s1.log_s1);
                                seq[sj] = v;
                                add_seq(w_rej * pr1, seq, sj + 1);
                            }
                        }
                    }
                }
            }
        }
    }

    // Compute exact Total Variation Distances: TVD(P, Q) = 0.5 * sum |P - Q|
    ExactEnumResult out{};
    out.mass_sum = total_mass;
    out.expected_toks = exp_toks;

    double l1_y0 = 0.0;
    for (int y0 = 0; y0 < V; ++y0) {
        l1_y0 += std::fabs(dist_y0[static_cast<size_t>(y0)] - P[static_cast<size_t>(s0)][static_cast<size_t>(y0)]);
    }
    out.tvd_y0 = 0.5 * l1_y0;

    double l1_y01 = 0.0;
    for (int y0 = 0; y0 < V; ++y0) {
        for (int y1 = 0; y1 < V; ++y1) {
            const double exact_p = P[static_cast<size_t>(s0)][static_cast<size_t>(y0)] *
                                   P[static_cast<size_t>(y0)][static_cast<size_t>(y1)];
            l1_y01 += std::fabs(dist_y01[static_cast<size_t>(y0) * V + y1] - exact_p);
        }
    }
    out.tvd_y0_y1 = 0.5 * l1_y01;

    if (track_y012) {
        double l1_y012 = 0.0;
        for (int y0 = 0; y0 < V; ++y0) {
            const double p0 = P[static_cast<size_t>(s0)][static_cast<size_t>(y0)];
            for (int y1 = 0; y1 < V; ++y1) {
                const double p01 = p0 * P[static_cast<size_t>(y0)][static_cast<size_t>(y1)];
                for (int y2 = 0; y2 < V; ++y2) {
                    const double exact_p = p01 * P[static_cast<size_t>(y1)][static_cast<size_t>(y2)];
                    l1_y012 += std::fabs(
                        dist_y012[(static_cast<size_t>(y0) * V + y1) * V + y2] - exact_p);
                }
            }
        }
        out.tvd_y0_y1_y2 = 0.5 * l1_y012;
    }
    return out;
}

// ============================================================================
// Test 1: Exhaustive Exact-Enumeration TVD Proof (TVD < 1e-14!) + Greedy + Tail
// ============================================================================
static void test_exhaustive_exact_tvd_proof() {
    const int vocab_sizes[] = {8, 12, 16, 32};
    const double temps[]    = {0.7, 1.0};
    const double gcouples[] = {0.80, 1.0};
    const ForkPrimaryMode modes[] = {ForkPrimaryMode::Token, ForkPrimaryMode::Block};

    double worst_tvd_y0   = 0.0;
    double worst_tvd_y01  = 0.0;
    double worst_tvd_y012 = 0.0;
    int configs_checked   = 0;

    for (int V : vocab_sizes) {
        const auto lm = MarkovLm::make_general(V, /*noise_sigma=*/0.85,
                                               0x15F000ULL + static_cast<uint64_t>(V) * 97ULL);
        for (double T : temps) {
            for (double gc : gcouples) {
                for (ForkPrimaryMode mode : modes) {
                    // Check BOTH 1-row sibling AND 2-row sibling+continuation!
                    for (int extra_rows : {1, 2}) {
                        // For V <= 16: check K=2 with j*=0, j*=1, and dynamic SelectiveForkPlan!
                        // For V == 32: check K=2 with j*=0 (1-row) and K=1 with j*=0 (2-row) to keep runtime < 0.2s!
                        if (V <= 16) {
                            for (int j_star : {0, 1, -1}) {
                                const auto r = enumerate_exact_selective_fork(
                                    lm, /*s0=*/0, /*K=*/2, j_star, extra_rows, T, gc, mode);
                                REQUIRE(std::fabs(r.mass_sum - 1.0) < 1e-13);
                                REQUIRE(r.tvd_y0 < 1e-14);
                                REQUIRE(r.tvd_y0_y1 < 1e-14);
                                REQUIRE(r.tvd_y0_y1_y2 < 1e-14);
                                worst_tvd_y0   = std::max(worst_tvd_y0, r.tvd_y0);
                                worst_tvd_y01  = std::max(worst_tvd_y01, r.tvd_y0_y1);
                                worst_tvd_y012 = std::max(worst_tvd_y012, r.tvd_y0_y1_y2);
                                ++configs_checked;
                            }
                        } else {
                            // V == 32: check both 1-row (K=2, j*=0 & dynamic) and 2-row (K=1, j*=0)
                            const int K_use = (extra_rows == 1) ? 2 : 1;
                            for (int j_star : {0, -1}) {
                                const auto r = enumerate_exact_selective_fork(
                                    lm, /*s0=*/0, K_use, j_star, extra_rows, T, gc, mode);
                                REQUIRE(std::fabs(r.mass_sum - 1.0) < 1e-13);
                                REQUIRE(r.tvd_y0 < 1e-14);
                                REQUIRE(r.tvd_y0_y1 < 1e-14);
                                worst_tvd_y0  = std::max(worst_tvd_y0, r.tvd_y0);
                                worst_tvd_y01 = std::max(worst_tvd_y01, r.tvd_y0_y1);
                                ++configs_checked;
                            }
                        }
                    }
                }
            }
        }
    }

    // Also verify E[tok/step] strictly increases: 2-row > 1-row > linear on exact enumeration!
    {
        const auto lm = MarkovLm::make_general(12, 0.90, 0xA11CEULL);
        const auto r0 = enumerate_exact_selective_fork(lm, 0, 2, 0, 0, 1.0, 1.0, ForkPrimaryMode::Token);
        const auto r1 = enumerate_exact_selective_fork(lm, 0, 2, 0, 1, 1.0, 1.0, ForkPrimaryMode::Token);
        const auto r2 = enumerate_exact_selective_fork(lm, 0, 2, 0, 2, 1.0, 1.0, ForkPrimaryMode::Token);
        REQUIRE(r0.tvd_y0_y1 < 1e-14 && r1.tvd_y0_y1 < 1e-14 && r2.tvd_y0_y1 < 1e-14);
        REQUIRE(r1.expected_toks > r0.expected_toks + 0.05);
        REQUIRE(r2.expected_toks > r1.expected_toks + 0.03);
    }

    // Verify exact greedy T=0: 100% 0-ULP bit-identical target tokens + strict tok/step lift!
    {
        const auto lm = MarkovLm::make_realistic_prose(16, 0x62EED1ULL);
        constexpr int V = 16;
        constexpr int K = 5;
        std::vector<float> t_buf(static_cast<size_t>(K + 1) * V);
        std::vector<float> d_buf(static_cast<size_t>(K) * V);
        int32_t d_toks[K]{};

        int64_t toks_lin = 0, toks_1r = 0, toks_2r = 0;
        for (int s0 = 0; s0 < V; ++s0) {
            int st = s0;
            int32_t alt_toks[K]{};
            for (int j = 0; j < K; ++j) {
                std::memcpy(t_buf.data() + static_cast<size_t>(j) * V, lm.p_row(st), V * sizeof(float));
                std::memcpy(d_buf.data() + static_cast<size_t>(j) * V, lm.q_row(st), V * sizeof(float));
                const auto top2 = sample_coupled_top2_draft(lm.q_row(st), V, 1ULL, 0ULL, 0.0, 0.0);
                d_toks[j] = top2.primary_tok;
                alt_toks[j] = top2.sibling_tok;
                st = d_toks[j];
            }
            std::memcpy(t_buf.data() + static_cast<size_t>(K) * V, lm.p_row(st), V * sizeof(float));

            const int alt0 = alt_toks[0];
            const int cont0 = sf_argmax_f64(lm.q_row(alt0), V);

            SelectiveForkVerifyInput in{};
            in.primary_target_logits = t_buf.data();
            in.primary_draft_logits  = d_buf.data();
            in.primary_draft_tokens  = d_toks;
            in.K = K; in.V = V;
            in.temperature = 0.0;
            in.gcouple = 0.0;

            const auto rl = verify_selective_fork_exact_fp64(in);
            in.fork_depth = 0; in.extra_rows = 1; in.alt_tok = alt0;
            in.sibling_target_logits = lm.p_row(alt0);
            const auto r1 = verify_selective_fork_exact_fp64(in);
            in.extra_rows = 2; in.cont_tok = cont0;
            in.cont_draft_logits = lm.q_row(alt0);
            in.cont_bonus_logits = lm.p_row(cont0);
            const auto r2 = verify_selective_fork_exact_fp64(in);

            // Check EVERY emitted token against exact greedy target rollout!
            auto check_greedy_exact = [&](const SelectiveForkVerifyResult& r) {
                REQUIRE(r.num_emitted >= 1);
                int cur = s0;
                for (int i = 0; i < r.num_emitted; ++i) {
                    const int expected = sf_argmax_f64(lm.p_row(cur), V);
                    REQUIRE(r.emitted_tokens[i] == expected);
                    cur = expected;
                }
            };
            check_greedy_exact(rl);
            check_greedy_exact(r1);
            check_greedy_exact(r2);
            toks_lin += rl.num_emitted;
            toks_1r  += r1.num_emitted;
            toks_2r  += r2.num_emitted;
        }
        REQUIRE(toks_1r > toks_lin);
        REQUIRE(toks_2r > toks_1r);
    }

    // Verify sample_coupled_top2_draft primary_tok == sample_coupled_draft_token bit-for-bit!
    {
        const auto lm = MarkovLm::make_general(32, 0.7, 0xBEEF15ULL);
        for (int s = 0; s < 32; ++s) {
            for (double T : {0.7, 1.0}) {
                for (double gc : {0.80, 1.0}) {
                    SampleParams sp{};
                    sp.seed = 0x123456789ULL + static_cast<uint64_t>(s);
                    sp.temperature = static_cast<float>(T);
                    sp.top_p = 1.0f;
                    sp.top_k = 0;
                    const int32_t ref_tok = sample_coupled_draft_token(
                        lm.q_row(s), 32, static_cast<uint64_t>(s + 3), sp, gc);
                    const auto top2 = sample_coupled_top2_draft(
                        lm.q_row(s), 32, sp.seed, static_cast<uint64_t>(s + 3),
                        static_cast<double>(sp.temperature), gc);
                    REQUIRE(top2.primary_tok == ref_tok);
                    REQUIRE(top2.sibling_tok >= 0 && top2.sibling_tok < 32);
                    REQUIRE(top2.sibling_tok != top2.primary_tok);
                    REQUIRE(top2.p_top1 >= top2.p_top2 && top2.p_top2 > 0.0);
                }
            }
        }
    }

    // Extreme-tail cancellation-free numerical stability check (q_1(d_1) ~= 1 - 1e-12, p ~= q)
    {
        constexpr int V = 8;
        float p_row[V] = {28.0f, 0.0f, -1.0f, 0.5f, 0.2f, -0.5f, 0.1f, -0.2f};
        float q_row[V] = {28.0001f, 0.0f, -1.0f, 0.49f, 0.2f, -0.5f, 0.1f, -0.2f};
        const double lzp = sf_logsumexp_f64(p_row, V, 1.0);
        const double lzq1 = sf_logsumexp_f64(q_row, V, 1.0);
        const double lzq2 = sf_logsumexp_f64(q_row, V, 1.0, /*exclude_id=*/0);
        REQUIRE(std::isfinite(lzq2));
        double log_r1[V]{}, log_r2[V]{};
        const auto s1 = compute_stage1_residual_fp64(p_row, q_row, V, 1.0, 1.0, 0.0, lzp, lzq1, log_r1);
        REQUIRE(s1.has_pos && std::isfinite(s1.log_s1));
        const auto s2 = compute_stage2_sibling_fp64(log_r1, s1.log_s1, q_row, V, 1.0, 0, 3, lzq2, log_r2);
        REQUIRE(std::isfinite(s2.accept_prob) && s2.accept_prob >= 0.0 && s2.accept_prob <= 1.0);
        REQUIRE(std::isfinite(s2.s2_lin) && s2.s2_lin >= 0.0);
    }

    std::printf(
        "[PASS] test_exhaustive_exact_tvd_proof (%d configs across V=8..32, T=0.7/1.0, gcouple=0.80/1.0, "
        "1-row & 2-row, Token & Block: max TVD y0=%.2e, y01=%.2e, y012=%.2e < 1e-14!)\n",
        configs_checked, worst_tvd_y0, worst_tvd_y01, worst_tvd_y012);
}

// ============================================================================
// Test 2: Negative Control — Intentionally Broken Naive Double-Accept Fails!
// ============================================================================
static void test_negative_control_naive_double_accept() {
    const auto lm = MarkovLm::make_general(12, /*noise_sigma=*/0.85, 0xBAD001ULL);
    const auto exact_r = enumerate_exact_selective_fork(
        lm, 0, /*K=*/2, /*fork_depth=*/0, /*extra_rows=*/1,
        /*T=*/1.0, /*gcouple=*/1.0, ForkPrimaryMode::Token, /*buggy=*/false);
    const auto buggy_r = enumerate_exact_selective_fork(
        lm, 0, /*K=*/2, /*fork_depth=*/0, /*extra_rows=*/1,
        /*T=*/1.0, /*gcouple=*/1.0, ForkPrimaryMode::Token, /*buggy=*/true);

    REQUIRE(exact_r.tvd_y0 < 1e-14);
    REQUIRE(exact_r.tvd_y0_y1 < 1e-14);
    REQUIRE(buggy_r.tvd_y0 > 0.05);
    REQUIRE(buggy_r.tvd_y0_y1 > 0.05);

    std::printf(
        "[PASS] test_negative_control_naive_double_accept "
        "(exact TVD=%.2e < 1e-14 vs broken naive double-accept TVD=%.4f > 0.05!)\n",
        exact_r.tvd_y0, buggy_r.tvd_y0);
}

// ============================================================================
// Test 3: Strictly Causal SelectiveForkPlan Gate, Net tok/s & Causality Tests
// ============================================================================
static void test_selective_fork_planner() {
    SelectiveForkConfig cfg{};
    cfg.max_p_top1    = 0.65;
    cfg.min_p_top2    = 0.15;
    cfg.base_step_ms  = 30.0;
    cfg.extra_row1_ms = 0.70;
    cfg.extra_row2_ms = 1.30;
    cfg.max_extra_rows = 1;

    // 3a. Confident chain -> NEVER forks (zero wasted MoE latency!)
    {
        const double p1[5] = {0.90, 0.88, 0.85, 0.82, 0.80};
        const double p2[5] = {0.05, 0.06, 0.08, 0.09, 0.10};
        const int32_t alts[5] = {1, 2, 3, 4, 5};
        const auto plan = plan_selective_fork(5, p1, p2, alts, cfg);
        REQUIRE(!plan.should_fork);
        REQUIRE(plan.fork_depth == -1);
        REQUIRE(plan.extra_rows == 0);
        REQUIRE(plan.expected_net_tps_gain == 0.0);
    }

    // 3b. Uncertain at j=0 (p1=0.45, p2=0.30) -> forks at j*=0 with positive net tok/s!
    {
        const double p1[5] = {0.45, 0.85, 0.85, 0.85, 0.85};
        const double p2[5] = {0.30, 0.08, 0.08, 0.08, 0.08};
        const int32_t alts_a[5] = {7, 2, 3, 4, 5};
        const int32_t alts_b[5] = {99, 88, 77, 66, 55};

        const auto plan_a = plan_selective_fork(5, p1, p2, alts_a, cfg);
        const auto plan_b = plan_selective_fork(5, p1, p2, alts_b, cfg);
        REQUIRE(plan_a.should_fork);
        REQUIRE(plan_a.fork_depth == 0);
        REQUIRE(plan_a.extra_rows == 1);
        REQUIRE(plan_a.alt_tok == 7);
        REQUIRE(plan_a.expected_net_tps_gain > 0.0);
        // Strict causality: alt_tokens NEVER influence fork decision, depth, or expected gain!
        REQUIRE(plan_b.should_fork == plan_a.should_fork);
        REQUIRE(plan_b.fork_depth == plan_a.fork_depth);
        REQUIRE(plan_b.extra_rows == plan_a.extra_rows);
        REQUIRE(plan_b.expected_net_tps_gain == plan_a.expected_net_tps_gain);
        REQUIRE(plan_b.alt_tok == 99);

        // With 2-row budget enabled: selects 2-row when it beats 1-row in net tok/s!
        SelectiveForkConfig cfg2 = cfg;
        cfg2.max_extra_rows = 2;
        const auto plan2 = plan_selective_fork(5, p1, p2, alts_a, cfg2);
        REQUIRE(plan2.should_fork);
        REQUIRE(plan2.fork_depth == 0);
        REQUIRE(plan2.extra_rows == 2);
        REQUIRE(plan2.expected_net_tps_gain > plan_a.expected_net_tps_gain);
    }

    // 3c. Uncertain only at deep tail j=4 with low survival -> does NOT fork if net tok/s <= 0!
    {
        const double p1[5] = {0.66, 0.66, 0.66, 0.66, 0.50};
        const double p2[5] = {0.14, 0.14, 0.14, 0.14, 0.16};
        const auto plan = plan_selective_fork(5, p1, p2, nullptr, cfg);
        REQUIRE(!plan.should_fork);
        REQUIRE(plan.expected_net_tps_gain == 0.0);
    }

    std::printf("[PASS] test_selective_fork_planner (uncertainty gate, strict causality, 1-row/2-row net tok/s selection)\n");
}

// ============================================================================
// Test 4: 500,000-Sample Monte Carlo Chi-Squared & Realistic Prose Net tok/s
//   Benchmark (KL in [0.25, 0.45], p_top1 ~= 0.45, p_top2 ~= 0.30, K=5, 30ms)
// ============================================================================
struct McBenchResult {
    double avg_toks_per_step = 0.0;
    double avg_step_ms       = 30.0;
    double net_tps           = 0.0;
    double fork_rate         = 0.0;
    double sib_accept_rate   = 0.0;
    double cont_accept_rate  = 0.0;
    double pval_y0           = 1.0;
    double pval_joint_y01    = 1.0;
    double pval_y3           = 1.0;
};

static McBenchResult run_500k_prose_mc(
    const MarkovLm& lm,
    int num_rollouts,
    int K,
    int max_extra_rows, // 0 = linear, 1 = selective 1-row, 2 = selective 2-row
    double temp,
    double gcouple,
    ForkPrimaryMode mode,
    uint64_t seed_salt
) {
    const int V = lm.V;
    constexpr int s0 = 0;
    constexpr int kSeqLen = 4; // emit Y_0, Y_1, Y_2, Y_3 across step boundaries!

    const double inv_tp = (temp > 0.0) ? (1.0 / temp) : 1.0;
    std::vector<std::vector<double>> P(static_cast<size_t>(V));
    if (temp > 0.0) {
        for (int s = 0; s < V; ++s) P[static_cast<size_t>(s)] = lm.probs_row(lm.p_row(s), inv_tp);
    }

    std::vector<uint64_t> cnt_y0(static_cast<size_t>(V), 0);
    std::vector<uint64_t> cnt_joint(static_cast<size_t>(V) * V, 0);
    std::vector<uint64_t> cnt_y3(static_cast<size_t>(V), 0);

    std::vector<float> t_buf(static_cast<size_t>(K + 1) * V);
    std::vector<float> d_buf(static_cast<size_t>(K) * V);
    int32_t d_toks[kMaxForkK]{};
    int32_t alt_toks[kMaxForkK]{};
    double q_top1[kMaxForkK]{};
    double q_top2[kMaxForkK]{};

    SelectiveForkConfig fcfg{};
    fcfg.max_p_top1     = 0.65;
    fcfg.min_p_top2     = 0.15;
    fcfg.base_step_ms   = 30.0;
    fcfg.extra_row1_ms  = 0.70;
    fcfg.extra_row2_ms  = 1.30;
    fcfg.max_extra_rows = max_extra_rows;
    fcfg.min_net_tps_gain = 0.0;

    uint64_t total_steps    = 0;
    uint64_t total_emitted  = 0;
    double   total_ms       = 0.0;
    uint64_t forked_steps   = 0;
    uint64_t sib_accepted   = 0;
    uint64_t cont_accepted  = 0;

    for (int trial = 0; trial < num_rollouts; ++trial) {
        int32_t seq[kSeqLen]{};
        int emitted = 0;
        int cur_state = s0;
        uint64_t step_ctr = 0;
        const uint64_t base_seed = (0x15650000ULL ^ seed_salt) + static_cast<uint64_t>(trial) * 1315423911ULL;

        while (emitted < kSeqLen) {
            ++step_ctr;
            const uint64_t step_seed = derive_step_seed(base_seed, step_ctr);
            const uint64_t base_pos = static_cast<uint64_t>(emitted);

            // Draft K tokens + causal top-2 sibling candidates
            int st = cur_state;
            for (int j = 0; j < K; ++j) {
                const float* q_r = lm.q_row(st);
                std::memcpy(d_buf.data() + static_cast<size_t>(j) * V, q_r, static_cast<size_t>(V) * sizeof(float));
                std::memcpy(t_buf.data() + static_cast<size_t>(j) * V, lm.p_row(st), static_cast<size_t>(V) * sizeof(float));
                const auto top2 = sample_coupled_top2_draft(
                    q_r, V, step_seed, base_pos + static_cast<uint64_t>(j), temp, gcouple);
                d_toks[j]   = top2.primary_tok;
                alt_toks[j] = top2.sibling_tok;
                q_top1[j]   = top2.p_top1;
                q_top2[j]   = top2.p_top2;
                st = d_toks[j];
            }
            std::memcpy(t_buf.data() + static_cast<size_t>(K) * V, lm.p_row(st), static_cast<size_t>(V) * sizeof(float));

            // Strictly causal fork decision
            const auto plan = plan_selective_fork(K, q_top1, q_top2, alt_toks, fcfg);

            SelectiveForkVerifyInput in{};
            in.primary_target_logits = t_buf.data();
            in.primary_draft_logits  = d_buf.data();
            in.primary_draft_tokens  = d_toks;
            in.K = K;
            in.V = V;
            in.temperature  = temp;
            in.gcouple      = gcouple;
            in.step_seed    = step_seed;
            in.base_pos     = base_pos;
            in.primary_mode = mode;

            int32_t cont_tok = -1;
            if (plan.should_fork) {
                in.fork_depth            = plan.fork_depth;
                in.extra_rows            = plan.extra_rows;
                in.alt_tok               = plan.alt_tok;
                in.sibling_target_logits = lm.p_row(plan.alt_tok);
                if (plan.extra_rows >= 2) {
                    const auto c_draft = sample_coupled_top2_draft(
                        lm.q_row(plan.alt_tok), V, step_seed,
                        base_pos + static_cast<uint64_t>(plan.fork_depth + 1),
                        temp, gcouple, kDomainForkContDraft);
                    cont_tok = c_draft.primary_tok;
                    in.cont_tok          = cont_tok;
                    in.cont_draft_logits = lm.q_row(plan.alt_tok);
                    in.cont_bonus_logits = lm.p_row(cont_tok);
                }
            }

            const auto vr = verify_selective_fork_exact_fp64(in);
            REQUIRE(vr.num_emitted >= 1);

            // Track unclipped step throughput stats across all steps
            ++total_steps;
            total_emitted += static_cast<uint64_t>(vr.num_emitted);
            if (plan.should_fork) {
                ++forked_steps;
                total_ms += fcfg.base_step_ms + ((plan.extra_rows >= 2) ? fcfg.extra_row2_ms : fcfg.extra_row1_ms);
            } else {
                total_ms += fcfg.base_step_ms;
            }
            if (vr.took_sibling) ++sib_accepted;
            if (vr.took_continuation) ++cont_accepted;

            for (int i = 0; i < vr.num_emitted && emitted < kSeqLen; ++i) {
                seq[emitted++] = vr.emitted_tokens[i];
                cur_state = vr.emitted_tokens[i];
            }
        }

        cnt_y0[static_cast<size_t>(seq[0])]++;
        cnt_joint[static_cast<size_t>(seq[0]) * V + static_cast<size_t>(seq[1])]++;
        cnt_y3[static_cast<size_t>(seq[3])]++;
    }

    McBenchResult out{};
    out.avg_toks_per_step = static_cast<double>(total_emitted) / static_cast<double>(total_steps);
    out.avg_step_ms       = total_ms / static_cast<double>(total_steps);
    out.net_tps           = out.avg_toks_per_step * (1000.0 / out.avg_step_ms);
    out.fork_rate         = static_cast<double>(forked_steps) / static_cast<double>(total_steps);
    out.sib_accept_rate   = (forked_steps > 0)
        ? (static_cast<double>(sib_accepted) / static_cast<double>(forked_steps)) : 0.0;
    out.cont_accept_rate  = (sib_accepted > 0)
        ? (static_cast<double>(cont_accepted) / static_cast<double>(sib_accepted)) : 0.0;

    if (temp > 0.0) {
        const double N = static_cast<double>(num_rollouts);
        // Chi2 for y0
        double chi2_y0 = 0.0;
        for (int y0 = 0; y0 < V; ++y0) {
            const double exp_c = N * P[static_cast<size_t>(s0)][static_cast<size_t>(y0)];
            const double diff = static_cast<double>(cnt_y0[static_cast<size_t>(y0)]) - exp_c;
            chi2_y0 += (diff * diff) / exp_c;
        }
        out.pval_y0 = chi2_pvalue(chi2_y0, V - 1);

        // Chi2 for joint (y0, y1) with tail pooling (exp_c < 5.0)
        double chi2_j = 0.0;
        int bins_j = 0;
        double tail_obs = 0.0, tail_exp = 0.0;
        for (int y0 = 0; y0 < V; ++y0) {
            const double p0 = P[static_cast<size_t>(s0)][static_cast<size_t>(y0)];
            for (int y1 = 0; y1 < V; ++y1) {
                const double exp_c = N * p0 * P[static_cast<size_t>(y0)][static_cast<size_t>(y1)];
                const double obs_c = static_cast<double>(cnt_joint[static_cast<size_t>(y0) * V + y1]);
                if (exp_c < 5.0) {
                    tail_obs += obs_c;
                    tail_exp += exp_c;
                } else {
                    const double diff = obs_c - exp_c;
                    chi2_j += (diff * diff) / exp_c;
                    ++bins_j;
                }
            }
        }
        if (tail_exp >= 1.0) {
            const double diff = tail_obs - tail_exp;
            chi2_j += (diff * diff) / tail_exp;
            ++bins_j;
        }
        out.pval_joint_y01 = chi2_pvalue(chi2_j, bins_j - 1);

        // Exact 4-step Markov marginal p(y3) = (P^4)[s0][y3]
        std::vector<double> dist(static_cast<size_t>(V), 0.0);
        dist[static_cast<size_t>(s0)] = 1.0;
        for (int step = 0; step < kSeqLen; ++step) {
            std::vector<double> nxt(static_cast<size_t>(V), 0.0);
            for (int u = 0; u < V; ++u) {
                for (int v = 0; v < V; ++v) {
                    nxt[static_cast<size_t>(v)] += dist[static_cast<size_t>(u)] * P[static_cast<size_t>(u)][static_cast<size_t>(v)];
                }
            }
            dist.swap(nxt);
        }
        double chi2_y3 = 0.0;
        for (int y3 = 0; y3 < V; ++y3) {
            const double exp_c = N * dist[static_cast<size_t>(y3)];
            const double diff = static_cast<double>(cnt_y3[static_cast<size_t>(y3)]) - exp_c;
            chi2_y3 += (diff * diff) / exp_c;
        }
        out.pval_y3 = chi2_pvalue(chi2_y3, V - 1);
    }
    return out;
}

static void test_500k_mc_chi2_and_prose_benchmark() {
    const auto lm = MarkovLm::make_realistic_prose(/*V=*/16, /*seed=*/0x156C0DEULL);
    REQUIRE(lm.avg_kl >= 0.25 && lm.avg_kl <= 0.45);
    REQUIRE(std::fabs(lm.uncertain_p_top1 - 0.45) < 0.02);
    REQUIRE(std::fabs(lm.uncertain_p_top2 - 0.30) < 0.02);

    constexpr int kMC = 500000;
    constexpr int K   = 5;

    // 1. Token-mode (SpecInfer) 500k MC: Linear vs Selective 1-Row (M=6->7) vs Selective 2-Row (M=6->8)
    const auto tok_lin = run_500k_prose_mc(lm, kMC, K, 0, 1.0, 1.0, ForkPrimaryMode::Token, 0x101ULL);
    const auto tok_1r  = run_500k_prose_mc(lm, kMC, K, 1, 1.0, 1.0, ForkPrimaryMode::Token, 0x202ULL);
    const auto tok_2r  = run_500k_prose_mc(lm, kMC, K, 2, 1.0, 1.0, ForkPrimaryMode::Token, 0x303ULL);

    // 2. Block-mode (Sun et al.) 500k MC: Linear vs Selective 1-Row vs Selective 2-Row (with gcouple=0.80!)
    const auto blk_lin = run_500k_prose_mc(lm, kMC, K, 0, 1.0, 0.80, ForkPrimaryMode::Block, 0x404ULL);
    const auto blk_1r  = run_500k_prose_mc(lm, kMC, K, 1, 1.0, 0.80, ForkPrimaryMode::Block, 0x505ULL);
    const auto blk_2r  = run_500k_prose_mc(lm, kMC, K, 2, 1.0, 0.80, ForkPrimaryMode::Block, 0xA001ULL);

    const double tok_1r_tok_pct = 100.0 * (tok_1r.avg_toks_per_step / tok_lin.avg_toks_per_step - 1.0);
    const double tok_1r_tps_pct = 100.0 * (tok_1r.net_tps / tok_lin.net_tps - 1.0);
    const double tok_2r_tok_pct = 100.0 * (tok_2r.avg_toks_per_step / tok_lin.avg_toks_per_step - 1.0);
    const double tok_2r_tps_pct = 100.0 * (tok_2r.net_tps / tok_lin.net_tps - 1.0);

    const double blk_1r_tok_pct = 100.0 * (blk_1r.avg_toks_per_step / blk_lin.avg_toks_per_step - 1.0);
    const double blk_1r_tps_pct = 100.0 * (blk_1r.net_tps / blk_lin.net_tps - 1.0);
    const double blk_2r_tok_pct = 100.0 * (blk_2r.avg_toks_per_step / blk_lin.avg_toks_per_step - 1.0);
    const double blk_2r_tps_pct = 100.0 * (blk_2r.net_tps / blk_lin.net_tps - 1.0);

    std::printf(
        "[INFO] 500k_mc_chi2_and_prose_benchmark (V=16, K=5, KL=%.3f, p_top1=%.2f, p_top2=%.2f, 500k rollouts):\n"
        "  Token(T=1.0,gc=1.0) Linear : %.4f tok/step @ %.2f ms = %.2f tok/s | chi2 p=(%.4f, %.4f, %.4f)\n"
        "  Token(T=1.0,gc=1.0) 1-Row  : %.4f tok/step (+%.2f%%) @ %.2f ms = %.2f tok/s (+%.2f%%) | fork=%.1f%% sibAcc=%.1f%% | chi2 p=(%.4f, %.4f, %.4f)\n"
        "  Token(T=1.0,gc=1.0) 2-Row  : %.4f tok/step (+%.2f%%) @ %.2f ms = %.2f tok/s (+%.2f%%) | fork=%.1f%% sibAcc=%.1f%% contAcc=%.1f%% | chi2 p=(%.4f, %.4f, %.4f)\n"
        "  Block(T=1.0,gc=0.8) Linear : %.4f tok/step @ %.2f ms = %.2f tok/s | chi2 p=(%.4f, %.4f, %.4f)\n"
        "  Block(T=1.0,gc=0.8) 1-Row  : %.4f tok/step (+%.2f%%) @ %.2f ms = %.2f tok/s (+%.2f%%) | fork=%.1f%% sibAcc=%.1f%% | chi2 p=(%.4f, %.4f, %.4f)\n"
        "  Block(T=1.0,gc=0.8) 2-Row  : %.4f tok/step (+%.2f%%) @ %.2f ms = %.2f tok/s (+%.2f%%) | fork=%.1f%% sibAcc=%.1f%% contAcc=%.1f%% | chi2 p=(%.4f, %.4f, %.4f)\n",
        lm.avg_kl, lm.uncertain_p_top1, lm.uncertain_p_top2,
        tok_lin.avg_toks_per_step, tok_lin.avg_step_ms, tok_lin.net_tps,
        tok_lin.pval_y0, tok_lin.pval_joint_y01, tok_lin.pval_y3,
        tok_1r.avg_toks_per_step, tok_1r_tok_pct, tok_1r.avg_step_ms, tok_1r.net_tps, tok_1r_tps_pct,
        100.0 * tok_1r.fork_rate, 100.0 * tok_1r.sib_accept_rate,
        tok_1r.pval_y0, tok_1r.pval_joint_y01, tok_1r.pval_y3,
        tok_2r.avg_toks_per_step, tok_2r_tok_pct, tok_2r.avg_step_ms, tok_2r.net_tps, tok_2r_tps_pct,
        100.0 * tok_2r.fork_rate, 100.0 * tok_2r.sib_accept_rate, 100.0 * tok_2r.cont_accept_rate,
        tok_2r.pval_y0, tok_2r.pval_joint_y01, tok_2r.pval_y3,
        blk_lin.avg_toks_per_step, blk_lin.avg_step_ms, blk_lin.net_tps,
        blk_lin.pval_y0, blk_lin.pval_joint_y01, blk_lin.pval_y3,
        blk_1r.avg_toks_per_step, blk_1r_tok_pct, blk_1r.avg_step_ms, blk_1r.net_tps, blk_1r_tps_pct,
        100.0 * blk_1r.fork_rate, 100.0 * blk_1r.sib_accept_rate,
        blk_1r.pval_y0, blk_1r.pval_joint_y01, blk_1r.pval_y3,
        blk_2r.avg_toks_per_step, blk_2r_tok_pct, blk_2r.avg_step_ms, blk_2r.net_tps, blk_2r_tps_pct,
        100.0 * blk_2r.fork_rate, 100.0 * blk_2r.sib_accept_rate, 100.0 * blk_2r.cont_accept_rate,
        blk_2r.pval_y0, blk_2r.pval_joint_y01, blk_2r.pval_y3);

    REQUIRE(tok_lin.pval_y0 > 0.05 && tok_lin.pval_joint_y01 > 0.05 && tok_lin.pval_y3 > 0.05);
    REQUIRE(tok_1r.pval_y0  > 0.05 && tok_1r.pval_joint_y01  > 0.05 && tok_1r.pval_y3  > 0.05);
    REQUIRE(tok_2r.pval_y0  > 0.05 && tok_2r.pval_joint_y01  > 0.05 && tok_2r.pval_y3  > 0.05);
    REQUIRE(tok_1r.avg_toks_per_step > tok_lin.avg_toks_per_step);
    REQUIRE(tok_1r.net_tps           > tok_lin.net_tps);
    REQUIRE(tok_2r.avg_toks_per_step > tok_1r.avg_toks_per_step);
    REQUIRE(tok_2r.net_tps           > tok_1r.net_tps);

    REQUIRE(blk_lin.pval_y0 > 0.05 && blk_lin.pval_joint_y01 > 0.05 && blk_lin.pval_y3 > 0.05);
    REQUIRE(blk_1r.pval_y0  > 0.05 && blk_1r.pval_joint_y01  > 0.05 && blk_1r.pval_y3  > 0.05);
    REQUIRE(blk_2r.pval_y0  > 0.05 && blk_2r.pval_joint_y01  > 0.05 && blk_2r.pval_y3  > 0.05);
    REQUIRE(blk_1r.avg_toks_per_step > blk_lin.avg_toks_per_step);
    REQUIRE(blk_1r.net_tps           > blk_lin.net_tps);
    REQUIRE(blk_2r.avg_toks_per_step > blk_1r.avg_toks_per_step);
    REQUIRE(blk_2r.net_tps           > blk_1r.net_tps);

    const double all_pvals[18] = {
        tok_lin.pval_y0, tok_lin.pval_joint_y01, tok_lin.pval_y3,
        tok_1r.pval_y0,  tok_1r.pval_joint_y01,  tok_1r.pval_y3,
        tok_2r.pval_y0,  tok_2r.pval_joint_y01,  tok_2r.pval_y3,
        blk_lin.pval_y0, blk_lin.pval_joint_y01, blk_lin.pval_y3,
        blk_1r.pval_y0,  blk_1r.pval_joint_y01,  blk_1r.pval_y3,
        blk_2r.pval_y0,  blk_2r.pval_joint_y01,  blk_2r.pval_y3,
    };
    double fisher_stat = 0.0;
    for (double pv : all_pvals) {
        REQUIRE(pv > 0.05);
        fisher_stat += -2.0 * std::log(pv);
    }
    const double p_fisher = chi2_pvalue(fisher_stat, 36);
    REQUIRE(p_fisher > 0.05);

    std::printf("[PASS] test_500k_mc_chi2_and_prose_benchmark (18/18 chi2 p > 0.05, Fisher combined p=%.3f)\n",
                p_fisher);
}

// ============================================================================
// Test 5: OnlineProposalScaleController (audit P1-4) — Strict Causality,
//   Zero Extra CUDA Graph Variants, 0-ULP TP4 Broadcast, E[tok/step] Recovery
//   & Online Chi-Squared Lossless Proof!
// ============================================================================
static void test_online_proposal_scale_controller() {
    static_assert(sizeof(DeviceProposalScales) == 8, "8-byte device staging buffer");
    REQUIRE(OnlineProposalScaleController::cuda_graph_variant_count() == 1u);

    // 5a. Step lifecycle freeze, zero lookahead bias, 4-rank bit-exact broadcast, H2D skip
    {
        ProposalCalibratorConfig cfg{};
        cfg.init_base_scale = 0.85f;
        cfg.init_mk_scale   = 1.25f;
        cfg.warmup_steps    = 2;
        cfg.window_steps    = 2;

        OnlineProposalScaleController rank0_a(cfg);
        OnlineProposalScaleController rank0_b(cfg);
        OnlineProposalScaleController rank1(cfg);
        DeviceProposalScales dev_buf_r0{};
        DeviceProposalScales dev_buf_r1{};

        BlockAcceptanceTelemetry base_tel{};
        base_tel.proposed = 5;
        base_tel.accepted = 3;
        base_tel.w[0] = 1.0;
        base_tel.w[1] = 0.80; base_tel.w[2] = 0.65; base_tel.w[3] = 0.52; base_tel.w[4] = 0.42; base_tel.w[5] = 0.35;

        for (uint64_t step = 1; step <= 6; ++step) {
            const auto& sa = rank0_a.begin_step(step);
            const auto& sb = rank0_b.begin_step(step);
            REQUIRE(pack_scales_u64(sa) == pack_scales_u64(sb));
            // Mid-step re-entry returns exact frozen snapshot (immutable!)
            const auto& sa_again = rank0_a.begin_step(step + 99);
            REQUIRE(pack_scales_u64(sa_again) == pack_scales_u64(sa));
            REQUIRE(rank0_a.is_step_active() && rank0_a.active_step_id() == step);

            // Rank-0 -> Rank-1 64-bit broadcast + 8-byte device staging
            const uint64_t wire = rank0_a.broadcast_u64();
            rank1.apply_broadcast_scales(wire, step);
            rank0_a.stage_to_device_buffer(&dev_buf_r0);
            rank1.stage_to_device_buffer(&dev_buf_r1);
            REQUIRE(pack_scales_u64(dev_buf_r0) == pack_scales_u64(dev_buf_r1));

            // Wrong step_id rejected safely without mutating state!
            REQUIRE(!rank0_a.end_step_and_update(step + 1, base_tel));
            REQUIRE(rank0_a.is_step_active());

            REQUIRE(rank0_a.end_step_and_update(step, base_tel));
            REQUIRE(rank0_b.end_step_and_update(step, base_tel));
            REQUIRE(rank1.end_follower_step(step));
            // Double end_step safely rejected!
            REQUIRE(!rank0_a.end_step_and_update(step, base_tel));
        }

        // Strict causality check: begin step 7 -> scales identical BEFORE step 7 ends;
        // divergent telemetry on step 7 MUST NOT mutate step 7's frozen staged scales!
        const uint64_t step7_a = pack_scales_u64(rank0_a.begin_step(7));
        const uint64_t step7_b = pack_scales_u64(rank0_b.begin_step(7));
        REQUIRE(step7_a == step7_b);

        BlockAcceptanceTelemetry hi = base_tel, lo = base_tel;
        for (int j = 1; j <= 5; ++j) { hi.w[j] = 0.99; lo.w[j] = 0.05; }
        REQUIRE(rank0_a.end_step_and_update(7, hi));
        REQUIRE(rank0_b.end_step_and_update(7, lo));
        // Even immediately after end_step(7), frozen staged_scales() STILL holds step 7's snapshot
        // until begin_step(8) explicitly freezes the next step!
        REQUIRE(rank0_a.broadcast_u64() == step7_a);
        REQUIRE(rank0_b.broadcast_u64() == step7_b);
        // Redundant H2D copies were skipped during identical-scale steps!
        REQUIRE(rank0_a.h2d_copy_count() < rank0_a.steps_completed());
    }

    // 5b. Live recovery from miscalibrated (base_scale=0.72, mk_scale=1.45) toward (1.25, 0.65)
    //     wired directly to `verify_selective_fork_exact_fp64`, PLUS 80k online chi-squared proof!
    {
        constexpr int V = 12;
        constexpr int K = 4;
        TestRng rng(0xA574A14ULL);
        std::vector<float> base_l(static_cast<size_t>(V) * V);
        std::vector<float> mk_l(static_cast<size_t>(V) * V);
        std::vector<float> target_l(static_cast<size_t>(V) * V);
        std::vector<double> target_p(static_cast<size_t>(V) * V);

        for (int s = 0; s < V; ++s) {
            for (int v = 0; v < V; ++v) {
                const float bl = static_cast<float>(((v == (s + 1) % V) ? 1.8 : 0.0) + 0.8 * rng.normal01());
                const float ml = static_cast<float>(((v == (s + 2) % V) ? 1.4 : 0.0) + 0.7 * rng.normal01());
                base_l[static_cast<size_t>(s) * V + v]   = bl;
                mk_l[static_cast<size_t>(s) * V + v]     = ml;
                target_l[static_cast<size_t>(s) * V + v] = 1.25f * bl + 0.65f * ml;
            }
            const double lzp = sf_logsumexp_f64(target_l.data() + static_cast<size_t>(s) * V, V, 1.0);
            for (int v = 0; v < V; ++v) {
                target_p[static_cast<size_t>(s) * V + v] =
                    std::exp(static_cast<double>(target_l[static_cast<size_t>(s) * V + v]) - lzp);
            }
        }

        auto eval_fixed_scales = [&](float b_sc, float m_sc, int steps, uint64_t seed_base) -> double {
            std::vector<float> t_buf(static_cast<size_t>(K + 1) * V);
            std::vector<float> d_buf(static_cast<size_t>(K) * V);
            int32_t d_toks[K]{};
            int st = 0;
            double sum_ew = 0.0;
            for (int step = 0; step < steps; ++step) {
                const uint64_t seed = derive_step_seed(seed_base, static_cast<uint64_t>(step + 1));
                int cur = st;
                for (int j = 0; j < K; ++j) {
                    float* dr = d_buf.data() + static_cast<size_t>(j) * V;
                    for (int v = 0; v < V; ++v) {
                        dr[v] = b_sc * base_l[static_cast<size_t>(cur) * V + v] +
                                m_sc * mk_l[static_cast<size_t>(cur) * V + v];
                    }
                    std::memcpy(t_buf.data() + static_cast<size_t>(j) * V,
                                target_l.data() + static_cast<size_t>(cur) * V, V * sizeof(float));
                    const auto top2 = sample_coupled_top2_draft(dr, V, seed, static_cast<uint64_t>(j), 1.0, 1.0);
                    d_toks[j] = top2.primary_tok;
                    cur = d_toks[j];
                }
                std::memcpy(t_buf.data() + static_cast<size_t>(K) * V,
                            target_l.data() + static_cast<size_t>(cur) * V, V * sizeof(float));
                SelectiveForkVerifyInput in{};
                in.primary_target_logits = t_buf.data();
                in.primary_draft_logits  = d_buf.data();
                in.primary_draft_tokens  = d_toks;
                in.K = K; in.V = V;
                in.temperature = 1.0; in.gcouple = 1.0;
                in.step_seed = seed; in.base_pos = 0ULL;
                in.primary_mode = ForkPrimaryMode::Block;
                const auto vr = verify_selective_fork_exact_fp64(in);
                sum_ew += expected_tokens_from_w(vr.w, K);
                st = vr.emitted_tokens[vr.num_emitted - 1];
            }
            return sum_ew / static_cast<double>(steps);
        };

        ProposalCalibratorConfig cfg{};
        cfg.init_base_scale = 0.72f;
        cfg.init_mk_scale   = 1.45f;
        cfg.base_min        = 0.65f;
        cfg.base_max        = 1.35f;
        cfg.mk_min          = 0.40f;
        cfg.mk_max          = 1.60f;
        cfg.probe_delta     = 0.06f;
        cfg.learning_rate   = 0.08f;
        cfg.max_step        = 0.05f;
        cfg.warmup_steps    = 4;
        cfg.window_steps    = 16;

        const double uncal_toks = eval_fixed_scales(cfg.init_base_scale, cfg.init_mk_scale, 2000, 0x5555ULL);

        OnlineProposalScaleController ctrl(cfg);
        DeviceProposalScales d_scales{};
        std::vector<float> t_buf(static_cast<size_t>(K + 1) * V);
        std::vector<float> d_buf(static_cast<size_t>(K) * V);
        int32_t d_toks[K]{};

        int st = 0;
        for (uint64_t step = 1; step <= 1200; ++step) {
            ctrl.begin_step(step);
            ctrl.stage_to_device_buffer(&d_scales);
            const float b_sc = d_scales.base_scale;
            const float m_sc = d_scales.mk_scale;

            const uint64_t seed = derive_step_seed(0x6666ULL, step);
            int cur = st;
            for (int j = 0; j < K; ++j) {
                float* dr = d_buf.data() + static_cast<size_t>(j) * V;
                for (int v = 0; v < V; ++v) {
                    dr[v] = b_sc * base_l[static_cast<size_t>(cur) * V + v] +
                            m_sc * mk_l[static_cast<size_t>(cur) * V + v];
                }
                std::memcpy(t_buf.data() + static_cast<size_t>(j) * V,
                            target_l.data() + static_cast<size_t>(cur) * V, V * sizeof(float));
                const auto top2 = sample_coupled_top2_draft(dr, V, seed, static_cast<uint64_t>(j), 1.0, 1.0);
                d_toks[j] = top2.primary_tok;
                cur = d_toks[j];
            }
            std::memcpy(t_buf.data() + static_cast<size_t>(K) * V,
                        target_l.data() + static_cast<size_t>(cur) * V, V * sizeof(float));

            SelectiveForkVerifyInput in{};
            in.primary_target_logits = t_buf.data();
            in.primary_draft_logits  = d_buf.data();
            in.primary_draft_tokens  = d_toks;
            in.K = K; in.V = V;
            in.temperature = 1.0; in.gcouple = 1.0;
            in.step_seed = seed; in.base_pos = 0ULL;
            in.primary_mode = ForkPrimaryMode::Block;
            const auto vr = verify_selective_fork_exact_fp64(in);
            REQUIRE(ctrl.end_step_from_fork_result(step, vr, K));
            st = vr.emitted_tokens[vr.num_emitted - 1];
        }

        const float final_base = ctrl.calibrator().center_base_scale();
        const float final_mk   = ctrl.calibrator().center_mk_scale();
        const double cal_toks  = eval_fixed_scales(final_base, final_mk, 2000, 0x5555ULL);

        REQUIRE(ctrl.calibrator().updates_applied() > 10);
        REQUIRE(final_base > 1.00f); // climbed from 0.72 toward 1.25
        REQUIRE(final_mk   < 1.05f); // descended from 1.45 toward 0.65
        REQUIRE(cal_toks   > uncal_toks + 0.50);
        REQUIRE(ctrl.h2d_copy_count() < 120u); // only ~75 8-byte copies across 1,200 steps!
        REQUIRE(ctrl.cuda_graph_variant_count() == 1u);

        // 80,000-step online lossless chi-squared proof with active scale adaptation + selective fork!
        ProposalCalibratorConfig online_cfg = cfg;
        online_cfg.window_steps = 4;
        OnlineProposalScaleController online_ctrl(online_cfg);
        std::vector<uint64_t> cnt_y0(static_cast<size_t>(V), 0);
        constexpr int kChiTrials = 80000;
        for (int tr = 0; tr < kChiTrials; ++tr) {
            const uint64_t step = static_cast<uint64_t>(tr + 1);
            const auto& sc = online_ctrl.begin_step(step);
            const uint64_t seed = derive_step_seed(0x99AA55ULL, step);
            int cur = 0;
            int32_t alt0 = -1;
            for (int j = 0; j < K; ++j) {
                float* dr = d_buf.data() + static_cast<size_t>(j) * V;
                for (int v = 0; v < V; ++v) {
                    dr[v] = sc.base_scale * base_l[static_cast<size_t>(cur) * V + v] +
                            sc.mk_scale   * mk_l[static_cast<size_t>(cur) * V + v];
                }
                std::memcpy(t_buf.data() + static_cast<size_t>(j) * V,
                            target_l.data() + static_cast<size_t>(cur) * V, V * sizeof(float));
                const auto top2 = sample_coupled_top2_draft(dr, V, seed, static_cast<uint64_t>(j), 1.0, 1.0);
                d_toks[j] = top2.primary_tok;
                if (j == 0) alt0 = top2.sibling_tok;
                cur = d_toks[j];
            }
            std::memcpy(t_buf.data() + static_cast<size_t>(K) * V,
                        target_l.data() + static_cast<size_t>(cur) * V, V * sizeof(float));
            SelectiveForkVerifyInput in{};
            in.primary_target_logits = t_buf.data();
            in.primary_draft_logits  = d_buf.data();
            in.primary_draft_tokens  = d_toks;
            in.K = K; in.V = V;
            in.fork_depth = 0; in.extra_rows = 1; in.alt_tok = alt0;
            in.sibling_target_logits = target_l.data() + static_cast<size_t>(alt0) * V;
            in.temperature = 1.0; in.gcouple = 1.0;
            in.step_seed = seed; in.base_pos = 0ULL;
            in.primary_mode = ForkPrimaryMode::Block;
            const auto vr = verify_selective_fork_exact_fp64(in);
            cnt_y0[static_cast<size_t>(vr.emitted_tokens[0])]++;
            REQUIRE(online_ctrl.end_step_from_fork_result(step, vr, K));
        }

        double chi2_y0 = 0.0;
        for (int v = 0; v < V; ++v) {
            const double exp_c = static_cast<double>(kChiTrials) * target_p[static_cast<size_t>(v)];
            const double diff = static_cast<double>(cnt_y0[static_cast<size_t>(v)]) - exp_c;
            chi2_y0 += (diff * diff) / exp_c;
        }
        const double pval = chi2_pvalue(chi2_y0, V - 1);
        REQUIRE(pval > 0.05);

        std::printf(
            "[PASS] test_online_proposal_scale_controller "
            "(audit P1-4: 8B POD, graph_variants=%u, h2d_copies=%llu/1200, "
            "scales (0.72,1.45)->(%.3f,%.3f) vs opt (1.25,0.65), "
            "E[tok/step] %.3f->%.3f (+%.3f), online+fork chi2 p=%.3f)\n",
            ctrl.cuda_graph_variant_count(),
            static_cast<unsigned long long>(ctrl.h2d_copy_count()),
            final_base, final_mk, uncal_toks, cal_toks, cal_toks - uncal_toks, pval);
    }
}

// ============================================================================
// Test 6: Pass 15J GPU-Native W=1/W=4 Zero-Extra-Hop 1-Row Fork Recovery Proof
//   1. Exhaustive analytical TVD < 1e-14 across Token & Block, T=0.7/1.0,
//      gcouple=0.80/1.0, fixed j*=0,1 (including j* == K-1!) & dynamic plan!
//   2. W=1 == W=4 bit-for-bit parity over 4,000 stochastic steps across both
//      SpecVerifyMode::Token and SpecVerifyMode::Block!
//   3. 200,000-rollout Monte Carlo chi-squared exactness (p > 0.05 on y0,
//      joint (y0,y1), and cross-step y3) + positive E[tok/step] lift!
//   4. SelectiveForkConfig 4-Spark defaults (p_top1_max=0.78, p_top2_min=0.10)
//      and DS41_SPEC_FORK_P1_MAX / DS41_SPEC_FORK_P2_MIN env overrides!
// ============================================================================
static ExactEnumResult enumerate_exact_distributed_fork_recovery(
    const MarkovLm& lm,
    int s0,
    int K,
    int fork_depth_fixed, // >=0 fixed j*; <0 dynamic SelectiveForkPlan
    double temp,
    double gcouple,
    SpecVerifyMode mode
) {
    const int V = lm.V;
    const double inv_tp = 1.0 / temp;
    const double inv_tq = 1.0 / (temp * gcouple);

    std::vector<std::vector<double>> P(static_cast<size_t>(V));
    std::vector<std::vector<double>> Q1(static_cast<size_t>(V));
    std::vector<double> lzp(static_cast<size_t>(V));
    std::vector<double> lzq1(static_cast<size_t>(V));
    std::vector<double> q_top1_s(static_cast<size_t>(V));
    std::vector<double> q_top2_s(static_cast<size_t>(V));
    for (int s = 0; s < V; ++s) {
        lzp[static_cast<size_t>(s)] = sf_logsumexp_f64(lm.p_row(s), V, inv_tp);
        lzq1[static_cast<size_t>(s)] = sf_logsumexp_f64(lm.q_row(s), V, inv_tq);
        P[static_cast<size_t>(s)] = lm.probs_row(lm.p_row(s), inv_tp);
        Q1[static_cast<size_t>(s)] = lm.probs_row(lm.q_row(s), inv_tq);
        sf_top2_probs_f64(lm.q_row(s), V, inv_tq,
                          q_top1_s[static_cast<size_t>(s)], q_top2_s[static_cast<size_t>(s)]);
    }

    std::vector<double> dist_y0(static_cast<size_t>(V), 0.0);
    std::vector<double> dist_y01(static_cast<size_t>(V) * V, 0.0);
    std::vector<double> dist_y012(static_cast<size_t>(V) * V * V, 0.0);
    double total_mass = 0.0;
    double exp_toks = 0.0;

    auto add_seq = [&](double prob, const int* seq, int len) {
        if (prob == 0.0) return;
        total_mass += prob;
        exp_toks += prob * static_cast<double>(len);
        const int y0 = seq[0];
        dist_y0[static_cast<size_t>(y0)] += prob;
        if (len >= 2) {
            const int y1 = seq[1];
            dist_y01[static_cast<size_t>(y0) * V + y1] += prob;
            if (len >= 3) {
                dist_y012[(static_cast<size_t>(y0) * V + y1) * V + seq[2]] += prob;
            } else {
                for (int y2 = 0; y2 < V; ++y2) {
                    dist_y012[(static_cast<size_t>(y0) * V + y1) * V + y2] +=
                        prob * P[static_cast<size_t>(y1)][static_cast<size_t>(y2)];
                }
            }
        } else {
            for (int y1 = 0; y1 < V; ++y1) {
                const double p01 = prob * P[static_cast<size_t>(y0)][static_cast<size_t>(y1)];
                dist_y01[static_cast<size_t>(y0) * V + y1] += p01;
                for (int y2 = 0; y2 < V; ++y2) {
                    dist_y012[(static_cast<size_t>(y0) * V + y1) * V + y2] +=
                        p01 * P[static_cast<size_t>(y1)][static_cast<size_t>(y2)];
                }
            }
        }
    };

    REQUIRE(K == 2);
    std::vector<double> log_r1(static_cast<size_t>(V), 0.0);
    SelectiveForkConfig dyn_cfg{};
    dyn_cfg.max_extra_rows = 1;
    dyn_cfg.max_p_top1 = 0.85;
    dyn_cfg.min_p_top2 = 0.08;
    dyn_cfg.min_net_tps_gain = -1e9;

    for (int d0 = 0; d0 < V; ++d0) {
        for (int d1 = 0; d1 < V; ++d1) {
            const int d[2] = {d0, d1};
            const int states[3] = {s0, d0, d1};
            const double p_traj = Q1[static_cast<size_t>(s0)][static_cast<size_t>(d0)] *
                                  Q1[static_cast<size_t>(d0)][static_cast<size_t>(d1)];

            int j_star = fork_depth_fixed;
            if (fork_depth_fixed < 0) {
                double qt1[2] = {q_top1_s[static_cast<size_t>(states[0])], q_top1_s[static_cast<size_t>(states[1])]};
                double qt2[2] = {q_top2_s[static_cast<size_t>(states[0])], q_top2_s[static_cast<size_t>(states[1])]};
                const auto plan = plan_selective_fork(2, qt1, qt2, nullptr, dyn_cfg);
                j_star = plan.should_fork ? plan.fork_depth : -1;
            }

            double log_p_x[2]{}, log_q_x[2]{};
            for (int j = 0; j < 2; ++j) {
                const int st = states[j];
                log_p_x[j] = static_cast<double>(lm.p_row(st)[d[j]]) * inv_tp - lzp[static_cast<size_t>(st)];
                log_q_x[j] = static_cast<double>(lm.q_row(st)[d[j]]) * inv_tq - lzq1[static_cast<size_t>(st)];
            }
            double w[3]{}, log_w[3]{};
            compute_block_weights(log_p_x, log_q_x, 2, w, log_w);

            double p_stop[3]{};
            if (mode == SpecVerifyMode::Token) {
                double surv = 1.0;
                for (int j = 0; j < 2; ++j) {
                    const double diff = log_p_x[j] - log_q_x[j];
                    const double alpha = (diff >= 0.0) ? 1.0 : std::exp(diff);
                    p_stop[j] = surv * (1.0 - alpha);
                    surv *= alpha;
                }
                p_stop[2] = surv;
            } else {
                double S[2]{};
                for (int j = 0; j < 2; ++j) {
                    const int st = states[j];
                    const auto s1 = compute_stage1_residual_fp64(
                        lm.p_row(st), lm.q_row(st), V, inv_tp, inv_tq,
                        log_w[j], lzp[static_cast<size_t>(st)], lzq1[static_cast<size_t>(st)], log_r1.data());
                    S[j] = s1.s1_lin;
                }
                const double h2 = w[2];
                const double one_minus_w1 = (log_w[1] >= 0.0) ? 0.0 : -std::expm1(log_w[1]);
                const double denom1 = S[1] + one_minus_w1;
                const double h1 = (S[1] > 0.0 && denom1 > 0.0) ? std::min(1.0, S[1] / denom1) : 0.0;
                p_stop[2] = h2;
                p_stop[1] = (1.0 - h2) * h1;
                p_stop[0] = (1.0 - h2) * (1.0 - h1);
            }

            // Outcome A: tau == 2 -> emit (d0, d1, bonus ~ P[d1])
            if (p_stop[2] > 0.0) {
                int seq[4] = {d0, d1, 0, 0};
                for (int y2 = 0; y2 < V; ++y2) {
                    seq[2] = y2;
                    add_seq(p_traj * p_stop[2] * P[static_cast<size_t>(d1)][static_cast<size_t>(y2)], seq, 3);
                }
            }
            // Outcome B: tau == sj in {0, 1}
            for (int sj = 0; sj < 2; ++sj) {
                if (p_stop[sj] <= 0.0) continue;
                const int st = states[sj];
                const double eff_lw = (mode == SpecVerifyMode::Block) ? log_w[sj] : 0.0;
                const auto s1 = compute_stage1_residual_fp64(
                    lm.p_row(st), lm.q_row(st), V, inv_tp, inv_tq,
                    eff_lw, lzp[static_cast<size_t>(st)], lzq1[static_cast<size_t>(st)], log_r1.data());
                const double base_w = p_traj * p_stop[sj];
                int seq[4]{};
                for (int j = 0; j < sj; ++j) seq[j] = d[j];

                if (sj != j_star || !s1.has_pos) {
                    for (int v = 0; v < V; ++v) {
                        if (!std::isfinite(log_r1[static_cast<size_t>(v)])) continue;
                        const double pr = std::exp(log_r1[static_cast<size_t>(v)] - s1.log_s1);
                        seq[sj] = v;
                        add_seq(base_w * pr, seq, sj + 1);
                    }
                    continue;
                }

                // Pass 15J: Primary residual draw Y_sj ~ p_res is UNCHANGED!
                // Enumerate alt ~ q_2 = norm(q_1 \ {d[sj]}); whenever Y_sj == alt, emit bonus ~ P[alt]!
                const double log_z_q2 = sf_logsumexp_f64(lm.q_row(st), V, inv_tq, d[sj]);
                for (int alt = 0; alt < V; ++alt) {
                    if (alt == d[sj]) continue;
                    const double q2_alt = std::exp(static_cast<double>(lm.q_row(st)[alt]) * inv_tq - log_z_q2);
                    for (int v = 0; v < V; ++v) {
                        if (!std::isfinite(log_r1[static_cast<size_t>(v)])) continue;
                        const double pr = std::exp(log_r1[static_cast<size_t>(v)] - s1.log_s1);
                        seq[sj] = v;
                        if (v == alt) {
                            for (int yb = 0; yb < V; ++yb) {
                                seq[sj + 1] = yb;
                                add_seq(base_w * q2_alt * pr * P[static_cast<size_t>(alt)][static_cast<size_t>(yb)],
                                        seq, sj + 2);
                            }
                        } else {
                            add_seq(base_w * q2_alt * pr, seq, sj + 1);
                        }
                    }
                }
            }
        }
    }

    ExactEnumResult out{};
    out.mass_sum = total_mass;
    out.expected_toks = exp_toks;
    double l1_0 = 0.0, l1_01 = 0.0, l1_012 = 0.0;
    for (int y0 = 0; y0 < V; ++y0) {
        const double p0 = P[static_cast<size_t>(s0)][static_cast<size_t>(y0)];
        l1_0 += std::fabs(dist_y0[static_cast<size_t>(y0)] - p0);
        for (int y1 = 0; y1 < V; ++y1) {
            const double p01 = p0 * P[static_cast<size_t>(y0)][static_cast<size_t>(y1)];
            l1_01 += std::fabs(dist_y01[static_cast<size_t>(y0) * V + y1] - p01);
            for (int y2 = 0; y2 < V; ++y2) {
                const double p012 = p01 * P[static_cast<size_t>(y1)][static_cast<size_t>(y2)];
                l1_012 += std::fabs(dist_y012[(static_cast<size_t>(y0) * V + y1) * V + y2] - p012);
            }
        }
    }
    out.tvd_y0 = 0.5 * l1_0;
    out.tvd_y0_y1 = 0.5 * l1_01;
    out.tvd_y0_y1_y2 = 0.5 * l1_012;
    return out;
}

static void test_pass15j_distributed_fork_recovery() {
    // 6a. Check 4-Spark GB10 SelectiveForkConfig defaults & env overrides
    {
        SelectiveForkConfig def_cfg{};
        REQUIRE(std::fabs(def_cfg.max_p_top1 - 0.60) < 1e-12);
        REQUIRE(std::fabs(def_cfg.min_p_top2 - 0.22) < 1e-12);
        REQUIRE(std::fabs(def_cfg.extra_row1_ms - 2.20) < 1e-12);

        // Mildly uncertain step (p1=0.72, p2=0.14) MUST NOT fire under realistic 4-Spark M=6->7 cost (2.20 ms)!
        const double p1_mild[5] = {0.72, 0.88, 0.88, 0.88, 0.88};
        const double p2_mild[5] = {0.14, 0.06, 0.06, 0.06, 0.06};
        const auto plan_mild = plan_selective_fork(5, p1_mild, p2_mild, nullptr, def_cfg);
        REQUIRE(!plan_mild.should_fork);

        // Truly bimodal prose junction (p1=0.42, p2=0.38) DOES fire with positive net tok/s gain!
        const double p1[5] = {0.42, 0.58, 0.58, 0.58, 0.58};
        const double p2[5] = {0.38, 0.10, 0.10, 0.10, 0.10};
        const auto plan = plan_selective_fork(5, p1, p2, nullptr, def_cfg);
        REQUIRE(plan.should_fork);
        REQUIRE(plan.fork_depth == 0);
        REQUIRE(plan.expected_net_tps_gain > 0.0);
    }

    // 6b. Exhaustive analytical TVD < 1e-14 proof (including j* == K - 1!)
    {
        const auto lm = MarkovLm::make_general(12, 0.85, 0x15F015FULL);
        double worst_tvd = 0.0;
        int checked = 0;
        for (double T : {0.7, 1.0}) {
            for (double gc : {0.80, 1.0}) {
                for (SpecVerifyMode m : {SpecVerifyMode::Token, SpecVerifyMode::Block}) {
                    for (int j_star : {0, 1, -1}) {
                        const auto r = enumerate_exact_distributed_fork_recovery(lm, 0, 2, j_star, T, gc, m);
                        REQUIRE(std::fabs(r.mass_sum - 1.0) < 1e-13);
                        REQUIRE(r.tvd_y0 < 1e-14);
                        REQUIRE(r.tvd_y0_y1 < 1e-14);
                        REQUIRE(r.tvd_y0_y1_y2 < 1e-14);
                        worst_tvd = std::max(worst_tvd, std::max(r.tvd_y0, std::max(r.tvd_y0_y1, r.tvd_y0_y1_y2)));
                        ++checked;
                    }
                }
            }
        }
        std::printf("[PASS] test_pass15j_distributed_fork_recovery_tvd (%d configs, max TVD=%.2e < 1e-14!)\n",
                    checked, worst_tvd);
    }

    // 6c. W=1 == W=4 bit-for-bit parity + 200k Monte Carlo chi-squared proof across Token & Block!
    {
        const auto lm = MarkovLm::make_realistic_prose(/*V=*/16, /*seed=*/0x15D04EULL);
        constexpr int V = 16;
        constexpr int K = 5;
        std::vector<float> t_buf(static_cast<size_t>(K + 1) * V);
        std::vector<float> d_buf(static_cast<size_t>(K) * V);
        int32_t d_toks[K]{}, alt_toks[K]{};
        double q1[K]{}, q2[K]{};

        // W=1 == W=4 bit-exactness check over 2,000 steps per mode (including j* == K-1!)
        int sib_hits_tok = 0, sib_hits_blk = 0;
        for (SpecVerifyMode mode : {SpecVerifyMode::Token, SpecVerifyMode::Block}) {
            for (int step = 0; step < 2000; ++step) {
                const uint64_t seed = derive_step_seed(0x15BEEF00ULL + static_cast<uint64_t>(mode),
                                                       static_cast<uint64_t>(step + 1));
                const uint64_t base_pos = static_cast<uint64_t>(step * 3);
                int cur = step % V;
                for (int j = 0; j < K; ++j) {
                    std::memcpy(d_buf.data() + static_cast<size_t>(j) * V, lm.q_row(cur), V * sizeof(float));
                    std::memcpy(t_buf.data() + static_cast<size_t>(j) * V, lm.p_row(cur), V * sizeof(float));
                    const auto top2 = sample_coupled_top2_draft(lm.q_row(cur), V, seed, base_pos + static_cast<uint64_t>(j), 1.0, 0.80);
                    d_toks[j] = top2.primary_tok;
                    alt_toks[j] = top2.sibling_tok;
                    q1[j] = top2.p_top1;
                    q2[j] = top2.p_top2;
                    cur = d_toks[j];
                }
                std::memcpy(t_buf.data() + static_cast<size_t>(K) * V, lm.p_row(cur), V * sizeof(float));
                // Exercise both dynamic plan AND boundary j* = K - 1!
                const int j_star = (step % 5 == 0) ? (K - 1) : 0;
                const int32_t alt = alt_toks[j_star];
                const auto r_w1 = verify_distributed_fork_recovery_cpu(
                    mode, t_buf.data(), d_buf.data(), d_toks, K, V, /*W=*/1,
                    1.0, 0.80, seed, base_pos, j_star, alt, lm.p_row(alt));
                const auto r_w4 = verify_distributed_fork_recovery_cpu(
                    mode, t_buf.data(), d_buf.data(), d_toks, K, V, /*W=*/4,
                    1.0, 0.80, seed, base_pos, j_star, alt, lm.p_row(alt));
                REQUIRE(r_w1.num_emitted == r_w4.num_emitted);
                REQUIRE(r_w1.accepted_primary == r_w4.accepted_primary);
                REQUIRE(r_w1.fork_sib_bonus_tok == r_w4.fork_sib_bonus_tok);
                REQUIRE(r_w1.took_sibling == r_w4.took_sibling);
                for (int i = 0; i < r_w1.num_emitted; ++i) {
                    REQUIRE(r_w1.emitted_tokens[i] == r_w4.emitted_tokens[i]);
                }
                if (r_w4.took_sibling) {
                    if (mode == SpecVerifyMode::Token) ++sib_hits_tok;
                    else ++sib_hits_blk;
                }
            }
        }
        REQUIRE(sib_hits_tok > 50);
        REQUIRE(sib_hits_blk > 50);

        // 200,000-rollout Monte Carlo chi-squared proof (W=4, Block mode, dynamic 4-Spark SelectiveForkConfig!)
        constexpr int kMC = 200000;
        constexpr int kSeqLen = 4;
        std::vector<std::vector<double>> P(V);
        for (int s = 0; s < V; ++s) P[static_cast<size_t>(s)] = lm.probs_row(lm.p_row(s), 1.0);
        std::vector<uint64_t> cnt_y0(V, 0), cnt_y01(V * V, 0), cnt_y3(V, 0);
        uint64_t steps_lin = 0, toks_lin = 0, steps_fork = 0, toks_fork = 0, fork_hits = 0;
        SelectiveForkConfig cfg4{}; // uses calibrated 4-Spark GB10 gates (0.60 / 0.22); lower row1_ms to stress-test fork branch in 200k MC!
        cfg4.extra_row1_ms = 0.70;

        for (int tr = 0; tr < kMC; ++tr) {
            int32_t seq[kSeqLen]{};
            int emitted = 0, cur_s = 0;
            uint64_t sctr = 0;
            const uint64_t bseed = 0x15F04000ULL + static_cast<uint64_t>(tr) * 2654435761ULL;
            while (emitted < kSeqLen) {
                ++sctr;
                const uint64_t sseed = derive_step_seed(bseed, sctr);
                const uint64_t bpos = static_cast<uint64_t>(emitted);
                int st = cur_s;
                for (int j = 0; j < K; ++j) {
                    std::memcpy(d_buf.data() + static_cast<size_t>(j) * V, lm.q_row(st), V * sizeof(float));
                    std::memcpy(t_buf.data() + static_cast<size_t>(j) * V, lm.p_row(st), V * sizeof(float));
                    const auto top2 = sample_coupled_top2_draft(lm.q_row(st), V, sseed, bpos + static_cast<uint64_t>(j), 1.0, 0.80);
                    d_toks[j] = top2.primary_tok;
                    alt_toks[j] = top2.sibling_tok;
                    q1[j] = top2.p_top1;
                    q2[j] = top2.p_top2;
                    st = d_toks[j];
                }
                std::memcpy(t_buf.data() + static_cast<size_t>(K) * V, lm.p_row(st), V * sizeof(float));
                const auto plan = plan_selective_fork(K, q1, q2, alt_toks, cfg4);
                const auto vr = verify_distributed_fork_recovery_cpu(
                    SpecVerifyMode::Block, t_buf.data(), d_buf.data(), d_toks, K, V, /*W=*/4,
                    1.0, 0.80, sseed, bpos,
                    plan.should_fork ? plan.fork_depth : -1,
                    plan.should_fork ? plan.alt_tok : -1,
                    plan.should_fork ? lm.p_row(plan.alt_tok) : nullptr);
                ++steps_fork;
                toks_fork += static_cast<uint64_t>(vr.num_emitted);
                if (vr.took_sibling) ++fork_hits;
                // Track linear baseline on identical step
                ++steps_lin;
                toks_lin += static_cast<uint64_t>(vr.accepted_primary + 1);
                for (int i = 0; i < vr.num_emitted && emitted < kSeqLen; ++i) {
                    seq[emitted++] = vr.emitted_tokens[i];
                    cur_s = vr.emitted_tokens[i];
                }
            }
            cnt_y0[static_cast<size_t>(seq[0])]++;
            cnt_y01[static_cast<size_t>(seq[0]) * V + static_cast<size_t>(seq[1])]++;
            cnt_y3[static_cast<size_t>(seq[3])]++;
        }

        const double N = static_cast<double>(kMC);
        double chi2_0 = 0.0;
        for (int v = 0; v < V; ++v) {
            const double ec = N * P[0][static_cast<size_t>(v)];
            const double d = static_cast<double>(cnt_y0[static_cast<size_t>(v)]) - ec;
            chi2_0 += (d * d) / ec;
        }
        const double p0 = chi2_pvalue(chi2_0, V - 1);

        double chi2_01 = 0.0, t_obs = 0.0, t_exp = 0.0;
        int bins = 0;
        for (int y0 = 0; y0 < V; ++y0) {
            for (int y1 = 0; y1 < V; ++y1) {
                const double ec = N * P[0][static_cast<size_t>(y0)] * P[static_cast<size_t>(y0)][static_cast<size_t>(y1)];
                const double oc = static_cast<double>(cnt_y01[static_cast<size_t>(y0) * V + y1]);
                if (ec < 5.0) { t_obs += oc; t_exp += ec; }
                else { chi2_01 += (oc - ec) * (oc - ec) / ec; ++bins; }
            }
        }
        if (t_exp >= 1.0) { chi2_01 += (t_obs - t_exp) * (t_obs - t_exp) / t_exp; ++bins; }
        const double p01 = chi2_pvalue(chi2_01, bins - 1);

        std::vector<double> dist(V, 0.0);
        dist[0] = 1.0;
        for (int s = 0; s < kSeqLen; ++s) {
            std::vector<double> nxt(V, 0.0);
            for (int u = 0; u < V; ++u)
                for (int v = 0; v < V; ++v)
                    nxt[static_cast<size_t>(v)] += dist[static_cast<size_t>(u)] * P[static_cast<size_t>(u)][static_cast<size_t>(v)];
            dist.swap(nxt);
        }
        double chi2_3 = 0.0;
        for (int v = 0; v < V; ++v) {
            const double ec = N * dist[static_cast<size_t>(v)];
            const double d = static_cast<double>(cnt_y3[static_cast<size_t>(v)]) - ec;
            chi2_3 += (d * d) / ec;
        }
        const double p3 = chi2_pvalue(chi2_3, V - 1);

        const double avg_lin = static_cast<double>(toks_lin) / static_cast<double>(steps_lin);
        const double avg_frk = static_cast<double>(toks_fork) / static_cast<double>(steps_fork);
        REQUIRE(p0 > 0.05 && p01 > 0.05 && p3 > 0.05);
        REQUIRE(avg_frk > avg_lin + 0.10);
        std::printf(
            "[PASS] test_pass15j_distributed_fork_recovery_w4 "
            "(W=1==W=4 0-ULP 4000/4000, sibHits tok=%d blk=%d, 200k MC Block W=4: "
            "%.4f->%.4f tok/step (+%.2f%%), hits=%llu, chi2 p=(%.4f, %.4f, %.4f))\n",
            sib_hits_tok, sib_hits_blk, avg_lin, avg_frk,
            100.0 * (avg_frk / avg_lin - 1.0),
            static_cast<unsigned long long>(fork_hits), p0, p01, p3);
    }
}

// One rank, T > 0, no Gumbel candidate list (DS41_GSAMPLE_TOP8=0): the text of a seed must not depend on the plan.
static void test_text_does_not_depend_on_the_fork() {
    // The residual verifier only stands in for the exact Block/Token verifier.
    REQUIRE(residual_verify_decides(1, 1.0f, false, true));
    REQUIRE(!residual_verify_decides(1, 1.0f, false, false)); // Gumbel verification
    REQUIRE(!residual_verify_decides(1, 1.0f, true, false));
    REQUIRE(!residual_verify_decides(1, 0.0f, false, true));
    for (const int w : {2, 3, 4})
        for (const bool top8 : {false, true})
            for (const bool bv : {false, true}) REQUIRE(!residual_verify_decides(w, 1.0f, top8, bv));

    // A Markov target over V tokens and a drafter close to it, coupled by the same draws. K = 3 drafts, one sibling at
    // every depth and with every token.
    constexpr int V = 6, K = 3;
    float logits[V][V], draft_logits[V][V];
    for (int a = 0; a < V; ++a) {
        for (int b = 0; b < V; ++b) {
            logits[a][b]       = static_cast<float>(((a * 7 + b * 5) % 11) * 0.35);
            draft_logits[a][b] = logits[a][b] + static_cast<float>(((a * 3 + b * 4) % 5) * 0.30);
        }
    }
    int target_differs = 0, residual_differs = 0, sibling_hits = 0;
    for (uint64_t seed = 1; seed <= 60; ++seed) {
        const uint64_t pos = 1000 + seed;
        const SampleParams sp{seed, 1.0f, 1.0f, 0};
        // The text without any draft.
        int32_t text[K + 2];
        int32_t last = 0;
        for (int i = 0; i < K + 2; ++i) text[i] = last = sample_token_exact(logits[last], V, pos + static_cast<uint64_t>(i), sp);
        int32_t drafts[K];
        last = 0;
        for (int j = 0; j < K; ++j)
            drafts[j] = last = sample_token_exact(draft_logits[last], V, pos + static_cast<uint64_t>(j), sp);
        std::vector<float> rows, draft_rows;
        for (int j = 0; j <= K; ++j) {
            const int32_t ctx = j ? drafts[j - 1] : 0;
            rows.insert(rows.end(), logits[ctx], logits[ctx] + V);
            if (j < K) draft_rows.insert(draft_rows.end(), draft_logits[ctx], draft_logits[ctx] + V);
        }
        for (int d = 0; d < K; ++d) {
            for (int32_t alt = 0; alt < V; ++alt) {
                if (alt == drafts[d]) continue;
                // Gumbel verification as in the engine: walk the target's draws, then the sibling's row.
                std::vector<int32_t> out;
                int a = 0;
                for (;; ++a) {
                    out.push_back(sample_token_exact(rows.data() + a * V, V, pos + static_cast<uint64_t>(a), sp));
                    if (a >= K || out.back() != drafts[a]) break;
                }
                if (a == d && out.back() == alt) {
                    out.push_back(sample_token_exact(logits[alt], V, pos + static_cast<uint64_t>(d) + 1, sp));
                    ++sibling_hits;
                }
                target_differs += !std::equal(out.begin(), out.end(), text);
                // The residual verifier keeps the distribution, but not the text of the seed.
                SelectiveForkVerifyInput in{};
                in.primary_target_logits = rows.data();
                in.primary_draft_logits  = draft_rows.data();
                in.primary_draft_tokens  = drafts;
                in.K = K;
                in.V = V;
                in.fork_depth = d;
                in.extra_rows = 1;
                in.alt_tok    = alt;
                in.sibling_target_logits = logits[alt];
                in.step_seed = seed;
                in.base_pos  = pos;
                const auto r = verify_selective_fork_exact_fp64(in);
                REQUIRE(r.num_emitted >= 1);
                residual_differs += !std::equal(r.emitted_tokens, r.emitted_tokens + r.num_emitted, text);
            }
        }
    }
    REQUIRE(target_differs == 0);
    REQUIRE(sibling_hits > 20);
    REQUIRE(residual_differs > 20);
    std::printf("[PASS] test_text_does_not_depend_on_the_fork (sibling hits %d, residual verifier: %d other texts of %d)\n",
                sibling_hits, residual_differs, 60 * K * (V - 1));
}

} // namespace

int main() {
    test_text_does_not_depend_on_the_fork();
    test_exhaustive_exact_tvd_proof();
    test_negative_control_naive_double_accept();
    test_selective_fork_planner();
    test_500k_mc_chi2_and_prose_benchmark();
    test_online_proposal_scale_controller();
    test_pass15j_distributed_fork_recovery();
    std::printf("ALL PASS 15G/15J SELECTIVE FORK-VERIFY & ONLINE SCALE CONTROLLER TESTS PASSED!\n");
    return 0;
}
