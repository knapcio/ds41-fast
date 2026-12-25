#pragma once

#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_moe_tetris.hpp"
#include <cerrno>

namespace ds41::routing {

using Rate = top16_bayes::RenewalRate;
using Plan = ytree_p28a::YTreePlan;
using Cost = c1::ExpertTreeCost;
constexpr int max_rows = ytree_p28a::kMaxVerifyM;
constexpr int taps = moe_tetris::kNumTapLayers;
constexpr int64_t expert_bytes = 4499712; // OP120-11 minimum hybrid payload including offsets
constexpr int64_t bytes_per_second = 239000000000LL;
constexpr double expert_us = expert_bytes * double(kNumLayers) * 1e6 / bytes_per_second;
static_assert(kTopK == moe_tetris::kTopK && kNumRoutedExperts == moe_tetris::kNumExperts);
static_assert(max_rows == Cost::max_k + 1);

#ifdef __CUDACC__
#define DS41_CUT_HD __host__ __device__ inline
#else
#define DS41_CUT_HD inline
#endif

DS41_CUT_HD bool eligible(bool enabled, bool binv, bverify::SpecVerifyMode mode) noexcept {
    return enabled && binv && mode == bverify::SpecVerifyMode::Gumbel;
}

// The planner runs on rank 0. Its route history comes from the router taps of rank 0, which hold all 384
// experts at any world size, and the workers receive the finished tree.

inline bool routing_sam_chain_enabled() noexcept {
    const char* v = std::getenv("DS41_C1_ROUTING_SAM_CHAIN");
    return v && std::strcmp(v, "1") == 0;
}

// Default OFF (DS41_C1_ROUTING_SAM_CHAIN=0) to avoid appending unpriced SAM rows
// onto low-reach prose chains. When opted-in (=1), allow free Copy/SAM/TAGE-RAS
// extensions only when no neural pruning occurred (planned_k == neural_k) AND the
// tail reach probability meets the break-even threshold (default 0.22).
inline constexpr int sam_chain_k_limit(
    int planned_k, int neural_k, int m_max, int total_fork_rows,
    bool allow_unpruned_sam = false, double tail_reach = 1.0, double min_reach = 0.22
) noexcept {
    if (!allow_unpruned_sam || planned_k != neural_k || tail_reach < min_reach) {
        return planned_k;
    }
    const int rem = m_max - 1 - total_fork_rows;
    return planned_k > rem ? planned_k : rem;
}

inline bool greedy_adapt_k_enabled() noexcept {
    const char* v = std::getenv("DS41_C1_GREEDY_ADAPT_K");
    if (!v || v[0] == '\0') return true;
    return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// Wave-4 (`DS41_C1_DUAL_CONF_CUTOFF`, default 1 since v0.11.0):
// Dual-confidence speculative prefix cutoff (100% TVD=0 under Shared-Gumbel BINV=1).
// Computes C_j = prod_{i=0..j} clamp(conf_i, 0, 1) along the primary draft chain and
// stops extending the speculative tree at the first j >= 1 where BOTH:
//   C_j < c_thresh (DS41_C1_DUAL_CONF_C, default 0.20) AND
//   p1[j] < p_thresh (DS41_C1_DUAL_CONF_P, default 0.75).
// Depth 0 (the first draft token) is always preserved. Optional request-local
// temperature gate (`DS41_C1_DUAL_CONF_MAX_TEMP`, default 0.70; 0.0 = unrestricted):
// when > 0.0, activates only for `0 < temp <= max_temp` (preserving greedy T=0
// unchanged and bypassing high-temperature regimes such as T=1.0).
struct DualConfCutoffConfig {
    static constexpr double kDefaultCThresh  = 0.20;
    static constexpr double kDefaultPThresh  = 0.75;
    static constexpr double kDefaultMaxTemp  = 0.70; // 0.0 = unrestricted (no upper temp gate)
    static constexpr double kMaxValidTemp    = 10.0;

    bool   enabled  = false;
    double c_thresh = kDefaultCThresh;
    double p_thresh = kDefaultPThresh;
    double max_temp = kDefaultMaxTemp;

    static bool parse_bool(const char* v) noexcept {
        if (!v || !*v) return false;
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
               std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0;
    }

    static bool parse_enabled(const char* v) noexcept {
        if (!v || !*v) return true;
        return parse_bool(v);
    }

    static double parse_range(const char* v, double def, double lo, double hi) noexcept {
        if (!v || !*v) return def;
        char* end = nullptr;
        const double d = std::strtod(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(d) || d < lo || d > hi) return def;
        return d;
    }

    static double parse_prob(const char* v, double def) noexcept {
        return parse_range(v, def, 0.0, 1.0);
    }

    static double parse_max_temp(const char* v, double def = kDefaultMaxTemp) noexcept {
        return parse_range(v, def, 0.0, kMaxValidTemp);
    }

    void canonicalize() noexcept {
        c_thresh = static_cast<double>(std::llround(std::clamp(c_thresh, 0.0, 1.0) * 10000.0)) / 10000.0;
        p_thresh = static_cast<double>(std::llround(std::clamp(p_thresh, 0.0, 1.0) * 10000.0)) / 10000.0;
        max_temp = static_cast<double>(std::llround(std::clamp(max_temp, 0.0, kMaxValidTemp) * 10000.0)) / 10000.0;
    }

    static DualConfCutoffConfig from_env(double default_max_temp = kDefaultMaxTemp) noexcept {
        DualConfCutoffConfig cfg{};
        cfg.enabled  = parse_enabled(std::getenv("DS41_C1_DUAL_CONF_CUTOFF"));
        cfg.c_thresh = parse_prob(std::getenv("DS41_C1_DUAL_CONF_C"), kDefaultCThresh);
        cfg.p_thresh = parse_prob(std::getenv("DS41_C1_DUAL_CONF_P"), kDefaultPThresh);
        cfg.max_temp = parse_max_temp(std::getenv("DS41_C1_DUAL_CONF_MAX_TEMP"), default_max_temp);
        cfg.canonicalize();
        return cfg;
    }

    bool temp_eligible(float temp) const noexcept {
        if (!enabled) return false;
        if (max_temp <= 0.0) return true;
        // Tolerance 1e-6 ensures binary32 literals like 0.6f (~0.6000000238) match max_temp=0.60.
        return std::isfinite(temp) && temp > 0.0f && static_cast<double>(temp) <= max_temp + 1e-6;
    }

    uint64_t digest_u64() const noexcept {
        const uint64_t qc = static_cast<uint64_t>(std::llround(std::clamp(c_thresh, 0.0, 1.0) * 10000.0));
        const uint64_t qp = static_cast<uint64_t>(std::llround(std::clamp(p_thresh, 0.0, 1.0) * 10000.0));
        return 0x4443433100000000ULL | (static_cast<uint64_t>(enabled ? 1u : 0u) << 31) |
               ((qc & 0x7FFFu) << 16) | (qp & 0xFFFFu);
    }

    uint64_t max_temp_digest_u64() const noexcept {
        const uint64_t qt = static_cast<uint64_t>(std::llround(std::clamp(max_temp, 0.0, kMaxValidTemp) * 10000.0));
        return 0x44434D5400000000ULL | (qt & 0xFFFFFFFFULL);
    }
};

// Diagnostic-only opt-in (`DS41_W4_PRUNE_STATS`, default 0):
// Enables rank-0 Wave-4 provenance counters and periodic/shutdown summary logging.
// Keep 0 in production/timing runs for zero hot-path overhead.
inline bool env_w4_prune_stats_enabled() noexcept {
    return DualConfCutoffConfig::parse_bool(std::getenv("DS41_W4_PRUNE_STATS"));
}

// Returns surviving primary draft depth in [1..k_neural] (or k_neural unchanged when
// disabled, k_neural <= 1, or any conf[j]/p1[j] in [0, k_neural) is unavailable,
// negative, or non-finite). Sets *invalid_out = true iff enabled && k_neural > 1 and
// an input pointer/element failed prevalidation.
inline int dual_conf_prefix_limit(
    int k_neural,
    const float* draft_confs,
    const double* p1,
    const DualConfCutoffConfig& cfg,
    bool* invalid_out = nullptr
) noexcept {
    if (invalid_out) *invalid_out = false;
    if (!cfg.enabled || k_neural <= 1) return k_neural;
    if (!draft_confs || !p1) {
        if (invalid_out) *invalid_out = true;
        return k_neural;
    }
    // Prevalidate the full neural vector so any negative/NaN sentinel at any depth
    // triggers a clean no-cut fallback rather than silently converting to 0.0.
    for (int j = 0; j < k_neural; ++j) {
        if (!std::isfinite(draft_confs[j]) || draft_confs[j] < 0.0f ||
            !std::isfinite(p1[j]) || p1[j] < 0.0) {
            if (invalid_out) *invalid_out = true;
            return k_neural;
        }
    }
    double c_prod = std::clamp(static_cast<double>(draft_confs[0]), 0.0, 1.0);
    for (int j = 1; j < k_neural; ++j) {
        c_prod *= std::clamp(static_cast<double>(draft_confs[j]), 0.0, 1.0);
        const double pj = std::clamp(p1[j], 0.0, 1.0);
        if (c_prod < cfg.c_thresh && pj < cfg.p_thresh) {
            return j;
        }
    }
    return k_neural;
}

// Opt-in (`DS41_C1_C2T_CALIB`, default 0):
// 30-parameter C2T logistic acceptance calibrator (120 bytes of static float32 weights,
// sub-microsecond CPU, 0 GPU FLOPs, TVD=0 and BINV=1 deterministic under Shared-Gumbel).
// Calibrates T > 0 conditional primary (13 weights), fork-1/fork-2 (13 weights), and
// first-continuation (4 weights, evaluated on the archived primary-depth j0+1 proxy and
// capped against the pre-C2T Markov posterior) probabilities fed into the C1 tree planner.
// Fitted with L2=10.0 logistic regression on x2+x1s C1 traces (32,231 steps, 59,552 reached
// primary rows, 30,646 fork rows, 1,330 continuation rows; 5-fold LFO-CV validated).
// Greedy T = 0 paths are never touched. Intentional parity refinement vs offline Python:
// exact zero fork posteriors (absent/duplicate siblings) remain 0.0 rather than receiving
// ~2e-4 sigmoid mass.
struct C2TWeights {
    static constexpr int kNumPrim = 13;
    static constexpr int kNumFork = 13;
    static constexpr int kNumCont = 4;
    static constexpr int kTotalParams = kNumPrim + kNumFork + kNumCont;

    float w_prim[kNumPrim];
    float w_fork[kNumFork];
    float w_cont[kNumCont];
};
static_assert(sizeof(C2TWeights) == C2TWeights::kTotalParams * sizeof(float) &&
              sizeof(C2TWeights) == 120u,
              "C2TWeights must be exactly 30 float32 parameters (120 bytes)");

inline constexpr C2TWeights kDefaultC2TWeights = {
    // w_prim[13]: [1, logit(p1), p1, H3, conf, logit(conf), log(cum_conf), log(cum_p1),
    //              j==0, j==1, j==2, j>=3, temp>=0.9]
    {
        -1.07903314f,  0.527765393f,  0.510587692f, -0.0693477169f,
         0.0782000944f, 0.427225202f, -0.0919632688f, 0.0737504736f,
        -0.0994672626f, 0.0399399698f, 0.015763076f,  0.0335374326f,
         0.928395629f
    },
    // w_fork[13]: [1, logit(pf), pf, p1, H3, conf, log(cum_conf), log(cum_p1),
    //              j==0, j==1, j>=2, rank==2, temp>=0.9]
    {
        -0.444600105f,  0.729203165f,  0.673511744f, -0.220547557f,
        -0.191840738f,  0.402101398f,  0.161540851f, -0.0835440904f,
        -0.191131592f,  0.0289969612f, 0.147013783f,  0.00271219271f,
        -0.0195955914f
    },
    // w_cont[4]: [1, logit(cp), cp, float(j0)]
    {
         0.43162033f,  0.231731579f, -0.250366181f,  0.0822938383f
    }
};

struct C2TCalibratorConfig {
    static constexpr double kDefaultMaxTemp  = 0.70; // 0.0 = unrestricted (no upper temp gate)
    static constexpr double kMinPositiveTemp = 0.0001; // smallest positive 1e-4 quantum (never collapses to 0.0)
    static constexpr double kMaxValidTemp    = 10.0;

    bool   enabled  = false;
    double max_temp = kDefaultMaxTemp;

    // Optional request-local upper temperature gate (`DS41_C1_C2T_MAX_TEMP`, default 0.70):
    //   unset / empty / invalid / negative -> `def` (0.70)
    //   explicit 0.0 or > kMaxValidTemp    -> 0.0 (unrestricted, enables T=1.0 calibration)
    //   in (0.0, kMaxValidTemp]            -> active upper temperature cap (floored at kMinPositiveTemp)
    static double parse_max_temp(const char* v, double def = kDefaultMaxTemp) noexcept {
        if (!v || !*v) return def;
        errno = 0;
        char* end = nullptr;
        const double d = std::strtod(v, &end);
        if (end == v || *end != '\0' || !std::isfinite(d) || d < 0.0 || std::signbit(d)) {
            return def;
        }
        if (d == 0.0) {
            // Positive numeric underflow (e.g. "1e-400") sets ERANGE: preserve positive cap instead of unrestricted 0.0.
            return (errno == ERANGE) ? kMinPositiveTemp : 0.0;
        }
        if (d > kMaxValidTemp) return 0.0;
        return (d < kMinPositiveTemp) ? kMinPositiveTemp : d;
    }

    static double normalized_max_temp(double raw) noexcept {
        if (!std::isfinite(raw) || raw <= 0.0 || raw > kMaxValidTemp) return 0.0;
        const double clamped = (raw < kMinPositiveTemp) ? kMinPositiveTemp : raw;
        const long long q = std::max<long long>(1LL, std::llround(clamped * 10000.0));
        return static_cast<double>(q) / 10000.0;
    }

    void canonicalize() noexcept {
        max_temp = normalized_max_temp(max_temp);
    }

    static C2TCalibratorConfig from_env(double default_max_temp = kDefaultMaxTemp) noexcept {
        C2TCalibratorConfig cfg{};
        cfg.enabled  = DualConfCutoffConfig::parse_bool(std::getenv("DS41_C1_C2T_CALIB"));
        cfg.max_temp = parse_max_temp(std::getenv("DS41_C1_C2T_MAX_TEMP"), default_max_temp);
        cfg.canonicalize();
        return cfg;
    }

    // Greedy T <= 0 is never calibrated. When max_temp > 0, activates only for
    // 0 < temp <= max_temp (with 1e-6 tolerance for binary32 literals like 0.7f).
    bool temp_eligible(float temp) const noexcept {
        if (!enabled || !std::isfinite(temp) || temp <= 0.0f) return false;
        const double cap = normalized_max_temp(max_temp);
        if (cap <= 0.0) return true;
        return static_cast<double>(temp) <= cap + 1e-6;
    }

    // FNV-1a digest over enable tag + canonical max_temp + all 120 bytes of static float32 weights
    // (returns 0 when disabled so default OFF matches stock startup agreement bit-for-bit).
    uint64_t digest_u64(const C2TWeights& w = kDefaultC2TWeights) const noexcept {
        if (!enabled) return 0ULL;
        uint64_t h = 14695981039346656037ULL;
        auto mix_bytes = [&h](const void* ptr, size_t n) noexcept {
            const auto* b = static_cast<const uint8_t*>(ptr);
            for (size_t i = 0; i < n; ++i) {
                h ^= static_cast<uint64_t>(b[i]);
                h *= 1099511628211ULL;
            }
        };
        constexpr uint64_t kTag = 0x4332543100000002ULL; // "C2T1\x00\x00\x00\x02"
        const double norm_mt = normalized_max_temp(max_temp);
        const uint64_t q_max_temp = static_cast<uint64_t>(std::llround(norm_mt * 10000.0));
        mix_bytes(&kTag, sizeof(kTag));
        mix_bytes(&q_max_temp, sizeof(q_max_temp));
        mix_bytes(&w, sizeof(w));
        return h;
    }
};

inline double c2t_clamp01(double p) noexcept {
    return std::isfinite(p) ? std::clamp(p, 0.0, 1.0) : 0.0;
}

inline double c2t_logit(double p) noexcept {
    const double q = std::isfinite(p) ? std::clamp(p, 1e-5, 1.0 - 1e-5) : 1e-5;
    return std::log(q / (1.0 - q));
}

inline double c2t_sigmoid(double z) noexcept {
    if (!std::isfinite(z)) return 0.0;
    const double zc = std::clamp(z, -20.0, 20.0);
    return 1.0 / (1.0 + std::exp(-zc));
}

// Top-3 Bayes posterior entropy proxy (residual mass split uniformly over 13 remaining top-16 slots).
inline double c2t_entropy_proxy_3(double p1, double p2, double p3) noexcept {
    const double a = c2t_clamp01(p1);
    const double b = std::clamp(c2t_clamp01(p2), 0.0, std::max(0.0, 1.0 - a));
    const double c = std::clamp(c2t_clamp01(p3), 0.0, std::max(0.0, 1.0 - a - b));
    const double rem = std::max(0.0, 1.0 - a - b - c);
    double h = 0.0;
    if (a > 1e-9) h -= a * std::log(a);
    if (b > 1e-9) h -= b * std::log(b);
    if (c > 1e-9) h -= c * std::log(c);
    if (rem > 1e-9) h -= rem * std::log(rem / 13.0);
    return h;
}

// Calibrates conditional primary (p1) and fork-1/fork-2 (p2, p3) probabilities across
// neural draft depths j in [0, k_neural). Safe for in-place aliasing (out_* == in_*).
// Strictly skips greedy / non-positive / non-finite temperatures (returns false and
// preserves inputs untouched when temp <= 0.0f).
// Preserves exact 0.0 sentinels for absent/sanitized forks (in_p2 <= 0 or in_p3 <= 0).
inline bool c2t_calibrate_chain(
    int k_neural,
    float temp,
    const float* draft_confs,
    const double* in_p1,
    const double* in_p2,
    const double* in_p3,
    double* out_p1,
    double* out_p2,
    double* out_p3,
    const C2TWeights& w = kDefaultC2TWeights
) noexcept {
    if (k_neural <= 0 || !in_p1 || !out_p1 || !std::isfinite(temp) || temp <= 0.0f) {
        if (k_neural > 0) {
            if (in_p1 && out_p1 && out_p1 != in_p1) {
                for (int j = 0; j < k_neural; ++j) out_p1[j] = in_p1[j];
            }
            if (in_p2 && out_p2 && out_p2 != in_p2) {
                for (int j = 0; j < k_neural; ++j) out_p2[j] = in_p2[j];
            }
            if (in_p3 && out_p3 && out_p3 != in_p3) {
                for (int j = 0; j < k_neural; ++j) out_p3[j] = in_p3[j];
            }
        }
        return false;
    }

    // Single binary32 temperature boundary at exactly 0.9f (0.6f/0.7f -> 0.0; 0.9f/1.0f -> 1.0).
    const double temp_hi = (temp >= 0.9f) ? 1.0 : 0.0;
    double cum_cf = 1.0;
    double cum_p1 = 1.0;

    for (int j = 0; j < k_neural; ++j) {
        const double raw_p1 = c2t_clamp01(in_p1[j]);
        const double raw_p2 = in_p2 ? c2t_clamp01(in_p2[j]) : 0.0;
        const double raw_p3 = in_p3 ? c2t_clamp01(in_p3[j]) : 0.0;
        const double cf = (draft_confs && std::isfinite(draft_confs[j]) && draft_confs[j] >= 0.0f)
            ? std::clamp(static_cast<double>(draft_confs[j]), 0.0, 1.0)
            : raw_p1;

        cum_cf *= std::clamp(cf, 1e-4, 1.0);
        cum_p1 *= std::clamp(raw_p1, 1e-4, 1.0);

        const double h3 = c2t_entropy_proxy_3(raw_p1, raw_p2, raw_p3);
        const double log_ccf = std::log(std::max(1e-5, cum_cf));
        const double log_cp1 = std::log(std::max(1e-5, cum_p1));
        const double d0 = (j == 0) ? 1.0 : 0.0;
        const double d1 = (j == 1) ? 1.0 : 0.0;
        const double d2 = (j == 2) ? 1.0 : 0.0;
        const double d3p = (j >= 3) ? 1.0 : 0.0;
        const double d2p = (j >= 2) ? 1.0 : 0.0;

        const double zp =
            static_cast<double>(w.w_prim[0])
            + static_cast<double>(w.w_prim[1]) * c2t_logit(raw_p1)
            + static_cast<double>(w.w_prim[2]) * raw_p1
            + static_cast<double>(w.w_prim[3]) * h3
            + static_cast<double>(w.w_prim[4]) * cf
            + static_cast<double>(w.w_prim[5]) * c2t_logit(cf)
            + static_cast<double>(w.w_prim[6]) * log_ccf
            + static_cast<double>(w.w_prim[7]) * log_cp1
            + static_cast<double>(w.w_prim[8]) * d0
            + static_cast<double>(w.w_prim[9]) * d1
            + static_cast<double>(w.w_prim[10]) * d2
            + static_cast<double>(w.w_prim[11]) * d3p
            + static_cast<double>(w.w_prim[12]) * temp_hi;
        const double cal_p1 = c2t_sigmoid(zp);

        auto eval_fork = [&](double pf, double is_r2) noexcept -> double {
            const double zf =
                static_cast<double>(w.w_fork[0])
                + static_cast<double>(w.w_fork[1]) * c2t_logit(pf)
                + static_cast<double>(w.w_fork[2]) * pf
                + static_cast<double>(w.w_fork[3]) * raw_p1
                + static_cast<double>(w.w_fork[4]) * h3
                + static_cast<double>(w.w_fork[5]) * cf
                + static_cast<double>(w.w_fork[6]) * log_ccf
                + static_cast<double>(w.w_fork[7]) * log_cp1
                + static_cast<double>(w.w_fork[8]) * d0
                + static_cast<double>(w.w_fork[9]) * d1
                + static_cast<double>(w.w_fork[10]) * d2p
                + static_cast<double>(w.w_fork[11]) * is_r2
                + static_cast<double>(w.w_fork[12]) * temp_hi;
            return c2t_sigmoid(zf);
        };

        double cal_p2 = (raw_p2 > 0.0) ? eval_fork(raw_p2, 0.0) : 0.0;
        double cal_p3 = (raw_p3 > 0.0) ? eval_fork(raw_p3, 1.0) : 0.0;

        const double rem = std::max(0.0, 1.0 - cal_p1);
        const double fsum = cal_p2 + cal_p3;
        if (fsum > rem) {
            const double sc = rem / std::max(1e-9, fsum);
            cal_p2 *= sc;
            cal_p3 *= sc;
        }

        out_p1[j] = cal_p1;
        if (out_p2) out_p2[j] = cal_p2;
        if (out_p3) out_p3[j] = cal_p3;
    }
    return true;
}

// Exact 4-parameter C2T continuation logistic head (returns 0.0 for non-positive/non-finite cp).
inline double c2t_calibrate_cont(
    int fork_depth_j0,
    double cp,
    const C2TWeights& w = kDefaultC2TWeights
) noexcept {
    if (!std::isfinite(cp) || cp <= 0.0) return 0.0;
    const double p = std::clamp(cp, 0.0, 1.0);
    const double j0 = static_cast<double>(std::clamp(fork_depth_j0, 0, 7));
    const double zc =
        static_cast<double>(w.w_cont[0])
        + static_cast<double>(w.w_cont[1]) * c2t_logit(p)
        + static_cast<double>(w.w_cont[2]) * p
        + static_cast<double>(w.w_cont[3]) * j0;
    return c2t_sigmoid(zc);
}

// Runtime first-continuation guard: evaluates w_cont on the exact training feature
// (pre-C2T primary posterior at fork_depth_j0 + 1) and caps against both the raw
// Markov continuation posterior and the pre-C2T planner score so low-probability
// continuations are never inflated.
inline double c2t_calibrate_cont_guarded(
    int fork_depth_j0,
    double proxy_primary_p1_next,
    double raw_markov_cp,
    double pre_c2t_cp,
    const C2TWeights& w = kDefaultC2TWeights
) noexcept {
    if (!std::isfinite(pre_c2t_cp) || pre_c2t_cp <= 0.0) return 0.0;
    if (std::isfinite(raw_markov_cp) && raw_markov_cp <= 0.0) return 0.0;
    const double pre_clamped = std::clamp(pre_c2t_cp, 0.0, 1.0);
    const double upper = std::isfinite(raw_markov_cp)
        ? std::min(std::clamp(raw_markov_cp, 0.0, 1.0), pre_clamped)
        : pre_clamped;
    if (!std::isfinite(proxy_primary_p1_next) || proxy_primary_p1_next <= 0.0) {
        return upper;
    }
    const double cal = c2t_calibrate_cont(fork_depth_j0, proxy_primary_p1_next, w);
    return std::min(upper, cal);
}

// T=0.0 greedy C1 adaptive-K survival ratio pruner (0-ULP greedy exact,
// stateless & BINV=1 deterministic):
//   k* = arg max_{k in 0..k_neural} (1 + sum_{j=0}^{k-1} prod_{i<=j} p_i) / (19.0 + 3.0 * k)
inline int plan_greedy_adapt_k(int k_neural, const float* conf) noexcept {
    if (k_neural <= 0 || !conf) return 0;
    double best_rate = 1.0 / 19.0;
    int best_k = 0;
    double reach = 1.0;
    double emit = 1.0;
    for (int k = 1; k <= k_neural; ++k) {
        const float raw = conf[k - 1];
        const double p = std::isfinite(raw) ? std::clamp(static_cast<double>(raw), 0.0, 1.0) : 0.0;
        reach *= p;
        emit += reach;
        const double rate = emit / (19.0 + 3.0 * static_cast<double>(k));
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

// Opt-in v2 T=0.0 greedy adaptive-K pruner using measured v0.8.0 T(M=1..8) + KV floor delta
// (0-ULP greedy exact, strictly lossless, BINV=1 deterministic when plant_t_ms is null).
inline int plan_greedy_adapt_k_v2(
    int k_neural, const float* conf, const c1::TreeCostV2Config& cfg,
    double kv_delta_ms = 0.0, const double* plant_t_ms = nullptr
) noexcept {
    if (!cfg.enabled) return plan_greedy_adapt_k(k_neural, conf);
    if (k_neural <= 0 || !conf) return 0;
    const double kv_ms = (std::isfinite(kv_delta_ms) && kv_delta_ms > 0.0) ? kv_delta_ms : 0.0;
    const double t0 = std::max(1.0, cfg.primary_ms(0, plant_t_ms) + kv_ms);
    double best_rate = 1.0 / t0;
    int best_k = 0;
    double reach = 1.0;
    double emit = 1.0;
    for (int k = 1; k <= k_neural; ++k) {
        const float raw = conf[k - 1];
        const double p = std::isfinite(raw) ? std::clamp(static_cast<double>(raw), 0.0, 1.0) : 0.0;
        reach *= p;
        emit += reach;
        const double tk = std::max(1.0, cfg.primary_ms(k, plant_t_ms) + kv_ms);
        const double rate = emit / tk;
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

// Same-request chain prior, with a separate same-prefix sibling marginal.
// A continuation advances the prefix again. Never add MoE to an all-in price.
inline constexpr double prior(int k, int forks, int cont = 0,
                              double sibling_experts = Cost::sibling) noexcept {
    return Cost::union_size(k + cont) + forks * sibling_experts;
}

inline int64_t step_us(top16_bayes::RenewalCostUs prices, double experts, double us_per_expert = expert_us) noexcept {
    return std::max<int64_t>(0, prices.step_us(5, 0) - std::llround(us_per_expert * prior(5, 0)))
           + std::llround(us_per_expert * experts);
}

struct Routes {
    uint16_t ids[taps][kTopK]{};
};

// Direct-mapped, request-local. Only the INPUT token of a committed target
// row may train the predictor. A collision, partial tap or miss needs no I/O.
struct History {
    struct Entry { int token = -1; Routes routes; };
    Entry entries[64]{};

    const Routes* find(int token) const noexcept {
        if (token < 0) return nullptr;
        const auto& e = entries[token % 64];
        return e.token == token ? &e.routes : nullptr;
    }

    void commit(int token, const uint16_t ids[taps][kTopK], uint8_t mask) noexcept {
        if (token < 0 || !ids || mask != (1u << taps) - 1) return;
        for (int l = 0; l < taps; ++l) {
            moe_tetris::ExpertMask384 m;
            m.or_with_eids(ids[l]);
            if (m.popcount() != kTopK) return;
        }
        auto& e = entries[token % 64];
        e.token = token;
        std::memcpy(e.routes.ids, ids, sizeof e.routes.ids);
    }
};

// Correct only the known subset's prior. Shrink the four-tap estimate
// toward the cold model since even repeated tokens can change routes.
struct Union {
    moe_tetris::ExpertMask384 seen[taps]{};
    int known = 0, siblings = 0;

    void add(const Routes* r, bool sibling = false) noexcept {
        if (!r) return;
        for (int l = 0; l < taps; ++l) seen[l].or_with_eids(r->ids[l]);
        ++known;
        siblings += sibling;
    }

    void merge(const Union& other) noexcept {
        for (int l = 0; l < taps; ++l) seen[l].or_with(other.seen[l]);
        known += other.known;
        siblings += other.siblings;
    }

    double correction(double sibling_experts = Cost::sibling) const noexcept {
        if (known < 2) return 0.;
        int count = 0;
        for (const auto& m : seen) count += m.popcount();
        const int f = std::min(siblings, known - 1);
        return .25 * (double(count) / taps - prior(known - 1 - f, f, 0, sibling_experts));
    }
};

// A routing-specific price takes precedence. Preserve the existing global
// override when unset. Nonpositive selects local E/T unless a global rate exists.
inline Rate env_hurdle(Rate global) noexcept {
    const char* value = std::getenv("DS41_C1_ROUTING_HURDLE_TPS");
    if (value && *value) {
        if (std::strcmp(value, "auto") == 0) return global;
        char* end = nullptr;
        const double tps = std::strtod(value, &end);
        if (end != value && !*end && std::isfinite(tps) && tps <= 1000.) {
            return tps > 0. ? Rate::from(float(tps), 1000000) : global;
        }
    }
    return global.cost_us ? global : Rate::from(90.f, 1000000);
}

inline Rate routing_hurdle() noexcept {
    static const Rate rate = env_hurdle(ytree_p28a::global_rate());
    return rate;
}

struct Planner {
    int available = 0;
    c1::TreeBudget budget{};
    top16_bayes::RenewalCostUs prices = c1_dink::ProseCost::prices(1200);
    Rate hurdle = routing_hurdle();
    c1::TreeCostV2Config cost_v2{};
    int64_t kv_delta_us = 0;
    const double* plant_t_ms = nullptr;
    double us_per_expert = expert_us; // one routed expert of this rank in all layers
    float primary[Cost::max_k]{}, second[Cost::max_k]{}, third[Cost::max_k]{};
    const Routes* chain[max_rows]{};
    const Routes* alt[2*Cost::max_k]{};
    const Routes* continuation[2]{};

    // Input arrays have already passed B2, WPR, OCO and corpus augmentation.
    void prepare(int k, const double* p, const double* q, const double* r,
                 const joint_survival::Model& joint) noexcept {
        available = std::clamp(k, 0, max_rows - 1);
        auto prob = [](double x) { return std::isfinite(x) ? float(std::clamp(x, 0., 1.)) : 0.f; };
        for (int j = 0; j < available; ++j) {
            primary[j] = p ? prob(p[j]) : 0.f;
            second[j] = q ? prob(q[j]) : 0.f;
            third[j] = r ? prob(r[j]) : 0.f;
        }
        joint.apply(available, primary, second, third);
        for (int j = 0; j < available; ++j) {
            const float sum = second[j] + third[j];
            if (sum > 1.f - primary[j]) {
                const float scale = (1.f - primary[j]) / sum;
                second[j] *= scale;
                third[j] *= scale;
            }
        }
    }

    // Enumerate distinct sibling subsets, including both ranks at the same
    // depth. With a rollout its root must be first, even if its gain is lower.
    Plan plan(c1_dink::Rollout y = {}, Rate* result = nullptr, bool used_graph_y = false) const noexcept {
        const auto cap = budget.bounded(available);
        const int limit = std::clamp(available, 0, cap.rows - 1);
        const int forks = std::min(cap.forks, ytree_p28a::kMaxTreeBranches);
        const int n = y.depth >= 0 && y.depth < limit
            ? std::clamp(y.count, 0, std::min(2, available - 1 - y.depth)) : 0;
        const int64_t setup = y.count > 0 && !used_graph_y ? std::max<int64_t>(0, y.setup_us) : 0;
        Plan best{};
        Rate best_rate{};
        float reach = 1.f, emit = 1.f, gain[2*Cost::max_k]{};
        // Decode each known alternative once across all prefix lengths and subsets.
        Union prefix{}, siblings[2*Cost::max_k]{};
        for (int k = 0; k <= limit; ++k) {
            prefix.add(chain[k]);
            if (k) {
                gain[2*k-2] = reach * second[k-1];
                gain[2*k-1] = reach * third[k-1];
                if (forks && k < cap.rows-1) {
                    siblings[2*k-2].add(alt[2*k-2], true);
                    siblings[2*k-1].add(alt[2*k-1], true);
                }
                reach *= primary[k-1];
                emit += reach;
            }
            if (k < cap.min_k) continue;
            const int room = cap.rows - 1 - k;
            // Eight rows bound the exact search. Four siblings can only fit
            // at K <= 3 (six candidates). Keep route-dependent lower ranks.
            float remaining[2*Cost::max_k+1]{}, largest[2*Cost::max_k+1]{};
            for (int i = 2*k-1; i >= 0; --i) {
                remaining[i] = remaining[i+1] + gain[i];
                largest[i] = std::max(largest[i+1], gain[i]);
            }
            int chosen[c1::TreeBudget::max_forks]{};
            const double sib_exp_eff = cost_v2.enabled
                ? (cost_v2.sibling_ms * 1000.0 / us_per_expert)
                : Cost::sibling;
            const int64_t min_us = cost_v2.enabled
                ? std::max<int64_t>(0, static_cast<int64_t>(0.75 * static_cast<double>(cost_v2.sibling_us())) - 1)
                : static_cast<int64_t>(.75 * Cost::sibling * us_per_expert);
            auto search = [&](auto&& self, int first, int f, int c, float extra, const Union& u) -> void {
                const int64_t total_us = cost_v2.enabled
                    ? (cost_v2.step_us(k, f, c, kv_delta_us,
                                       std::llround(us_per_expert * u.correction(sib_exp_eff)),
                                       plant_t_ms) + setup)
                    : (step_us(prices, prior(k, f, c) + u.correction(), us_per_expert) + setup);
                const auto rate = Rate::from(emit + extra, total_us);
                if (c1_dink::better_tree(rate, best_rate, hurdle)) {
                    best_rate = rate;
                    best = {};
                    best.K = k;
                    best.F = f;
                    best.total_fork_rows = f + c;
                    best.total_m = 1 + k + f + c;
                    best.expected_emit = emit + extra;
                    best.expected_ms = float(rate.cost_us)/1000.f;
                    for (int i = 0; i < c1::TreeBudget::max_forks && i < f; ++i) {
                        best.fork_depth[i] = chosen[i]/2;
                        best.fork_rank[i] = chosen[i]%2 + 1;
                        best.fork_len[i] = i ? 1 : 1 + c;
                    }
                }
                if (f >= forks || f + c >= room) return;
                // Bound every remaining subset by its entire suffix mass
                // and the best gain times free slots. Charge just one row
                // at maximum overlap (25% discount), rounding time down
                // and padding the FP32 sum. Y is evaluated separately.
                for (int i = first; i < 2*k; ++i) {
                    if (!(gain[i] > 0.f) || (c && i == 2*y.depth)) continue;
                    const float upper = std::min(remaining[i], largest[i] * (std::min(forks, room-c) - f));
                    const auto bound = Rate::from(emit + extra + upper + 1e-5f, rate.cost_us + min_us);
                    if (!c1_dink::better_tree(bound, best_rate, hurdle)) break;
                    chosen[f] = i;
                    if (alt[i]) {
                        auto branch = u;
                        branch.merge(siblings[i]);
                        self(self, i+1, f+1, c, extra + gain[i], branch);
                    } else {
                        self(self, i+1, f+1, c, extra + gain[i], u);
                    }
                }
            };
            search(search, 0, 0, 0, 0.f, prefix);
            if (!n || !forks || room < 2 || y.depth >= k) continue;
            const int root = 2*y.depth;
            float hit = gain[root], extra = hit;
            if (!(hit > 0.f)) continue;
            chosen[0] = root;
            auto branch = prefix;
            branch.merge(siblings[root]);
            for (int c = 1; c <= n && c < room; ++c) {
                branch.add(continuation[c-1]);
                hit *= ytree_p28a::yt_clamp01(y.conditional[c-1]);
                extra += hit;
                search(search, 0, 1, c, extra, branch);
            }
        }
        if (result) *result = best_rate;
        return best;
    }

    // Only one Markov rollout is available. Compare perfect continuations
    // at each eligible root against the unpaid tree, using cold future IDs.
    ytree_p28a::YTreeContTrigger preflight(int neural, const uint8_t* pure, const int* ids,
                                           const ytree_p28a::YTreeForkContConfig& cfg,
                                           int cached_depth_zero = 0) const noexcept {
        if (!cfg.enabled || !pure || !ids || budget.forks <= 0) return {};
        Rate best{};
        plan({}, &best);
        ytree_p28a::YTreeContTrigger trigger{};
        float reach = 1.f;
        const int k = std::min(available, neural);
        for (int d = 0; d+1 < k; ++d) {
            const float hit = reach * second[d];
            reach *= primary[d];
            if (!pure[d] || ids[d] < 0 || hit <= cfg.min_trigger_ev) continue;
            int n = 0;
            while (n < 2 && n+1 < cfg.max_fork_len && d+1+n < k && pure[d+1+n]) ++n;
            if (!n) continue;
            // The graph may cover only the first of two available rows.
            const int cached = d == 0 ? std::clamp(cached_depth_zero, 0, n) : 0;
            auto try_rollout = [&](int count, bool in_graph) {
                Rate rate{};
                const auto upper = plan({d, count, {1.f, 1.f}, ytree_p28a::MarkovCost::from(cfg).setup_us},
                                        &rate, in_graph);
                if (upper.fork_len[0] > 1 && c1_dink::better_tree(rate, best, hurdle)) {
                    trigger = {true, d, ids[d], upper.fork_len[0]-1, hit};
                    best = rate;
                }
            };
            if (cached) try_rollout(cached, true);
            if (n > cached) try_rollout(n, false);
        }
        return trigger;
    }
};

// L4 split-forward reference contract. One authoritative mask, broadcast
// before any TP rank resumes. Compact carry, taps, slots, KV lineage and
// DSpark window rows by original[], preserving absolute RNG positions.
// L2 scratch KV of excluded rows is discarded on rollback.
namespace l4 {

struct Row {
    int parent;       // original index, root = -1, parents precede children
    int token;        // target input, also the edge label from parent
    int position;     // absolute target sample position
    int slot;         // original primary or COW slot
    int reach_q24;    // unconditional probability of consuming this row
};

struct Cut {
    int count = 0;
    unsigned mask = 0;
    int original[max_rows]{};
    int parent[max_rows]{}; // compact indices
};

// Drop descendants of a missing parent. Always retain the root. Reject
// malformed trees, including ambiguous edges, before reading any samples.
DS41_CUT_HD Cut compact(const Row* rows, int n, unsigned wanted) noexcept {
    Cut out{};
    if (!rows || n < 1 || n > max_rows || rows[0].parent != -1) return {};
    int remap[max_rows]{};
    for (int i = 0; i < n; ++i) {
        const auto& r = rows[i];
        if (r.position < 0 || r.slot < 0 || r.token < 0 || r.token >= kVocabSize) return {};
        if (i) {
            if (r.parent < 0 || r.parent >= i || r.position - 1 != rows[r.parent].position) return {};
            for (int j = 1; j < i; ++j)
                if (rows[j].parent == r.parent && rows[j].token == r.token) return {};
            if (!(wanted & (1u << i)) || !(out.mask & (1u << r.parent))) continue;
        }
        remap[i] = out.count;
        out.original[out.count] = i;
        out.parent[out.count++] = i ? remap[r.parent] : -1;
        out.mask |= 1u << i;
    }
    return out;
}

// Enumerate at most 128 subsets. Project the average L0..3 union onto
// L4..39. Per-layer IDs are separate. Missing or corrupt taps keep all.
// Integer scoring allows exact agreement, with ties favoring the full tree.
DS41_CUT_HD Cut decide(const Row* rows, int n, const Routes* early, bool binv,
                       bverify::SpecVerifyMode mode, int target_tps) noexcept {
    const auto full = compact(rows, n, ~0u);
    if (!full.count || !early || !eligible(true, binv, mode) || target_tps <= 0 || target_tps > 1000)
        return full;
    static_assert(taps == 4 && kNumLayers == 40);
    for (int i = 0; i < n; ++i) {
        if (rows[i].reach_q24 < 0 || rows[i].reach_q24 > (1<<24)) return full;
        for (int l = 0; l < taps; ++l) {
            for (int j = 0; j < kTopK; ++j) {
                const auto e = early[i].ids[l][j];
                if (e >= kNumRoutedExperts) return full;
                for (int a = 0; a < j; ++a) if (early[i].ids[l][a] == e) return full;
            }
        }
    }
    // Q24 tokens per distinct observed (layer, expert). 9 = (40-4)/4.
    const int64_t price = (int64_t(target_tps)*9*expert_bytes*(1LL<<24) + bytes_per_second/2)
                          / bytes_per_second;
    int64_t best = 0;
    unsigned keep = full.mask;
    for (int subset = int(full.mask); subset > 0; subset -= 2) {
        const unsigned mask = unsigned(subset);
        uint64_t seen[taps][kNumRoutedExperts/64]{};
        int64_t score = 0;
        bool closed = true;
        for (int i = 0; i < n; ++i) {
            if (!(mask & (1u << i))) continue;
            if (i && !(mask & (1u << rows[i].parent))) { closed = false; break; }
            score += rows[i].reach_q24;
            for (int l = 0; l < taps; ++l) {
                for (int j = 0; j < kTopK; ++j) {
                    const auto e = early[i].ids[l][j];
                    auto& word = seen[l][e/64];
                    const auto bit = 1ULL << (e%64);
                    if (!(word & bit)) score -= price;
                    word |= bit;
                }
            }
        }
        if (closed && (mask == full.mask || score > best)) {
            best = score;
            keep = mask;
        }
    }
    return compact(rows, n, keep);
}

struct Commit {
    int count = 0;
    int tokens[max_rows]{};
    int original[max_rows]{}; // the only eligible KV, tap and affinity writes
};

// Samples are dense in compact order and must come from full target rows
// with all six experts and the original seed and position. Missing child:
// emit the exact parent draw and stop. No path reads a pruned sample.
DS41_CUT_HD Commit verify(const Row* rows, int n, unsigned mask, const int* sampled,
                         unsigned complete, int remaining, int eos) noexcept {
    const auto cut = compact(rows, n, mask);
    if (!cut.count || mask != cut.mask || !sampled || remaining < 1 ||
        complete != (1u << cut.count) - 1u) return {};
    Commit out{};
    int i = 0;
    for (;;) {
        const int token = sampled[i];
        if (token < 0 || token >= kVocabSize) return {};
        out.original[out.count] = cut.original[i];
        out.tokens[out.count++] = token;
        if (token == eos || out.count == remaining) break;
        int child = i+1;
        while (child < cut.count && (cut.parent[child] != i || rows[cut.original[child]].token != token))
            ++child;
        if (child == cut.count) break;
        i = child;
    }
    return out;
}

} // namespace l4
#undef DS41_CUT_HD
} // namespace ds41::routing
