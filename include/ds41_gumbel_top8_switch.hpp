#pragma once
// ============================================================================
// include/ds41_gumbel_top8_switch.hpp — Pass 15O-MiaGems
//   Conditional Exact-Gumbel Top-8 Draft Switcher (`pick_top8`) +
//   Exact Shared-Gumbel Verification (`GSAMPLE=2`) + 1-Row Fork +
//   Strict G_draft vs G_target Separation Guard for BlockVerify
//
// Strictly 100% lossless (`0-ULP` pointwise parity / `TVD = 0.0`):
//   1. Gathers top-2 local draft logits from each of the 4 TP ranks in a
//      single 64-byte `Top8GatherPacket` (8 global candidates, ZERO extra
//      RoCE hops beyond the existing TP4 argmax all-gather!).
//   2. Under Shared-Gumbel verification (`DS41_SPEC_VERIFY_MODE=gumbel` /
//      `GSAMPLE=2`), `pick_top8` keeps the full 129K draft logits CLEAN
//      (`GCOUPLE=0` full-vocab noise OFF) and conditionally switches greedy
//      `id1 -> cid` ONLY among the top-8 global candidates when:
//        v1 - v_cid < dmax   AND   (g_cid - g_id1) > (a * (v1 - v_cid) + b) / T
//      using the EXACT target Philox4x32-10 Gumbel noise `g_v` (domain "DS41").
//   3. Exactness Theorem (Pointwise 0-ULP & TVD = 0.0):
//      Under `verify_shared_gumbel_exact`, target token at `pos` is strictly
//        y_pos = argmax_{v in allowed(z_pos)} (z_pos(v) / T + G_{seed,pos,v})
//      independent of any draft proposal `d_pos`. Because `pick_top8` at depth
//      `j` only reads `G_{seed, base_pos + j, cid}` (strictly causal filtration
//      F_{base_pos + j}) and acceptance requires exact equality `d_j == y_j`,
//      every emitted token is POINTWISE BIT-IDENTICAL to non-speculative
//      `sample_token_exact` for EVERY seed — `TVD = 0.0` identically!
//      The exact same pointwise identity holds for `1-row Fork`: if primary
//      rejects at `j*` and `alt_{j*} == y_{j*}`, the pre-evaluated fork row
//      matches the exact true prefix `(y_0..y_{j*-1}, y_{j*})` and emits exact
//      `y_{j*+1}`!
//   4. CRITICAL SEPARATION GUARD (`BlockVerify` / `TokenVerify` Safety):
//      In `SpecVerifyMode::Block` and `SpecVerifyMode::Token`, acceptance checks
//      `u_acc <= p(d) / q(d)` where `q = softmax(draft_logits / T_q)` MUST be
//      the true marginal distribution of `d` AND independent of verify RNG
//      (`BVU1`/`BVR1`/`BVB1`). Feeding `pick_top8` into `BlockVerify` would
//      corrupt `TVD` (both via mismatched `q` and via RNG correlation!).
//      `can_use_gumbel_top8_switch()` and `select_draft_noise_policy()` HARD-
//      DISABLE `pick_top8` whenever `verify_mode != SpecVerifyMode::Gumbel`!
//
// Host + Device header-only (compiles under clang++ -std=c++17 and nvcc sm_121a).
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_c1_dinkelbach.hpp"
#include "ds41_host_seam_opt.hpp"
#include "ds41_sampler.hpp"
#include "ds41_top16_bayes_weights.hpp"
#include "ds41_ytree_cont.hpp"
#include "ds41_joint_survival.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#define DS41_GT8_HD __host__ __device__ __forceinline__
#else
#define DS41_GT8_HD inline
#endif

namespace ds41::ytree_p28a {

// Read the actual Markov row price, never the discounted first-sibling
// price returned by the legacy effective_cont_row_ms(). Round only once.
struct MarkovCost {
    int64_t row_us, setup_us;
    static MarkovCost from(const YTreeForkContConfig& cfg) noexcept {
        return {std::llround(1000. * cfg.fork_cont_row_ms),
                std::llround(1000. * cfg.cont_overhead_ms)};
    }
};

// The engine snapshots its environment at startup. The array trigger and
// final planner must use the same fixed price, independent of timing history.
inline top16_bayes::RenewalRate global_rate() noexcept {
    static const auto rate = [] {
        const double tps = c1_dink::detail::parse_env_double("DS41_C1_TREE_GLOBAL_TPS", 0., 0., 1000.);
        return tps > 0. ? top16_bayes::RenewalRate::from(static_cast<float>(tps), 1000000)
                        : top16_bayes::RenewalRate{};
    }();
    return rate;
}

// Bounded DSpark buffers with a neural eligibility mask (engine call site).
// Keep the P28A pointer API for legacy callers without a mask. A perfect
// n-row continuation earns at most n * hit. Amortize setup over the actual
// available length, never over two rows if only one can fit.
template <size_t N>
inline YTreeContTrigger check_ytree_cont_trigger(
    int k, const double (&primary)[N], const double (&second)[N],
    const int32_t (&tokens)[N], const int32_t (&alt)[N], float lambda,
    float legacy_row_ms, int rows, const YTreeForkContConfig& cfg,
    uint8_t (&neural)[N], top16_bayes::RenewalRate baseline, int64_t legacy_us,
    int cached_depth_zero = 0,
    const int* cached_by_depth = nullptr
) noexcept {
    const int limit = std::min<int>(N, top16_bayes::kMaxTreeK);
    k = std::min(k, limit);
    if (!baseline.cost_us) {
        return check_ytree_cont_trigger(k, primary, second, tokens, alt, lambda,
            legacy_row_ms, rows, cfg, static_cast<const uint8_t*>(neural), baseline, legacy_us);
    }
    const auto cost = MarkovCost::from(cfg);
    const auto hurdle = global_rate();
    if (hurdle.cost_us) baseline = hurdle;
    YTreeContTrigger best{};
    float reach = 1.f;
    rows = std::min(rows, kMaxVerifyM);
    for (int d = 0; cfg.enabled && d + 1 < k && d + 3 < rows; ++d) {
        const float hit = reach * yt_clamp01(static_cast<float>(second[d]));
        reach *= yt_clamp01(static_cast<float>(primary[d]));
        if (!neural[d] || alt[d] < 0 || tokens[d] == alt[d] ||
            hit <= cfg.min_trigger_ev || hit <= best.ev_hit) continue;
        const int cap = std::min({kMaxContSteps, cfg.max_fork_len - 1, k - d - 1, rows - d - 3});
        int n = 0;
        while (n < cap && neural[d + 1 + n]) ++n;
        const int cached_d = cached_by_depth
            ? (d < host_seam::kMaxInGraphYDepths ? cached_by_depth[d] : 0)
            : (d == 0 ? cached_depth_zero : 0);
        const int64_t setup = (n <= cached_d) ? 0 : cost.setup_us;
        if (n && top16_bayes::RenewalRate::from(n * hit, setup + n * cost.row_us).beats(baseline))
            best = {true, d, alt[d], n, hit};
    }
    return best;
}

} // namespace ds41::ytree_p28a

namespace ds41 {
namespace gumbel_top8 {

static constexpr int32_t kTop8Ranks      = 4;
static constexpr int32_t kTop8MaxCands   = 8; // 4 ranks x top-2 local logits
static constexpr int32_t kTop8MaxSpecK   = bverify::kBvMaxK; // 8
static constexpr uint32_t kDomainDs41    = bverify::kDomainDraftGumbel; // 0x44533431u "DS41"

// ============================================================================
// 1. Portable Host + Device Math & Exact Philox4x32-10 ("DS41") Gumbel
//    Bit-identical to `ds41::Philox4x32::gumbel_f64` on CPU and CUDA GB10!
// ============================================================================

DS41_GT8_HD bool gt8_isfinite_f32(float x) noexcept {
#ifdef __CUDACC__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DS41_GT8_HD bool gt8_isfinite_f64(double x) noexcept {
#ifdef __CUDACC__
    return isfinite(x);
#else
    return std::isfinite(x);
#endif
}

DS41_GT8_HD double gt8_neg_inf() noexcept {
#ifdef __CUDACC__
    return -static_cast<double>(INFINITY);
#else
    return -std::numeric_limits<double>::infinity();
#endif
}

DS41_GT8_HD float gt8_neg_inf_f32() noexcept {
#ifdef __CUDACC__
    return -static_cast<float>(INFINITY);
#else
    return -std::numeric_limits<float>::infinity();
#endif
}

// Bit-identical to `ds41::Philox4x32::uniform_open_f64` (domain = "DS41").
DS41_GT8_HD double philox_ds41_uniform_f64(
    uint64_t seed,
    uint64_t pos,
    uint32_t token_id
) noexcept {
    return bverify::philox_verify_uniform_f64(seed, pos, token_id, kDomainDs41);
}

// Bit-identical to `ds41::Philox4x32::gumbel_f64` (domain = "DS41").
DS41_GT8_HD double philox_ds41_gumbel_f64(
    uint64_t seed,
    uint64_t pos,
    uint32_t token_id
) noexcept {
    return bverify::philox_verify_gumbel_f64(seed, pos, token_id, kDomainDs41);
}

// ============================================================================
// 2. Configuration & Environment Parsing
//    - `DS41_GUMBEL_TOP8_SWITCH=1` (default ON for Shared-Gumbel mode)
//    - `DS41_TOP2=a_p95,b_p95,dmax_p95,a_p10,b_p10,dmax_p10`
//      Default: `1.5,0.2,1.3,1.1,0.05,3.5` (calibrated defaults)
// ============================================================================

struct Top8SwitchParams {
    double a    = 1.1;  // Logit-gap slope multiplier
    double b    = 0.05; // Minimum switch bias (prevents jitter near ties)
    double dmax = 3.5;  // Max logit gap (v1 - v_cid) eligible to switch
};

struct Top8SwitchConfig {
    Top8SwitchParams top_p_lt1{1.5, 0.2, 1.3};  // Used when 0 < top_p < 1.0 (e.g. 0.95)
    Top8SwitchParams top_p_eq1{1.1, 0.05, 3.5}; // Used when top_p >= 1.0 (untruncated)
    double           posterior_sigma = 0.85;    // Pass 15S Wave 1: draft-target logit RMSE for pi(v, g) posterior
    bool             enabled = true;
    bool             bayes_top16 = true;        // Pass 16G: <4KB Bayes-optimal Top-16 scorer (DS41_BAYES_TOP16=1)
    bool             hybrid_toprace = false;    // Pass 23B: opt-in DS41_HYBRID_TOPRACE=1 (default OFF: real 129K trace proved tail winner's curse)

    // Only the clean runner-up can displace greedy. Other candidates
    // retain their posterior mass and remain eligible for sibling rows.
    bool conditional_top2 = false;
    uint8_t ingraph_ycont = 0;        // number of extra Markov rows per root (0..2)
    uint8_t ingraph_ycont_depths = 1; // number of root depths covered in-graph (1..3; default 1 = depth 0)
    uint64_t tree_prices = 0;

    DS41_GT8_HD const Top8SwitchParams& select_for_top_p(float top_p) const noexcept {
        if (gt8_isfinite_f32(top_p) && top_p > 0.0f && top_p < 1.0f) {
            return top_p_lt1;
        }
        return top_p_eq1;
    }
};
using GumbelTop8Config = Top8SwitchConfig;

inline bool env_gumbel_top8_switch_enabled() noexcept {
    // Primary Pass 15R env toggle `DS41_GSAMPLE_TOP8` (default ON for Shared-Gumbel mode,
    // hard-guarded off for Block/Token verify). Falls back to `DS41_GUMBEL_TOP8_SWITCH`.
    if (const char* v = std::getenv("DS41_GSAMPLE_TOP8"); v && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    if (const char* v = std::getenv("DS41_GUMBEL_TOP8_SWITCH"); v && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

inline bool env_bayes_top16_enabled() noexcept {
    // Pass 16G: < 4 KB Bayes-Optimal Exact-Gumbel Top-16 Scorer (`DS41_BAYES_TOP16`,
    // default 1 when DS41_GSAMPLE_TOP8=1 and T > 0; =0 falls back to analytical pi(v,g)).
    if (const char* v = std::getenv("DS41_BAYES_TOP16"); v && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

inline bool env_hybrid_toprace_enabled() noexcept {
    // Pass 23B: Hybrid TopClean U TopRace(z'/T + G) inside existing 448 B RankTop12LseCand
    // wire struct (0 extra RoCE bytes, T=0 0-ULP identity, TVD=0.0). Default 0 (opt-in =1)
    // after real V=129,280 DS41TRC2 traces proved TopClean strictly beats un-filtered TopRace.
    if (const char* v = std::getenv("DS41_HYBRID_TOPRACE"); v && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return false;
}

inline bool env_c1_bayes_dynamic_tree_enabled() noexcept {
    // Pass 16G: C1 Causal Dinkelbach Dynamic Renewal Tree (`DS41_C1_BAYES_DYNAMIC_TREE`,
    // default 1; =0 disables dynamic K=2..5 / F=0..2 renewal tree for clean A/B).
    if (const char* v = std::getenv("DS41_C1_BAYES_DYNAMIC_TREE"); v && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

static constexpr int32_t kC1TreeMaxForksCap = c1::TreeBudget::max_forks;

inline int32_t env_c1_tree_max_forks(bool c1_bayes_dynamic_tree = true,
                                     int capacity = kC1TreeMaxForksCap) noexcept {
    const int cap = std::clamp(capacity, 0, c1::TreeBudget::max_forks);
    // Max simultaneous fork branches for C1 Bayes Dynamic Renewal Tree
    // (`DS41_C1_TREE_MAX_FORKS`: default 4 when DS41_C1_BAYES_DYNAMIC_TREE=1,
    //  =1..2 for narrower trees, =0 disables fork).
    if (const char* v = std::getenv("DS41_C1_TREE_MAX_FORKS"); v && v[0] != '\0') {
        const int parsed = std::atoi(v);
        if (parsed <= 0) return 0;
        return std::min(cap, parsed);
    }
    return std::min(cap, c1_bayes_dynamic_tree ? 4 : 1);
}

// BINV always uses request-local prices. Only non-BINV may opt into EMA.
inline bool env_c1_tree_ratio_plan(bool binv_exact) noexcept {
    const char* v = std::getenv("DS41_C1_TREE_RATIO_PLAN");
    return binv_exact || !v || !*v || std::atoi(v) != 0;
}

inline int32_t env_c1_tree_min_k() noexcept {
    // Pass 23A: Minimum primary draft depth K for C1 Bayes Dynamic Renewal Tree
    // (`DS41_C1_TREE_MIN_K`, default 1, supports 0..7 so dead high-entropy <think>
    //  steps can shrink cleanly to K=0/1 without forcing M=4..6!).
    if (const char* v = std::getenv("DS41_C1_TREE_MIN_K"); v && v[0] != '\0') {
        const int parsed = std::atoi(v);
        if (parsed <= 0) return 0;
        return (parsed > ds41::top16_bayes::kMaxTreeK) ? ds41::top16_bayes::kMaxTreeK : parsed;
    }
    return 1;
}

inline Top8SwitchConfig parse_top8_switch_config(const char* top2_str, bool enabled) noexcept {
    Top8SwitchConfig cfg{};
    cfg.enabled = enabled;
    if (!top2_str || top2_str[0] == '\0') return cfg;
    double vals[6] = {
        cfg.top_p_lt1.a, cfg.top_p_lt1.b, cfg.top_p_lt1.dmax,
        cfg.top_p_eq1.a, cfg.top_p_eq1.b, cfg.top_p_eq1.dmax
    };
    const char* p = top2_str;
    int parsed = 0;
    while (parsed < 6 && *p != '\0') {
        char* end = nullptr;
        const double v = std::strtod(p, &end);
        if (end == p || !std::isfinite(v)) break;
        vals[parsed++] = v;
        p = end;
        if (*p == ',' || *p == ':' || *p == ';') ++p;
    }
    if (parsed == 6) {
        if (vals[0] >= 0.0 && vals[2] > 0.0) {
            cfg.top_p_lt1 = {vals[0], vals[1], vals[2]};
        }
        if (vals[3] >= 0.0 && vals[5] > 0.0) {
            cfg.top_p_eq1 = {vals[3], vals[4], vals[5]};
        }
    } else if (parsed == 3 && vals[0] >= 0.0 && vals[2] > 0.0) {
        cfg.top_p_lt1 = {vals[0], vals[1], vals[2]};
        cfg.top_p_eq1 = {vals[0], vals[1], vals[2]};
    }
    return cfg;
}

inline void apply_top8_scalar_overrides(
    Top8SwitchConfig& cfg,
    const char* a_str,
    const char* b_str,
    const char* dmax_str
) noexcept {
    auto parse_d = [](const char* s, double& out) noexcept -> bool {
        if (!s || s[0] == '\0') return false;
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end == s || !std::isfinite(v)) return false;
        out = v;
        return true;
    };
    double v = 0.0;
    if (parse_d(a_str, v) && v >= 0.0) {
        cfg.top_p_lt1.a = v;
        cfg.top_p_eq1.a = v;
    }
    if (parse_d(b_str, v)) {
        cfg.top_p_lt1.b = v;
        cfg.top_p_eq1.b = v;
    }
    if (parse_d(dmax_str, v) && v > 0.0) {
        cfg.top_p_lt1.dmax = v;
        cfg.top_p_eq1.dmax = v;
    }
}

inline Top8SwitchConfig parse_top8_switch_config_env() noexcept {
    Top8SwitchConfig cfg = parse_top8_switch_config(
        std::getenv("DS41_TOP2"), env_gumbel_top8_switch_enabled());
    apply_top8_scalar_overrides(
        cfg,
        std::getenv("DS41_GSAMPLE_TOP8_A"),
        std::getenv("DS41_GSAMPLE_TOP8_B"),
        std::getenv("DS41_GSAMPLE_TOP8_DMAX"));
    if (const char* s = std::getenv("DS41_POSTERIOR_SIGMA"); s && s[0] != '\0') {
        char* end = nullptr;
        const double v = std::strtod(s, &end);
        if (end != s && std::isfinite(v) && v >= 0.05 && v <= 10.0) {
            cfg.posterior_sigma = v;
        }
    }
    cfg.conditional_top2 = c1::opt_in(std::getenv("DS41_C1_CONDITIONAL_TOP2"));
    // Route the non-adapter P17F reducer through the analytical picker.
    // The independently loaded B2 adapter has its own scoring path.
    cfg.bayes_top16 = !cfg.conditional_top2 && env_bayes_top16_enabled();
    cfg.hybrid_toprace = env_hybrid_toprace_enabled();
    // The existing startup cost digest sees only the legacy discounted
    // price. Include the undiscounted row, one-off setup and fixed rate too.
    const auto cont = ytree_p28a::YTreeForkContConfig::from_env();
    if (cont.enabled && c1::default_on(std::getenv("DS41_DSPARK_INGRAPH_YCONT"))) {
        cfg.ingraph_ycont = static_cast<uint8_t>(cont.max_fork_len - 1);
        cfg.ingraph_ycont_depths = static_cast<uint8_t>(host_seam::parse_ingraph_ycont_depths_env());
    }
    const auto y = ytree_p28a::MarkovCost::from(cont);
    const auto rate = ytree_p28a::global_rate();
    // Env bounds are 5000 us (13 bits), 2000 us (11), 1000 tok/s (34).
    cfg.tree_prices = (uint64_t(y.row_us) << 45) | (uint64_t(y.setup_us) << 34) |
                      uint64_t(rate.emit_q24);
    return cfg;
}

inline uint64_t top8_switch_config_digest_u64(const Top8SwitchConfig& cfg) noexcept {
    auto mix_u64 = [](uint64_t h, uint64_t v) noexcept -> uint64_t {
        for (int i = 0; i < 8; ++i) {
            h ^= static_cast<uint64_t>((v >> (8 * i)) & 0xFFu);
            h *= 1099511628211ULL;
        }
        return h;
    };
    auto mix_f64 = [&](uint64_t h, double x) noexcept -> uint64_t {
        const double cx = (x == 0.0) ? 0.0 : x;
        uint64_t bits = 0ULL;
        std::memcpy(&bits, &cx, sizeof(bits));
        return mix_u64(h, bits);
    };
    uint64_t h = 14695981039346656037ULL;
    h = mix_u64(h, cfg.enabled ? 0x544F503800000001ULL : 0x544F503800000000ULL);
    h = mix_f64(h, cfg.top_p_lt1.a);
    h = mix_f64(h, cfg.top_p_lt1.b);
    h = mix_f64(h, cfg.top_p_lt1.dmax);
    h = mix_f64(h, cfg.top_p_eq1.a);
    h = mix_f64(h, cfg.top_p_eq1.b);
    h = mix_f64(h, cfg.top_p_eq1.dmax);
    h = mix_f64(h, cfg.posterior_sigma);
    h = mix_u64(h, cfg.bayes_top16 ? 0x4241594500000001ULL : 0x4241594500000000ULL);
    h = mix_u64(h, cfg.tree_prices);
    if (cfg.ingraph_ycont) h = mix_u64(h, 0x59434f4e54000000ULL | cfg.ingraph_ycont);
    if (cfg.ingraph_ycont && cfg.ingraph_ycont_depths > 1u) {
        h = mix_u64(h, 0x5944455054480000ULL | cfg.ingraph_ycont_depths);
    }
    if (cfg.conditional_top2) h = mix_u64(h, 0x544F503200000001ULL);
    h = mix_u64(h, cfg.hybrid_toprace ? 0x5452414300000001ULL : 0x5452414300000000ULL);
    return h;
}

// ============================================================================
// 3. Strict G_draft vs G_target Separation Guard
//    Guarantees `pick_top8` can NEVER corrupt BlockVerify or TokenVerify!
// ============================================================================

enum class DraftNoisePolicy : int32_t {
    GreedyClean              = 0, // T <= 0 or switcher disabled: clean argmax draft
    SharedGumbelTop8         = 1, // GSAMPLE=2 ONLY: clean greedy + conditional exact-Gumbel top-8 switch
    IndependentBlockProposal = 2, // Block/Token verify ONLY: independent full-vocab q ~ softmax(z/T_q)
};

// Returns true IFF `pick_top8` is mathematically lossless (TVD = 0) for this mode & params.
DS41_GT8_HD bool can_use_gumbel_top8_switch(
    bverify::SpecVerifyMode verify_mode,
    const SampleParams& sp,
    bool env_enabled = true
) noexcept {
    // HARD GUARD: NEVER allow shared-Gumbel top-8 switching under Block or Token verify!
    // Block/Token verify divides by q(d) = softmax(draft_logits / T_q) and requires
    // draft draws to be strictly independent of verification domains (BVU1/BVR1/BVB1).
    if (verify_mode != bverify::SpecVerifyMode::Gumbel) return false;
    if (!env_enabled) return false;
    if (!gt8_isfinite_f32(sp.temperature) || sp.temperature <= 0.0f) return false;
    return true;
}

DS41_GT8_HD DraftNoisePolicy select_draft_noise_policy(
    bverify::SpecVerifyMode verify_mode,
    const SampleParams& sp,
    bool env_enabled = true
) noexcept {
    if (!gt8_isfinite_f32(sp.temperature) || sp.temperature <= 0.0f) {
        return DraftNoisePolicy::GreedyClean;
    }
    if (verify_mode == bverify::SpecVerifyMode::Block ||
        verify_mode == bverify::SpecVerifyMode::Token) {
        // Note: Block/Token verify only applies when top_p >= 1.0 && top_k <= 0;
        // if caller fell back to Gumbel due to top_p < 1.0 or top_k > 0, caller
        // should pass SpecVerifyMode::Gumbel. Never share noise in Block/Token mode!
        return DraftNoisePolicy::IndependentBlockProposal;
    }
    return env_enabled ? DraftNoisePolicy::SharedGumbelTop8 : DraftNoisePolicy::GreedyClean;
}

// Compile-time + runtime check that a Block/Token verification RNG domain is
// strictly disjoint from the draft/shared-Gumbel domain ("DS41").
DS41_GT8_HD constexpr bool is_verify_domain_disjoint_from_draft(
    uint32_t draft_domain,
    uint32_t verify_domain
) noexcept {
    return (draft_domain != verify_domain) &&
           (draft_domain != bverify::kDomainVerifyUniform) &&
           (draft_domain != bverify::kDomainVerifyResidual) &&
           (draft_domain != bverify::kDomainVerifyBonus);
}

static_assert(
    is_verify_domain_disjoint_from_draft(kDomainDs41, bverify::kDomainVerifyUniform) &&
    is_verify_domain_disjoint_from_draft(kDomainDs41, bverify::kDomainVerifyResidual) &&
    is_verify_domain_disjoint_from_draft(kDomainDs41, bverify::kDomainVerifyBonus),
    "Draft domain DS41 must remain strictly disjoint from BlockVerify domains BVU1/BVR1/BVB1"
);

// ============================================================================
// 4. 64-Byte TP4 Top-2 Gather Record (4 ranks x 16 B = 64 B, 0 extra RoCE hops!)
// ============================================================================

struct alignas(16) RankTop2Cand {
    float   v1  = -3.402823466e+38f;
    int32_t id1 = -1;
    float   v2  = -3.402823466e+38f;
    int32_t id2 = -1;
};
static_assert(sizeof(RankTop2Cand) == 16, "RankTop2Cand must be 16 bytes");
static_assert(std::is_trivially_copyable<RankTop2Cand>::value, "RankTop2Cand must be POD");

struct alignas(16) Top8GatherPacket {
    RankTop2Cand rank[kTop8Ranks];
};
static_assert(sizeof(Top8GatherPacket) == 64, "Top8GatherPacket must be exactly 64 bytes");
static_assert(std::is_trivially_copyable<Top8GatherPacket>::value, "Top8GatherPacket must be POD");

struct Top8Cand {
    float   logit = -3.402823466e+38f;
    int32_t id    = -1;
};

// Canonical comparison: higher logit wins; exact tie breaks to smaller token_id.
DS41_GT8_HD bool cand_better(float va, int32_t ida, float vb, int32_t idb) noexcept {
    if (ida < 0) return false;
    if (idb < 0) return true;
    if (va != vb) return va > vb;
    return ida < idb;
}

// Extracts local top-2 clean logits from a rank's vocab shard [vocab_off, vocab_off + V_local).
DS41_GT8_HD RankTop2Cand extract_local_top2(
    const float* local_logits,
    int32_t V_local,
    int32_t vocab_off
) noexcept {
    RankTop2Cand out{};
    out.v1 = gt8_neg_inf_f32();
    out.id1 = -1;
    out.v2 = gt8_neg_inf_f32();
    out.id2 = -1;
    if (!local_logits || V_local <= 0) return out;
    for (int32_t i = 0; i < V_local; ++i) {
        const float v = local_logits[i];
        if (!gt8_isfinite_f32(v)) continue;
        const int32_t gid = vocab_off + i;
        if (cand_better(v, gid, out.v1, out.id1)) {
            out.v2 = out.v1;
            out.id2 = out.id1;
            out.v1 = v;
            out.id1 = gid;
        } else if (cand_better(v, gid, out.v2, out.id2)) {
            out.v2 = v;
            out.id2 = gid;
        }
    }
    return out;
}

// Gathers, deduplicates, and canonically sorts up to 8 global top candidates
// from `world_size` (1..4) ranks' `RankTop2Cand` records.
DS41_GT8_HD int32_t gather_top8_from_ranks(
    const RankTop2Cand* raw_ranks,
    int32_t world_size,
    Top8Cand out_cands[kTop8MaxCands]
) noexcept {
    int32_t n = 0;
    if (!raw_ranks || world_size <= 0) return 0;
    const int32_t w = (world_size > kTop8Ranks) ? kTop8Ranks : world_size;

    auto push_cand = [&](float v, int32_t id) {
        if (id < 0 || !gt8_isfinite_f32(v)) return;
        for (int32_t k = 0; k < n; ++k) {
            if (out_cands[k].id == id) {
                if (v > out_cands[k].logit) out_cands[k].logit = v;
                return;
            }
        }
        if (n < kTop8MaxCands) {
            out_cands[n++] = {v, id};
        }
    };

    for (int32_t r = 0; r < w; ++r) {
        push_cand(raw_ranks[r].v1, raw_ranks[r].id1);
        push_cand(raw_ranks[r].v2, raw_ranks[r].id2);
    }

    // Insertion sort (<= 8 items, deterministic canonical order, 0-ULP host+device).
    for (int32_t i = 1; i < n; ++i) {
        const Top8Cand key = out_cands[i];
        int32_t j = i - 1;
        while (j >= 0 && cand_better(key.logit, key.id, out_cands[j].logit, out_cands[j].id)) {
            out_cands[j + 1] = out_cands[j];
            --j;
        }
        out_cands[j + 1] = key;
    }
    return n;
}

// Convenience helper: extract top-2 per TP shard on CPU (simulating 4-rank gather).
inline Top8GatherPacket extract_tp4_top2_packet_cpu(
    const float* full_logits,
    int32_t V,
    int32_t world_size = 4
) noexcept {
    Top8GatherPacket pkt{};
    if (!full_logits || V <= 0 || world_size <= 0) return pkt;
    const int32_t w = (world_size > kTop8Ranks) ? kTop8Ranks : world_size;
    const int32_t base = V / w;
    const int32_t rem  = V % w;
    for (int32_t r = 0; r < w; ++r) {
        const int32_t off = r * base + ((r < rem) ? r : rem);
        const int32_t len = base + ((r < rem) ? 1 : 0);
        pkt.rank[r] = extract_local_top2(full_logits + off, len, off);
    }
    return pkt;
}

// ============================================================================
// 5. Conditional Exact-Gumbel Top-8 Draft Switcher (`pick_top8`)
//
// Switches primary greedy `id1 -> cid` ONLY when:
//   d = v1 - v_cid < dmax
//   AND (g_cid - g_id1) > (a * d + b) / T
// where `g_v = philox_ds41_gumbel_f64(seed, seq_pos, v)` is the EXACT target
// Gumbel noise. Among all clearing runner-ups, picks the candidate with largest
// excess margin `(g_cid - g_id1) - (a * d + b) / T` (canonical ascending id on
// exact ties). Also selects the optimal `fork_alt_id != primary_id` for 1-row
// Shared-Gumbel Fork (the #2 predicted target Gumbel-Max winner among top-8!).
// ============================================================================

struct Top8PickResult {
    int32_t primary_id    = -1;   // Final drafted token (either id1 or switched cid)
    int32_t fork_alt_id   = -1;   // Best distinct runner-up for 1-row Shared-Gumbel Fork
    int32_t greedy_id     = -1;   // Clean greedy argmax id1
    float   greedy_v1     = 0.0f; // Clean logit of id1
    float   picked_v      = 0.0f; // Clean logit of primary_id
    float   gap_12        = 0.0f; // Clean top1 - top2 logit gap (for survival MLP / fork gate)
    double  gumbel_diff   = 0.0;  // g_picked - g_id1 (0.0 if unswitched)
    double  switch_margin = 0.0;  // (g_picked - g_id1) - (a * d + b) / T (0.0 if unswitched)
    double  alt_score_gap = 0.0;  // Predicted Gumbel-Max score gap: primary_score - fork_alt_score
    uint8_t switched      = 0;    // 1 iff primary_id != greedy_id
    uint8_t n_cands       = 0;    // Number of valid unique candidates in [0..8]
    uint8_t n_eligible    = 0;    // Number of runner-ups with d < dmax
    uint8_t policy_used   = 0;    // static_cast<uint8_t>(DraftNoisePolicy)
};

DS41_GT8_HD Top8PickResult pick_top8(
    const RankTop2Cand* raw_ranks,
    int32_t world_size,
    uint64_t seed,
    uint64_t seq_pos,
    const SampleParams& sp,
    const Top8SwitchConfig& cfg = Top8SwitchConfig{},
    bverify::SpecVerifyMode verify_mode = bverify::SpecVerifyMode::Gumbel
) noexcept {
    Top8PickResult res{};
    Top8Cand cands[kTop8MaxCands];
    const int32_t n = gather_top8_from_ranks(raw_ranks, world_size, cands);
    res.n_cands = static_cast<uint8_t>(n);
    if (n <= 0) return res;

    const int32_t id1 = cands[0].id;
    const float   v1  = cands[0].logit;
    res.greedy_id  = id1;
    res.greedy_v1  = v1;
    res.primary_id = id1;
    res.picked_v   = v1;
    res.gap_12     = (n >= 2) ? (v1 - cands[1].logit) : 1e6f;
    res.fork_alt_id = (n >= 2) ? cands[1].id : -1;

    const DraftNoisePolicy pol = select_draft_noise_policy(verify_mode, sp, cfg.enabled);
    res.policy_used = static_cast<uint8_t>(pol);

    // Guarded fallback: greedy clean when T <= 0, disabled, or non-Gumbel verify mode.
    if (pol != DraftNoisePolicy::SharedGumbelTop8 || n <= 1) {
        return res;
    }

    const Top8SwitchParams sw = cfg.select_for_top_p(sp.top_p);
    const double inv_t = 1.0 / static_cast<double>(sp.temperature);
    const double g0 = philox_ds41_gumbel_f64(seed, seq_pos, static_cast<uint32_t>(id1));

    // Predicted target Gumbel-Max score centered at v1:
    //   S_pred(id1) = g0
    //   S_pred(cid) = g_cid - a * (v1 - v_cid) / T
    // Switch criterion: S_pred(cid) - b / T > S_pred(id1)
    //   <=> (g_cid - g0) > (a * d + b) / T   (strictly identical!)
    double best_margin = 0.0;
    double best_gdiff  = 0.0;
    int32_t best_id    = id1;
    float   best_v     = v1;
    uint8_t n_elig     = 0;

    // Also track predicted target scores across all top-8 candidates so we can
    // select the single best distinct `fork_alt_id != primary_id` for 1-row Fork!
    double cand_pred_score[kTop8MaxCands];
    cand_pred_score[0] = g0;
    for (int32_t i = 1; i < n; ++i) {
        const double d = static_cast<double>(v1) - static_cast<double>(cands[i].logit);
        if (d < sw.dmax) {
            if (!cfg.conditional_top2 || i == 1) ++n_elig;
            const double gc = philox_ds41_gumbel_f64(seed, seq_pos, static_cast<uint32_t>(cands[i].id));
            const double gdiff = gc - g0;
            const double thresh = (sw.a * d + sw.b) * inv_t;
            const double margin = gdiff - thresh;
            cand_pred_score[i] = gc - sw.a * d * inv_t;
            if (cfg.conditional_top2 && i != 1) continue;
            if (margin > best_margin || (margin == best_margin && margin > 0.0 && cands[i].id < best_id)) {
                best_margin = margin;
                best_gdiff  = gdiff;
                best_id     = cands[i].id;
                best_v      = cands[i].logit;
            }
        } else {
            // Outside dmax: never evaluated for switching; low predicted score fallback
            cand_pred_score[i] = gt8_neg_inf();
        }
    }

    res.primary_id    = best_id;
    res.picked_v      = best_v;
    res.gumbel_diff   = best_gdiff;
    res.switch_margin = best_margin;
    res.switched      = (best_id != id1) ? 1u : 0u;
    res.n_eligible    = n_elig;

    // Pick best fork sibling `alt != primary_id`: highest predicted Gumbel-Max score
    // among eligible candidates (falling back to clean runner-up if none eligible).
    int32_t best_alt_idx = -1;
    double  best_alt_sc  = gt8_neg_inf();
    double  primary_sc   = g0;
    for (int32_t i = 0; i < n; ++i) {
        if (cands[i].id == best_id) {
            primary_sc = cand_pred_score[i];
            continue;
        }
        const double sc = cand_pred_score[i];
        if (best_alt_idx < 0 || sc > best_alt_sc ||
            (sc == best_alt_sc && cands[i].id < cands[best_alt_idx].id)) {
            best_alt_sc  = sc;
            best_alt_idx = i;
        }
    }
    if (best_alt_idx >= 0) {
        res.fork_alt_id = cands[best_alt_idx].id;
        res.alt_score_gap = gt8_isfinite_f64(best_alt_sc) ? (primary_sc - best_alt_sc) : 1e6;
    } else {
        res.fork_alt_id = -1;
        res.alt_score_gap = 1e6;
    }
    return res;
}

// Clean top-8 softmax probabilities for `1-row Fork` (`p_top1` for primary_id,
// `p_top2` for distinct `fork_alt_id != primary_id`). Host + Device 0-ULP identical!
DS41_GT8_HD void compute_top8_fork_probs(
    const RankTop2Cand* raw_ranks,
    int32_t world_size,
    const Top8PickResult& pick,
    float temperature,
    float& out_p1,
    float& out_p2
) noexcept {
    Top8Cand cands[kTop8MaxCands];
    const int32_t n = gather_top8_from_ranks(raw_ranks, world_size, cands);
    if (n <= 0) {
        out_p1 = 0.0f;
        out_p2 = 0.0f;
        return;
    }
    if (n == 1) {
        out_p1 = 1.0f;
        out_p2 = 0.0f;
        return;
    }
    const double inv_t = (gt8_isfinite_f32(temperature) && temperature > 0.0f)
        ? (1.0 / static_cast<double>(temperature))
        : 1.0;
    const double v0 = static_cast<double>(cands[0].logit);
    double w[kTop8MaxCands];
    double sum_w = 0.0;
    int32_t idx_p = -1;
    int32_t idx_a = -1;
    for (int32_t i = 0; i < n; ++i) {
        const double dx = (static_cast<double>(cands[i].logit) - v0) * inv_t;
        const double wi = (dx > -745.0) ? bverify::bv_exp(dx) : 0.0;
        w[i] = wi;
        sum_w += wi;
        if (cands[i].id == pick.primary_id) idx_p = i;
        if (cands[i].id == pick.fork_alt_id) idx_a = i;
    }
    const double inv_z = (sum_w > 0.0 && gt8_isfinite_f64(sum_w)) ? (1.0 / sum_w) : 0.0;
    const double p1 = (idx_p >= 0) ? bverify::bv_clamp01(w[idx_p] * inv_z) : 0.0;
    const double p2 = (idx_a >= 0) ? bverify::bv_clamp01(w[idx_a] * inv_z) : 0.0;
    out_p1 = static_cast<float>(p1);
    out_p2 = static_cast<float>(p2);
}

// Compact 48-byte per-(j, b) DSpark Top-8/Top-16 output record (host + device POD).
// Transferred ONLY in the single final D2H (never on the RoCE wire; wire stays <= 112 B/rank!).
// Pass 15S Wave 1 / Pass 16G / Pass 16N:
//   - When T > 0 (Shared-Gumbel): `p_top1 = pi_primary`, `p_top2 = pi_alt`, `p_top3 = pi_alt2`
//     (Gumbel-realized / Bayes Top-16 posteriors with exact unseen tail LSE), `pad` bit 0
//     (`kFlagGumbelPosterior`) set, and `reserved` encodes FP32 `alt_score_gap`!
//   - When T <= 0 (Greedy): `p_top1`, `p_top2`, `p_top3` hold exact full-129K clean softmax probs.
struct alignas(16) DsparkTop8Out {
    static constexpr uint16_t kFlagGumbelPosterior = 1u;
    static constexpr uint16_t kFlagBayesTop16      = 2u;

    int32_t  primary_id   = -1;
    int32_t  fork_alt_id  = -1;
    float    conf         = -1.0f;
    float    p_top1       = 0.0f;
    float    p_top2       = 0.0f;
    float    gap_12       = 0.0f;
    uint8_t  switched     = 0u;
    uint8_t  n_cands      = 0u;
    uint16_t pad          = 0u;
    uint32_t reserved     = 0u;
    int32_t  fork2_alt_id = -1;   // Pass 16N: #3 sibling candidate for F=2 width-3 / 2-depth renewal tree
    float    p_top3       = 0.0f; // Pass 16N: posterior pi_alt2 (T > 0) or clean full-129K p3 (T <= 0)
    uint64_t pad2         = 0u;   // Explicit zero padding for 16-byte alignment & bit-exact memcmp

    DS41_GT8_HD bool is_gumbel_posterior() const noexcept {
        return (pad & kFlagGumbelPosterior) != 0u;
    }
    DS41_GT8_HD void set_gumbel_posterior(bool v) noexcept {
        if (v) {
            pad = static_cast<uint16_t>(pad | kFlagGumbelPosterior);
        } else {
            pad = static_cast<uint16_t>(pad & static_cast<uint16_t>(~kFlagGumbelPosterior));
        }
    }
    DS41_GT8_HD bool is_bayes_top16() const noexcept {
        return (pad & kFlagBayesTop16) != 0u;
    }
    DS41_GT8_HD void set_bayes_top16(bool v) noexcept {
        if (v) {
            pad = static_cast<uint16_t>(pad | kFlagBayesTop16);
        } else {
            pad = static_cast<uint16_t>(pad & static_cast<uint16_t>(~kFlagBayesTop16));
        }
    }
    DS41_GT8_HD void set_alt_score_gap_f32(float g) noexcept {
#ifdef __CUDA_ARCH__
        reserved = __float_as_uint(g);
#else
        uint32_t bits = 0u;
        std::memcpy(&bits, &g, sizeof(bits));
        reserved = bits;
#endif
    }
    DS41_GT8_HD float alt_score_gap_f32() const noexcept {
#ifdef __CUDA_ARCH__
        return __uint_as_float(reserved);
#else
        float g = 0.0f;
        std::memcpy(&g, &reserved, sizeof(g));
        return g;
#endif
    }
};

// The additional records immediately follow the K primary proposals. Match
// the actual root after WPR before consuming a precomputed continuation.
// Depth 0 uses the direct `root`/`count`/`rows` members for source compatibility;
// optional depths 1..2 live in `extra_roots`/`extra_counts`/`extra_rows`.
struct GraphYContinuation {
    int root = -1;
    int count = 0;
    DsparkTop8Out rows[ytree_p28a::kMaxContSteps]{};
    int extra_roots[host_seam::kMaxInGraphYDepths - 1] = {-1, -1};
    int extra_counts[host_seam::kMaxInGraphYDepths - 1]{};
    DsparkTop8Out extra_rows[host_seam::kMaxInGraphYDepths - 1][ytree_p28a::kMaxContSteps]{};

    void set_depth(int depth, int alt, int n, const DsparkTop8Out* src) noexcept {
        if (depth < 0 || depth >= host_seam::kMaxInGraphYDepths) return;
        const int clamped = std::clamp(n, 0, static_cast<int>(ytree_p28a::kMaxContSteps));
        if (depth == 0) {
            root = alt;
            count = clamped;
            if (src && clamped > 0) std::copy_n(src, clamped, rows);
        } else {
            extra_roots[depth - 1] = alt;
            extra_counts[depth - 1] = clamped;
            if (src && clamped > 0) std::copy_n(src, clamped, extra_rows[depth - 1]);
        }
    }

    int count_for(int depth, int alt) const noexcept {
        if (alt < 0 || depth < 0 || depth >= host_seam::kMaxInGraphYDepths) return 0;
        if (depth == 0) return (root >= 0 && alt == root) ? count : 0;
        const int r = extra_roots[depth - 1];
        return (r >= 0 && alt == r) ? extra_counts[depth - 1] : 0;
    }

    bool get(int depth, int alt, int n, int32_t* tokens, double* probs) const noexcept {
        if (depth < 0 || depth >= host_seam::kMaxInGraphYDepths ||
            n < 1 || n > ytree_p28a::kMaxContSteps || !tokens || !probs) return false;
        const int r = (depth == 0) ? root : extra_roots[depth - 1];
        const int c = (depth == 0) ? count : extra_counts[depth - 1];
        const DsparkTop8Out* src = (depth == 0) ? rows : extra_rows[depth - 1];
        if (r < 0 || alt != r || n > c) return false;
        for (int i = 0; i < n; ++i)
            if (src[i].primary_id < 0 || src[i].primary_id >= kVocabSize) return false;
        for (int i = 0; i < n; ++i) {
            tokens[i] = src[i].primary_id;
            probs[i] = src[i].p_top1;
        }
        return true;
    }
};

static_assert(sizeof(DsparkTop8Out) == 48, "DsparkTop8Out must be 48 bytes");
static_assert(std::is_trivially_copyable<DsparkTop8Out>::value, "DsparkTop8Out must be POD");

// ============================================================================
// 6. Exact Shared-Gumbel Verification (`GSAMPLE=2`) & 1-Row Fork Verification
//    100% Pointwise Bit-Identical to Non-Speculative `sample_token_exact`!
// ============================================================================

struct SharedGumbelShardMax {
    double  best_score = -1e300;
    int32_t best_id    = -1;
    int32_t pad        = 0;
};
static_assert(sizeof(SharedGumbelShardMax) == 16, "SharedGumbelShardMax must be 16 bytes");

// Untruncated (top_p >= 1.0, top_k <= 0) sharded Shared-Gumbel argmax per TP rank.
inline SharedGumbelShardMax compute_shard_shared_gumbel_max_cpu(
    const float* local_logits,
    int32_t V_local,
    int32_t vocab_off,
    uint64_t seq_pos,
    const SampleParams& sp
) noexcept {
    SharedGumbelShardMax out{};
    out.best_score = gt8_neg_inf();
    out.best_id = -1;
    if (!local_logits || V_local <= 0) return out;
    const bool greedy = (!std::isfinite(sp.temperature) || sp.temperature <= 0.0f);
    const double inv_t = greedy ? 1.0 : (1.0 / static_cast<double>(sp.temperature));
    for (int32_t i = 0; i < V_local; ++i) {
        const float lf = local_logits[i];
        const double l = std::isfinite(lf) ? static_cast<double>(lf) : gt8_neg_inf();
        const int32_t gid = vocab_off + i;
        const double sc = greedy
            ? l
            : (l * inv_t + philox_ds41_gumbel_f64(sp.seed, seq_pos, static_cast<uint32_t>(gid)));
        if (out.best_id < 0 || sc > out.best_score || (sc == out.best_score && gid < out.best_id)) {
            out.best_score = sc;
            out.best_id = gid;
        }
    }
    return out;
}

DS41_GT8_HD int32_t merge_shared_gumbel_shards(
    const SharedGumbelShardMax* shards,
    int32_t world_size
) noexcept {
    int32_t best_id = -1;
    double best_sc = gt8_neg_inf();
    if (!shards || world_size <= 0) return -1;
    for (int32_t r = 0; r < world_size; ++r) {
        if (shards[r].best_id < 0) continue;
        const double sc = shards[r].best_score;
        const int32_t id = shards[r].best_id;
        if (best_id < 0 || sc > best_sc || (sc == best_sc && id < best_id)) {
            best_sc = sc;
            best_id = id;
        }
    }
    return best_id;
}

struct SharedGumbelVerifyResult {
    int32_t accepted_drafts = 0;     // Primary accepted drafts in [0..K]
    int32_t emitted_count   = 0;     // Total exact tokens emitted in [1..K+1]
    int32_t emitted_tokens[kTop8MaxSpecK + 2]{};
    int32_t target_tokens[kTop8MaxSpecK + 1]{}; // Exact y_0..y_a for diagnostics
    bool    fork_hit        = false; // True iff any fork branch caught primary rejection
    int32_t fork_hit_idx    = -1;    // Pass 16N: Winning fork branch index (0..F-1), or -1 if none
};

struct SharedGumbelForkBranch {
    int32_t      fork_depth    = -1;      // j* in [0..K-1], or < 0 to disable branch
    int32_t      alt_token     = -1;      // alt_{j*} != draft_tokens[j*]
    const float* target_logits = nullptr; // [V] target logits after (d_0..d_{j*-1}, alt_{j*})
};

// Exact Shared-Gumbel Verification (`verify_shared_gumbel_exact`):
//   y_j = sample_token_exact(target_logits[j], V, base_pos + j, sp)
//       = argmax_{v in allowed} (z_j(v) / T + G_{seed, base_pos + j, v})
//   Accept draft d_j iff d_j == y_j; stop at first mismatch `a` and emit `y_a`
//   (or emit bonus `y_K` when all K drafts match).
//
// Strictly 0-ULP pointwise identical (TVD = 0.0) for ANY draft sequence `d_0..d_{K-1}`,
// including `pick_top8` conditioned on the exact same Philox Gumbel noise `G`!
inline SharedGumbelVerifyResult verify_shared_gumbel_exact(
    const float* target_logits, // [(K + 1) * V]
    const int32_t* draft_tokens,// [K]
    int32_t K,
    int32_t V,
    uint64_t base_pos,
    const SampleParams& sp,
    int32_t world_size = 1
) noexcept {
    SharedGumbelVerifyResult res{};
    if (!target_logits || V <= 0 || K < 0 || K > kTop8MaxSpecK) return res;

    const bool use_sharded = (world_size > 1) &&
                             !(sp.top_p > 0.0f && sp.top_p < 1.0f) &&
                             !(sp.top_k > 0 && sp.top_k < V);

    auto eval_target = [&](const float* row, uint64_t pos) -> int32_t {
        if (!use_sharded) {
            return sample_token_exact(row, V, pos, sp);
        }
        SharedGumbelShardMax sh[kTop8Ranks];
        const int32_t w = (world_size > kTop8Ranks) ? kTop8Ranks : world_size;
        const int32_t base = V / w;
        const int32_t rem  = V % w;
        for (int32_t r = 0; r < w; ++r) {
            const int32_t off = r * base + ((r < rem) ? r : rem);
            const int32_t len = base + ((r < rem) ? 1 : 0);
            sh[r] = compute_shard_shared_gumbel_max_cpu(row + off, len, off, pos, sp);
        }
        return merge_shared_gumbel_shards(sh, w);
    };

    int32_t a = 0;
    for (int32_t j = 0; j < K; ++j) {
        const int32_t yj = eval_target(target_logits + static_cast<size_t>(j) * V,
                                       base_pos + static_cast<uint64_t>(j));
        res.target_tokens[j] = yj;
        if (draft_tokens && draft_tokens[j] == yj) {
            res.emitted_tokens[res.emitted_count++] = yj;
            ++a;
        } else {
            res.emitted_tokens[res.emitted_count++] = yj;
            res.accepted_drafts = a;
            return res;
        }
    }
    // All K drafts accepted -> emit exact bonus token at base_pos + K
    const int32_t y_bon = eval_target(target_logits + static_cast<size_t>(K) * V,
                                      base_pos + static_cast<uint64_t>(K));
    res.target_tokens[K] = y_bon;
    res.emitted_tokens[res.emitted_count++] = y_bon;
    res.accepted_drafts = K;
    return res;
}

// Pass 16N: Exact Shared-Gumbel Verification + Multi-Branch Renewal Tree (`F in 0..2`, `M <= 8`):
//   Supports BOTH Topology 2A (two distinct depths j1 != j2) AND Topology 2B (width-3 at single
//   depth j1 with distinct alt1 != alt2). If primary rejects at `a < K` AND branch `f` matches
//   `(fork_depth == a && alt_token == y_a)`, immediately consumes `forks[f].target_logits` to emit
//   exact `y_{a+1}`. Strictly 0-ULP pointwise identical (`TVD = 0.0`) for ANY T >= 0, top_p, top_k!
inline SharedGumbelVerifyResult verify_shared_gumbel_exact_with_forks(
    const float* target_logits,          // [(K + 1) * V]
    const int32_t* draft_tokens,         // [K]
    int32_t K,
    int32_t V,
    uint64_t base_pos,
    const SampleParams& sp,
    const SharedGumbelForkBranch* forks, // [num_forks]
    int32_t num_forks,
    int32_t world_size = 1
) noexcept {
    SharedGumbelVerifyResult res = verify_shared_gumbel_exact(
        target_logits, draft_tokens, K, V, base_pos, sp, world_size);
    if (!forks || num_forks <= 0) return res;

    for (int32_t f = 0; f < num_forks; ++f) {
        const auto& br = forks[f];
        if (br.fork_depth >= 0 && br.fork_depth < K &&
            br.target_logits != nullptr &&
            br.alt_token >= 0 &&
            res.accepted_drafts == br.fork_depth &&
            res.emitted_count == br.fork_depth + 1 &&
            res.emitted_tokens[br.fork_depth] == br.alt_token) {
            // Exact branch hit! Prefix (y_0..y_{a-1}, alt_token) == (y_0..y_a) -> emit exact y_{a+1}!
            const int32_t y_next = sample_token_exact(
                br.target_logits, V, base_pos + static_cast<uint64_t>(br.fork_depth + 1), sp);
            res.emitted_tokens[res.emitted_count++] = y_next;
            res.fork_hit     = true;
            res.fork_hit_idx = f;
            break;
        }
    }
    return res;
}

// Exact Shared-Gumbel Verification + 1-Row Fork (`M = K+1 -> K+2`):
//   If primary rejects at depth `j*` (`a == fork_depth`) AND `y_{j*} == fork_alt_token`,
//   immediately consumes the pre-evaluated fork row `target_fork_logits` (whose prefix is
//   `(d_0..d_{j*-1}, fork_alt_token) == (y_0..y_{j*-1}, y_{j*})`) to emit exact `y_{j*+1}`!
//   Strictly 0-ULP pointwise identical (`TVD = 0.0`) for ANY T >= 0, ANY top_p, ANY top_k!
inline SharedGumbelVerifyResult verify_shared_gumbel_exact_with_fork(
    const float* target_logits,      // [(K + 1) * V]
    const int32_t* draft_tokens,     // [K]
    int32_t K,
    int32_t V,
    uint64_t base_pos,
    const SampleParams& sp,
    int32_t fork_depth,              // j* in [0..K-1], or < 0 to disable fork
    int32_t fork_alt_token,          // alt_{j*} != draft_tokens[j*]
    const float* target_fork_logits, // [V] target logits after (d_0..d_{j*-1}, fork_alt_token)
    int32_t world_size = 1
) noexcept {
    const SharedGumbelForkBranch br{fork_depth, fork_alt_token, target_fork_logits};
    return verify_shared_gumbel_exact_with_forks(
        target_logits, draft_tokens, K, V, base_pos, sp, &br, 1, world_size);
}

// ============================================================================
// 7. Compact Survival Feature Extractor for Dinkelbach K* Calibration at T > 0
// ============================================================================

struct Top8SurvivalFeatures {
    float f[12]{}; // [v1_gap12, alt_score_gap, switched, n_eligible_norm, gdiff, margin,
                   //  inv_temp, is_top_p, depth_norm, prev_switched, cum_min_gap, p1_proxy]
};

DS41_GT8_HD Top8SurvivalFeatures extract_top8_survival_features(
    const Top8PickResult& pick,
    int32_t depth,
    const SampleParams& sp,
    bool prev_switched = false,
    float cum_min_gap = 10.0f
) noexcept {
    Top8SurvivalFeatures out{};
    const float inv_t = (gt8_isfinite_f32(sp.temperature) && sp.temperature > 0.0f)
        ? (1.0f / sp.temperature)
        : 0.0f;
    const float gap = (pick.gap_12 > 20.0f) ? 20.0f : ((pick.gap_12 < 0.0f) ? 0.0f : pick.gap_12);
    const float alt_gap = (pick.alt_score_gap > 20.0)
        ? 20.0f
        : ((pick.alt_score_gap < -20.0) ? -20.0f : static_cast<float>(pick.alt_score_gap));
    const float scaled_gap = gap * ((inv_t > 0.0f) ? inv_t : 1.0f);
    // 2-class sigmoid proxy for top-1 dominance
    const float p1_proxy = (scaled_gap > 20.0f)
        ? 1.0f
        : (1.0f / (1.0f + static_cast<float>(bverify::bv_exp(-static_cast<double>(scaled_gap)))));

    out.f[0]  = gap;
    out.f[1]  = alt_gap;
    out.f[2]  = static_cast<float>(pick.switched);
    out.f[3]  = static_cast<float>(pick.n_eligible) * (1.0f / 7.0f);
    out.f[4]  = static_cast<float>(pick.gumbel_diff);
    out.f[5]  = static_cast<float>(pick.switch_margin);
    out.f[6]  = inv_t;
    out.f[7]  = (gt8_isfinite_f32(sp.top_p) && sp.top_p > 0.0f && sp.top_p < 1.0f) ? 1.0f : 0.0f;
    out.f[8]  = static_cast<float>(depth) * (1.0f / 8.0f);
    out.f[9]  = prev_switched ? 1.0f : 0.0f;
    out.f[10] = (gap < cum_min_gap) ? gap : cum_min_gap;
    out.f[11] = p1_proxy;
    return out;
}

// ============================================================================
// 8. Pass 15S Wave 1: Top-4/Rank + Exact Residual LSE (48 B/rank -> 192 B < 256 B
//    inline Direct-MR RDMA, ZERO extra RoCE hops!) + Exact Gumbel-Realized
//    Posterior `pi(v, g)` + Clairvoyant B18 Survival + Wrong-Path Reuse
// ============================================================================

static constexpr int32_t kTop16MaxCands = 16; // 4 ranks x top-4 local logits

DS41_GT8_HD float gt8_expf(float x) noexcept {
#ifdef __CUDACC__
    return expf(x);
#else
    return std::exp(x);
#endif
}

DS41_GT8_HD float gt8_logf(float x) noexcept {
#ifdef __CUDACC__
    return logf(x);
#else
    return std::log(x);
#endif
}

DS41_GT8_HD float gt8_effective_inv_t(float temperature) noexcept {
    return (gt8_isfinite_f32(temperature) && temperature > 0.0f)
        ? (1.0f / temperature)
        : 1.0f;
}

// Cancellation-free online scaled log-sum-exp accumulator: tracks (tmax, tsum)
// representing `sum_i exp(x_i) = tsum * exp(tmax)`.
DS41_GT8_HD void lse_accum_scaled(float& tmax, float& tsum, float x) noexcept {
    if (!gt8_isfinite_f32(x)) return;
    if (tsum <= 0.0f || !gt8_isfinite_f32(tmax)) {
        tmax = x;
        tsum = 1.0f;
        return;
    }
    if (x > tmax) {
        const float d = tmax - x;
        tsum = ((d > -88.0f) ? (tsum * gt8_expf(d)) : 0.0f) + 1.0f;
        tmax = x;
    } else {
        const float d = x - tmax;
        if (d > -88.0f) tsum += gt8_expf(d);
    }
}

DS41_GT8_HD void lse_merge_scaled(
    float& amax, float& asum,
    float  bmax, float  bsum
) noexcept {
    if (bsum <= 0.0f || !gt8_isfinite_f32(bmax)) return;
    if (asum <= 0.0f || !gt8_isfinite_f32(amax)) {
        amax = bmax;
        asum = bsum;
        return;
    }
    if (bmax > amax) {
        const float d = amax - bmax;
        asum = ((d > -88.0f) ? (asum * gt8_expf(d)) : 0.0f) + bsum;
        amax = bmax;
    } else {
        const float d = bmax - amax;
        if (d > -88.0f) asum += bsum * gt8_expf(d);
    }
}

DS41_GT8_HD float lse_finalize_scaled(float tmax, float tsum) noexcept {
    if (tsum <= 0.0f || !gt8_isfinite_f32(tmax)) return gt8_neg_inf_f32();
    return tmax + gt8_logf(tsum);
}

// Templated cancellation-free push of a unique candidate `(v, id)` into sorted local
// top-K_CAP + exact residual tail LSE. Any evicted (K_CAP+1)-th candidate is seamlessly
// folded into `(tmax, tsum)` with ZERO cancellation!
template <int K_CAP>
DS41_GT8_HD void topk_lse_push_unique(
    float v, int32_t id, float inv_t,
    float bv[K_CAP], int32_t bid[K_CAP],
    float& tmax, float& tsum
) noexcept {
    static_assert(K_CAP >= 1 && K_CAP <= 16, "K_CAP must be in [1, 16]");
    if (id < 0 || !gt8_isfinite_f32(v)) return;
    for (int k = 0; k < K_CAP; ++k) {
        if (bid[k] == id) return;
    }
    if (cand_better(v, id, bv[K_CAP - 1], bid[K_CAP - 1])) {
        if (bid[K_CAP - 1] >= 0 && gt8_isfinite_f32(bv[K_CAP - 1])) {
            lse_accum_scaled(tmax, tsum, bv[K_CAP - 1] * inv_t);
        }
        int pos = K_CAP - 1;
        while (pos > 0 && cand_better(v, id, bv[pos - 1], bid[pos - 1])) {
            bv[pos]  = bv[pos - 1];
            bid[pos] = bid[pos - 1];
            --pos;
        }
        bv[pos]  = v;
        bid[pos] = id;
    } else {
        lse_accum_scaled(tmax, tsum, v * inv_t);
    }
}

// Associative merge of two disjoint Top-K_CAP + residual LSE states.
template <int K_CAP>
DS41_GT8_HD void topk_lse_merge(
    float av[K_CAP], int32_t aid[K_CAP], float& amax, float& asum,
    const float bv[K_CAP], const int32_t bid[K_CAP], float bmax, float bsum,
    float inv_t
) noexcept {
    lse_merge_scaled(amax, asum, bmax, bsum);
    for (int k = 0; k < K_CAP; ++k) {
        if (bid[k] >= 0 && gt8_isfinite_f32(bv[k])) {
            topk_lse_push_unique<K_CAP>(bv[k], bid[k], inv_t, av, aid, amax, asum);
        }
    }
}

// Push a unique candidate `(v, id)` into sorted local top-4 + exact residual tail LSE.
// Any evicted 5th candidate is seamlessly folded into `(tmax, tsum)` with ZERO cancellation!
DS41_GT8_HD void top4_lse_push_unique(
    float v, int32_t id, float inv_t,
    float bv[4], int32_t bid[4],
    float& tmax, float& tsum
) noexcept {
    topk_lse_push_unique<4>(v, id, inv_t, bv, bid, tmax, tsum);
}

// Associative merge of two disjoint Top-4 + residual LSE states.
DS41_GT8_HD void top4_lse_merge(
    float av[4], int32_t aid[4], float& amax, float& asum,
    const float bv[4], const int32_t bid[4], float bmax, float bsum,
    float inv_t
) noexcept {
    topk_lse_merge<4>(av, aid, amax, asum, bv, bid, bmax, bsum, inv_t);
}

// 48-byte 16-byte-aligned per-rank Top-4 + Exact Residual LSE wire record.
// 4 ranks x 48 B = 192 B/slot (< 256 B inline Direct-MR RDMA, ZERO extra RoCE hops!).
struct alignas(16) RankTop4LseCand {
    float   v[4]       = { -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f };
    int32_t id[4]      = { -1, -1, -1, -1 };
    float   res_lse    = -3.402823466e+38f; // logsumexp(v_tail * inv_t_used) over all V_local - 4 tail logits
    float   res_max    = -3.402823466e+38f; // max(v_tail * inv_t_used) for associative CTA reduction
    float   res_sum    = 0.0f;              // sum(exp(v_tail * inv_t_used - res_max))
    float   inv_t_used = 1.0f;              // 1/T (or 1.0 when greedy) used when accumulating res_lse
};
static_assert(sizeof(RankTop4LseCand) == 48, "RankTop4LseCand must be exactly 48 bytes");
static_assert(std::is_trivially_copyable<RankTop4LseCand>::value, "RankTop4LseCand must be POD");

struct alignas(16) Top16LseGatherPacket {
    RankTop4LseCand rank[kTop8Ranks];
};
static_assert(sizeof(Top16LseGatherPacket) == 192,
              "Top16LseGatherPacket must be exactly 192 bytes (< 256 B inline Direct-MR RDMA)");
static_assert(std::is_trivially_copyable<Top16LseGatherPacket>::value,
              "Top16LseGatherPacket must be POD");

// Extracts local top-4 clean logits + exact cancellation-free residual LSE of all
// remaining (V_local - 4) logits scaled by `inv_t = (T > 0) ? 1/T : 1.0`.
DS41_GT8_HD RankTop4LseCand extract_local_top4_lse(
    const float* local_logits,
    int32_t V_local,
    int32_t vocab_off,
    float temperature = 1.0f
) noexcept {
    RankTop4LseCand out{};
    const float neg_inf = gt8_neg_inf_f32();
    const float inv_t = gt8_effective_inv_t(temperature);
    for (int k = 0; k < 4; ++k) {
        out.v[k]  = neg_inf;
        out.id[k] = -1;
    }
    out.res_lse    = neg_inf;
    out.res_max    = neg_inf;
    out.res_sum    = 0.0f;
    out.inv_t_used = inv_t;
    if (!local_logits || V_local <= 0) return out;
    for (int32_t i = 0; i < V_local; ++i) {
        const float lv = local_logits[i];
        if (!gt8_isfinite_f32(lv)) continue;
        top4_lse_push_unique(lv, vocab_off + i, inv_t, out.v, out.id, out.res_max, out.res_sum);
    }
    out.res_lse = lse_finalize_scaled(out.res_max, out.res_sum);
    return out;
}

// Convenience CPU helper simulating 4-rank TP4 Top-4 + residual LSE gather.
inline Top16LseGatherPacket extract_tp4_top4_lse_packet_cpu(
    const float* full_logits,
    int32_t V,
    int32_t world_size = 4,
    float temperature = 1.0f
) noexcept {
    Top16LseGatherPacket pkt{};
    const float neg_inf = gt8_neg_inf_f32();
    const float inv_t = gt8_effective_inv_t(temperature);
    for (int r = 0; r < kTop8Ranks; ++r) {
        for (int k = 0; k < 4; ++k) {
            pkt.rank[r].v[k]  = neg_inf;
            pkt.rank[r].id[k] = -1;
        }
        pkt.rank[r].res_lse    = neg_inf;
        pkt.rank[r].res_max    = neg_inf;
        pkt.rank[r].res_sum    = 0.0f;
        pkt.rank[r].inv_t_used = inv_t;
    }
    if (!full_logits || V <= 0 || world_size <= 0) return pkt;
    const int32_t w = (world_size > kTop8Ranks) ? kTop8Ranks : world_size;
    const int32_t base = V / w;
    const int32_t rem  = V % w;
    for (int32_t r = 0; r < w; ++r) {
        const int32_t off = r * base + ((r < rem) ? r : rem);
        const int32_t len = base + ((r < rem) ? 1 : 0);
        pkt.rank[r] = extract_local_top4_lse(full_logits + off, len, off, temperature);
    }
    return pkt;
}

// Gathers, deduplicates, and canonically sorts up to 16 global top candidates from
// `world_size` (1..4) ranks' `RankTop4LseCand` records, AND combines all ranks'
// unseen residual LSEs into exact global FP64 `out_tail_lse` (in `v * target_inv_t` units).
DS41_GT8_HD int32_t gather_top16_lse_from_ranks(
    const RankTop4LseCand* raw_ranks,
    int32_t world_size,
    Top8Cand out_cands[kTop16MaxCands],
    double& out_tail_lse,
    double target_inv_t = 1.0
) noexcept {
    out_tail_lse = gt8_neg_inf();
    int32_t n = 0;
    if (!raw_ranks || world_size <= 0) return 0;
    const int32_t w = (world_size > kTop8Ranks) ? kTop8Ranks : world_size;

    auto push_cand = [&](float v, int32_t id) {
        if (id < 0 || !gt8_isfinite_f32(v)) return;
        for (int32_t k = 0; k < n; ++k) {
            if (out_cands[k].id == id) {
                if (v > out_cands[k].logit) out_cands[k].logit = v;
                return;
            }
        }
        if (n < kTop16MaxCands) {
            out_cands[n++] = {v, id};
        }
    };

    double r_lse[kTop8Ranks];
    double max_r_lse = gt8_neg_inf();
    for (int32_t r = 0; r < w; ++r) {
        for (int k = 0; k < 4; ++k) {
            push_cand(raw_ranks[r].v[k], raw_ranks[r].id[k]);
        }
        double rl = gt8_neg_inf();
        if (gt8_isfinite_f32(raw_ranks[r].res_lse)) {
            rl = static_cast<double>(raw_ranks[r].res_lse);
            const double src_inv_t = (gt8_isfinite_f32(raw_ranks[r].inv_t_used) && raw_ranks[r].inv_t_used > 0.0f)
                ? static_cast<double>(raw_ranks[r].inv_t_used)
                : 1.0;
            if (gt8_isfinite_f64(target_inv_t) && target_inv_t > 0.0 &&
                (src_inv_t != target_inv_t) && gt8_isfinite_f32(raw_ranks[r].res_max)) {
                const double rm = static_cast<double>(raw_ranks[r].res_max);
                rl = (rl - rm) + rm * (target_inv_t / src_inv_t);
            }
        }
        r_lse[r] = rl;
        if (gt8_isfinite_f64(rl) && rl > max_r_lse) max_r_lse = rl;
    }

    if (gt8_isfinite_f64(max_r_lse)) {
        double sum_e = 0.0;
        for (int32_t r = 0; r < w; ++r) {
            if (gt8_isfinite_f64(r_lse[r])) {
                const double d = r_lse[r] - max_r_lse;
                if (d > -745.0) sum_e += bverify::bv_exp(d);
            }
        }
        if (sum_e > 0.0 && gt8_isfinite_f64(sum_e)) {
            out_tail_lse = max_r_lse + bverify::bv_log(sum_e);
        }
    }

    // Deterministic insertion sort (<= 16 items, 0-ULP identical host+device).
    for (int32_t i = 1; i < n; ++i) {
        const Top8Cand key = out_cands[i];
        int32_t j = i - 1;
        while (j >= 0 && cand_better(key.logit, key.id, out_cands[j].logit, out_cands[j].id)) {
            out_cands[j + 1] = out_cands[j];
            --j;
        }
        out_cands[j + 1] = key;
    }
    return n;
}

struct Top16PickResult {
    int32_t primary_id          = -1;
    int32_t fork_alt_id         = -1;
    int32_t fork2_alt_id        = -1;   // Pass 16G: #3 sibling candidate (for F<=2 renewal trees)
    int32_t greedy_id           = -1;
    float   greedy_v1           = 0.0f;
    float   picked_v            = 0.0f;
    float   gap_12              = 0.0f;
    // The T=0 parity contract compares the whole object representation.
    // Name both padding regions so initialization covers every byte.
    uint32_t reserved_alignment = 0;
    double  gumbel_diff         = 0.0;
    double  switch_margin       = 0.0;
    double  alt_score_gap       = 0.0;  // Realized score gap: S_real(primary) - S_real(fork_alt)
    double  pi_primary          = 0.0;  // T > 0: Gumbel-realized posterior P(primary wins | g, tail_lse); T <= 0: exact full-129K clean p_top1
    double  pi_alt              = 0.0;  // T > 0: Gumbel-realized posterior P(fork_alt wins | g, tail_lse); T <= 0: exact full-129K clean p_top2
    double  pi_alt2             = 0.0;  // Pass 16G: posterior P(fork2_alt wins | g, tail_lse)
    double  pi_tail             = 0.0;  // Posterior probability that an unseen tail token (outside Top-16) wins
    double  clean_p1            = 0.0;  // Exact full-129K clean softmax prob of primary_id (via Z_full)
    double  clean_p2            = 0.0;  // Exact full-129K clean softmax prob of fork_alt_id (via Z_full)
    double  tail_lse            = -1e300;
    uint8_t switched            = 0;
    uint8_t n_cands             = 0;
    uint8_t n_eligible          = 0;
    uint8_t policy_used         = 0;
    uint8_t is_gumbel_posterior = 0;    // 1 iff pi_primary/pi_alt are Gumbel-realized posteriors (T > 0)
    uint8_t used_bayes          = 0;    // 1 iff Pass 16G <4KB score_top16_bayes was used
    uint16_t reserved_tail      = 0;
};
static_assert(sizeof(Top16PickResult) == 120, "Preserve the Top16 pick layout");

// ============================================================================
// 8b. Pass 16G: Asymmetric 12+2+1+1 Top-16 + Exact Residual LSE (112 B/rank ->
//     448 B total, 1-hop Direct-MR RDMA, captures 99.94-100.0% of Global Top-16
//     under contiguous BPE vocab sharding where Rank 0 holds 89.97% of winners!)
// ============================================================================

static constexpr int32_t kAsymMaxRankCands = 12;

DS41_GT8_HD constexpr int32_t asym_rank_k_local(int32_t rank, int32_t world_size) noexcept {
    if (world_size <= 1) return 12;
    if (world_size == 2) return (rank == 0) ? 12 : 4;
    if (world_size == 3) return (rank == 0) ? 12 : 2;
    return (rank == 0) ? 12 : ((rank == 1) ? 2 : 1);
}

// 112-byte 16-byte-aligned per-rank asymmetric Top-K (K <= 12) + Exact Residual LSE wire record.
// Rank 0 populates slots [0..11]; Rank 1 populates [0..1]; Ranks 2 & 3 populate [0].
// Remaining slots stay {-inf, -1}. 4 ranks x 112 B = 448 B (single 1-hop Direct-MR RDMA!).
struct alignas(16) RankTop12LseCand {
    float   v[kAsymMaxRankCands]  = {
        -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f,
        -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f,
        -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f
    };
    int32_t id[kAsymMaxRankCands] = {
        -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1
    };
    float   res_lse    = -3.402823466e+38f;
    float   res_max    = -3.402823466e+38f;
    float   res_sum    = 0.0f;
    float   inv_t_used = 1.0f;
};
static_assert(sizeof(RankTop12LseCand) == 112, "RankTop12LseCand must be exactly 112 bytes");
static_assert(std::is_trivially_copyable<RankTop12LseCand>::value, "RankTop12LseCand must be POD");

struct alignas(16) AsymTop16LseGatherPacket {
    RankTop12LseCand rank[kTop8Ranks];
};
static_assert(sizeof(AsymTop16LseGatherPacket) == 448,
              "AsymTop16LseGatherPacket must be exactly 448 bytes (4 x 112 B)");
static_assert(std::is_trivially_copyable<AsymTop16LseGatherPacket>::value,
              "AsymTop16LseGatherPacket must be POD");

template <int K_CAP>
DS41_GT8_HD RankTop12LseCand extract_local_topk_lse(
    const float* local_logits,
    int32_t V_local,
    int32_t vocab_off,
    float temperature = 1.0f
) noexcept {
    static_assert(K_CAP >= 1 && K_CAP <= kAsymMaxRankCands, "K_CAP must be in [1, 12]");
    RankTop12LseCand out{};
    const float neg_inf = gt8_neg_inf_f32();
    const float inv_t = gt8_effective_inv_t(temperature);
    for (int k = 0; k < kAsymMaxRankCands; ++k) {
        out.v[k]  = neg_inf;
        out.id[k] = -1;
    }
    out.res_lse    = neg_inf;
    out.res_max    = neg_inf;
    out.res_sum    = 0.0f;
    out.inv_t_used = inv_t;
    if (!local_logits || V_local <= 0) return out;

    float   bv[K_CAP];
    int32_t bid[K_CAP];
    for (int k = 0; k < K_CAP; ++k) {
        bv[k]  = neg_inf;
        bid[k] = -1;
    }
    for (int32_t i = 0; i < V_local; ++i) {
        const float lv = local_logits[i];
        if (!gt8_isfinite_f32(lv)) continue;
        topk_lse_push_unique<K_CAP>(lv, vocab_off + i, inv_t, bv, bid, out.res_max, out.res_sum);
    }
    for (int k = 0; k < K_CAP; ++k) {
        out.v[k]  = bv[k];
        out.id[k] = bid[k];
    }
    out.res_lse = lse_finalize_scaled(out.res_max, out.res_sum);
    return out;
}

DS41_GT8_HD RankTop12LseCand extract_local_asym_lse(
    const float* local_logits,
    int32_t V_local,
    int32_t vocab_off,
    int32_t rank,
    int32_t world_size = 4,
    float temperature = 1.0f
) noexcept {
    const int32_t k_local = asym_rank_k_local(rank, world_size);
    if (k_local >= 12) return extract_local_topk_lse<12>(local_logits, V_local, vocab_off, temperature);
    if (k_local == 4)  return extract_local_topk_lse<4>(local_logits, V_local, vocab_off, temperature);
    if (k_local == 2)  return extract_local_topk_lse<2>(local_logits, V_local, vocab_off, temperature);
    return extract_local_topk_lse<1>(local_logits, V_local, vocab_off, temperature);
}

inline AsymTop16LseGatherPacket extract_tp4_asym_lse_packet_cpu(
    const float* full_logits,
    int32_t V,
    int32_t world_size = 4,
    float temperature = 1.0f
) noexcept {
    AsymTop16LseGatherPacket pkt{};
    const float neg_inf = gt8_neg_inf_f32();
    const float inv_t = gt8_effective_inv_t(temperature);
    for (int r = 0; r < kTop8Ranks; ++r) {
        for (int k = 0; k < kAsymMaxRankCands; ++k) {
            pkt.rank[r].v[k]  = neg_inf;
            pkt.rank[r].id[k] = -1;
        }
        pkt.rank[r].res_lse    = neg_inf;
        pkt.rank[r].res_max    = neg_inf;
        pkt.rank[r].res_sum    = 0.0f;
        pkt.rank[r].inv_t_used = inv_t;
    }
    if (!full_logits || V <= 0 || world_size <= 0) return pkt;
    const int32_t w = (world_size > kTop8Ranks) ? kTop8Ranks : world_size;
    const int32_t base = V / w;
    const int32_t rem  = V % w;
    for (int32_t r = 0; r < w; ++r) {
        const int32_t off = r * base + ((r < rem) ? r : rem);
        const int32_t len = base + ((r < rem) ? 1 : 0);
        pkt.rank[r] = extract_local_asym_lse(full_logits + off, len, off, r, w, temperature);
    }
    return pkt;
}

// Gathers, deduplicates, and canonically sorts up to 16 global top candidates from
// `world_size` (1..4) ranks' `RankTop12LseCand` records (Asymmetric 12+2+1+1 = 16!),
// AND combines all ranks' unseen residual LSEs into exact global FP64 `out_tail_lse`.
DS41_GT8_HD int32_t gather_top16_lse_from_asym_ranks(
    const RankTop12LseCand* raw_ranks,
    int32_t world_size,
    Top8Cand out_cands[kTop16MaxCands],
    double& out_tail_lse,
    double target_inv_t = 1.0
) noexcept {
    out_tail_lse = gt8_neg_inf();
    int32_t n = 0;
    if (!raw_ranks || world_size <= 0) return 0;
    const int32_t w = (world_size > kTop8Ranks) ? kTop8Ranks : world_size;

    double extra_max = gt8_neg_inf();
    double extra_sum = 0.0;
    auto accum_extra_tail = [&](float v) {
        const double x = static_cast<double>(v) * target_inv_t;
        if (!gt8_isfinite_f64(x)) return;
        if (extra_sum <= 0.0 || !gt8_isfinite_f64(extra_max)) {
            extra_max = x;
            extra_sum = 1.0;
        } else if (x > extra_max) {
            const double d = extra_max - x;
            extra_sum = ((d > -745.0) ? (extra_sum * bverify::bv_exp(d)) : 0.0) + 1.0;
            extra_max = x;
        } else {
            const double d = x - extra_max;
            if (d > -745.0) extra_sum += bverify::bv_exp(d);
        }
    };

    auto push_cand = [&](float v, int32_t id) {
        if (id < 0 || !gt8_isfinite_f32(v)) return;
        for (int32_t k = 0; k < n; ++k) {
            if (out_cands[k].id == id) {
                if (v > out_cands[k].logit) out_cands[k].logit = v;
                return;
            }
        }
        if (n < kTop16MaxCands) {
            out_cands[n++] = {v, id};
        } else {
            // Find worst candidate currently in out_cands; evict if (v, id) is strictly better
            int32_t worst = 0;
            for (int32_t k = 1; k < n; ++k) {
                if (cand_better(out_cands[worst].logit, out_cands[worst].id,
                                out_cands[k].logit, out_cands[k].id)) {
                    worst = k;
                }
            }
            if (cand_better(v, id, out_cands[worst].logit, out_cands[worst].id)) {
                accum_extra_tail(out_cands[worst].logit);
                out_cands[worst] = {v, id};
            } else {
                accum_extra_tail(v);
            }
        }
    };

    double r_lse[kTop8Ranks + 1];
    double max_r_lse = gt8_neg_inf();
    for (int32_t r = 0; r < w; ++r) {
        for (int32_t k = 0; k < kAsymMaxRankCands; ++k) {
            push_cand(raw_ranks[r].v[k], raw_ranks[r].id[k]);
        }
        double rl = gt8_neg_inf();
        if (gt8_isfinite_f32(raw_ranks[r].res_lse)) {
            rl = static_cast<double>(raw_ranks[r].res_lse);
            const double src_inv_t = (gt8_isfinite_f32(raw_ranks[r].inv_t_used) && raw_ranks[r].inv_t_used > 0.0f)
                ? static_cast<double>(raw_ranks[r].inv_t_used)
                : 1.0;
            if (gt8_isfinite_f64(target_inv_t) && target_inv_t > 0.0 &&
                (src_inv_t != target_inv_t) && gt8_isfinite_f32(raw_ranks[r].res_max)) {
                const double rm = static_cast<double>(raw_ranks[r].res_max);
                rl = (rl - rm) + rm * (target_inv_t / src_inv_t);
            }
        }
        r_lse[r] = rl;
        if (gt8_isfinite_f64(rl) && rl > max_r_lse) max_r_lse = rl;
    }
    r_lse[w] = (extra_sum > 0.0 && gt8_isfinite_f64(extra_max))
        ? (extra_max + bverify::bv_log(extra_sum))
        : gt8_neg_inf();
    if (gt8_isfinite_f64(r_lse[w]) && r_lse[w] > max_r_lse) max_r_lse = r_lse[w];

    if (gt8_isfinite_f64(max_r_lse)) {
        double sum_e = 0.0;
        for (int32_t r = 0; r <= w; ++r) {
            if (gt8_isfinite_f64(r_lse[r])) {
                const double d = r_lse[r] - max_r_lse;
                if (d > -745.0) sum_e += bverify::bv_exp(d);
            }
        }
        if (sum_e > 0.0 && gt8_isfinite_f64(sum_e)) {
            out_tail_lse = max_r_lse + bverify::bv_log(sum_e);
        }
    }

    // Deterministic insertion sort (<= 16 items, 0-ULP identical host+device).
    for (int32_t i = 1; i < n; ++i) {
        const Top8Cand key = out_cands[i];
        int32_t j = i - 1;
        while (j >= 0 && cand_better(key.logit, key.id, out_cands[j].logit, out_cands[j].id)) {
            out_cands[j + 1] = out_cands[j];
            --j;
        }
        out_cands[j + 1] = key;
    }
    return n;
}

// Pass 23B: Deterministic CPU==GPU 0-ULP Gumbel race score `z_v / T + G_{seed, seq_pos, id}`
// and strict tie-break comparator for Hybrid `TopClean U TopRace`.
static constexpr int32_t kHybridMergeCleanK = 12; // Keep global Clean-12 + Race-4 = 16 for Bayes-Top16!
static constexpr int32_t kHybridMaxPoolSize = kTop8Ranks * kAsymMaxRankCands; // 48

// Pass 23B: High-throughput pure-FP32 exact-tail Gumbel(0, 1) from exact 52-bit Philox4x32-10
// ("DS41") draw (`max |fast - f64| < 5e-7` across the entire [2^-53, 1 - 2^-53] tail up to G=+36.7,
// ZERO FP64 `log()` stalls on GB10 1:64 FP64 pipes!). Used ONLY for `TopRace` candidate selection;
// `score_top16_bayes` and Shared-Gumbel verification ALWAYS use exact FP64 `philox_ds41_gumbel_f64`!
DS41_GT8_HD float philox_ds41_gumbel_fast_f32(
    uint64_t seed,
    uint64_t pos,
    uint32_t token_id
) noexcept {
    const uint64_t bits52 = bverify::philox_verify_u64(seed, pos, token_id, kDomainDs41);
    constexpr uint64_t kHalf52 = (1ULL << 51);
    constexpr float kInv2p52 = 2.2204460492503130808e-16f; // exact 2^-52
    float neg_log_u = 0.0f;
    if (bits52 < kHalf52) {
        const float u = (static_cast<float>(bits52) + 0.5f) * kInv2p52;
        neg_log_u = -gt8_logf(u);
    } else {
        const uint64_t comp52 = ((1ULL << 52) - 1ULL) - bits52;
        const float q = (static_cast<float>(comp52) + 0.5f) * kInv2p52;
#ifdef __CUDACC__
        neg_log_u = -log1pf(-q);
#else
        neg_log_u = -std::log1pf(-q);
#endif
    }
    return -gt8_logf(neg_log_u);
}

DS41_GT8_HD float hybrid_race_score_f32(
    float v,
    double inv_t,
    uint64_t seed,
    uint64_t seq_pos,
    uint32_t token_id
) noexcept {
    const float gv     = philox_ds41_gumbel_fast_f32(seed, seq_pos, token_id);
    const float inv_tf = static_cast<float>(inv_t);
#ifdef __CUDA_ARCH__
    return __fadd_rn(__fmul_rn(v, inv_tf), gv);
#else
    return (v * inv_tf) + gv;
#endif
}

DS41_GT8_HD bool race_better(float sa, int32_t ida, float sb, int32_t idb) noexcept {
    if (ida < 0) return false;
    if (idb < 0) return true;
    return (sa > sb) || (sa == sb && ida < idb);
}

// Pass 23B: Hybrid `TopClean U TopRace` gather from up to 48 candidates across 1..4 ranks'
// `RankTop12LseCand` wire packets (0 extra RoCE bytes!).
//   - When total unique valid candidates <= 16 (legacy 12+2+1+1 or W=1 hybrid 8+4=12),
//     preserves ALL candidates with 0-ULP identity to `gather_top16_lse_from_asym_ranks`.
//   - When > 16 unique candidates arrive under Shared-Gumbel (`T > 0`):
//       1. Selects global Top-12 by clean logit `v` (preserving exact `v_max` and `gap12`),
//       2. Fills remaining 4 slots by highest Gumbel race score `z_v / T + G_{seed, pos, id}`,
//       3. Folds all evicted candidates into exact FP64 `out_tail_lse` in canonical pool order,
//       4. Sorts the chosen 16 descending by clean logit `v` for `score_top16_bayes`.
DS41_GT8_HD int32_t gather_hybrid_top16_lse_from_asym_ranks(
    const RankTop12LseCand* raw_ranks,
    int32_t world_size,
    uint64_t seed,
    uint64_t seq_pos,
    Top8Cand out_cands[kTop16MaxCands],
    double& out_tail_lse,
    double target_inv_t = 1.0
) noexcept {
    out_tail_lse = gt8_neg_inf();
    if (!raw_ranks || world_size <= 0) return 0;
    const int32_t w = (world_size > kTop8Ranks) ? kTop8Ranks : world_size;

    Top8Cand pool[kHybridMaxPoolSize];
    uint8_t  taken[kHybridMaxPoolSize];
    int32_t  m = 0;

    double r_lse[kTop8Ranks + 1];
    double max_r_lse = gt8_neg_inf();
    for (int32_t r = 0; r < w; ++r) {
        for (int32_t k = 0; k < kAsymMaxRankCands; ++k) {
            const float   v  = raw_ranks[r].v[k];
            const int32_t id = raw_ranks[r].id[k];
            if (id < 0 || !gt8_isfinite_f32(v)) continue;
            bool dup = false;
            for (int32_t i = 0; i < m; ++i) {
                if (pool[i].id == id) {
                    if (v > pool[i].logit) pool[i].logit = v;
                    dup = true;
                    break;
                }
            }
            if (!dup && m < kHybridMaxPoolSize) {
                pool[m]  = {v, id};
                taken[m] = 0u;
                ++m;
            }
        }
        double rl = gt8_neg_inf();
        if (gt8_isfinite_f32(raw_ranks[r].res_lse)) {
            rl = static_cast<double>(raw_ranks[r].res_lse);
            const double src_inv_t = (gt8_isfinite_f32(raw_ranks[r].inv_t_used) && raw_ranks[r].inv_t_used > 0.0f)
                ? static_cast<double>(raw_ranks[r].inv_t_used)
                : 1.0;
            if (gt8_isfinite_f64(target_inv_t) && target_inv_t > 0.0 &&
                (src_inv_t != target_inv_t) && gt8_isfinite_f32(raw_ranks[r].res_max)) {
                const double rm = static_cast<double>(raw_ranks[r].res_max);
                rl = (rl - rm) + rm * (target_inv_t / src_inv_t);
            }
        }
        r_lse[r] = rl;
        if (gt8_isfinite_f64(rl) && rl > max_r_lse) max_r_lse = rl;
    }

    int32_t n = 0;
    r_lse[w] = gt8_neg_inf();
    if (m <= kTop16MaxCands) {
        for (int32_t i = 0; i < m; ++i) {
            out_cands[n++] = pool[i];
        }
    } else {
        // 1. Select Top-12 by clean logit `v`
        for (int32_t c = 0; c < kHybridMergeCleanK; ++c) {
            int32_t best_i = -1;
            for (int32_t i = 0; i < m; ++i) {
                if (taken[i] != 0u) continue;
                if (best_i < 0 || cand_better(pool[i].logit, pool[i].id, pool[best_i].logit, pool[best_i].id)) {
                    best_i = i;
                }
            }
            if (best_i < 0) break;
            taken[best_i]  = 1u;
            out_cands[n++] = pool[best_i];
        }

        // 2. Compute exact Gumbel race score for untaken candidates and select Top-(16 - n)
        float race_s[kHybridMaxPoolSize];
        for (int32_t i = 0; i < m; ++i) {
            if (taken[i] == 0u) {
                race_s[i] = hybrid_race_score_f32(
                    pool[i].logit, target_inv_t, seed, seq_pos, static_cast<uint32_t>(pool[i].id));
            } else {
                race_s[i] = gt8_neg_inf_f32();
            }
        }
        while (n < kTop16MaxCands) {
            int32_t best_i = -1;
            for (int32_t i = 0; i < m; ++i) {
                if (taken[i] != 0u) continue;
                if (best_i < 0 || race_better(race_s[i], pool[i].id, race_s[best_i], pool[best_i].id)) {
                    best_i = i;
                }
            }
            if (best_i < 0) break;
            taken[best_i]  = 1u;
            out_cands[n++] = pool[best_i];
        }

        // 3. Exact two-pass FP64 residual LSE over all evicted candidates in canonical pool order
        double extra_max = gt8_neg_inf();
        for (int32_t i = 0; i < m; ++i) {
            if (taken[i] != 0u) continue;
            const double x = static_cast<double>(pool[i].logit) * target_inv_t;
            if (gt8_isfinite_f64(x) && x > extra_max) extra_max = x;
        }
        if (gt8_isfinite_f64(extra_max)) {
            double extra_sum = 0.0;
            for (int32_t i = 0; i < m; ++i) {
                if (taken[i] != 0u) continue;
                const double x = static_cast<double>(pool[i].logit) * target_inv_t;
                if (gt8_isfinite_f64(x)) {
                    const double d = x - extra_max;
                    if (d > -745.0) extra_sum += bverify::bv_exp(d);
                }
            }
            if (extra_sum > 0.0 && gt8_isfinite_f64(extra_sum)) {
                r_lse[w] = extra_max + bverify::bv_log(extra_sum);
                if (gt8_isfinite_f64(r_lse[w]) && r_lse[w] > max_r_lse) max_r_lse = r_lse[w];
            }
        }
    }

    if (gt8_isfinite_f64(max_r_lse)) {
        double sum_e = 0.0;
        for (int32_t r = 0; r <= w; ++r) {
            if (gt8_isfinite_f64(r_lse[r])) {
                const double d = r_lse[r] - max_r_lse;
                if (d > -745.0) sum_e += bverify::bv_exp(d);
            }
        }
        if (sum_e > 0.0 && gt8_isfinite_f64(sum_e)) {
            out_tail_lse = max_r_lse + bverify::bv_log(sum_e);
        }
    }

    // Deterministic insertion sort descending by clean logit `v` (<= 16 items, 0-ULP host+device).
    for (int32_t i = 1; i < n; ++i) {
        const Top8Cand key = out_cands[i];
        int32_t j = i - 1;
        while (j >= 0 && cand_better(key.logit, key.id, out_cands[j].logit, out_cands[j].id)) {
            out_cands[j + 1] = out_cands[j];
            --j;
        }
        out_cands[j + 1] = key;
    }
    return n;
}

// Core Pass 15S/16G Top-16 + Exact Residual LSE Switcher operating on canonically sorted
// candidates `cands[0..n-1]` and exact `tail_lse` (scaled by `inv_t`).
//   - When `cfg.bayes_top16 == true` (`DS41_BAYES_TOP16=1`, default) and `T > 0` under
//     Shared-Gumbel: runs `< 4 KB` `score_top16_bayes` (Step AUROC 0.8463, Prefix-Survival
//     AUROC 0.9300, ECE 0.0061) to pick `(primary, fork1, fork2)` and calibrated `(pi_1, pi_2, pi_3, pi_other)`.
//   - When `cfg.bayes_top16 == false` (`DS41_BAYES_TOP16=0`): falls back cleanly to analytical `pi(v, g)`.
//   - Hard-guarded: strictly greedy clean when `T <= 0`, disabled, or `verify_mode != Gumbel` (`TVD = 0.0`).
DS41_GT8_HD Top16PickResult pick_top16_lse_from_cands(
    const Top8Cand* cands,
    int32_t n,
    double tail_lse,
    uint64_t seed,
    uint64_t seq_pos,
    const SampleParams& sp,
    const Top8SwitchConfig& cfg = Top8SwitchConfig{},
    bverify::SpecVerifyMode verify_mode = bverify::SpecVerifyMode::Gumbel,
    float conf_j = -1.0f,
    int32_t depth_j = 0
) noexcept {
    Top16PickResult res{};
    const bool has_pos_t = (gt8_isfinite_f32(sp.temperature) && sp.temperature > 0.0f);
    const double inv_t = has_pos_t ? (1.0 / static_cast<double>(sp.temperature)) : 1.0;

    res.n_cands  = static_cast<uint8_t>(n);
    res.tail_lse = tail_lse;
    if (n <= 0 || !cands) return res;

    const int32_t id1 = cands[0].id;
    const float   v1  = cands[0].logit;
    res.greedy_id    = id1;
    res.greedy_v1    = v1;
    res.primary_id   = id1;
    res.picked_v     = v1;
    res.gap_12       = (n >= 2) ? (v1 - cands[1].logit) : 1e6f;
    res.fork_alt_id  = (n >= 2) ? cands[1].id : -1;
    res.fork2_alt_id = (n >= 3) ? cands[2].id : -1;

    const DraftNoisePolicy pol = select_draft_noise_policy(verify_mode, sp, cfg.enabled);
    res.policy_used = static_cast<uint8_t>(pol);

    // Compute exact full-129K clean softmax weights & `full_lse` using `Z_full`.
    double m_s = static_cast<double>(cands[0].logit) * inv_t;
    if (gt8_isfinite_f64(tail_lse) && tail_lse > m_s) m_s = tail_lse;
    double wc[kTop16MaxCands];
    double sum_c = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double dx = static_cast<double>(cands[i].logit) * inv_t - m_s;
        const double wi = (dx > -745.0) ? bverify::bv_exp(dx) : 0.0;
        wc[i] = wi;
        sum_c += wi;
    }
    double w_tail = 0.0;
    if (gt8_isfinite_f64(tail_lse)) {
        const double dt = tail_lse - m_s;
        if (dt > -745.0) w_tail = bverify::bv_exp(dt);
    }
    const double z_full = sum_c + w_tail;
    const double inv_z = (z_full > 0.0 && gt8_isfinite_f64(z_full)) ? (1.0 / z_full) : 0.0;
    const double full_lse = (z_full > 0.0 && gt8_isfinite_f64(z_full))
        ? (m_s + bverify::bv_log(z_full))
        : m_s;

    auto clean_prob_at = [&](int32_t idx) noexcept -> double {
        return (idx >= 0 && idx < n) ? bverify::bv_clamp01(wc[idx] * inv_z) : 0.0;
    };

    // Guarded fallback: greedy clean (T <= 0), disabled, or non-Gumbel verify mode.
    if (pol != DraftNoisePolicy::SharedGumbelTop8 || n <= 1) {
        res.clean_p1            = clean_prob_at(0);
        res.clean_p2            = clean_prob_at((n >= 2) ? 1 : -1);
        res.pi_primary          = res.clean_p1;
        res.pi_alt              = res.clean_p2;
        res.pi_alt2             = clean_prob_at((n >= 3) ? 2 : -1);
        res.pi_tail             = bverify::bv_clamp01(w_tail * inv_z);
        res.alt_score_gap       = (n >= 2) ? static_cast<double>(res.gap_12) : 1e6;
        res.is_gumbel_posterior = 0u;
        res.used_bayes          = 0u;
        return res;
    }

    double g[kTop16MaxCands];
    double s_real[kTop16MaxCands]; // Exact realized score: v_i / T + g_i (same scale as tail_lse!)
    for (int32_t i = 0; i < n; ++i) {
        g[i]      = philox_ds41_gumbel_f64(seed, seq_pos, static_cast<uint32_t>(cands[i].id));
        s_real[i] = static_cast<double>(cands[i].logit) * inv_t + g[i];
    }

    // Pass 16G: < 4 KB Bayes-Optimal Exact-Gumbel Top-16 Scorer (`DS41_BAYES_TOP16=1`)
    if (cfg.bayes_top16 && !cfg.conditional_top2) {
        float   vals_b[ds41::top16_bayes::kNumCands];
        int32_t ids_b[ds41::top16_bayes::kNumCands];
        float   g_b[ds41::top16_bayes::kNumCands];
        const float pad_v = static_cast<float>(static_cast<double>(cands[n - 1].logit) * inv_t) - 20.0f;
        for (int32_t i = 0; i < ds41::top16_bayes::kNumCands; ++i) {
            if (i < n) {
                vals_b[i] = static_cast<float>(static_cast<double>(cands[i].logit) * inv_t);
                ids_b[i]  = cands[i].id;
                g_b[i]    = static_cast<float>(g[i]);
            } else {
                vals_b[i] = pad_v;
                ids_b[i]  = -1;
                g_b[i]    = 0.0f;
            }
        }
        const float res_lse_f = gt8_isfinite_f64(tail_lse)
            ? static_cast<float>(tail_lse)
            : (vals_b[0] - 30.0f);
        const float full_lse_f = static_cast<float>(full_lse);
        const auto bres = ds41::top16_bayes::score_top16_bayes(
            vals_b, ids_b, g_b, res_lse_f, full_lse_f, conf_j, depth_j);

        int32_t b1 = bres.primary_idx;
        int32_t b2 = bres.fork1_idx;
        int32_t b3 = bres.fork2_idx;
        if (n < ds41::top16_bayes::kNumCands) {
            // Restrict top-3 selection strictly to valid indices [0..n-1]
            b1 = -1; b2 = -1; b3 = -1;
            float p1 = -1.0f, p2 = -1.0f, p3 = -1.0f;
            for (int32_t i = 0; i < n; ++i) {
                const float pi_i = bres.pi[i];
                if (pi_i > p1) {
                    p3 = p2; b3 = b2;
                    p2 = p1; b2 = b1;
                    p1 = pi_i; b1 = i;
                } else if (pi_i > p2) {
                    p3 = p2; b3 = b2;
                    p2 = pi_i; b2 = i;
                } else if (pi_i > p3) {
                    p3 = pi_i; b3 = i;
                }
            }
            if (b1 < 0) b1 = 0;
        }

        res.primary_id          = cands[b1].id;
        res.picked_v            = cands[b1].logit;
        res.fork_alt_id         = (b2 >= 0) ? cands[b2].id : -1;
        res.fork2_alt_id        = (b3 >= 0) ? cands[b3].id : -1;
        res.switched            = (b1 != 0) ? 1u : 0u;
        res.gumbel_diff         = g[b1] - g[0];
        res.switch_margin       = (b1 != 0) ? (s_real[b1] - s_real[0]) : 0.0;
        res.alt_score_gap       = (b2 >= 0) ? (s_real[b1] - s_real[b2]) : 1e6;
        res.n_eligible          = static_cast<uint8_t>((n > 1) ? (n - 1) : 0);
        res.clean_p1            = clean_prob_at(b1);
        res.clean_p2            = clean_prob_at(b2);
        res.pi_primary          = static_cast<double>(bres.pi[b1]);
        res.pi_alt              = (b2 >= 0) ? static_cast<double>(bres.pi[b2]) : 0.0;
        res.pi_alt2             = (b3 >= 0) ? static_cast<double>(bres.pi[b3]) : 0.0;
        res.pi_tail             = static_cast<double>(bres.pi_other);
        res.is_gumbel_posterior = 1u;
        res.used_bayes          = 1u;
        return res;
    }

    // Pass 15S Wave 1 Analytical Fallback (`DS41_BAYES_TOP16=0`):
    const Top8SwitchParams sw = cfg.select_for_top_p(sp.top_p);
    double best_margin = 0.0;
    double best_gdiff  = 0.0;
    int32_t best_idx   = 0;
    uint8_t n_elig     = 0;
    const int32_t switch_limit = cfg.conditional_top2 ? 2 : n;
    for (int32_t i = 1; i < switch_limit; ++i) {
        const double d = static_cast<double>(v1) - static_cast<double>(cands[i].logit);
        if (d < sw.dmax) {
            ++n_elig;
            const double gdiff  = g[i] - g[0];
            const double thresh = (sw.a * d + sw.b) * inv_t;
            const double margin = gdiff - thresh;
            if (margin > best_margin ||
                (margin == best_margin && margin > 0.0 && cands[i].id < cands[best_idx].id)) {
                best_margin = margin;
                best_gdiff  = gdiff;
                best_idx    = i;
            }
        }
    }

    res.primary_id    = cands[best_idx].id;
    res.picked_v      = cands[best_idx].logit;
    res.gumbel_diff   = best_gdiff;
    res.switch_margin = best_margin;
    res.switched      = (best_idx != 0) ? 1u : 0u;
    res.n_eligible    = n_elig;

    // Select runner-up #2 and #3 != primary_id with highest realized Gumbel-Max score `s_real[i]`.
    int32_t best_alt_idx  = -1;
    int32_t best_alt2_idx = -1;
    double  best_alt_sc   = gt8_neg_inf();
    double  best_alt2_sc  = gt8_neg_inf();
    for (int32_t i = 0; i < n; ++i) {
        if (i == best_idx) continue;
        const double sc = s_real[i];
        if (best_alt_idx < 0 || sc > best_alt_sc ||
            (sc == best_alt_sc && cands[i].id < cands[best_alt_idx].id)) {
            best_alt2_sc  = best_alt_sc;
            best_alt2_idx = best_alt_idx;
            best_alt_sc   = sc;
            best_alt_idx  = i;
        } else if (best_alt2_idx < 0 || sc > best_alt2_sc ||
                   (sc == best_alt2_sc && cands[i].id < cands[best_alt2_idx].id)) {
            best_alt2_sc  = sc;
            best_alt2_idx = i;
        }
    }
    if (best_alt_idx >= 0) {
        res.fork_alt_id   = cands[best_alt_idx].id;
        res.alt_score_gap = s_real[best_idx] - best_alt_sc;
    } else {
        res.fork_alt_id   = -1;
        res.alt_score_gap = 1e6;
    }
    res.fork2_alt_id = (best_alt2_idx >= 0) ? cands[best_alt2_idx].id : -1;

    res.clean_p1 = clean_prob_at(best_idx);
    res.clean_p2 = clean_prob_at(best_alt_idx);

    const double sigma = (gt8_isfinite_f64(cfg.posterior_sigma) && cfg.posterior_sigma > 0.05)
        ? cfg.posterior_sigma : 0.85;
    double tau = sigma * inv_t;
    if (tau < 0.35) tau = 0.35;
    if (tau > 4.0)  tau = 4.0;
    const double inv_tau = 1.0 / tau;

    double s_max = s_real[0];
    for (int32_t i = 1; i < n; ++i) {
        if (s_real[i] > s_max) s_max = s_real[i];
    }
    double w[kTop16MaxCands];
    double sum_w = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        const double dx = (s_real[i] - s_max) * inv_tau;
        const double wi = (dx > -745.0) ? bverify::bv_exp(dx) : 0.0;
        w[i] = wi;
        sum_w += wi;
    }
    const double inv_sum_w = (sum_w > 0.0 && gt8_isfinite_f64(sum_w)) ? (1.0 / sum_w) : 0.0;
    double pi_sum = 0.0;
    double pi_cand[kTop16MaxCands];
    for (int32_t i = 0; i < n; ++i) {
        double p_beat_tail = 1.0;
        if (gt8_isfinite_f64(tail_lse)) {
            const double diff_t = tail_lse - s_real[i];
            if (diff_t > 50.0) {
                p_beat_tail = 0.0;
            } else if (diff_t > -745.0) {
                const double lam = bverify::bv_exp(diff_t);
                p_beat_tail = (lam > 745.0) ? 0.0 : bverify::bv_exp(-lam);
            }
        }
        pi_cand[i] = bverify::bv_clamp01((w[i] * inv_sum_w) * p_beat_tail);
        pi_sum += pi_cand[i];
    }

    res.pi_primary          = pi_cand[best_idx];
    res.pi_alt              = (best_alt_idx >= 0) ? pi_cand[best_alt_idx] : 0.0;
    res.pi_alt2             = (best_alt2_idx >= 0) ? pi_cand[best_alt2_idx] : 0.0;
    res.pi_tail             = bverify::bv_clamp01(1.0 - pi_sum);
    res.is_gumbel_posterior = 1u;
    res.used_bayes          = 0u;
    return res;
}

// Pass 15S Wave 1 overload (symmetric 4x4 `RankTop4LseCand`, 48 B/rank)
DS41_GT8_HD Top16PickResult pick_top16_lse(
    const RankTop4LseCand* raw_ranks,
    int32_t world_size,
    uint64_t seed,
    uint64_t seq_pos,
    const SampleParams& sp,
    const Top8SwitchConfig& cfg = Top8SwitchConfig{},
    bverify::SpecVerifyMode verify_mode = bverify::SpecVerifyMode::Gumbel,
    float conf_j = -1.0f,
    int32_t depth_j = 0
) noexcept {
    const bool has_pos_t = (gt8_isfinite_f32(sp.temperature) && sp.temperature > 0.0f);
    const double inv_t = has_pos_t ? (1.0 / static_cast<double>(sp.temperature)) : 1.0;
    Top8Cand cands[kTop16MaxCands];
    double tail_lse = gt8_neg_inf();
    const int32_t n = gather_top16_lse_from_ranks(raw_ranks, world_size, cands, tail_lse, inv_t);
    return pick_top16_lse_from_cands(cands, n, tail_lse, seed, seq_pos, sp, cfg, verify_mode, conf_j, depth_j);
}

// Pass 16G / Pass 23B overload (asymmetric 12+2+1+1 or Hybrid TopClean U TopRace `RankTop12LseCand`, 112 B/rank)
DS41_GT8_HD Top16PickResult pick_top16_lse(
    const RankTop12LseCand* raw_ranks,
    int32_t world_size,
    uint64_t seed,
    uint64_t seq_pos,
    const SampleParams& sp,
    const Top8SwitchConfig& cfg = Top8SwitchConfig{},
    bverify::SpecVerifyMode verify_mode = bverify::SpecVerifyMode::Gumbel,
    float conf_j = -1.0f,
    int32_t depth_j = 0
) noexcept {
    const bool has_pos_t = (gt8_isfinite_f32(sp.temperature) && sp.temperature > 0.0f);
    const double inv_t = has_pos_t ? (1.0 / static_cast<double>(sp.temperature)) : 1.0;
    const DraftNoisePolicy pol = select_draft_noise_policy(verify_mode, sp, cfg.enabled);
    Top8Cand cands[kTop16MaxCands];
    double tail_lse = gt8_neg_inf();
    const int32_t n = (cfg.hybrid_toprace && pol == DraftNoisePolicy::SharedGumbelTop8)
        ? gather_hybrid_top16_lse_from_asym_ranks(raw_ranks, world_size, seed, seq_pos, cands, tail_lse, inv_t)
        : gather_top16_lse_from_asym_ranks(raw_ranks, world_size, cands, tail_lse, inv_t);
    return pick_top16_lse_from_cands(cands, n, tail_lse, seed, seq_pos, sp, cfg, verify_mode, conf_j, depth_j);
}

// ============================================================================
// 8c. Pass 16G / Pass 16N: Causal C1 Bayes Dynamic Renewal Tree Controller
//     Wraps `ds41::top16_bayes::select_dynamic_renewal_tree` with:
//       - Strictly causal ratio-of-EMAs renewal rate `lambda_ema = ema_tok / ema_ms`
//       - Live 4-Spark GB10 silicon latency calibration (`30.6 + 1.40 * M_prim + 1.05 * F` ms,
//         verified from live 4-Spark C1: 36.60 ms @ M=4.22 -> 39.63 ms @ M=6.34 = 1.43 ms/row!)
//       - Causal online Bayesian Ridge latency calibrator adapting `(base_floor_ms, primary_row_ms,
//         fork_row_ms)` smoothly from live `(M_prim, F, step_ms)` observations!
// ============================================================================

struct C1BayesRenewalTreeController {
    // Pass 26C: Live 4-Spark GB10 measured Gumbel latency calibration:
    //   M=4 -> ~36.0 ms, M=6 -> ~39.8 ms, M=8 -> ~43.0 ms (floor ~29.0 ms, row ~1.75 ms, fork ~1.30 ms).
    //   Previous 18.0 + 2.45*M prior over-penalized marginal draft rows by ~1.8x (8.8% vs 4.86% of step time),
    //   prematurely truncating 74% of <think> steps to K=3 despite 68.5% acceptance at depth 3.
    static constexpr float kPriorBaseFloorMs   = 29.0f;
    static constexpr float kPriorPrimaryRowMs  = 1.75f;
    static constexpr float kPriorForkRowMs     = 1.30f;
    static constexpr float kForkCostRatio      = kPriorForkRowMs / kPriorPrimaryRowMs; // ~0.7429

    float    ema_tok            = 3.15f;
    float    ema_ms             = kPriorBaseFloorMs + kPriorPrimaryRowMs * 5.5f; // 31.475 ms
    float    alpha              = 0.08f;
    uint64_t steps              = 0ULL;

    // Online causal latency curve model: step_ms ~= base_floor_ms + primary_row_ms * M_prim + fork_row_ms * F
    float    prior_floor_ms     = kPriorBaseFloorMs;
    float    prior_primary_ms   = kPriorPrimaryRowMs;
    float    prior_fork_ratio   = kForkCostRatio;
    float    base_floor_ms      = kPriorBaseFloorMs;
    float    primary_row_ms     = kPriorPrimaryRowMs;
    float    fork_row_ms        = kPriorForkRowMs;
    float    lat_mean_x         = 5.5f;
    float    lat_mean_y         = kPriorBaseFloorMs + kPriorPrimaryRowMs * 5.5f;
    float    lat_var_x          = 0.0f;
    float    lat_cov_xy         = 0.0f;
    uint64_t lat_steps          = 0ULL;

    ds41::joint_survival::Model joint = ds41::joint_survival::Model::from_env();

    // configure_priors freezes engine prices at startup. Standalone callers
    // supplying a raw table without configuration retain explicit table costs.
    ytree_p28a::MarkovCost markov{};
    top16_bayes::RenewalRate hurdle{};

    void configure_priors(float floor_ms, float row_ms, float fork_ms) noexcept {
        hurdle = ytree_p28a::global_rate();
        markov = ytree_p28a::MarkovCost::from(ytree_p28a::YTreeForkContConfig::from_env());
        if (!std::isfinite(floor_ms) || floor_ms < 1.0f || floor_ms > 200.0f) floor_ms = kPriorBaseFloorMs;
        if (!std::isfinite(row_ms)   || row_ms   < 0.50f || row_ms  > 4.00f)  row_ms   = kPriorPrimaryRowMs;
        if (!std::isfinite(fork_ms)  || fork_ms  < 0.40f || fork_ms > 3.50f)  fork_ms  = kPriorForkRowMs;
        prior_floor_ms   = floor_ms;
        prior_primary_ms = row_ms;
        prior_fork_ratio = std::max(0.20f, std::min(1.50f, fork_ms / row_ms));
        base_floor_ms    = floor_ms;
        primary_row_ms   = row_ms;
        fork_row_ms      = fork_ms;
        lat_mean_x       = 5.5f;
        lat_mean_y       = floor_ms + row_ms * lat_mean_x;
        ema_ms           = lat_mean_y;
    }

    float lambda_ema() const noexcept {
        const float denom = (ema_ms > 1.0f) ? ema_ms : 1.0f;
        const float lam = ema_tok / denom;
        return (lam < 0.02f) ? 0.02f : ((lam > 0.50f) ? 0.50f : lam);
    }

    void fill_calibrated_ms_by_m(float out_ms[9]) const noexcept {
        out_ms[0] = base_floor_ms;
        for (int32_t m = 1; m <= 8; ++m) {
            out_ms[m] = base_floor_ms + primary_row_ms * static_cast<float>(m);
        }
    }

    void observe_step(
        int32_t emitted_tokens,
        double step_ms,
        int32_t primary_m = -1,
        int32_t num_forks = 0
    ) noexcept {
        if (emitted_tokens <= 0 || !std::isfinite(step_ms) || step_ms < 1.0 || step_ms > 5000.0) {
            return;
        }
        const float a = (steps < 8ULL) ? 0.20f : alpha;
        ema_tok = (1.0f - a) * ema_tok + a * static_cast<float>(emitted_tokens);
        ema_ms  = (1.0f - a) * ema_ms  + a * static_cast<float>(step_ms);
        ++steps;

        // Online causal Bayesian Ridge calibration of `(base_floor_ms, primary_row_ms, fork_row_ms)`
        // when `(primary_m, num_forks)` is reported (supports primary_m=1..8 for K=0..7, fork rows 0..4!).
        if (primary_m >= 1 && primary_m <= 8 && num_forks >= 0 && num_forks <= 4) {
            const float x = static_cast<float>(primary_m) + prior_fork_ratio * static_cast<float>(num_forks);
            const float pred_y = base_floor_ms + primary_row_ms * x;
            const float y_raw  = static_cast<float>(step_ms);
            const float resid  = y_raw - pred_y;
            const bool  is_spike = (lat_steps >= 4ULL) && (std::fabs(resid) > 8.0f);
            // Huber-clamped residual for mean tracking; exclude extreme jitter spikes from slope covariance!
            const float y = (lat_steps >= 4ULL)
                ? (pred_y + std::max(-8.0f, std::min(8.0f, resid)))
                : y_raw;
            if (lat_steps == 0ULL) {
                lat_mean_x = x;
                lat_mean_y = y;
            } else {
                const float beta = (lat_steps < 12ULL) ? 0.15f : 0.06f;
                const float dx = x - lat_mean_x;
                const float dy = y - lat_mean_y;
                lat_mean_x += beta * dx;
                lat_mean_y += beta * dy;
                if (!is_spike && std::fabs(dx) >= 0.35f) {
                    lat_var_x  = (1.0f - beta) * lat_var_x  + beta * (dx * dx);
                    lat_cov_xy = (1.0f - beta) * lat_cov_xy + beta * (dx * dy);
                }
            }
            ++lat_steps;
            // Pass 23A: Widened RLS slope clamps [0.50, 4.00] and [0.40, 3.50] with Bayesian Ridge shrinkage!
            const float eff_n = (lat_steps < 32ULL) ? static_cast<float>(lat_steps) : 32.0f;
            const float prior_w = 8.0f;
            const float slope = (prior_w * prior_primary_ms + eff_n * lat_cov_xy) /
                                (prior_w + eff_n * lat_var_x);
            primary_row_ms = std::max(0.50f, std::min(4.00f, slope));
            fork_row_ms    = std::max(0.40f, std::min(3.50f, prior_fork_ratio * primary_row_ms));
            base_floor_ms  = std::max(8.0f,  std::min(120.0f, lat_mean_y - primary_row_ms * lat_mean_x));
        }
    }

    ds41::top16_bayes::DynamicTreePlan plan(
        int32_t k_avail,
        const double* pi_prim_d,
        const double* pi_fork1_d,
        const double* pi_fork2_d,
        const float ms_by_m[9],
        int32_t f_max = 1,
        int32_t m_max = 8,
        int32_t k_min_arg = 1,
        float fork_row_ms_override = -1.0f,
        const ds41::top16_bayes::RenewalCostUs* ratio_cost = nullptr
    ) const noexcept {
        float p0[ds41::top16_bayes::kMaxTreeK]{};
        float p1[ds41::top16_bayes::kMaxTreeK]{};
        float p2[ds41::top16_bayes::kMaxTreeK]{};
        const int32_t k_lim = (k_avail < 0) ? 0
            : ((k_avail > ds41::top16_bayes::kMaxTreeK) ? ds41::top16_bayes::kMaxTreeK : k_avail);
        for (int32_t j = 0; j < k_lim; ++j) {
            if (pi_prim_d  && std::isfinite(pi_prim_d[j]))  p0[j] = static_cast<float>(bverify::bv_clamp01(pi_prim_d[j]));
            if (pi_fork1_d && std::isfinite(pi_fork1_d[j])) p1[j] = static_cast<float>(bverify::bv_clamp01(pi_fork1_d[j]));
            if (pi_fork2_d && std::isfinite(pi_fork2_d[j])) p2[j] = static_cast<float>(bverify::bv_clamp01(pi_fork2_d[j]));
        }
        joint.apply(k_lim, p0, p1, p2);
        const int32_t k_min_clamped = (k_min_arg < 0) ? 0 : ((k_min_arg > k_lim) ? k_lim : k_min_arg);
        float cal_ms[9]{};
        const float* ms_ptr = ms_by_m;
        if (!ratio_cost && !ms_ptr) {
            fill_calibrated_ms_by_m(cal_ms);
            ms_ptr = cal_ms;
        }
        if (ratio_cost && (hurdle.cost_us || f_max > 2)) {
            const auto multi = c1_dink::select_multibranch(k_lim, p0, p1, p2,
                {m_max, std::min(f_max, kC1TreeMaxForksCap), k_min_clamped}, *ratio_cost, {}, hurdle);
            top16_bayes::DynamicTreePlan plan{};
            plan.K = multi.K;
            plan.F = multi.F;
            plan.expected_emit = multi.expected_emit;
            std::copy_n(multi.fork_depth, multi.F, plan.fork_depth);
            std::copy_n(multi.fork_rank, multi.F, plan.fork_rank);
            return plan;
        }
        return ds41::top16_bayes::select_dynamic_renewal_tree(
            p0, p1, p2, ms_ptr, ratio_cost ? 0.0f : lambda_ema(), k_min_clamped, k_lim, f_max, m_max,
            fork_row_ms_override, ratio_cost);
    }

    // Joint Y-tree planning with a fixed global hurdle or local renewal prices.
    ds41::ytree_p28a::YTreePlan plan_ytree(
        int32_t k_avail,
        const double* pi_prim_d,
        const double* pi_fork1_d,
        const double* pi_fork2_d,
        int32_t cont_fork_depth,
        int32_t cont_len_avail,
        const double* p_cont_d,
        const float ms_by_m[9],
        int32_t f_max = 1,
        int32_t m_max = 8,
        int32_t k_min_arg = 1,
        float fork_row_ms_override = -1.0f,
        float fork_cont_row_ms = ds41::ytree_p28a::kDefaultForkContRowMs,
        const ds41::top16_bayes::RenewalCostUs* ratio_cost = nullptr,
        bool used_graph_y = false
    ) const noexcept {
        float p0[ds41::top16_bayes::kMaxTreeK]{};
        float p1[ds41::top16_bayes::kMaxTreeK]{};
        float p2[ds41::top16_bayes::kMaxTreeK]{};
        float pc[ds41::ytree_p28a::kMaxContSteps]{};
        const int32_t k_lim = (k_avail < 0) ? 0
            : ((k_avail > ds41::top16_bayes::kMaxTreeK) ? ds41::top16_bayes::kMaxTreeK : k_avail);
        for (int32_t j = 0; j < k_lim; ++j) {
            if (pi_prim_d  && std::isfinite(pi_prim_d[j]))  p0[j] = static_cast<float>(bverify::bv_clamp01(pi_prim_d[j]));
            if (pi_fork1_d && std::isfinite(pi_fork1_d[j])) p1[j] = static_cast<float>(bverify::bv_clamp01(pi_fork1_d[j]));
            if (pi_fork2_d && std::isfinite(pi_fork2_d[j])) p2[j] = static_cast<float>(bverify::bv_clamp01(pi_fork2_d[j]));
        }
        const int32_t c_lim = (cont_len_avail < 0) ? 0
            : ((cont_len_avail > ds41::ytree_p28a::kMaxContSteps) ? ds41::ytree_p28a::kMaxContSteps : cont_len_avail);
        for (int32_t c = 0; c < c_lim; ++c) {
            if (p_cont_d && std::isfinite(p_cont_d[c])) pc[c] = static_cast<float>(bverify::bv_clamp01(p_cont_d[c]));
        }
        joint.apply(k_lim, p0, p1, p2);
        const int32_t k_min_clamped = (k_min_arg < 0) ? 0 : ((k_min_arg > k_lim) ? k_lim : k_min_arg);
        float cal_ms[9]{};
        const float* ms_ptr = ms_by_m;
        if (!ratio_cost && !ms_ptr) {
            fill_calibrated_ms_by_m(cal_ms);
            ms_ptr = cal_ms;
        }
        // Once the rollout has run, setup is sunk for *every* topology.
        // Price it once even on a fallback to F=0 or L=1.
        top16_bayes::RenewalCostUs paid{};
        if (ratio_cost && c_lim && markov.row_us > 0) {
            paid = *ratio_cost;
            paid.continuation_us = markov.row_us;
            if (!used_graph_y) paid.floor_us += markov.setup_us;
            ratio_cost = &paid;
        }
        if (ratio_cost && (hurdle.cost_us || f_max > 2)) {
            const auto multi = c1_dink::select_multibranch(k_lim, p0, p1, p2,
                {m_max, std::min(f_max, kC1TreeMaxForksCap), k_min_clamped}, *ratio_cost,
                {cont_fork_depth, c_lim, {pc[0], pc[1]}}, hurdle);
            ytree_p28a::YTreePlan plan{};
            plan.K = multi.K;
            plan.F = multi.F;
            plan.total_m = multi.total_m;
            plan.total_fork_rows = multi.total_m - 1 - multi.K;
            plan.expected_emit = multi.expected_emit;
            plan.expected_ms = static_cast<float>(multi.rate.cost_us) / 1000.f;
            std::copy_n(multi.fork_depth, multi.F, plan.fork_depth);
            std::copy_n(multi.fork_rank, multi.F, plan.fork_rank);
            std::copy_n(multi.fork_len, multi.F, plan.fork_len);
            return plan;
        }
        const float eff_f_ms = ratio_cost ? static_cast<float>(ratio_cost->fork_us) / 1000.0f
            : (fork_row_ms_override >= 0.0f) ? fork_row_ms_override : fork_row_ms;
        return ds41::ytree_p28a::select_ytree_renewal_plan(
            p0, p1, p2,
            cont_fork_depth, c_lim, (c_lim > 0) ? pc : nullptr,
            ms_ptr, ratio_cost ? 0.0f : lambda_ema(), k_min_clamped, k_lim, f_max, m_max,
            eff_f_ms, fork_cont_row_ms, ratio_cost);
    }
};

// ============================================================================
// 9. Pass 15S Wave 1: Clairvoyant Gumbel-Realized PB-B18 Survival (`C2..C16`)
//    Env: `DS41_CLAIRVOYANT_B18=1` (default ON), `DS41_CLAIRVOYANT_B18_WEIGHT=0.80`
// ============================================================================

inline bool env_clairvoyant_b18_enabled() noexcept {
    if (const char* v = std::getenv("DS41_CLAIRVOYANT_B18"); v && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

inline float env_clairvoyant_b18_weight() noexcept {
    if (const char* v = std::getenv("DS41_CLAIRVOYANT_B18_WEIGHT"); v && v[0] != '\0') {
        char* end = nullptr;
        const float w = std::strtof(v, &end);
        if (end != v && std::isfinite(w) && w >= 0.0f && w <= 1.0f) {
            return w;
        }
    }
    return 0.80f;
}

// Strictly causal prefix survival `S(j) = prod_{i <= j} p_eff(i)` using Gumbel-realized
// `pi_primary[i]` (blended with ConfHead `conf_head[i]` when available).
// Under Shared-Gumbel (`SpecVerifyMode::Gumbel`), target verification is strictly
// independent of draft allocation -> 100% pointwise 0-ULP exact (`TVD = 0.0`)!
inline void compute_clairvoyant_b18_survival(
    const float* pi_primary,
    const float* conf_head,
    int32_t K,
    float pi_weight,
    float* out_surv
) noexcept {
    if (!pi_primary || !out_surv || K <= 0) return;
    const float w = (std::isfinite(pi_weight))
        ? std::max(0.0f, std::min(1.0f, pi_weight))
        : 0.80f;
    float cum = 1.0f;
    for (int32_t j = 0; j < K; ++j) {
        const float pi = std::isfinite(pi_primary[j])
            ? std::max(0.0f, std::min(1.0f, pi_primary[j]))
            : 0.0f;
        float p_eff = pi;
        if (conf_head != nullptr && std::isfinite(conf_head[j]) && conf_head[j] >= 0.0f) {
            const float cf = std::max(0.0f, std::min(1.0f, conf_head[j]));
            p_eff = w * pi + (1.0f - w) * cf;
        }
        cum *= p_eff;
        out_surv[j] = cum;
    }
}

// ============================================================================
// 10. Pass 15S Wave 1: Wrong-Path Reuse (Stale-Row Target Recycling)
//     Env: `DS41_WRONG_PATH_REUSE=1` (default ON, =0 for clean A/B)
//     0.00 ms exposed cost, 100% pointwise 0-ULP / TVD = 0.0 under Shared-Gumbel!
// ============================================================================

inline bool env_wrong_path_reuse_enabled() noexcept {
    if (const char* v = std::getenv("DS41_WRONG_PATH_REUSE"); v && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

static constexpr int32_t kWprV2MaxEntries = 4;

struct WprV2Entry {
    int32_t abs_pos  = -1;
    int32_t token_id = -1;
    float   margin   = 0.0f; // >= 0 confidence margin signal (0.0f = unknown/default prior)
};

struct WrongPathReuseState {
    int32_t  stale_tok   = -1;
    int32_t  stale_pos   = -1;
    uint64_t stale_seed  = 0ULL;
    float    stale_temp  = -1.0f;
    float    stale_top_p = -1.0f;
    int32_t  stale_top_k = -1;
    // Pass 23B (WPR-v2): multi-depth stale target cache (up to 4 entries, strictly per-request -> BINV=1!)
    WprV2Entry entries[kWprV2MaxEntries]{};
    int32_t    num_entries = 0;

    void clear() noexcept {
        stale_tok   = -1;
        stale_pos   = -1;
        stale_seed  = 0ULL;
        stale_temp  = -1.0f;
        stale_top_p = -1.0f;
        stale_top_k = -1;
        num_entries = 0;
        for (int32_t i = 0; i < kWprV2MaxEntries; ++i) {
            entries[i] = WprV2Entry{};
        }
    }

    void record(
        int32_t tok,
        int32_t pos,
        uint64_t seed,
        float temp,
        float top_p,
        int32_t top_k,
        float margin = 0.0f
    ) noexcept {
        stale_tok   = tok;
        stale_pos   = pos;
        stale_seed  = seed;
        stale_temp  = temp;
        stale_top_p = top_p;
        stale_top_k = top_k;
        num_entries = (tok >= 0 && pos >= 0) ? 1 : 0;
        entries[0]  = {pos, tok, (gt8_isfinite_f32(margin) && margin > 0.0f) ? margin : 0.0f};
        for (int32_t i = 1; i < kWprV2MaxEntries; ++i) {
            entries[i] = WprV2Entry{};
        }
    }

    // Pass 23B (WPR-v2): record up to `kWprV2MaxEntries` (4) stale target winners for `d = 0..count-1`
    // at absolute positions `base_stale_pos + d` computed on step `t` under exact same sampling params.
    void record_multi(
        const int32_t* toks,
        const float* margins,
        int32_t count,
        int32_t base_stale_pos,
        uint64_t seed,
        float temp,
        float top_p,
        int32_t top_k
    ) noexcept {
        clear();
        if (!toks || count <= 0 || base_stale_pos < 0) return;
        stale_seed  = seed;
        stale_temp  = temp;
        stale_top_p = top_p;
        stale_top_k = top_k;
        const int32_t n = (count > kWprV2MaxEntries) ? kWprV2MaxEntries : count;
        int32_t kept = 0;
        for (int32_t d = 0; d < n; ++d) {
            const int32_t tok = toks[d];
            if (tok < 0) continue;
            const float m = (margins != nullptr && gt8_isfinite_f32(margins[d]) && margins[d] > 0.0f)
                ? margins[d] : 0.0f;
            entries[kept++] = {base_stale_pos + d, tok, m};
        }
        num_entries = kept;
        if (kept > 0) {
            stale_tok = entries[0].token_id;
            stale_pos = entries[0].abs_pos;
        }
    }

    bool matches(
        int32_t cur_pos,
        uint64_t seed,
        float temp,
        float top_p,
        int32_t top_k
    ) const noexcept {
        return (stale_tok >= 0) &&
               (stale_pos == cur_pos) &&
               (stale_seed == seed) &&
               (stale_temp == temp) &&
               (stale_top_p == top_p) &&
               (stale_top_k == top_k);
    }

    // Pass 23B (WPR-v2): exact causal lookup by `(abs_pos, seed, temp, top_p, top_k)`.
    // Returns true iff a matching stale target entry exists for `abs_pos`.
    bool find_at(
        int32_t abs_pos,
        uint64_t seed,
        float temp,
        float top_p,
        int32_t top_k,
        WprV2Entry* out_entry = nullptr
    ) const noexcept {
        if (num_entries <= 0 || abs_pos < 0) return false;
        if (stale_seed != seed || stale_temp != temp ||
            stale_top_p != top_p || stale_top_k != top_k) {
            return false;
        }
        const int32_t n = (num_entries > kWprV2MaxEntries) ? kWprV2MaxEntries : num_entries;
        for (int32_t i = 0; i < n; ++i) {
            if (entries[i].abs_pos == abs_pos && entries[i].token_id >= 0) {
                if (out_entry) *out_entry = entries[i];
                return true;
            }
        }
        return false;
    }
};

// Expose a valid recycled `y_stale` (computed at the EXACT same `pos` and Philox Gumbel
// noise during the previous step's rejected row `j* + 1`) as a high-priority depth-0 fork
// alternative when `y_stale != primary_0`. Never alters primary draft `primary_0`!
// Returns true iff depth-0 fork alt or probability was updated.
inline bool apply_wrong_path_reuse_to_fork_depth0(
    int32_t y_stale,
    int32_t primary_0,
    int32_t& fork_alt_0,
    double& fork_p1_0,
    double& fork_p2_0,
    bool is_gumbel_posterior
) noexcept {
    if (y_stale < 0 || primary_0 < 0 || y_stale == primary_0) return false;
    const double p1 = bverify::bv_clamp01(fork_p1_0);
    const double p2 = bverify::bv_clamp01(fork_p2_0);
    const double rem = std::max(0.0, 1.0 - p1);
    if (rem <= 1e-6) return false;

    if (y_stale == fork_alt_0) {
        // Both DSpark and the 1-token-off target model independently agree on `y_stale`!
        const double boosted = std::min(rem, std::max(p2, std::min(0.48, p2 + 0.14)));
        if (boosted > p2) {
            fork_p2_0 = boosted;
            return true;
        }
        return false;
    }

    // `y_stale != primary_0` and `y_stale != fork_alt_0`:
    // Promote `y_stale` into depth-0 fork alternative when DSpark's own runner-up is weak
    // (or absent) and primary is not already overwhelmingly certain.
    const double weak_alt_thresh = is_gumbel_posterior ? 0.18 : 0.20;
    const double max_p1_promote  = is_gumbel_posterior ? 0.82 : 0.72;
    if ((fork_alt_0 < 0 || p2 < weak_alt_thresh) && p1 < max_p1_promote) {
        const double prior_p2 = std::min(rem, is_gumbel_posterior ? 0.22 : 0.24);
        if (prior_p2 > p2) {
            fork_alt_0 = y_stale;
            fork_p2_0  = prior_p2;
            return true;
        }
    }
    return false;
}

// Pass 16N: F=2-aware Wrong-Path Reuse at depth 0!
// Exposes recycled `y_stale` across BOTH `fork_alt_0` (#2) and `fork2_alt_0` (#3) while preserving
// strict pairwise distinctness (`primary_0 != fork_alt_0 != fork2_alt_0`) and simplex mass
// (`p1 + p2 + p3 <= 1.0`). Never alters `primary_0` -> 100% 0-ULP / TVD = 0.0 under Shared-Gumbel!
inline bool apply_wrong_path_reuse_to_fork_depth0_f2(
    int32_t y_stale,
    int32_t primary_0,
    int32_t& fork_alt_0,
    int32_t& fork2_alt_0,
    double& fork_p1_0,
    double& fork_p2_0,
    double& fork_p3_0,
    bool is_gumbel_posterior
) noexcept {
    if (y_stale < 0 || primary_0 < 0 || y_stale == primary_0) return false;
    const double p1 = bverify::bv_clamp01(fork_p1_0);
    const double p2 = bverify::bv_clamp01(fork_p2_0);
    const double p3 = bverify::bv_clamp01(fork_p3_0);
    const double rem = std::max(0.0, 1.0 - p1);
    if (rem <= 1e-6) return false;

    if (y_stale == fork_alt_0) {
        const double boosted = std::min(rem, std::max(p2, std::min(0.48, p2 + 0.14)));
        if (boosted > p2) {
            fork_p2_0 = boosted;
            const double rem3 = std::max(0.0, rem - fork_p2_0);
            if (fork_p3_0 > rem3) fork_p3_0 = rem3;
            return true;
        }
        return false;
    }

    if (y_stale == fork2_alt_0) {
        const double rem_for_3 = std::max(0.0, rem - p2);
        const double boosted3 = std::min(rem_for_3, std::max(p3, std::min(0.42, p3 + 0.14)));
        if (boosted3 > p3) {
            fork_p3_0 = boosted3;
            if (fork_p3_0 > fork_p2_0) {
                std::swap(fork_alt_0, fork2_alt_0);
                std::swap(fork_p2_0, fork_p3_0);
            }
            return true;
        }
        return false;
    }

    // Distinct from primary, fork_alt_0, and fork2_alt_0:
    const double weak_alt_thresh = is_gumbel_posterior ? 0.18 : 0.20;
    const double max_p1_promote  = is_gumbel_posterior ? 0.82 : 0.72;
    if ((fork_alt_0 < 0 || p2 < weak_alt_thresh) && p1 < max_p1_promote) {
        const double prior_p2 = std::min(rem, is_gumbel_posterior ? 0.22 : 0.24);
        if (prior_p2 > p2) {
            // Demote old fork_alt_0 into fork2_alt_0 if it beats existing #3
            const int32_t old_alt = fork_alt_0;
            const double  old_p2  = p2;
            fork_alt_0 = y_stale;
            fork_p2_0  = prior_p2;
            const double rem3 = std::max(0.0, rem - fork_p2_0);
            if (old_alt >= 0 && old_alt != primary_0 && old_alt != y_stale && old_p2 > p3) {
                fork2_alt_0 = old_alt;
                fork_p3_0   = std::min(rem3, old_p2);
            } else if (fork_p3_0 > rem3) {
                fork_p3_0 = rem3;
            }
            return true;
        }
    }

    // Otherwise promote `y_stale` into #3 slot (`fork2_alt_0`) when #3 is weak and room remains!
    const double weak_alt2_thresh = is_gumbel_posterior ? 0.15 : 0.16;
    const double rem3 = std::max(0.0, rem - p2);
    if ((fork2_alt_0 < 0 || p3 < weak_alt2_thresh) && (p1 + p2) < 0.88 && rem3 > 1e-4) {
        const double prior_p3 = std::min(rem3, is_gumbel_posterior ? 0.16 : 0.18);
        if (prior_p3 > p3) {
            fork2_alt_0 = y_stale;
            fork_p3_0   = prior_p3;
            return true;
        }
    }
    return false;
}

} // namespace gumbel_top8
} // namespace ds41
