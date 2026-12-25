#pragma once
// ============================================================================
// include/ds41_c1_adaptive_depth.hpp — Request-Local C=1 Adaptive Depth
//   (K=5..8 with M=9 TreeCostV2 Pricing) + Lossless PLD Draft Selection
//   + Opt-In C1 Spec Instrumentation (100% Lossless / TVD=0 / BINV=1 Safe)
//
// Promoted defaults (v0.11.0) with explicit =0 rollback overrides:
//   DS41_C1_ADAPT_DEPTH=1     (enable two-stage C=1 adaptive K=5..8 controller; default 1)
//   DS41_C1_ADAPT_MAX_K=8     (max width in [5..8]; default 8; K=8 is linear-only & bypasses 8-row GPU pipeline)
//   DS41_C1_K8_UNLOCK_TP3=1   (three ranks only: K=8 without the 5% lead below, see ds41_tp3_cost_scale.hpp)
//   DS41_C1_PLD=1             (enable allocation-free indexed PLD with neural bypass; default 1)
//   DS41_C1_PLD_STOCHASTIC=1  (enable Shared-Gumbel T>0 PLD for top_p==1.0 && top_k==0; default 1)
//   DS41_C1_PLD_MIN_MATCH=6   (minimum suffix match length for full PLD hit, [4..64])
//   DS41_C1_PLD_MIN_TOKENS=3  (minimum continuation tokens for partial PLD hit, [1..8])
//   DS41_C1_SPEC_STATS=0      (opt-in rank-0 periodic/shutdown C=1 speculation telemetry; test only)
//
// Safety Invariants:
//   1. BINV=1 determinism: every policy decision uses ONLY frozen cost tables
//      and request-local history (never live wall clocks, rank-local graph hits,
//      or cross-request state).
//   2. Losslessness (TVD=0): under Shared-Gumbel verification (SpecVerifyPolicy::Gumbel,
//      use_block_verify=false), target token draws depend solely on (seed, pos, vocab)
//      so draft width K and draft source (Neural vs PLD) never alter emitted tokens.
//   3. Strict C=1 gating: bypassed whenever live_request_count != 1 (checked BEFORE
//      microbatch partitioning) so C>=2 scheduling remains unchanged.
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_prompt_lookup.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ds41::c1 {

enum class DraftSource : uint8_t {
    Neural     = 0u,
    LegacyCopy = 1u,
    PLD        = 2u,
};

enum class PldDecisionKind : uint8_t {
    Miss               = 0u,
    WeakHit            = 1u,
    CooldownSuppressed = 2u,
    PartialRejected    = 3u,
    FullRejected       = 4u,
    FullHit            = 5u,
    PartialHit         = 6u,
};

struct C1AdaptConfig {
    static constexpr int kMinAdaptK       = 5;
    static constexpr int kDefaultMaxK     = 8;
    static constexpr int kHardMaxK        = 8;
    static constexpr int kDefaultMinMatch = 6;
    static constexpr int kDefaultMinToks  = 3;

    bool adapt_depth    = true;  // DS41_C1_ADAPT_DEPTH (default 1 since v0.11.0)
    int  adapt_max_k    = kDefaultMaxK; // DS41_C1_ADAPT_MAX_K (default 8 since v0.11.1, [5..8], M=9 gated)
    bool pld_enabled    = true;  // DS41_C1_PLD (default 1 since v0.11.0)
    bool pld_stochastic = true;  // DS41_C1_PLD_STOCHASTIC (default 1 since v0.11.0)
    int  pld_min_match  = kDefaultMinMatch; // DS41_C1_PLD_MIN_MATCH (default 6, [4..64])
    int  pld_min_tokens = kDefaultMinToks;  // DS41_C1_PLD_MIN_TOKENS (default 3, [1..8])
    int  pld_max_k      = 0;     // DS41_C1_PLD_MAX_K (8 with two ranks, else 0 = depth of the drafter), see long_copy_target()
    bool spec_stats     = false; // DS41_C1_SPEC_STATS (default 0)

    static bool parse_default_on_val(const char* v) noexcept {
        if (!v || !*v) return true;
        return std::strcmp(v, "1") == 0;
    }

    static bool parse_default_on(const char* name) noexcept {
        return parse_default_on_val(std::getenv(name));
    }

    static bool parse_opt_in(const char* name) noexcept {
        const char* v = std::getenv(name);
        if (!v || !*v) return false;
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
               std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0;
    }

    static int parse_int_clamped(const char* name, int def, int lo, int hi) noexcept {
        const char* v = std::getenv(name);
        if (!v || !*v) return def;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || *end != '\0') return def;
        if (parsed < lo) return lo;
        if (parsed > hi) return hi;
        return static_cast<int>(parsed);
    }

    void canonicalize() noexcept {
        adapt_max_k    = std::clamp(adapt_max_k, kMinAdaptK, kHardMaxK);
        pld_min_match  = std::clamp(pld_min_match, static_cast<int>(pld::PromptLookup::kGram),
                                    pld::PromptLookup::kMaxBackward);
        pld_min_tokens = std::clamp(pld_min_tokens, 1, pld::PldResult::kMaxDraft);
        pld_max_k      = pld_max_k <= 0 ? 0 : std::clamp(pld_max_k, kMinAdaptK, kHardMaxK);
    }

    static C1AdaptConfig from_env(int world_size = 4) noexcept {
        C1AdaptConfig cfg{};
        cfg.adapt_depth    = parse_default_on("DS41_C1_ADAPT_DEPTH");
        cfg.adapt_max_k    = parse_int_clamped("DS41_C1_ADAPT_MAX_K", kDefaultMaxK, kMinAdaptK, kHardMaxK);
        cfg.pld_enabled    = parse_default_on("DS41_C1_PLD");
        cfg.pld_stochastic = parse_default_on("DS41_C1_PLD_STOCHASTIC");
        cfg.pld_min_match  = parse_int_clamped("DS41_C1_PLD_MIN_MATCH", kDefaultMinMatch,
                                               static_cast<int>(pld::PromptLookup::kGram),
                                               pld::PromptLookup::kMaxBackward);
        cfg.pld_min_tokens = parse_int_clamped("DS41_C1_PLD_MIN_TOKENS", kDefaultMinToks,
                                               1, pld::PldResult::kMaxDraft);
        cfg.pld_max_k      = parse_int_clamped("DS41_C1_PLD_MAX_K", world_size == 2 ? kHardMaxK : 0, 0, kHardMaxK);
        cfg.spec_stats     = parse_opt_in("DS41_C1_SPEC_STATS");
        cfg.canonicalize();
        return cfg;
    }

    // Canonical FNV-1a startup agreement digest over collective/policy-affecting knobs.
    // Returns 0ULL when both adapt_depth and pld_enabled are explicitly OFF so legacy-OFF
    // startup agreement stays bit-identical; non-zero at the v0.11.0 default ON config.
    uint64_t digest_u64() const noexcept {
        if (!adapt_depth && !pld_enabled) return 0ULL;
        C1AdaptConfig c = *this;
        c.canonicalize();
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&h](uint64_t v) noexcept {
            for (int i = 0; i < 8; ++i) {
                h ^= (v >> (8 * i)) & 0xFFULL;
                h *= 1099511628211ULL;
            }
        };
        mix(0x4331414450543031ULL); // "C1ADPT01"
        mix((c.adapt_depth ? 1ULL : 0ULL) |
            (c.pld_enabled ? 2ULL : 0ULL) |
            (c.pld_stochastic ? 4ULL : 0ULL));
        mix(static_cast<uint64_t>(c.adapt_max_k));
        mix(static_cast<uint64_t>(c.pld_min_match));
        mix(static_cast<uint64_t>(c.pld_min_tokens));
        if (c.pld_max_k > 0) mix(static_cast<uint64_t>(c.pld_max_k));
        return h ? h : 0x4331414450543031ULL;
    }
};

struct C1EligibilityInput {
    bool                      c1_enabled              = false;
    bool                      batch_invariant_exact   = false;
    int                       live_request_count      = 0;
    int                       eligible_decode_count   = 0;
    bool                      use_spec_dspark         = false;
    bool                      use_spec_eagle3         = false;
    bverify::SpecVerifyPolicy spec_verify_policy      = bverify::SpecVerifyPolicy::Gumbel;
    bool                      c1_gpu_pipeline_enabled = false;
};

// Exact §3.1 eligibility gate. Callers must pass live_request_count BEFORE
// microbatch partitioning so draining concurrent batches retain existing policy.
inline constexpr bool is_c1_controller_eligible(const C1EligibilityInput& in) noexcept {
    return in.c1_enabled &&
           in.batch_invariant_exact &&
           in.live_request_count == 1 &&
           in.eligible_decode_count == 1 &&
           in.use_spec_dspark &&
           !in.use_spec_eagle3 &&
           in.spec_verify_policy == bverify::SpecVerifyPolicy::Gumbel &&
           !in.c1_gpu_pipeline_enabled;
}

// Exact §5.2 lossless Shared-Gumbel sampler gate for PLD.
// Keeps PLD strictly disabled for token / block / c1_block modes and unsupported filters.
inline bool is_pld_sampler_eligible(
    bool batch_invariant_exact,
    bverify::SpecVerifyPolicy spec_verify_policy,
    bool pld_stochastic_enabled,
    float temperature,
    float top_p,
    int32_t top_k
) noexcept {
    if (!batch_invariant_exact || spec_verify_policy != bverify::SpecVerifyPolicy::Gumbel) {
        return false;
    }
    if (!std::isfinite(temperature)) return false;
    if (temperature == 0.0f) return true;
    return pld_stochastic_enabled &&
           temperature > 0.0f &&
           std::isfinite(top_p) && top_p == 1.0f &&
           top_k == 0;
}

// Fixed-size, zero-allocation per-request right-censored Kaplan-Meier survival window.
struct CensoredSurvivalWindow {
    static constexpr int kCap      = 16;
    static constexpr int kMaxDepth = 8;

    uint8_t proposed[kCap]{};
    uint8_t accepted[kCap]{};
    int     size = 0;
    int     next = 0;

    void reset() noexcept {
        for (int i = 0; i < kCap; ++i) {
            proposed[i] = 0u;
            accepted[i] = 0u;
        }
        size = 0;
        next = 0;
    }

    void observe(int prop, int acc) noexcept {
        if (prop <= 0 || acc < 0) return;
        const int p = std::clamp(prop, 1, kMaxDepth);
        const int a = std::clamp(acc, 0, p);
        proposed[next] = static_cast<uint8_t>(p);
        accepted[next] = static_cast<uint8_t>(a);
        next = (next + 1) % kCap;
        if (size < kCap) ++size;
    }

    bool last_was_full_accept() const noexcept {
        if (size <= 0) return true;
        const int last = (next + kCap - 1) % kCap;
        return accepted[last] >= proposed[last];
    }

    // Exact right-censored Kaplan-Meier product-limit survival S(depth_1based).
    // Censored runs (accepted == proposed) leave the risk set at k > proposed
    // and are NEVER penalized as failures at deeper positions!
    double km_survival(int depth_1based) const noexcept {
        if (depth_1based <= 0 || size <= 0) return 1.0;
        const int d = std::min(depth_1based, kMaxDepth);
        double km = 1.0;
        for (int k = 1; k <= d; ++k) {
            int risk = 0;
            int failures = 0;
            for (int i = 0; i < size; ++i) {
                const int p = static_cast<int>(proposed[i]);
                const int a = static_cast<int>(accepted[i]);
                if (k > p || k > a + 1) continue;
                ++risk;
                if (k > a) ++failures;
            }
            if (risk > 0) {
                km *= static_cast<double>(risk - failures) / static_cast<double>(risk);
            }
        }
        return std::clamp(km, 0.0, 1.0);
    }

    double blended_survival(int depth_1based, double prior_p, double prior_w) const noexcept {
        if (depth_1based <= 0) return 1.0;
        const double p = std::clamp(prior_p, 0.0, 1.0);
        const double w = std::max(0.0, prior_w);
        const double prior = std::pow(p, static_cast<double>(depth_1based));
        const double n = static_cast<double>(size);
        if (n <= 0.0) return prior;
        const double km = km_survival(depth_1based);
        return (w * prior + n * km) / (w + n);
    }

    double expected_emit(int k, double prior_p, double prior_w) const noexcept {
        const int clamped = std::clamp(k, 0, kMaxDepth);
        double e = 1.0; // guaranteed target root/bonus token
        for (int j = 1; j <= clamped; ++j) {
            e += blended_survival(j, prior_p, prior_w);
        }
        return e;
    }
};

struct PldSelection {
    PldDecisionKind kind        = PldDecisionKind::Miss;
    bool            use_pld     = false;
    int             chosen_k    = 0;
    double          pld_rate    = 0.0;
    double          neural_rate = 0.0;
};

// Strictly per-request C=1 adaptive depth + PLD controller state.
// Owned inside ActiveReq; zero heap allocations; 100% BINV=1 deterministic.
struct C1AdaptiveDepthState {
    static constexpr double kPromotionMargin    = 1.05; // 5% hysteresis / promotion gate
    static constexpr int    kCooldownSteps      = 2;
    static constexpr int    kStrongMatchBypass  = 16;
    static constexpr double kNeuralPriorP       = 0.80;
    static constexpr double kPriorWeight        = 2.0;

    CensoredSurvivalWindow neural_surv{};
    CensoredSurvivalWindow pld_surv{};

    int      base_k                = 5;
    int      current_k             = 5;
    int      prev_neural_proposed  = 0;
    int      prev_neural_accepted  = 0;
    int      consec_accept_ge5     = 0;
    int      consec_k7_full        = 0;
    int      consec_low_accept     = 0;
    int      escalation_cooldown   = 0;
    int      consec_pld_low_accept = 0;
    int      pld_cooldown          = 0;
    bool     last_pld_full         = false; // every token of the last copy held
    bool     m9_tested             = false;
    double   neural_rate_ema       = 0.0; // deterministic modeled tok/ms
    uint64_t neural_steps          = 0u;
    uint64_t pld_steps             = 0u;

    void reset(int init_base_k = 5) noexcept {
        neural_surv.reset();
        pld_surv.reset();
        base_k                = std::clamp(init_base_k, 1, C1AdaptConfig::kHardMaxK);
        current_k             = base_k;
        prev_neural_proposed  = 0;
        prev_neural_accepted  = 0;
        consec_accept_ge5     = 0;
        consec_k7_full        = 0;
        consec_low_accept     = 0;
        escalation_cooldown   = 0;
        consec_pld_low_accept = 0;
        pld_cooldown          = 0;
        last_pld_full         = false;
        m9_tested             = false;
        neural_rate_ema       = 0.0;
        neural_steps          = 0u;
        pld_steps             = 0u;
    }

    static double modeled_primary_ms(
        const TreeCostV2Config& cost_v2,
        int k,
        double kv_delta_ms = 0.0
    ) noexcept {
        const double kv = (std::isfinite(kv_delta_ms) && kv_delta_ms > 0.0) ? kv_delta_ms : 0.0;
        return std::max(5.0, cost_v2.primary_ms(k) + kv);
    }

    // Independent profitability gate for promoting K=7 (M=8) -> K=8 (M=9).
    // Uses frozen TreeCostV2Config (with calibrated/default M=9 price) + request-local
    // censored survival; requires 5% predicted tok/s gain when M=9 is untested (not with
    // cost_v2.k8_unlocked), and retains K=7 on ties.
    bool m9_passes_profitability_gate(
        const TreeCostV2Config& cost_v2,
        double kv_delta_ms = 0.0,
        double draft_delta_ms = 0.25
    ) const noexcept {
        const double e7 = neural_surv.expected_emit(7, kNeuralPriorP, kPriorWeight);
        const double e8 = neural_surv.expected_emit(8, kNeuralPriorP, kPriorWeight);
        const double t7 = modeled_primary_ms(cost_v2, 7, kv_delta_ms);
        const double d_extra = (std::isfinite(draft_delta_ms) && draft_delta_ms > 0.0) ? draft_delta_ms : 0.0;
        const double t8 = modeled_primary_ms(cost_v2, 8, kv_delta_ms) + d_extra;
        const double r7 = e7 / t7;
        const double r8 = e8 / t8;
        const double mult = (m9_tested || cost_v2.k8_unlocked) ? 1.0 : kPromotionMargin;
        return r8 > r7 * mult;
    }

    // Stage A: Select neural draft width before DSpark (K in [step_base_k .. hard_cap]).
    int select_neural_width(
        const C1AdaptConfig& cfg,
        const TreeCostV2Config& cost_v2,
        int step_base_k,
        int hard_cap,
        double kv_delta_ms = 0.0,
        double draft_delta_ms = 0.25
    ) const noexcept {
        const int max_allowed = std::min(hard_cap, std::clamp(cfg.adapt_max_k,
                                                              C1AdaptConfig::kMinAdaptK,
                                                              C1AdaptConfig::kHardMaxK));
        if (max_allowed <= 0) return 0;
        if (step_base_k < C1AdaptConfig::kMinAdaptK) {
            return std::min(step_base_k, max_allowed);
        }
        if (escalation_cooldown > 0) {
            return std::min(step_base_k, max_allowed);
        }
        int k = std::max(step_base_k, current_k);
        if (k >= 8) {
            if (cfg.adapt_max_k < 8 || !m9_passes_profitability_gate(cost_v2, kv_delta_ms, draft_delta_ms)) {
                k = 7;
            }
        }
        return std::clamp(k, 0, max_allowed);
    }

    // How many tokens a copy may have. It follows the depth of the drafter, which grows only on neural steps, so a
    // file that is copied from start to end would stay at five. DS41_C1_PLD_MAX_K lets a long repeat go deeper as long
    // as every token of the last copy held.
    int long_copy_target(const pld::PldResult& cand, int neural_k, const C1AdaptConfig& cfg) const noexcept {
        if (cfg.pld_max_k <= neural_k || !last_pld_full || static_cast<int>(cand.match_len) < kStrongMatchBypass) {
            return neural_k;
        }
        return std::clamp(static_cast<int>(cand.count), neural_k, cfg.pld_max_k);
    }

    // §4.3: Choose between PLD and Neural drafting using frozen cost tables and
    // request-local survival history.
    PldSelection select_pld_draft(
        const pld::PldResult& cand,
        int target_neural_k,
        const C1AdaptConfig& cfg,
        const TreeCostV2Config& cost_v2,
        double kv_delta_ms = 0.0,
        double draft_ms_saved = 3.35
    ) const noexcept {
        PldSelection sel{};
        const int min_match = std::clamp(cfg.pld_min_match,
                                         static_cast<int>(pld::PromptLookup::kGram),
                                         pld::PromptLookup::kMaxBackward);
        const int min_tokens = std::clamp(cfg.pld_min_tokens, 1, pld::PldResult::kMaxDraft);
        const int k_target = std::clamp(target_neural_k, 1, pld::PldResult::kMaxDraft);

        if (cand.count == 0u || static_cast<int>(cand.match_len) < min_match) {
            sel.kind = PldDecisionKind::Miss;
            return sel;
        }
        if (pld_cooldown > 0 && static_cast<int>(cand.match_len) < kStrongMatchBypass) {
            sel.kind = PldDecisionKind::CooldownSuppressed;
            return sel;
        }
        const int m = std::min<int>(static_cast<int>(cand.count), k_target);
        if (m < min_tokens) {
            sel.kind = PldDecisionKind::WeakHit;
            return sel;
        }

        const double d_saved = (std::isfinite(draft_ms_saved) && draft_ms_saved > 0.0) ? draft_ms_saved : 0.0;
        const double t_pld = std::max(5.0, modeled_primary_ms(cost_v2, m, kv_delta_ms) - d_saved);
        const double t_neural = modeled_primary_ms(cost_v2, k_target, kv_delta_ms);

        const double rate_neural = (neural_steps > 0u && neural_rate_ema > 0.0)
            ? neural_rate_ema
            : (neural_surv.expected_emit(k_target, kNeuralPriorP, kPriorWeight) / t_neural);

        const int match_bonus = std::clamp(static_cast<int>(cand.match_len) - 4, 0, 10);
        const double pld_prior_p = std::clamp(0.84 + 0.01 * static_cast<double>(match_bonus), 0.84, 0.94);
        const double e_pld = pld_surv.expected_emit(m, pld_prior_p, kPriorWeight);
        const double rate_pld = e_pld / t_pld;

        sel.pld_rate    = rate_pld;
        sel.neural_rate = rate_neural;

        if (m >= k_target) {
            // Full hit: m == K && match >= min_match. Verify directly when profitable (or initial probe).
            if (pld_steps == 0u || rate_pld >= rate_neural) {
                sel.kind     = PldDecisionKind::FullHit;
                sel.use_pld  = true;
                sel.chosen_k = m;
            } else {
                sel.kind = PldDecisionKind::FullRejected;
            }
            return sel;
        }

        // Partial hit: min_tokens <= m < K, requires match >= max(min_match + 2, 8) and >= 5% throughput win.
        const int partial_min_match = std::max(min_match + 2, 8);
        if (static_cast<int>(cand.match_len) < partial_min_match) {
            sel.kind = PldDecisionKind::Miss;
            return sel;
        }
        if (rate_pld >= rate_neural * kPromotionMargin) {
            sel.kind     = PldDecisionKind::PartialHit;
            sel.use_pld  = true;
            sel.chosen_k = m;
        } else {
            sel.kind = PldDecisionKind::PartialRejected;
        }
        return sel;
    }

    // Strictly post-verify update after a neural decode step.
    void observe_neural_step(
        int proposed,
        int accepted,
        int emitted,
        double modeled_ms,
        int step_base_k,
        const C1AdaptConfig& cfg
    ) noexcept {
        const int bk = std::clamp(step_base_k, 1, C1AdaptConfig::kHardMaxK);
        if (proposed > 0) {
            neural_surv.observe(proposed, accepted);
            if (proposed >= 8) m9_tested = true;
        }
        ++neural_steps;
        if (pld_cooldown > 0) --pld_cooldown;

        if (emitted >= 1 && std::isfinite(modeled_ms) && modeled_ms > 0.0) {
            const double rate = static_cast<double>(emitted) / modeled_ms;
            if (std::isfinite(rate) && rate > 0.0) {
                neural_rate_ema = (neural_rate_ema > 0.0)
                    ? (0.80 * neural_rate_ema + 0.20 * rate)
                    : rate;
            }
        }

        prev_neural_proposed = proposed;
        prev_neural_accepted = accepted;

        if (accepted >= 5) {
            ++consec_accept_ge5;
        } else {
            consec_accept_ge5 = 0;
        }

        if (proposed >= 7 && accepted >= 7) {
            ++consec_k7_full;
        } else {
            consec_k7_full = 0;
        }

        if (accepted <= 2) {
            ++consec_low_accept;
            if (consec_low_accept >= 2) {
                escalation_cooldown = kCooldownSteps;
                current_k = bk;
            } else if (current_k > bk) {
                // Fast fallback to base K (5) immediately on accept <= 2 after escalation.
                current_k = bk;
            } else {
                if (escalation_cooldown > 0) --escalation_cooldown;
                current_k = bk;
            }
            return;
        }

        consec_low_accept = 0;
        if (escalation_cooldown > 0) {
            --escalation_cooldown;
            current_k = bk;
            return;
        }

        const int max_k = std::clamp(cfg.adapt_max_k, C1AdaptConfig::kMinAdaptK, C1AdaptConfig::kHardMaxK);
        if (bk < C1AdaptConfig::kMinAdaptK) {
            current_k = bk;
            return;
        }

        if (current_k <= 5) {
            // Instant 5 -> 7 promotion on full 5/5 accept (matching DS41_DRAFT_DYN responsiveness).
            current_k = (accepted >= 5) ? std::min(7, max_k) : bk;
        } else if (current_k == 6) {
            if (consec_accept_ge5 >= 2 && accepted >= 6) {
                current_k = std::min(7, max_k);
            } else if (accepted >= 5) {
                current_k = 6;
            } else {
                current_k = bk;
            }
        } else if (current_k == 7) {
            if (max_k >= 8 && consec_k7_full >= 2) {
                current_k = 8; // subject to m9_passes_profitability_gate() in Stage A
            } else if (consec_accept_ge5 >= 2 && accepted >= 6) {
                current_k = 7;
            } else if (accepted >= 5) {
                current_k = 6;
            } else {
                current_k = bk;
            }
        } else {
            // current_k == 8
            if (accepted >= 7) {
                current_k = std::min(8, max_k);
            } else if (accepted >= 6) {
                current_k = std::min(7, max_k);
            } else if (accepted >= 5) {
                current_k = std::min(6, max_k);
            } else {
                current_k = bk;
            }
        }
    }

    // Strictly post-verify update after a PLD decode step.
    void observe_pld_step(int proposed, int accepted) noexcept {
        if (proposed > 0) {
            pld_surv.observe(proposed, accepted);
        }
        ++pld_steps;
        last_pld_full = proposed > 0 && accepted >= proposed;
        if (accepted < 2) {
            ++consec_pld_low_accept;
            if (consec_pld_low_accept >= 2) {
                pld_cooldown = kCooldownSteps;
                consec_pld_low_accept = 0;
            }
        } else {
            consec_pld_low_accept = 0;
            pld_cooldown = 0;
        }
    }
};

// Stage B: Choose optimal linear verification length K* in [0 .. min(k_drafted, max_k_allowed)]
// using frozen TreeCostV2Config (with real M=9 price for K=8).
// Applies 5% promotion gate when M=9 is untested and not unlocked, and retains incumbent on ties.
// Invalid (non-finite or negative) confidences are treated conservatively as 0.0.
inline int select_verify_k_linear(
    int k_drafted,
    const float* conf,
    const TreeCostV2Config& cost_v2,
    double kv_delta_ms = 0.0,
    const double* plant_t_ms = nullptr,
    bool m9_tested = false,
    int max_k_allowed = C1AdaptConfig::kHardMaxK
) noexcept {
    const int k_max = std::min(k_drafted, std::clamp(max_k_allowed, 0, C1AdaptConfig::kHardMaxK));
    if (k_max <= 0 || !conf) return 0;
    const double kv_ms = (std::isfinite(kv_delta_ms) && kv_delta_ms > 0.0) ? kv_delta_ms : 0.0;
    const double t0 = std::max(1.0, cost_v2.primary_ms(0, plant_t_ms) + kv_ms);
    double best_rate = 1.0 / t0;
    int best_k = 0;
    double reach = 1.0;
    double emit = 1.0;
    for (int k = 1; k <= k_max; ++k) {
        const float raw = conf[k - 1];
        const double p = (std::isfinite(raw) && raw > 0.0f)
            ? std::clamp(static_cast<double>(raw), 0.0, 1.0)
            : 0.0;
        reach *= p;
        emit += reach;
        const double tk = std::max(1.0, cost_v2.primary_ms(k, plant_t_ms) + kv_ms);
        const double rate = emit / tk;
        const double req = (k == 8 && !m9_tested && !cost_v2.k8_unlocked)
            ? (best_rate * C1AdaptiveDepthState::kPromotionMargin)
            : best_rate;
        // Strict '>' retains incumbent on ties.
        if (rate > req) {
            best_rate = rate;
            best_k = k;
        }
    }
    return best_k;
}

// Stage B (T>0): Compare independent linear K=8 (M=9, F=0) candidate against the
// best M<=8 forked/linear routing tree plan. Returns true iff linear K=8 strictly wins
// (by >= 5% when M=9 is untested, or strictly > when tested or unlocked).
inline bool should_choose_linear_k8(
    const double* p1,
    int k_avail,
    double incumbent_emit,
    double incumbent_ms,
    const TreeCostV2Config& cost_v2,
    double kv_delta_ms = 0.0,
    const double* plant_t_ms = nullptr,
    bool m9_tested = false,
    double* out_k8_emit = nullptr,
    double* out_k8_ms = nullptr
) noexcept {
    if (!p1 || k_avail < 8) return false;
    if (!std::isfinite(incumbent_emit) || !std::isfinite(incumbent_ms) || incumbent_ms <= 0.0) {
        return false;
    }
    double reach = 1.0;
    double emit = 1.0;
    for (int j = 0; j < 8; ++j) {
        if (!std::isfinite(p1[j]) || p1[j] < 0.0) return false;
        reach *= std::clamp(p1[j], 0.0, 1.0);
        emit += reach;
    }
    const double kv_ms = (std::isfinite(kv_delta_ms) && kv_delta_ms > 0.0) ? kv_delta_ms : 0.0;
    const double t8 = std::max(1.0, cost_v2.primary_ms(8, plant_t_ms) + kv_ms);
    if (out_k8_emit) *out_k8_emit = emit;
    if (out_k8_ms) *out_k8_ms = t8;
    const double r_inc = incumbent_emit / incumbent_ms;
    const double r_k8  = emit / t8;
    const double mult  = (m9_tested || cost_v2.k8_unlocked) ? 1.0 : C1AdaptiveDepthState::kPromotionMargin;
    return r_k8 > r_inc * mult;
}

// Diagnostic-only C=1 speculation telemetry (active ONLY when DS41_C1_SPEC_STATS=1).
struct C1SpecStats {
    uint64_t steps_total         = 0u;
    uint64_t neural_steps        = 0u;
    uint64_t pld_steps           = 0u;
    uint64_t legacy_copy_steps   = 0u;
    uint64_t verify_m_hist[10]{};  // index 1..9 for M=1..9, index 0 for M>9 or M<1
    uint64_t neural_k_hist[9]{};   // index 0..8
    uint64_t pld_k_hist[9]{};      // index 0..8
    uint64_t neural_drafted      = 0u;
    uint64_t neural_accepted     = 0u;
    uint64_t pld_drafted         = 0u;
    uint64_t pld_accepted        = 0u;
    uint64_t pld_full_hits       = 0u;
    uint64_t pld_partial_hits    = 0u;
    uint64_t pld_partial_reject  = 0u;
    uint64_t pld_full_reject     = 0u;
    uint64_t pld_weak_hits       = 0u;
    uint64_t pld_misses          = 0u;
    uint64_t pld_cooldown_skip   = 0u;
    uint64_t pld_dspark_bypassed = 0u;
    uint64_t pld_lookup_calls    = 0u;
    double   pld_lookup_us_sum   = 0.0;
    double   pld_lookup_us_max   = 0.0;
    uint64_t k8_linear_selected  = 0u;
    uint64_t k8_pipe_bypassed    = 0u;

    void record_pld_lookup(const PldSelection& sel, double lookup_us) noexcept {
        ++pld_lookup_calls;
        if (std::isfinite(lookup_us) && lookup_us >= 0.0) {
            pld_lookup_us_sum += lookup_us;
            if (lookup_us > pld_lookup_us_max) pld_lookup_us_max = lookup_us;
        }
        switch (sel.kind) {
            case PldDecisionKind::FullHit:            ++pld_full_hits;      ++pld_dspark_bypassed; break;
            case PldDecisionKind::PartialHit:         ++pld_partial_hits;   ++pld_dspark_bypassed; break;
            case PldDecisionKind::PartialRejected:    ++pld_partial_reject; break;
            case PldDecisionKind::FullRejected:       ++pld_full_reject;    break;
            case PldDecisionKind::WeakHit:            ++pld_weak_hits;      break;
            case PldDecisionKind::CooldownSuppressed: ++pld_cooldown_skip;  break;
            case PldDecisionKind::Miss:               ++pld_misses;         break;
        }
    }

    void record_step(
        DraftSource src,
        int k_verified,
        int accepted,
        int total_m,
        bool k8_linear
    ) noexcept {
        ++steps_total;
        const int m_bin = (total_m >= 1 && total_m <= 9) ? total_m : 0;
        ++verify_m_hist[m_bin];
        const int k_bin = std::clamp(k_verified, 0, 8);
        if (k8_linear) ++k8_linear_selected;
        if (src == DraftSource::PLD) {
            ++pld_steps;
            ++pld_k_hist[k_bin];
            pld_drafted  += static_cast<uint64_t>(std::max(0, k_verified));
            pld_accepted += static_cast<uint64_t>(std::max(0, accepted));
        } else if (src == DraftSource::LegacyCopy) {
            ++legacy_copy_steps;
        } else {
            ++neural_steps;
            ++neural_k_hist[k_bin];
            neural_drafted  += static_cast<uint64_t>(std::max(0, k_verified));
            neural_accepted += static_cast<uint64_t>(std::max(0, accepted));
        }
    }

    void log_summary(const char* tag) const noexcept {
        const double avg_us = (pld_lookup_calls > 0u)
            ? (pld_lookup_us_sum / static_cast<double>(pld_lookup_calls))
            : 0.0;
        std::fprintf(stderr,
            "[ds41_c1_spec_stats] rank=0 tag=%s steps=%llu neural=%llu pld=%llu legacy_copy=%llu "
            "M=[1:%llu,2:%llu,3:%llu,4:%llu,5:%llu,6:%llu,7:%llu,8:%llu,9:%llu,o:%llu] "
            "neural_K=[0:%llu,1:%llu,2:%llu,3:%llu,4:%llu,5:%llu,6:%llu,7:%llu,8:%llu] "
            "neural_acc=%llu/%llu pld_acc=%llu/%llu "
            "pld_sel=[full=%llu,part=%llu,part_rej=%llu,full_rej=%llu,weak=%llu,miss=%llu,cool=%llu,bypass=%llu] "
            "pld_us=[n=%llu,avg=%.2f,max=%.2f] k8=[lin=%llu,pipe_bypass=%llu]\n",
            tag ? tag : "summary",
            static_cast<unsigned long long>(steps_total),
            static_cast<unsigned long long>(neural_steps),
            static_cast<unsigned long long>(pld_steps),
            static_cast<unsigned long long>(legacy_copy_steps),
            static_cast<unsigned long long>(verify_m_hist[1]),
            static_cast<unsigned long long>(verify_m_hist[2]),
            static_cast<unsigned long long>(verify_m_hist[3]),
            static_cast<unsigned long long>(verify_m_hist[4]),
            static_cast<unsigned long long>(verify_m_hist[5]),
            static_cast<unsigned long long>(verify_m_hist[6]),
            static_cast<unsigned long long>(verify_m_hist[7]),
            static_cast<unsigned long long>(verify_m_hist[8]),
            static_cast<unsigned long long>(verify_m_hist[9]),
            static_cast<unsigned long long>(verify_m_hist[0]),
            static_cast<unsigned long long>(neural_k_hist[0]),
            static_cast<unsigned long long>(neural_k_hist[1]),
            static_cast<unsigned long long>(neural_k_hist[2]),
            static_cast<unsigned long long>(neural_k_hist[3]),
            static_cast<unsigned long long>(neural_k_hist[4]),
            static_cast<unsigned long long>(neural_k_hist[5]),
            static_cast<unsigned long long>(neural_k_hist[6]),
            static_cast<unsigned long long>(neural_k_hist[7]),
            static_cast<unsigned long long>(neural_k_hist[8]),
            static_cast<unsigned long long>(neural_accepted),
            static_cast<unsigned long long>(neural_drafted),
            static_cast<unsigned long long>(pld_accepted),
            static_cast<unsigned long long>(pld_drafted),
            static_cast<unsigned long long>(pld_full_hits),
            static_cast<unsigned long long>(pld_partial_hits),
            static_cast<unsigned long long>(pld_partial_reject),
            static_cast<unsigned long long>(pld_full_reject),
            static_cast<unsigned long long>(pld_weak_hits),
            static_cast<unsigned long long>(pld_misses),
            static_cast<unsigned long long>(pld_cooldown_skip),
            static_cast<unsigned long long>(pld_dspark_bypassed),
            static_cast<unsigned long long>(pld_lookup_calls),
            avg_us, pld_lookup_us_max,
            static_cast<unsigned long long>(k8_linear_selected),
            static_cast<unsigned long long>(k8_pipe_bypassed));
    }
};

} // namespace ds41::c1
