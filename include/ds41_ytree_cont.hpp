#pragma once
// ============================================================================
// include/ds41_ytree_cont.hpp — Zero-Extra-Layer Multi-Token
//   Y-Tree Fork Continuation (`L_fork = 1..3`) under Shared-Gumbel
//   (`GSAMPLE=2`, `BINV=1`, `0-ULP`, `TVD=0.0`, `0` training)
//
// Core Idea:
//   Stock DSpark (`draft_dspark_block`) is a parallel-block drafter that ALREADY
//   runs `mtp.0..2` + `head.weight` in ONE parallel pass for all `blk = 5`
//   positions, leaving clean `base_logits[0..K-1]` resident in GPU HBM/L2.
//   When `C1` Shared-Gumbel (`GSAMPLE=2`) forks branch 0 (`fork_slots[0]`) at
//   depth `jd < K - 1` with `alt_0 != prim_{jd}`, we condition ONLY DSpark's
//   tiny Markov head (`< 0.08 ms`, ZERO extra transformer layers, ZERO extra
//   LM-head GEMM, ZERO extra CUDA graph variants!) on `alt_0` -> `cont_1`
//   (at exact Philox position `base_pos + jd + 1`) and `cont_1` -> `cont_2`
//   (at exact Philox position `base_pos + jd + 2`) reusing `base_logits[jd+1]`
//   and `base_logits[jd+2]`.
//
//   Feeding `L_fork in {1, 2, 3}` consecutive tokens `(alt_0[, cont_1[, cont_2]])`
//   into `fork_slots[0]` uses the existing causal COW attention path (zero
//   custom tree masks, ~1.20 ms/row shared-KV sibling cost) under `M <= 8`.
//   Because Shared-Gumbel target sampling at every position `pos` depends ONLY
//   on `(target_logits(prefix_up_to_pos), seed, pos)`, multi-token Y-tree fork
//   continuation is strictly 100% 0-ULP lossless (`TVD = 0.0`, `BINV = 1`!).
//
// Env Controls:
//   - `DS41_YTREE_FORK_CONT`             (default 1 = ON; 0 = legacy L_fork=1)
//   - `DS41_YTREE_FORK_MAX_LEN`          (default 3; clamped to [1..3])
//   - `DS41_YTREE_FORK_ROW_MS`           (default 1.20 ms; continuation row cost)
//   - `DS41_YTREE_FORK_CONT_OVERHEAD_MS` (default 0.08 ms; Markov continuation overhead)
//   - `DS41_YTREE_FORK_MIN_TRIGGER_EV`   (default 0.06; min S_pre[jd]*p2[jd] trigger)
//
// Host + Device header-only (compiles under clang++ -std=c++17 and nvcc sm_121a).
// ============================================================================

#include "ds41_top16_bayes_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#ifdef __CUDACC__
#define DS41_YTREE_HD __host__ __device__ __forceinline__
#else
#define DS41_YTREE_HD inline
#endif

namespace ds41 {
namespace ytree_p28a {

// Only unmodified base logits can be reused with the alternative Markov history.
inline constexpr bool can_reuse_base_logits(bool sam_prior_active, bool hfd_active) noexcept {
    return !sam_prior_active && !hfd_active;
}

// In-graph paired Y-tree continuation rows are only consumed by sampled
// Shared-Gumbel posterior renewal trees (temperature > 0). Greedy B=1
// never reads them, so it skips computing and exchanging the second history.
inline bool ingraph_ycont_needed_for_temp(float temperature) noexcept {
    return std::isfinite(temperature) && (temperature > 0.0f);
}

static constexpr int32_t kMaxForkLen                 = 3;     // alt_0 + up to 2 continuation tokens
static constexpr int32_t kMaxContSteps               = 2;     // L_cont = L_fork - 1 in [0..2]
static constexpr int32_t kMaxTreeBranches            = c1::TreeBudget::max_forks;
static constexpr int32_t kMaxVerifyM                 = 8;     // M_prim + sum(L_fork) <= 8 CUDA graph bucket
static constexpr float   kDefaultForkContRowMs       = 1.20f; // Shared-KV sibling continuation cost (ms/row)
static constexpr float   kDefaultContOverheadMs      = 0.08f; // Markov-only continuation draft overhead (ms)
static constexpr float   kDefaultMinTriggerEv        = 0.06f; // Minimum S_pre[jd] * p2[jd] to run Markov cont

struct YTreeForkContConfig {
    bool    enabled                  = true;
    int32_t max_fork_len             = kMaxForkLen;
    float   fork_cont_row_ms         = kDefaultForkContRowMs;
    bool    fork_cont_row_ms_explicit = false;
    float   cont_overhead_ms         = kDefaultContOverheadMs;
    float   min_trigger_ev           = kDefaultMinTriggerEv;

    static YTreeForkContConfig from_env() noexcept {
        YTreeForkContConfig cfg{};
        if (const char* v = std::getenv("DS41_YTREE_FORK_CONT"); v && v[0] != '\0') {
            cfg.enabled = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("DS41_YTREE_FORK_MAX_LEN"); v && v[0] != '\0') {
            const int parsed = std::atoi(v);
            cfg.max_fork_len = (parsed < 1) ? 1 : ((parsed > kMaxForkLen) ? kMaxForkLen : parsed);
        }
        if (const char* v = std::getenv("DS41_YTREE_FORK_ROW_MS"); v && v[0] != '\0') {
            char* end = nullptr;
            const float f = std::strtof(v, &end);
            if (end != v && std::isfinite(f) && f >= 0.25f && f <= 5.0f) {
                cfg.fork_cont_row_ms = f;
                cfg.fork_cont_row_ms_explicit = true;
            }
        }
        if (const char* v = std::getenv("DS41_YTREE_FORK_CONT_OVERHEAD_MS"); v && v[0] != '\0') {
            char* end = nullptr;
            const float f = std::strtof(v, &end);
            if (end != v && std::isfinite(f) && f >= 0.0f && f <= 2.0f) {
                cfg.cont_overhead_ms = f;
            }
        }
        if (const char* v = std::getenv("DS41_YTREE_FORK_MIN_TRIGGER_EV"); v && v[0] != '\0') {
            char* end = nullptr;
            const float f = std::strtof(v, &end);
            if (end != v && std::isfinite(f) && f >= 0.0f && f <= 1.0f) {
                cfg.min_trigger_ev = f;
            }
        }
        if (cfg.max_fork_len <= 1) {
            cfg.enabled = false;
        }
        return cfg;
    }

    DS41_YTREE_HD float effective_cont_row_ms(float base_fork_row_ms) const noexcept {
        if (fork_cont_row_ms_explicit) return fork_cont_row_ms;
        if (base_fork_row_ms > 0.0f && base_fork_row_ms < fork_cont_row_ms) {
            return base_fork_row_ms;
        }
        return fork_cont_row_ms;
    }
};

inline bool env_ytree_fork_cont_enabled() noexcept {
    return YTreeForkContConfig::from_env().enabled;
}

DS41_YTREE_HD float yt_clamp01(float x) noexcept {
#ifdef __CUDACC__
    if (!isfinite(x)) return 0.0f;
#else
    if (!std::isfinite(x)) return 0.0f;
#endif
    return (x < 0.0f) ? 0.0f : ((x > 1.0f) ? 1.0f : x);
}

// ============================================================================
// 1. Exact Mathematical Pre-Continuation Trigger
//    By Dinkelbach renewal algebra, extending branch 0 at depth `jd` from
//    `L_fork = 1` to `L_fork = 2..3` can strictly beat BOTH `(K, L=1)` and
//    `(K-1, L=1)` ONLY IF:
//      S_pre[jd] * pi_fork1[jd] > lambda_ema * fork_cont_row_ms
//    (because `p_cont[0] <= 1` and `p_cont[0]*(1 + p_cont[1])/2 <= 1`).
//    Thus skipping the 0.06 ms Markov continuation call whenever this bound
//    fails incurs ZERO theoretical regret!
// ============================================================================

struct YTreeContTrigger {
    bool    should_run = false;
    int32_t fork_depth = -1;     // jd in [0 .. k_avail - 2]
    int32_t alt_tok    = -1;     // alt_0 != prim_{jd}
    int32_t num_cont   = 0;      // 1 or 2 continuation steps to run
    float   ev_hit     = 0.0f;   // S_pre[jd] * pi_fork1[jd]
};

inline YTreeContTrigger check_ytree_cont_trigger(
    int32_t k_avail,
    const double* pi_prim,
    const double* pi_fork1,
    const int32_t* prim_toks,
    const int32_t* sib_toks,
    float lambda_ema,
    float fork_cont_row_ms,
    int32_t m_max,
    const YTreeForkContConfig& cfg,
    const uint8_t* depth_pure_neural = nullptr,
    ds41::top16_bayes::RenewalRate baseline = {},
    int64_t continuation_us = 0
) noexcept {
    YTreeContTrigger out{};
    if (!cfg.enabled || cfg.max_fork_len <= 1 || k_avail < 2 || !pi_prim || !pi_fork1 || !prim_toks || !sib_toks) {
        return out;
    }
    const int32_t m_cap = (m_max < 1) ? 1 : ((m_max > kMaxVerifyM) ? kMaxVerifyM : m_max);
    if (m_cap < 4) {
        // Need at least 1 anchor + 1 primary + 2 fork rows = 4
        return out;
    }
    const int32_t k_lim = (k_avail > ds41::top16_bayes::kMaxTreeK) ? ds41::top16_bayes::kMaxTreeK : k_avail;

    // S_pre[j] = prod_{i=0}^{j-1} pi_prim[i]
    float S_pre[ds41::top16_bayes::kMaxTreeK + 1];
    S_pre[0] = 1.0f;
    for (int32_t j = 1; j <= k_lim; ++j) {
        S_pre[j] = S_pre[j - 1] * yt_clamp01(static_cast<float>(pi_prim[j - 1]));
    }

    // Choose best eligible fork depth `jd` in [0 .. k_lim - 2] (must leave >= 1 base_logits slot!)
    // Also require `1 + (jd + 1) + 2 <= m_cap` so `(K = jd + 1, L_fork = 2)` fits in `m_cap`.
    int32_t best_jd  = -1;
    int32_t best_alt = -1;
    float   best_ev  = -1.0f;
    for (int32_t jd = 0; jd <= k_lim - 2; ++jd) {
        if ((1 + (jd + 1) + 2) > m_cap) break;
        if (depth_pure_neural != nullptr && depth_pure_neural[jd] == 0u) continue;
        const int32_t alt = sib_toks[jd];
        if (alt < 0 || alt == prim_toks[jd]) continue;
        const float q1 = yt_clamp01(static_cast<float>(pi_fork1[jd]));
        const float ev = S_pre[jd] * q1;
        if (ev > best_ev) {
            best_ev  = ev;
            best_jd  = jd;
            best_alt = alt;
        }
    }
    if (best_jd < 0 || best_alt < 0) return out;

    if (best_ev <= cfg.min_trigger_ev) return out;
    if (baseline.cost_us > 0) {
        // The best L=1 plan lower-bounds attainable throughput. Even a
        // certain continuation cannot improve it if this marginal rate loses.
        if (!ds41::top16_bayes::RenewalRate::from(best_ev, continuation_us).beats(baseline)) return out;
    } else {
        const float lam = (lambda_ema > 0.0f && std::isfinite(lambda_ema)) ? lambda_ema : 0.08f;
        const float row_ms = (fork_cont_row_ms > 0.0f && std::isfinite(fork_cont_row_ms))
            ? fork_cont_row_ms : kDefaultForkContRowMs;
        if (best_ev <= lam * row_ms) return out;
    }

    int32_t max_cont = std::min<int32_t>(cfg.max_fork_len - 1, k_lim - 1 - best_jd);
    // Also cap by m_cap: need at least K >= best_jd + 1, so L_fork <= m_cap - (1 + best_jd + 1)
    const int32_t m_fork_cap = m_cap - (2 + best_jd);
    max_cont = std::min<int32_t>(max_cont, std::max<int32_t>(0, m_fork_cap - 1));
    if (max_cont <= 0) return out;

    out.should_run = true;
    out.fork_depth = best_jd;
    out.alt_tok    = best_alt;
    out.num_cont   = (max_cont > kMaxContSteps) ? kMaxContSteps : max_cont;
    out.ev_hit     = best_ev;
    return out;
}

// ============================================================================
// 2. Exact Joint Renewal-Tree Planner with Y-Tree Continuation (`L_fork = 1..3`)
//    Enumerates ALL legal `(K, F, L_fork0)` inside `M = 1 + K + F_rows <= m_max`:
//      - `L_fork0 = 1`: exact legacy renewal tree (bit-identical when cont_len == 0!)
//      - `L_fork0 = 2`: `+ S_pre[jd] * q1[jd] * p_cont[0]` at `+fork_cont_row_ms`
//      - `L_fork0 = 3`: `+ S_pre[jd] * q1[jd] * p_cont[0] * (1 + p_cont[1])` at `+2*fork_cont_row_ms`
//    Naturally trades low-value deep primary drafts (e.g. `d=4` at 1.75 ms) for
//    higher-value Y-continuation rows (1.20 ms) while keeping `M <= 8`!
// ============================================================================

struct YTreePlan {
    int32_t K               = 5;
    int32_t F               = 0;
    int32_t fork_depth[kMaxTreeBranches] = {-1, -1, -1, -1};
    int32_t fork_rank[kMaxTreeBranches]{};     // 1 = fork1 (#2), 2 = fork2 (#3)
    int32_t fork_len[kMaxTreeBranches]{};     // 0 if inactive; 1..3 for branch 0; 1 for other branches
    int32_t total_fork_rows = 0;          // sum of active fork_len[0..F-1]
    int32_t total_m         = 1;          // 1 + K + total_fork_rows <= m_max
    float   expected_emit   = 1.0f;
    float   expected_ms     = 30.0f;
};

DS41_YTREE_HD YTreePlan select_ytree_renewal_plan(
    const float* pi_prim,                // [k_max]
    const float* pi_fork1,               // [k_max] (nullable)
    const float* pi_fork2,               // [k_max] (nullable)
    int32_t      cont_fork_depth,        // jd in [0..k_max-2] if continuation available, else -1
    int32_t      cont_len_avail,         // 0, 1, or 2 (number of continuation steps in p_cont[])
    const float* p_cont,                 // [cont_len_avail] calibrated continuation probs
    const float* ms_by_m,                // [9] step latency in ms for M_prim = 0..8
    float        lambda_ema,             // causal EMA tok/ms
    int32_t      k_min = 1,
    int32_t      k_max = 7,
    int32_t      f_max = 2,
    int32_t      m_max = 8,
    float        fork_row_ms = 1.30f,    // cost of 1st row per fork branch
    float        fork_cont_row_ms = kDefaultForkContRowMs, // cost of each continuation row (L=2..3)
    const ds41::top16_bayes::RenewalCostUs* ratio_cost = nullptr
) noexcept {
    // When no continuation is available (`cont_len_avail <= 0` or `cont_fork_depth < 0`),
    // delegate directly to `select_dynamic_renewal_tree` for 100% bit-exact legacy identity!
    const auto base_plan = ds41::top16_bayes::select_dynamic_renewal_tree(
        pi_prim, pi_fork1, pi_fork2, ms_by_m, lambda_ema, k_min, k_max, f_max, m_max, fork_row_ms, ratio_cost);

    YTreePlan best{};
    best.K               = base_plan.K;
    best.F               = base_plan.F;
    for (int f = 0; f < base_plan.F; ++f) {
        best.fork_depth[f] = base_plan.fork_depth[f];
        best.fork_rank[f] = base_plan.fork_rank[f];
        best.fork_len[f] = 1;
    }
    best.total_fork_rows = base_plan.F;
    best.total_m         = 1 + base_plan.K + base_plan.F;
    best.expected_emit   = base_plan.expected_emit;
    const int64_t base_us = ratio_cost ? ratio_cost->step_us(best.K, best.F) : 0;
    best.expected_ms     = ratio_cost ? static_cast<float>(base_us) / 1000.0f
        : (fork_row_ms >= 0.0f)
        ? (ms_by_m[1 + base_plan.K] + static_cast<float>(base_plan.F) * fork_row_ms)
        : ms_by_m[best.total_m];

    const int32_t c_avail = (p_cont != nullptr && cont_fork_depth >= 0 && cont_len_avail > 0)
        ? ((cont_len_avail > kMaxContSteps) ? kMaxContSteps : cont_len_avail)
        : 0;
    if (c_avail <= 0 || f_max <= 0 || !pi_fork1) {
        return best;
    }

    const int32_t m_cap     = (m_max < 1) ? 1 : ((m_max > kMaxVerifyM) ? kMaxVerifyM : m_max);
    const int32_t k_max_lim = (k_max < 0) ? 0 : ((k_max > ds41::top16_bayes::kMaxTreeK) ? ds41::top16_bayes::kMaxTreeK : k_max);
    const int32_t k_max_eff = (k_max_lim > (m_cap - 1)) ? (m_cap - 1) : k_max_lim;
    const int32_t k_min_eff = (k_min < 0) ? 0 : ((k_min > k_max_eff) ? k_max_eff : k_min);
    const int32_t f_max_eff = (f_max > kMaxTreeBranches) ? kMaxTreeBranches : f_max;

    if (cont_fork_depth >= k_max_eff) {
        return best;
    }

    float S_pre[ds41::top16_bayes::kMaxTreeK + 1];
    S_pre[0] = 1.0f;
    for (int32_t j = 1; j <= k_max_eff; ++j) {
        const float p = (pi_prim != nullptr) ? yt_clamp01(pi_prim[j - 1]) : 0.0f;
        S_pre[j] = S_pre[j - 1] * p;
    }

    const float pc0 = yt_clamp01(p_cont[0]);
    const float pc1 = (c_avail >= 2) ? yt_clamp01(p_cont[1]) : 0.0f;
    const float q1_jd = yt_clamp01(pi_fork1[cont_fork_depth]);
    const float ev_hit_jd = S_pre[cont_fork_depth] * q1_jd;
    if (ev_hit_jd <= 0.0f) {
        return best;
    }

    const float eff_f_ms = (fork_row_ms >= 0.0f) ? fork_row_ms : kDefaultForkContRowMs;
    const float eff_c_ms = (fork_cont_row_ms >= 0.0f) ? fork_cont_row_ms : eff_f_ms;

    auto best_rate = ds41::top16_bayes::RenewalRate::from(best.expected_emit, base_us);
    float best_obj = best.expected_emit - lambda_ema * best.expected_ms;

    // Now evaluate every legal Y-continuation topology `(K, F in 1..f_max_eff, L0 in 2..1+c_avail)`
    // Reserve branch zero for the continuation and rank the other siblings independently.
    const int32_t k_start = (k_min_eff > (cont_fork_depth + 1)) ? k_min_eff : (cont_fork_depth + 1);
    for (int32_t K = k_start; K <= k_max_eff; ++K) {
        float prim_emit = 1.0f;
        for (int32_t j = 0; j < K; ++j) prim_emit += S_pre[j + 1];

        top16_bayes::RankedForks top{};
        for (int j = 0; j < K; ++j) {
            if (j != cont_fork_depth)
                top.insert(S_pre[j] * yt_clamp01(pi_fork1[j]), j, 1, f_max_eff-1);
            if (pi_fork2)
                top.insert(S_pre[j] * yt_clamp01(pi_fork2[j]), j, 2, f_max_eff-1);
        }

        for (int32_t L0 = 2; L0 <= 1 + c_avail; ++L0) {
            // Exact expected token gain of branch 0 with length L0:
            //   L0 == 2: ev_hit * (1 + p_cont[0])
            //   L0 == 3: ev_hit * (1 + p_cont[0] * (1 + p_cont[1]))
            const float cont_mult = (L0 == 2)
                ? (1.0f + pc0)
                : (1.0f + pc0 * (1.0f + pc1));
            const float ev_b0 = ev_hit_jd * cont_mult;

            float e_emit = prim_emit + ev_b0;
            for (int32_t F = 1; F <= f_max_eff; ++F) {
                const int32_t f_rows = L0 + F - 1;
                const int32_t M = 1 + K + f_rows;
                if (M > m_cap) break;
                if (F > 1) {
                    if (!(top.rows[F-2].gain > 0.f)) break;
                    e_emit += top.rows[F-2].gain;
                }
                float step_ms;
                if (ratio_cost) {
                    const auto rate = ds41::top16_bayes::RenewalRate::from(
                        e_emit, ratio_cost->step_us(K, F, L0 - 1));
                    if (!rate.beats(best_rate)) continue;
                    best_rate = rate;
                    step_ms = static_cast<float>(rate.cost_us) / 1000.0f;
                } else {
                    step_ms = ms_by_m[1 + K] + static_cast<float>(F) * eff_f_ms
                        + static_cast<float>(L0 - 1) * eff_c_ms;
                    const float obj = e_emit - lambda_ema * step_ms;
                    if (!(obj > best_obj + 1e-6f)) continue;
                    best_obj = obj;
                }
                best.K               = K;
                best.F               = F;
                best.fork_depth[0]   = cont_fork_depth;
                best.fork_rank[0]    = 1;
                best.fork_len[0]     = L0;
                for (int f = 1; f < kMaxTreeBranches; ++f) {
                    best.fork_depth[f] = f < F ? top.rows[f-1].depth : -1;
                    best.fork_rank[f] = f < F ? top.rows[f-1].rank : 0;
                    best.fork_len[f] = f < F ? 1 : 0;
                }
                best.total_fork_rows = f_rows;
                best.total_m         = M;
                best.expected_emit   = e_emit;
                best.expected_ms     = step_ms;
            }
        }
    }

    return best;
}

// ============================================================================
// 3. Exact Shared-Gumbel Multi-Token Y-Tree Verification Reference (`0-ULP`)
//    Given pre-evaluated target logits for:
//      - primary rows `0 .. K` (at `base_pos .. base_pos + K`)
//      - branch 0 fork rows `0 .. L0 - 1` (at `base_pos + jd0 + 1 .. base_pos + jd0 + L0`)
//        for tokens `(alt_0, cont_1[, cont_2])`
//      - optional branch 1 fork row (at `base_pos + jd1 + 1`) for `alt_1`
//    Returns exact emitted tokens, `win_fork_idx`, and `win_fork_kv_len` (0..3).
//    Also models EOS / `max_tokens` mid-continuation truncation with 0 off-by-one!
// ============================================================================

struct YTreeVerifyOutcome {
    int32_t accepted_primary = 0;      // [0..K]
    int32_t emitted_count    = 0;      // [1..K+3], after EOS/max_tokens clamp
    int32_t emitted_tokens[12]{};
    bool    took_sibling     = false;
    int32_t hit_fork_idx     = -1;     // -1 or active branch index
    int32_t win_fork_kv_len  = 0;      // 0..3 actual fork KV rows to commit into src_slot
    int32_t final_kv_len     = 0;      // exact src_slot KV length = base_pos + emitted_count
    int32_t final_tap_row    = -1;     // exact verify batch row for tap commit
    bool    hit_stop         = false;  // true iff EOS or max_tokens reached
};

// Pure verification + emission + KV commit calculator matching `src/ds41_engine.cu` 1:1!
inline YTreeVerifyOutcome verify_ytree_step_from_sampled(
    const int32_t* sampled_tokens,     // [total_M] exact target sampled token per verify row
    int32_t        total_M,
    int32_t        base_pos,
    int32_t        K,
    const int32_t* primary_drafts,     // [K]
    int32_t        fork_active_count,  // 0..4
    const int32_t* fork_depths,        // [fork_active_count]
    const int32_t* fork_alt_toks,      // [fork_active_count]
    const int32_t* fork_lens,          // [fork_active_count] (1..3 for fi=0, 1 for fi=1)
    const int32_t* fork_batch_rows,    // [fork_active_count]
    const int32_t* fork0_cont_toks,    // [2] (cont_1, cont_2)
    int32_t        remaining_budget,   // max_tokens - generated (>= 1)
    int32_t        eos_token_id
) noexcept {
    YTreeVerifyOutcome out{};
    if (!sampled_tokens || total_M < K + 1 || K < 0 || remaining_budget <= 0) return out;

    // 1. Primary prefix acceptance
    int32_t a = 0;
    while (a < K) {
        if (primary_drafts && sampled_tokens[a] == primary_drafts[a]) {
            ++a;
        } else {
            break;
        }
    }
    out.accepted_primary = a;

    int32_t step_toks[12]{};
    int32_t step_n = 0;
    for (int32_t j = 0; j <= a; ++j) {
        step_toks[step_n++] = sampled_tokens[j];
    }

    // 2. Multi-token Y-tree fork recovery
    bool    took_sib = false;
    int32_t hit_fi   = -1;
    for (int32_t fi = 0; fi < fork_active_count; ++fi) {
        if (a == fork_depths[fi] && step_toks[a] == fork_alt_toks[fi]) {
            const int32_t flen = (fi == 0 && fork_lens && fork_lens[0] >= 1 && fork_lens[0] <= kMaxForkLen)
                ? fork_lens[0] : 1;
            const int32_t r0 = fork_batch_rows[fi];
            if (r0 >= 0 && r0 + flen <= total_M) {
                took_sib = true;
                hit_fi   = fi;
                for (int32_t fj = 0; fj < flen; ++fj) {
                    const int32_t y_f = sampled_tokens[r0 + fj];
                    step_toks[step_n++] = y_f;
                    if (fj + 1 >= flen) break;
                    if (!fork0_cont_toks || y_f != fork0_cont_toks[fj]) break;
                }
                break;
            }
        }
    }

    // 3. Emission loop with EOS / max_tokens guard
    int32_t emitted = 0;
    for (int32_t j = 0; j < step_n; ++j) {
        const int32_t tok = step_toks[j];
        out.emitted_tokens[emitted++] = tok;
        if (emitted >= remaining_budget || (eos_token_id >= 0 && tok == eos_token_id)) {
            out.hit_stop = true;
            break;
        }
    }
    out.emitted_count = emitted;

    // 4. Exact KV / tap commit lengths (ZERO off-by-one even on mid-fork EOS/max_tokens!)
    int32_t win_kv = 0;
    if (took_sib) {
        win_kv = emitted - (a + 1);
        if (win_kv <= 0) {
            took_sib = false;
            hit_fi   = -1;
            win_kv   = 0;
        }
    }
    out.took_sibling    = took_sib;
    out.hit_fork_idx    = hit_fi;
    out.win_fork_kv_len = win_kv;
    out.final_kv_len    = base_pos + emitted;
    out.final_tap_row   = took_sib
        ? (fork_batch_rows[hit_fi] + win_kv - 1)
        : (emitted - 1);
    return out;
}

} // namespace ytree_p28a
} // namespace ds41
