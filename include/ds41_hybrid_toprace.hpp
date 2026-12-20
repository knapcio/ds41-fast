#pragma once
// ============================================================================
// include/ds41_hybrid_toprace.hpp — Pass 23B (Wave 7B Actions 2 & 4)
//   Action 2: Hybrid `TopClean U TopRace(z'/T + G)` inside existing 448 B
//             `RankTop12LseCand` wire packets (0 extra RoCE bytes, T=0 0-ULP
//             identity, TVD=0.0, BINV=1).
//   Action 4: Multi-Depth `WPR-v2` Stale Target Recycling (`<= 4` depths,
//             strictly per-request, causal, soft-prior never overriding
//             high-confidence new drafts).
//
// Host + Device header-only (compiles under clang++ -std=c++17 and nvcc sm_121a).
// ============================================================================

#include "ds41_gumbel_top8_switch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

#ifdef __CUDACC__
#define DS41_P23B_HD __host__ __device__ __forceinline__
#else
#define DS41_P23B_HD inline
#endif

namespace ds41 {
namespace p23b {

using ds41::gumbel_top8::AsymTop16LseGatherPacket;
using ds41::gumbel_top8::RankTop12LseCand;
using ds41::gumbel_top8::Top16PickResult;
using ds41::gumbel_top8::Top8Cand;
using ds41::gumbel_top8::Top8SwitchConfig;
using ds41::gumbel_top8::WrongPathReuseState;
using ds41::gumbel_top8::WprV2Entry;
using ds41::gumbel_top8::kAsymMaxRankCands;
using ds41::gumbel_top8::kTop16MaxCands;
using ds41::gumbel_top8::kTop8Ranks;
using ds41::gumbel_top8::kWprV2MaxEntries;

// ============================================================================
// 1. Environment Flags (`DS41_HYBRID_TOPRACE`, `DS41_WPR_V2`)
// ============================================================================

inline bool env_hybrid_toprace_enabled() noexcept {
    return ds41::gumbel_top8::env_hybrid_toprace_enabled();
}

inline bool env_wpr_v2_enabled() noexcept {
    // Pass 23B Action 4: Multi-depth stale target recycling (`DS41_WPR_V2`, default 1;
    // =0 reverts cleanly to legacy depth-0-only WPR).
    if (const char* v = std::getenv("DS41_WPR_V2"); v && v[0] != '\0') {
        return std::atoi(v) != 0;
    }
    return true;
}

inline bool parse_wpr_no_stale_promo(const char* v) noexcept {
    if (!v || v[0] == '\0') return true;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "yes") == 0 || std::strcmp(v, "on") == 0;
}

// Wave-4 (`DS41_WPR_NO_STALE_PROMO`, default 1; =0 rollback):
// Suppresses WPR Case 4/5 (and F1 Case 3) synthetic insertion of stale tokens
// absent from DSpark's original top-3, while preserving genuine DSpark agreement
// boosts (Cases 1/2/3). Strictly TVD=0 under Shared-Gumbel BINV=1.
inline bool env_wpr_no_stale_promo() noexcept {
    return parse_wpr_no_stale_promo(std::getenv("DS41_WPR_NO_STALE_PROMO"));
}

enum class WprV2Outcome : uint8_t {
    kNone            = 0,
    kAgreePrimary    = 1,
    kAgreeFork2      = 2,
    kAgreeFork3      = 3,
    kPromoteFork2    = 4,
    kPromoteFork3    = 5,
    kSuppressedPromo = 6,
};

struct WprV2StepProvenance {
    uint8_t outcome[kWprV2MaxEntries]{};
    int32_t agree_primary    = 0;
    int32_t agree_fork       = 0;
    int32_t promo_inserted   = 0;
    int32_t promo_suppressed = 0;

    void record(int32_t depth_j, WprV2Outcome out) noexcept {
        if (depth_j >= 0 && depth_j < kWprV2MaxEntries) {
            outcome[depth_j] = static_cast<uint8_t>(out);
        }
        switch (out) {
            case WprV2Outcome::kAgreePrimary:    ++agree_primary;    break;
            case WprV2Outcome::kAgreeFork2:
            case WprV2Outcome::kAgreeFork3:      ++agree_fork;       break;
            case WprV2Outcome::kPromoteFork2:
            case WprV2Outcome::kPromoteFork3:    ++promo_inserted;   break;
            case WprV2Outcome::kSuppressedPromo: ++promo_suppressed; break;
            case WprV2Outcome::kNone:            break;
        }
    }
};

// ============================================================================
// 2. Action 2: Per-Rank Hybrid `TopClean U TopRace` Quotas (<= 12 slots/rank)
//    Packs into existing 112 B `RankTop12LseCand` (448 B TP4 wire packet):
//      - Rank 0:    8 Clean + 4 Race = 12 slots (fills 12/12!)
//      - Ranks 1-3: 4 Clean + 4 Race =  8 slots (uses 24 of 32 previously empty slots!)
//      - Total TP4: 20 Clean + 16 Race = 36 unique candidates (0 extra RoCE bytes!)
//      - Greedy (T <= 0): bypasses Race completely -> legacy `{12, 2, 1, 1}` 0-ULP!
// ============================================================================

DS41_P23B_HD constexpr int32_t hybrid_rank_k_clean(int32_t rank, int32_t world_size) noexcept {
    if (world_size <= 1) return 8;
    return (rank == 0) ? 8 : 4;
}

DS41_P23B_HD constexpr int32_t hybrid_rank_k_race(int32_t /*rank*/, int32_t /*world_size*/) noexcept {
    return 4;
}

DS41_P23B_HD constexpr int32_t hybrid_rank_k_total(int32_t rank, int32_t world_size) noexcept {
    return hybrid_rank_k_clean(rank, world_size) + hybrid_rank_k_race(rank, world_size);
}

static_assert(hybrid_rank_k_total(0, 4) == 12 && hybrid_rank_k_total(1, 4) == 8 &&
              hybrid_rank_k_total(2, 4) == 8  && hybrid_rank_k_total(3, 4) == 8,
              "Hybrid TP4 per-rank quotas must fit within kAsymMaxRankCands (12)");
static_assert(hybrid_rank_k_total(0, 1) == 12,
              "Hybrid W=1 quota must fit within kAsymMaxRankCands (12)");

// ============================================================================
// 3. Exact Host+Device Reference Extractor for Local Hybrid `TopClean U TopRace`
//    + Cancellation-Free Residual LSE (excluding deduped Clean U Race union!).
//    When `temperature <= 0.0f` or `!hybrid_enabled`, falls back 0-ULP to legacy
//    clean `extract_local_asym_lse` with ZERO Philox calls!
// ============================================================================

DS41_P23B_HD RankTop12LseCand extract_local_hybrid_toprace_lse(
    const float* local_logits,
    int32_t V_local,
    int32_t vocab_off,
    int32_t rank,
    int32_t world_size,
    uint64_t seed,
    uint64_t seq_pos,
    float temperature,
    bool hybrid_enabled = true
) noexcept {
    using namespace ds41::gumbel_top8;
    const bool has_pos_t = gt8_isfinite_f32(temperature) && (temperature > 0.0f);
    if (!hybrid_enabled || !has_pos_t) {
        return extract_local_asym_lse(local_logits, V_local, vocab_off, rank, world_size, temperature);
    }

    RankTop12LseCand out{};
    const float neg_inf = gt8_neg_inf_f32();
    const float inv_t_f = gt8_effective_inv_t(temperature);
    const double inv_t_d = 1.0 / static_cast<double>(temperature);
    for (int32_t k = 0; k < kAsymMaxRankCands; ++k) {
        out.v[k]  = neg_inf;
        out.id[k] = -1;
    }
    out.res_lse    = neg_inf;
    out.res_max    = neg_inf;
    out.res_sum    = 0.0f;
    out.inv_t_used = inv_t_f;
    if (!local_logits || V_local <= 0) return out;

    const int32_t k_clean = hybrid_rank_k_clean(rank, world_size);
    const int32_t k_race  = hybrid_rank_k_race(rank, world_size);

    // Pass 1: Extract exact Top-`k_clean` by clean logit `v` (descending `cand_better`).
    float   cv[kAsymMaxRankCands];
    int32_t cid[kAsymMaxRankCands];
    for (int32_t k = 0; k < kAsymMaxRankCands; ++k) {
        cv[k]  = neg_inf;
        cid[k] = -1;
    }
    for (int32_t i = 0; i < V_local; ++i) {
        const float lv = local_logits[i];
        if (!gt8_isfinite_f32(lv)) continue;
        const int32_t gid = vocab_off + i;
        if (cand_better(lv, gid, cv[k_clean - 1], cid[k_clean - 1])) {
            int32_t pos = k_clean - 1;
            while (pos > 0 && cand_better(lv, gid, cv[pos - 1], cid[pos - 1])) {
                cv[pos]  = cv[pos - 1];
                cid[pos] = cid[pos - 1];
                --pos;
            }
            cv[pos]  = lv;
            cid[pos] = gid;
        }
    }

    // Pass 2: Over all tokens NOT in `Clean[0..k_clean-1]`, maintain Top-`k_race` by exact
    // Gumbel race score `z_v / T + G_{seed, seq_pos, gid}`, folding ALL non-winning tokens
    // cancellation-free into `(res_max, res_sum)`!
    float   rs[kAsymMaxRankCands];
    float   rv[kAsymMaxRankCands];
    int32_t rid[kAsymMaxRankCands];
    for (int32_t k = 0; k < kAsymMaxRankCands; ++k) {
        rs[k]  = neg_inf;
        rv[k]  = neg_inf;
        rid[k] = -1;
    }

    float tm = neg_inf;
    float ts = 0.0f;
    for (int32_t i = 0; i < V_local; ++i) {
        const float lv = local_logits[i];
        if (!gt8_isfinite_f32(lv)) continue;
        const int32_t gid = vocab_off + i;
        bool in_clean = false;
        for (int32_t k = 0; k < k_clean; ++k) {
            if (cid[k] == gid) { in_clean = true; break; }
        }
        if (in_clean) continue;

        const float sc = hybrid_race_score_f32(lv, inv_t_d, seed, seq_pos, static_cast<uint32_t>(gid));
        if (race_better(sc, gid, rs[k_race - 1], rid[k_race - 1])) {
            if (rid[k_race - 1] >= 0 && gt8_isfinite_f32(rv[k_race - 1])) {
                lse_accum_scaled(tm, ts, rv[k_race - 1] * inv_t_f);
            }
            int32_t pos = k_race - 1;
            while (pos > 0 && race_better(sc, gid, rs[pos - 1], rid[pos - 1])) {
                rs[pos]  = rs[pos - 1];
                rv[pos]  = rv[pos - 1];
                rid[pos] = rid[pos - 1];
                --pos;
            }
            rs[pos]  = sc;
            rv[pos]  = lv;
            rid[pos] = gid;
        } else {
            lse_accum_scaled(tm, ts, lv * inv_t_f);
        }
    }

    for (int32_t k = 0; k < k_clean; ++k) {
        out.v[k]  = cv[k];
        out.id[k] = cid[k];
    }
    for (int32_t k = 0; k < k_race; ++k) {
        out.v[k_clean + k]  = rv[k];
        out.id[k_clean + k] = rid[k];
    }
    out.res_max    = tm;
    out.res_sum    = ts;
    out.res_lse    = lse_finalize_scaled(tm, ts);
    out.inv_t_used = inv_t_f;
    return out;
}

inline AsymTop16LseGatherPacket extract_tp4_hybrid_toprace_packet_cpu(
    const float* full_logits,
    int32_t V,
    int32_t world_size,
    uint64_t seed,
    uint64_t seq_pos,
    float temperature,
    bool hybrid_enabled = true
) noexcept {
    using namespace ds41::gumbel_top8;
    AsymTop16LseGatherPacket pkt{};
    const float neg_inf = gt8_neg_inf_f32();
    const float inv_t = gt8_effective_inv_t(temperature);
    for (int32_t r = 0; r < kTop8Ranks; ++r) {
        for (int32_t k = 0; k < kAsymMaxRankCands; ++k) {
            pkt.rank[r].v[k]  = neg_inf;
            pkt.rank[r].id[k] = -1;
        }
        pkt.rank[r].res_lse    = neg_inf;
        pkt.rank[r].res_max    = neg_inf;
        pkt.rank[r].res_sum    = 0.0f;
        pkt.rank[r].inv_t_used = inv_t;
    }
    if (!full_logits || V <= 0 || world_size <= 0) return pkt;
    const int32_t w    = (world_size > kTop8Ranks) ? kTop8Ranks : world_size;
    const int32_t base = V / w;
    const int32_t rem  = V % w;
    for (int32_t r = 0; r < w; ++r) {
        const int32_t off = r * base + ((r < rem) ? r : rem);
        const int32_t len = base + ((r < rem) ? 1 : 0);
        pkt.rank[r] = extract_local_hybrid_toprace_lse(
            full_logits + off, len, off, r, w, seed, seq_pos, temperature, hybrid_enabled);
    }
    return pkt;
}

// ============================================================================
// 4. Action 4: Multi-Depth `WPR-v2` Stale Target Recycling (`<= 4` depths)
//    - Strictly per-request (lives in `RequestState::wpr_state` -> BINV=1).
//    - Strictly causal: only matches exact `(abs_pos, seed, temp, top_p, top_k)`
//      from step `t`'s rejected rows `r+1..K`!
//    - Soft-prior only: NEVER mutates `primary_j` and NEVER overrides a
//      high-confidence new draft or strong runner-up (so insertions/deletions
//      never hurt!).
//    - 100% TVD = 0.0 under Shared-Gumbel verification.
// ============================================================================

inline constexpr double kWprV2DepthDecay[kWprV2MaxEntries] = {1.00, 0.82, 0.65, 0.50};

inline double wpr_v2_margin_scale(float margin) noexcept {
    if (!std::isfinite(margin) || margin <= 0.0f) return 1.0;
    // Bounded gentle boost [1.0, 1.25] when stale target margin is high
    const double clamped = std::min(4.0, static_cast<double>(margin));
    return 1.0 + 0.0625 * clamped;
}

// Single-fork (F <= 1) multi-depth soft-prior WPR-v2 update at depth `depth_j in [0..3]`.
// Never mutates `primary_j`! Returns true iff any fork candidate or posterior was updated.
inline bool apply_wpr_v2_to_fork_depth(
    int32_t y_stale,
    float   stale_margin,
    int32_t depth_j,
    int32_t primary_j,
    int32_t& fork_alt_j,
    double& fork_p1_j,
    double& fork_p2_j,
    bool is_gumbel_posterior,
    bool suppress_stale_promo = false,
    WprV2Outcome* outcome_out = nullptr
) noexcept {
    if (outcome_out) *outcome_out = WprV2Outcome::kNone;
    if (y_stale < 0 || primary_j < 0 || depth_j < 0 || depth_j >= kWprV2MaxEntries) return false;
    const double decay  = kWprV2DepthDecay[depth_j];
    const double mscale = wpr_v2_margin_scale(stale_margin);
    const double p1 = ds41::bverify::bv_clamp01(fork_p1_j);
    const double p2 = ds41::bverify::bv_clamp01(fork_p2_j);

    // Case 1: Stale target winner AGREES with DSpark's new primary -> alignment confirmed!
    // Gently raise `p1` (capped cleanly, preserving simplex `p1 + p2 <= 1.0`) so Renewal Tree
    // invests fork rows at uncertain depths where DSpark and stale target DISAGREE.
    if (y_stale == primary_j) {
        const double max_agree_p1 = is_gumbel_posterior ? 0.94 : 0.90;
        if (p1 < max_agree_p1) {
            const double boost = 0.07 * decay * mscale;
            const double new_p1 = std::min(max_agree_p1, p1 + boost);
            if (new_p1 > p1) {
                fork_p1_j = new_p1;
                const double rem = std::max(0.0, 1.0 - new_p1);
                if (fork_p2_j > rem) fork_p2_j = rem;
                if (outcome_out) *outcome_out = WprV2Outcome::kAgreePrimary;
                return true;
            }
        }
        return false;
    }

    const double rem = std::max(0.0, 1.0 - p1);
    if (rem <= 1e-6) return false;

    // Case 2: Stale target winner AGREES with DSpark's #2 runner-up!
    if (y_stale == fork_alt_j) {
        const double add = 0.14 * decay * mscale;
        const double cap = std::min(0.48, 0.34 + 0.14 * decay);
        const double boosted = std::min(rem, std::max(p2, std::min(cap, p2 + add)));
        if (boosted > p2) {
            fork_p2_j = boosted;
            if (outcome_out) *outcome_out = WprV2Outcome::kAgreeFork2;
            return true;
        }
        return false;
    }

    // Case 3: Distinct from primary and runner-up -> promote ONLY as conservative soft prior
    // when primary is uncertain AND runner-up is weak (protects against insertion/deletion shifts!).
    const double weak_alt_thresh = (is_gumbel_posterior ? 0.18 : 0.20) * (0.65 + 0.35 * decay);
    const double max_p1_promote  = (is_gumbel_posterior ? 0.82 : 0.72) - 0.10 * (1.0 - decay);
    if ((fork_alt_j < 0 || p2 < weak_alt_thresh) && p1 < max_p1_promote) {
        const double base_prior = is_gumbel_posterior ? 0.22 : 0.24;
        const double prior_p2 = std::min(rem, base_prior * decay * std::min(1.15, mscale));
        if (prior_p2 > p2) {
            if (suppress_stale_promo) {
                if (outcome_out) *outcome_out = WprV2Outcome::kSuppressedPromo;
                return false;
            }
            fork_alt_j = y_stale;
            fork_p2_j  = prior_p2;
            if (outcome_out) *outcome_out = WprV2Outcome::kPromoteFork2;
            return true;
        }
    }
    return false;
}

// F <= 2 multi-depth soft-prior WPR-v2 update at depth `depth_j in [0..3]`.
// Preserves strict pairwise distinctness (`primary != fork1 != fork2`), simplex mass
// (`p1 + p2 + p3 <= 1.0`), and NEVER mutates `primary_j`!
inline bool apply_wpr_v2_to_fork_depth_f2(
    int32_t y_stale,
    float   stale_margin,
    int32_t depth_j,
    int32_t primary_j,
    int32_t& fork_alt_j,
    int32_t& fork2_alt_j,
    double& fork_p1_j,
    double& fork_p2_j,
    double& fork_p3_j,
    bool is_gumbel_posterior,
    bool suppress_stale_promo = false,
    WprV2Outcome* outcome_out = nullptr
) noexcept {
    if (outcome_out) *outcome_out = WprV2Outcome::kNone;
    if (y_stale < 0 || primary_j < 0 || depth_j < 0 || depth_j >= kWprV2MaxEntries) return false;
    const double decay  = kWprV2DepthDecay[depth_j];
    const double mscale = wpr_v2_margin_scale(stale_margin);
    const double p1 = ds41::bverify::bv_clamp01(fork_p1_j);
    const double p2 = ds41::bverify::bv_clamp01(fork_p2_j);
    const double p3 = ds41::bverify::bv_clamp01(fork_p3_j);

    // Case 1: Stale target agrees with primary -> gentle confidence calibration boost
    if (y_stale == primary_j) {
        const double max_agree_p1 = is_gumbel_posterior ? 0.94 : 0.90;
        if (p1 < max_agree_p1) {
            const double boost = 0.07 * decay * mscale;
            const double new_p1 = std::min(max_agree_p1, p1 + boost);
            if (new_p1 > p1) {
                fork_p1_j = new_p1;
                const double rem = std::max(0.0, 1.0 - new_p1);
                if (fork_p2_j > rem) fork_p2_j = rem;
                const double rem3 = std::max(0.0, rem - fork_p2_j);
                if (fork_p3_j > rem3) fork_p3_j = rem3;
                if (outcome_out) *outcome_out = WprV2Outcome::kAgreePrimary;
                return true;
            }
        }
        return false;
    }

    const double rem = std::max(0.0, 1.0 - p1);
    if (rem <= 1e-6) return false;

    // Case 2: Stale target agrees with #2 runner-up
    if (y_stale == fork_alt_j) {
        const double add = 0.14 * decay * mscale;
        const double cap = std::min(0.48, 0.34 + 0.14 * decay);
        const double boosted = std::min(rem, std::max(p2, std::min(cap, p2 + add)));
        if (boosted > p2) {
            fork_p2_j = boosted;
            const double rem3 = std::max(0.0, rem - fork_p2_j);
            if (fork_p3_j > rem3) fork_p3_j = rem3;
            if (outcome_out) *outcome_out = WprV2Outcome::kAgreeFork2;
            return true;
        }
        return false;
    }

    // Case 3: Stale target agrees with #3 runner-up
    if (y_stale == fork2_alt_j) {
        const double rem_for_3 = std::max(0.0, rem - p2);
        const double add = 0.14 * decay * mscale;
        const double cap = std::min(0.42, 0.28 + 0.14 * decay);
        const double boosted3 = std::min(rem_for_3, std::max(p3, std::min(cap, p3 + add)));
        if (boosted3 > p3) {
            fork_p3_j = boosted3;
            if (fork_p3_j > fork_p2_j) {
                std::swap(fork_alt_j, fork2_alt_j);
                std::swap(fork_p2_j, fork_p3_j);
            }
            if (outcome_out) *outcome_out = WprV2Outcome::kAgreeFork3;
            return true;
        }
        return false;
    }

    // Case 4: Distinct from primary, #2, and #3 -> promote into #2 only if #2 is weak & primary uncertain
    const double weak_alt_thresh = (is_gumbel_posterior ? 0.18 : 0.20) * (0.65 + 0.35 * decay);
    const double max_p1_promote  = (is_gumbel_posterior ? 0.82 : 0.72) - 0.10 * (1.0 - decay);
    if ((fork_alt_j < 0 || p2 < weak_alt_thresh) && p1 < max_p1_promote) {
        const double base_prior = is_gumbel_posterior ? 0.22 : 0.24;
        const double prior_p2 = std::min(rem, base_prior * decay * std::min(1.15, mscale));
        if (prior_p2 > p2) {
            if (suppress_stale_promo) {
                if (outcome_out) *outcome_out = WprV2Outcome::kSuppressedPromo;
                return false;
            }
            const int32_t old_alt = fork_alt_j;
            const double  old_p2  = p2;
            fork_alt_j = y_stale;
            fork_p2_j  = prior_p2;
            const double rem3 = std::max(0.0, rem - fork_p2_j);
            if (old_alt >= 0 && old_alt != primary_j && old_alt != y_stale && old_p2 > p3) {
                fork2_alt_j = old_alt;
                fork_p3_j   = std::min(rem3, old_p2);
            } else if (fork_p3_j > rem3) {
                fork_p3_j = rem3;
            }
            if (outcome_out) *outcome_out = WprV2Outcome::kPromoteFork2;
            return true;
        }
    }

    // Case 5: Otherwise promote into #3 slot (`fork2_alt_j`) when #3 is weak and room remains!
    const double weak_alt2_thresh = (is_gumbel_posterior ? 0.15 : 0.16) * (0.65 + 0.35 * decay);
    const double rem3 = std::max(0.0, rem - p2);
    if ((fork2_alt_j < 0 || p3 < weak_alt2_thresh) && (p1 + p2) < 0.88 && rem3 > 1e-4) {
        const double base_prior3 = is_gumbel_posterior ? 0.16 : 0.18;
        const double prior_p3 = std::min(rem3, base_prior3 * decay * std::min(1.15, mscale));
        if (prior_p3 > p3) {
            if (suppress_stale_promo) {
                if (outcome_out) *outcome_out = WprV2Outcome::kSuppressedPromo;
                return false;
            }
            fork2_alt_j = y_stale;
            fork_p3_j   = prior_p3;
            if (outcome_out) *outcome_out = WprV2Outcome::kPromoteFork3;
            return true;
        }
    }
    return false;
}

// Applies WPR-v2 causally across all matching depths `j = 0 .. min(k_slot, 4) - 1`.
// Returns the number of depths updated.
inline int32_t apply_wpr_v2_multi_depth(
    const WrongPathReuseState& wpr_state,
    int32_t base_pos,
    int32_t k_slot,
    uint64_t seed,
    float temp,
    float top_p,
    int32_t top_k,
    const int32_t* fork_prim_toks,
    int32_t* fork_sib_toks,
    int32_t* fork_sib2_toks, // nullable when f_max < 2
    double* fork_p1,
    double* fork_p2,
    double* fork_p3,         // nullable when f_max < 2
    bool is_gumbel_posterior,
    bool allow_f2,
    bool suppress_stale_promo = false,
    WprV2StepProvenance* prov_out = nullptr
) noexcept {
    if (prov_out) *prov_out = WprV2StepProvenance{};
    if (wpr_state.num_entries <= 0 || k_slot <= 0 || base_pos < 0 ||
        !fork_prim_toks || !fork_sib_toks || !fork_p1 || !fork_p2) {
        return 0;
    }
    const int32_t max_d = (k_slot < kWprV2MaxEntries) ? k_slot : kWprV2MaxEntries;
    int32_t updated = 0;
    for (int32_t j = 0; j < max_d; ++j) {
        WprV2Entry ent{};
        if (!wpr_state.find_at(base_pos + j, seed, temp, top_p, top_k, &ent)) continue;
        bool chg = false;
        WprV2Outcome out = WprV2Outcome::kNone;
        if (allow_f2 && fork_sib2_toks && fork_p3) {
            chg = apply_wpr_v2_to_fork_depth_f2(
                ent.token_id, ent.margin, j,
                fork_prim_toks[j], fork_sib_toks[j], fork_sib2_toks[j],
                fork_p1[j], fork_p2[j], fork_p3[j], is_gumbel_posterior,
                suppress_stale_promo, &out);
        } else {
            chg = apply_wpr_v2_to_fork_depth(
                ent.token_id, ent.margin, j,
                fork_prim_toks[j], fork_sib_toks[j],
                fork_p1[j], fork_p2[j], is_gumbel_posterior,
                suppress_stale_promo, &out);
        }
        if (prov_out) prov_out->record(j, out);
        if (chg) ++updated;
    }
    return updated;
}

} // namespace p23b
} // namespace ds41
