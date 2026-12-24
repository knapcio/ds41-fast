#pragma once

// ============================================================================
// ds41_tp2_dynamic_k.hpp — TP=2 NVMe-Aware Dynamic-K Speculative Governor
//                          (C=8 NVMe Cliff Killer, 100% 0-ULP Lossless)
//
// Physics & Invariants:
//   - On TP=2, the 3.2 GiB DSpark drafter is 100% RAM-pinned, while ~96..115
//     main routed experts/layer (9.000 MiB each) spill to NVMe.
//   - At C=1..2 with warm hit rates, K=5 speculation yields a major decode
//     speedup with tiny cold-miss overhead.
//   - At C=8, unthrottled K=5 (M = 48 verify rows) reads about 3x as many cold
//     experts per layer as K=0 (a draft row adds 2.45 distinct experts, not 6),
//     causing a severe throughput cliff.
//   - Smoothly throttling K down (K = 5 -> 3 -> 1 -> 0) based on active_reqs
//     and deterministic lockstep EWMA cold-miss rate cuts C=8 NVMe volume up
//     to 3x while preserving 100% 0-ULP / TVD=0 / BINV=1 lossless exactness.
//   - 100% deterministic across both ranks: consumes ONLY shared batch state
//     (active_reqs, resident caps, canonical lookup/miss counts) — NEVER wall
//     clocks or rank-local I/O latency!
// ============================================================================

#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_knapsack_k.hpp"
#include "ds41_copy_first_drafter.hpp"
#include "ds41_tp3_cost_scale.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::tp2 {

struct DynamicKConfig {
    uint32_t base_max_k             = 5u;      // Nominal DSpark speculative depth (C=1..2 warm)
    uint32_t avg_resident_cap       = kCalibratedBaseAvgCap; // 280 / 384
    uint32_t min_layer_cap          = kDefaultMinLayerFloor; // 192 -> guards M * 6 <= min_layer_cap
    bool     enforce_single_pass_cap = true;   // Clamp K so C*(K+1)*6 <= min_layer_cap
    uint32_t split_row_limit        = 0u;      // Last row count of the split decode path; 0 = no such limit
    uint64_t expert_slot_bytes      = kExpertSlotBytes; // 9,437,184 B (9.000 MiB)

    // Calibrated GB10 TP=2 physics parameters (frozen constants for BINV=1 determinism)
    double   nvme_bw_gbs            = 11.4;    // Live measured single-SQE io_uring READ_FIXED GB/s
    double   dram_bw_gbs            = 238.0;   // Sustained GB10 LPDDR5X GB/s
    double   nvme_base_lat_ms       = 0.10;    // Per-layer NVMe IRQ/submit overhead when misses > 0
    double   overlap_efficiency     = 0.90;    // Fraction of Hot-MoE window overlapping cold DMA
    bool     role_major_pipe        = true;    // Role-Major W13->W2 overlap factor (0.67x exposed NVMe)
    double   ewma_alpha             = 0.20;    // Cold-miss rate EWMA smoothing factor (in (0, 1])
    double   accept_ewma_alpha      = 0.15;    // Acceptance rate EWMA smoothing factor
    double   init_p_cold            = 0.02;    // Initial cold-miss probability prior
    double   init_accept_prob       = 0.80;    // Initial per-draft-token geometric acceptance prob
    double   hysteresis_margin      = 0.04;    // 4% relative gain required to step K back UP
    uint32_t step_up_cooldown_steps = 3u;      // Min steps after stepping K down before stepping up
    uint32_t min_k_low_c            = 0u;      // Optional floor on K for C<=2 (0 = unrestricted)
    uint32_t k0_probe_steps         = 16u;     // At K=0, one step in this many drafts K=1 (0 = never)
    double   dense_attn_base_ms     = 0.72;    // Per-layer fixed dense Attn+Router+RoCE+Head ms (28.7 ms / 40L)
    bool     c1_planner_depth       = false;   // DS41_TP2_C1_PLANNER_DEPTH, see lone_request_depth_cap()

    // Full discrete K ladder (highest to lowest) including 4 and 2 for fine Prose control
    static constexpr std::array<uint32_t, 6> kLadder = {5u, 4u, 3u, 2u, 1u, 0u};

    // The defaults above are those of two ranks. One rank reads 18 MiB per miss, computes a whole layer
    // alone, keeps fewer experts in RAM and so misses more often (an estimate, see ds41_tp3_cost_scale.hpp).
    static DynamicKConfig for_world(int world_size) noexcept {
        DynamicKConfig c{};
        if (!ds41::tp::uses_nvme_offload(world_size)) return c;
        const auto spec = ds41::tp::NvmeOffloadSpec::for_world(world_size);
        const auto& two = ds41::tp3_cost::offload_scale(2);
        const auto& own = ds41::tp3_cost::offload_scale(world_size);
        c.expert_slot_bytes   = spec.slot_bytes;
        c.avg_resident_cap    = spec.default_avg_cap;
        c.min_layer_cap       = spec.min_layer_cap;
        c.dense_attn_base_ms *= own.ram.first_row / two.ram.first_row;
        c.init_p_cold         = own.init_p_cold;
        return c;
    }
};

struct DynamicKDecision {
    uint32_t chosen_k                 = 0u;
    uint32_t verify_rows_m            = 1u;
    double   ewma_p_cold              = 0.0;
    double   expected_cold_per_layer  = 0.0;
    uint64_t expected_nvme_bytes_step = 0ULL;
    double   predicted_step_ms        = 0.0;
    double   predicted_tok_per_s      = 0.0;
    bool     clamped_by_layer_cap     = false;
    bool     held_by_hysteresis       = false;
    bool     k0_probe                 = false; // K=0 won, but this step drafts one token to refresh the acceptance
    bool     needs_scratch_subpass    = false; // True when active_reqs > min_layer_cap / 6 (M*6 > min_layer_cap even at K=0)
    uint32_t max_reqs_per_pass        = 0u;    // Safe single-pass request cap: min_layer_cap / kTopK
};

// DS41_TP2_C1_PLANNER_DEPTH: `1` or `0`, for requests with T > 0. Default: on at W=2, where it measured 1 to 9 %
// faster. Off at W=1, where the extra rows cost as much in NVMe reads as they saved in steps.
inline bool c1_planner_depth_from_env(int world_size) noexcept {
    const char* v = std::getenv("DS41_TP2_C1_PLANNER_DEPTH");
    return (v && v[0] != '\0') ? std::strcmp(v, "1") == 0 : world_size == 2;
}

// Longest draft of a step with one request. The governor knows only the mean acceptance and never plans more than
// DS41_SPEC_K drafts. With `planner_prunes` the C=1 planners cut each draft by its own confidence at the same
// NVMe-aware prices, so the governor only decides whether to draft at all, and the depth follows
// DS41_C1_ADAPT_DEPTH as on three and four ranks. The limits of one cache pass and of the split decode path hold.
inline int lone_request_depth_cap(
    const DynamicKDecision& plan, uint32_t split_row_limit, bool planner_prunes
) noexcept {
    const int planned = static_cast<int>(plan.chosen_k);
    if (!planner_prunes || planned == 0 || plan.k0_probe) return planned;
    uint32_t rows = plan.max_reqs_per_pass;
    if (split_row_limit > 0u) rows = std::min(rows, split_row_limit);
    return std::max(planned, static_cast<int>(rows) - 1); // a plan past the split path keeps its depth
}

class DynamicKGovernor {
public:
    DynamicKGovernor() { reset(DynamicKConfig{}); }
    explicit DynamicKGovernor(const DynamicKConfig& cfg) { reset(cfg); }

    void reset(const DynamicKConfig& cfg) noexcept {
        cfg_ = cfg;
        cfg_.base_max_k       = std::min<uint32_t>(cfg_.base_max_k, 8u);
        cfg_.avg_resident_cap = std::clamp<uint32_t>(cfg_.avg_resident_cap, 1u, kNumExperts);
        cfg_.min_layer_cap    = std::clamp<uint32_t>(cfg_.min_layer_cap, kTopK, kNumExperts);
        cfg_.nvme_bw_gbs      = std::max(cfg_.nvme_bw_gbs, 0.5);
        cfg_.dram_bw_gbs      = std::max(cfg_.dram_bw_gbs, 10.0);
        cfg_.ewma_alpha       = std::clamp(cfg_.ewma_alpha, 0.01, 1.0);
        cfg_.accept_ewma_alpha = std::clamp(cfg_.accept_ewma_alpha, 0.01, 1.0);
        cfg_.init_p_cold      = std::clamp(cfg_.init_p_cold, 0.0, 1.0);
        cfg_.init_accept_prob = std::clamp(cfg_.init_accept_prob, 0.05, 0.98);
        cfg_.hysteresis_margin = std::clamp(cfg_.hysteresis_margin, 0.0, 0.5);

        p_cold_ewma_         = cfg_.init_p_cold;
        accept_prob_ewma_    = cfg_.init_accept_prob;
        accept_acc_ewma_     = cfg_.init_accept_prob;
        accept_rej_ewma_     = 1.0 - cfg_.init_accept_prob;
        has_observed_misses_ = false;
        last_active_reqs_    = 0u;
        last_chosen_k_       = cfg_.base_max_k;
        steps_since_drop_    = cfg_.step_up_cooldown_steps;
        steps_since_draft_   = 0u;
        k0_probe_            = false;
        probe_from_id_       = 0ULL;
        total_steps_         = 0ULL;
        total_lookups_       = 0ULL;
        total_misses_        = 0ULL;
    }

    // Update caps cleanly after Elastic Idle-KV Loan expand/reclaim.
    void update_resident_caps(uint32_t avg_resident_cap, uint32_t min_layer_cap) noexcept {
        cfg_.avg_resident_cap = std::clamp<uint32_t>(avg_resident_cap, 1u, kNumExperts);
        cfg_.min_layer_cap    = std::clamp<uint32_t>(min_layer_cap, kTopK, kNumExperts);
    }

    // Update binding min_layer_cap directly on Elastic Idle-KV Loan transitions.
    void update_min_layer_cap(uint32_t min_layer_cap) noexcept {
        cfg_.min_layer_cap = std::clamp<uint32_t>(min_layer_cap, kTopK, kNumExperts);
    }

    // The runtime's split decode limit. It follows min_layer_cap and the staging slots, so refresh both together.
    void update_split_row_limit(uint32_t rows) noexcept { cfg_.split_row_limit = rows; }

    uint32_t min_layer_cap() const noexcept { return cfg_.min_layer_cap; }
    uint32_t split_row_limit() const noexcept { return cfg_.split_row_limit; }
    bool c1_planner_depth() const noexcept { return cfg_.c1_planner_depth; }
    uint32_t avg_resident_cap() const noexcept { return cfg_.avg_resident_cap; }

    // Deterministically observe completed step outcomes (identical inputs on both TP=2 ranks!).
    // Uses exact truncated-geometric MLE sufficient statistics (EWMA of per-request accepted drafts
    // vs per-request rejections): E[acc] / (E[acc] + E[rej]) === p identically for every p in (0,1),
    // every K >= 1, and every concurrency C >= 1 (fixing the raw acc/K underestimation bug!).
    void observe_step(
        uint64_t step_lookups,
        uint64_t step_cold_misses,
        uint32_t step_accepted_draft = 0u,
        uint32_t step_proposed_draft = 0u,
        uint32_t active_reqs = 1u,
        uint32_t step_rejects = 0xFFFFFFFFu
    ) noexcept {
        ++total_steps_;
        if (steps_since_drop_ < 1000000u) ++steps_since_drop_;
        // A probe counts even if the drafter proposed nothing, so that it never repeats on every step.
        if (step_proposed_draft > 0u || k0_probe_) {
            steps_since_draft_ = 0u;
        } else if (steps_since_draft_ < 1000000u) {
            ++steps_since_draft_;
        }
        if (k0_probe_ && step_accepted_draft == 0u) ++probe_from_id_;
        k0_probe_ = false;

        if (step_lookups > 0ULL) {
            const uint64_t clamped_misses = std::min<uint64_t>(step_cold_misses, step_lookups);
            total_lookups_ += step_lookups;
            total_misses_  += clamped_misses;
            const double inst_p = static_cast<double>(clamped_misses) / static_cast<double>(step_lookups);
            if (!has_observed_misses_) {
                p_cold_ewma_ = inst_p;
                has_observed_misses_ = true;
            } else {
                p_cold_ewma_ = cfg_.ewma_alpha * inst_p + (1.0 - cfg_.ewma_alpha) * p_cold_ewma_;
            }
            p_cold_ewma_ = std::clamp(p_cold_ewma_, 0.0, 1.0);
        }

        if (step_proposed_draft > 0u) {
            const uint32_t acc  = std::min<uint32_t>(step_accepted_draft, step_proposed_draft);
            const uint32_t reqs = std::clamp<uint32_t>(active_reqs, 1u, step_proposed_draft);
            double rej = 0.0;
            if (step_rejects != 0xFFFFFFFFu) {
                rej = static_cast<double>(std::min<uint32_t>(step_rejects, reqs));
            } else if (acc < step_proposed_draft) {
                rej = static_cast<double>(std::min<uint32_t>(reqs, step_proposed_draft - acc));
            } else {
                // Right-censored: all proposed drafts were accepted (0 rejections observed).
                rej = 0.0;
            }
            const double d_reqs = static_cast<double>(reqs);
            const double acc_per_req = static_cast<double>(acc) / d_reqs;
            const double rej_per_req = rej / d_reqs;
            const double a = cfg_.accept_ewma_alpha;
            accept_acc_ewma_ = a * acc_per_req + (1.0 - a) * accept_acc_ewma_;
            accept_rej_ewma_ = a * rej_per_req + (1.0 - a) * accept_rej_ewma_;
            const double denom = accept_acc_ewma_ + accept_rej_ewma_;
            if (denom > 1e-12) {
                accept_prob_ewma_ = std::clamp(accept_acc_ewma_ / denom, 0.05, 0.98);
            }
        }
    }

    // Force-set deterministic EWMA state (useful for calibration & unit testing).
    void set_observed_p_cold(double p_cold) noexcept {
        p_cold_ewma_ = std::clamp(std::isfinite(p_cold) ? p_cold : 0.0, 0.0, 1.0);
        has_observed_misses_ = true;
    }

    void set_observed_accept_prob(double accept_prob) noexcept {
        accept_prob_ewma_ = std::clamp(std::isfinite(accept_prob) ? accept_prob : cfg_.init_accept_prob, 0.05, 0.98);
        accept_acc_ewma_  = accept_prob_ewma_;
        accept_rej_ewma_  = 1.0 - accept_prob_ewma_;
    }

    // Expected NVMe bytes read across all 40 layers for one decode step at (C, K, p_cold).
    uint64_t expected_nvme_bytes_per_step(uint32_t active_reqs, uint32_t k, double p_cold) const noexcept {
        const double cold_per_layer =
            expected_cold_experts(expert_draws(active_reqs, active_reqs * k), p_cold, cfg_.avg_resident_cap);
        const double total_bytes = static_cast<double>(kNumLayers) * cold_per_layer *
                                   static_cast<double>(cfg_.expert_slot_bytes);
        if (total_bytes <= 0.0) return 0ULL;
        return static_cast<uint64_t>(std::llround(total_bytes));
    }

    // Analytical expected step time (ms) and aggregate throughput (tok/s) for (C, K, p_cold).
    void evaluate_candidate(
        uint32_t active_reqs,
        uint32_t k,
        double p_cold,
        double& out_cold_per_layer,
        uint64_t& out_nvme_bytes_step,
        double& out_step_ms,
        double& out_tok_per_s
    ) const noexcept {
        const uint32_t m = std::max<uint32_t>(1u, active_reqs * (k + 1u));
        const double draws  = expert_draws(active_reqs, active_reqs * k);
        const double cold_l = expected_cold_experts(draws, p_cold, cfg_.avg_resident_cap);
        const double hot_l  = expected_hot_experts(draws, p_cold, cfg_.avg_resident_cap);
        const double blob_mb = static_cast<double>(cfg_.expert_slot_bytes) / 1e6;

        // Per-layer GPU compute (anchored to GB10 TP=2 pure-RAM timings: M=6 ~62 ms, M=24 ~118 ms, M=48 ~168 ms):
        //   - Dense Attn + mHC + Shared + 1-hop RoCE + LM head amortized per layer
        const double dense_attn_l_ms = cfg_.dense_attn_base_ms + 0.008 * static_cast<double>(m);
        //   - Routed hot MoE streaming from cudaMalloc (~238 GB/s)
        const double hot_moe_l_ms    = (hot_l * blob_mb) / cfg_.dram_bw_gbs;
        //   - Cold MoE compute (once DMA arrives, ~238-251 GB/s)
        const double cold_moe_l_ms   = (cold_l * blob_mb) / cfg_.dram_bw_gbs;

        const double exposed_nvme_l_ms = exposed_nvme_ms(knapsack_physics(), m, cold_l, hot_moe_l_ms);

        // DSpark 3-layer drafter is 100% RAM-pinned (3.2 GiB): ~3.37 ms @ C=1 K=5, ~9.4 ms @ C=8 K=5
        const double dspark_ms = (k > 0u)
                                     ? (static_cast<double>(k) * (0.52 + 0.16 * static_cast<double>(active_reqs)))
                                     : 0.0;

        const double step_ms = static_cast<double>(kNumLayers) *
                                   (dense_attn_l_ms + hot_moe_l_ms + cold_moe_l_ms + exposed_nvme_l_ms) +
                               dspark_ms;

        // Expected emitted tokens per request under geometric acceptance probability a:
        //   E[emit] = 1 + a + a^2 + ... + a^k
        double emit_per_req = 1.0;
        double p_pow = accept_prob_ewma_;
        for (uint32_t j = 1u; j <= k; ++j) {
            emit_per_req += p_pow;
            p_pow *= accept_prob_ewma_;
        }
        const double total_emit = static_cast<double>(active_reqs) * emit_per_req;
        const double tok_per_s  = (step_ms > 1e-6) ? (total_emit * 1000.0 / step_ms) : 0.0;

        out_cold_per_layer  = cold_l;
        out_nvme_bytes_step = static_cast<uint64_t>(
            std::llround(static_cast<double>(kNumLayers) * cold_l * static_cast<double>(cfg_.expert_slot_bytes)));
        out_step_ms   = step_ms;
        out_tok_per_s = tok_per_s;
    }

    // Choose optimal lossless speculative depth K for the upcoming step (deterministic across ranks!).
    DynamicKDecision choose_k(uint32_t active_reqs, uint32_t req_max_k = 0xFFFFFFFFu) noexcept {
        DynamicKDecision out{};
        const uint32_t max_m = cfg_.min_layer_cap / kTopK;
        out.max_reqs_per_pass = max_m;
        if (active_reqs == 0u) {
            out.chosen_k      = 0u;
            out.verify_rows_m = 0u;
            out.ewma_p_cold   = p_cold_ewma_;
            return out;
        }

        const uint32_t ceiling_k = std::min<uint32_t>(cfg_.base_max_k, req_max_k);
        uint32_t max_allowed_k   = ceiling_k;
        bool clamped_cap         = false;
        bool needs_subpass       = false;

        // Single-pass safety clamp: C * (K + 1) * 6 <= min_layer_cap (never trigger over-cap fault!).
        // When active_reqs > min_layer_cap / 6, even K=0 breaches single-pass cap -> explicitly signal
        // needs_scratch_subpass so caller splits batch into <= max_reqs_per_pass sub-passes!
        if (cfg_.enforce_single_pass_cap) {
            if (active_reqs > max_m) {
                needs_subpass = true;
                if (0u < max_allowed_k) {
                    max_allowed_k = 0u;
                    clamped_cap   = true;
                }
            } else {
                const uint32_t cap_k = (max_m / active_reqs) - 1u;
                if (cap_k < max_allowed_k) {
                    max_allowed_k = cap_k;
                    clamped_cap   = true;
                }
            }
        }

        // Build candidate K values from ladder {5, 4, 3, 2, 1, 0} plus ceiling_k/max_allowed_k if distinct.
        const uint32_t min_k_floor = (active_reqs <= 2u && cfg_.min_k_low_c > 0u)
            ? std::min<uint32_t>(cfg_.min_k_low_c, max_allowed_k)
            : 0u;
        std::array<uint32_t, 8> cands{};
        uint32_t nc = 0u;
        auto push_unique = [&](uint32_t kv) noexcept {
            if (kv > max_allowed_k || kv < min_k_floor) return;
            for (uint32_t i = 0u; i < nc; ++i) {
                if (cands[i] == kv) return;
            }
            if (nc < cands.size()) cands[nc++] = kv;
        };
        push_unique(max_allowed_k);
        for (uint32_t kv : DynamicKConfig::kLadder) push_unique(kv);
        if (nc == 0u) push_unique(min_k_floor);

        // NVMe-saturation guard for concurrent batches:
        // At C=1..2 with warm hit rates (p_cold <= 2.5%), keep K=5 (DSpark is 100% RAM-pinned).
        // As C and p_cold grow, maximize exact predicted tok/s while penalizing NVMe saturation
        // where unaccepted speculative rows amplify cold NVMe reads disproportionately.
        uint32_t best_k       = 0u;
        double   best_score   = -1.0;
        double   best_cold    = 0.0;
        uint64_t best_bytes   = 0ULL;
        double   best_ms      = 0.0;
        double   best_tps     = 0.0;

        // Keep metrics for previous K to apply upward hysteresis cleanly
        bool     have_prev    = false;
        double   prev_score   = -1.0;
        double   prev_cold    = 0.0;
        uint64_t prev_bytes   = 0ULL;
        double   prev_ms      = 0.0;
        double   prev_tps     = 0.0;

        // Compute linear NVMe read-pressure ceiling per layer (bytes) for concurrency throttling
        const double p_cold = p_cold_ewma_;

        for (uint32_t i = 0u; i < nc; ++i) {
            const uint32_t kv = cands[i];
            double   cold_l = 0.0;
            uint64_t nbytes = 0ULL;
            double   sms    = 0.0;
            double   tps    = 0.0;
            evaluate_candidate(active_reqs, kv, p_cold, cold_l, nbytes, sms, tps);

            // At C <= 2 when linear cold demand draws * p_cold <= 1.5 experts/layer (unsaturated
            // NVMe), keep full K=max_allowed_k because the 3.2 GiB DSpark drafter is 100% RAM-pinned.
            const double linear_cold_l = expert_draws(active_reqs, active_reqs * kv) * p_cold;
            double score = tps;
            if (active_reqs <= 2u && kv == max_allowed_k && linear_cold_l <= 1.5 &&
                !past_split_limit(active_reqs * (kv + 1u), cfg_.split_row_limit)) {
                score *= 1.08;
            }
            // Penalize NVMe-saturated wide speculation where linear cold demand draws * p_cold
            // exceeds sustainable per-layer NVMe overlap budget (> 2.5 cold experts/layer at C>=4).
            if (active_reqs >= 4u && kv > 0u) {
                if (linear_cold_l > 2.5) {
                    // Smooth saturation penalty reflecting tail-latency & max(rank0, rank1) skew
                    const double excess = linear_cold_l - 2.5;
                    score /= (1.0 + 0.06 * excess);
                }
            }

            if (active_reqs == last_active_reqs_ && kv == last_chosen_k_) {
                have_prev  = true;
                prev_score = score;
                prev_cold  = cold_l;
                prev_bytes = nbytes;
                prev_ms    = sms;
                prev_tps   = tps;
            }

            if (score > best_score || (score == best_score && kv < best_k)) {
                best_k     = kv;
                best_score = score;
                best_cold  = cold_l;
                best_bytes = nbytes;
                best_ms    = sms;
                best_tps   = tps;
            }
        }

        // Hysteresis: stepping K DOWN is immediate (protects against sudden NVMe cliffs);
        // stepping K UP at the same concurrency requires both cooldown elapsed AND margin lead.
        bool held_hyst = false;
        if (have_prev && best_k > last_chosen_k_) {
            const bool cooldown_blocked = (steps_since_drop_ < cfg_.step_up_cooldown_steps);
            const bool margin_blocked   = (best_score < prev_score * (1.0 + cfg_.hysteresis_margin));
            if (cooldown_blocked || margin_blocked) {
                best_k     = last_chosen_k_;
                best_cold  = prev_cold;
                best_bytes = prev_bytes;
                best_ms    = prev_ms;
                best_tps   = prev_tps;
                held_hyst  = true;
            }
        }

        if (active_reqs == last_active_reqs_ && best_k < last_chosen_k_) {
            steps_since_drop_ = 0u;
        }
        last_active_reqs_ = active_reqs;
        last_chosen_k_    = best_k;

        // Only drafts update the acceptance, so without a probe K=0 would hold forever after a stretch of
        // rejected drafts. The probe leaves the hysteresis state at K=0.
        k0_probe_ = best_k == 0u && max_allowed_k > 0u && cfg_.k0_probe_steps > 0u &&
                    steps_since_draft_ + 1u >= cfg_.k0_probe_steps;
        if (k0_probe_) {
            best_k    = 1u;
            held_hyst = false;
            evaluate_candidate(active_reqs, best_k, p_cold, best_cold, best_bytes, best_ms, best_tps);
        }

        out.chosen_k                 = best_k;
        out.verify_rows_m            = active_reqs * (best_k + 1u);
        out.ewma_p_cold              = p_cold_ewma_;
        out.expected_cold_per_layer  = best_cold;
        out.expected_nvme_bytes_step = best_bytes;
        out.predicted_step_ms        = best_ms;
        out.predicted_tok_per_s      = best_tps;
        out.clamped_by_layer_cap     = clamped_cap;
        out.held_by_hysteresis       = held_hyst;
        out.k0_probe                 = k0_probe_;
        out.needs_scratch_subpass    = needs_subpass;
        out.max_reqs_per_pass        = max_m;
        return out;
    }

    double   p_cold_ewma() const noexcept { return p_cold_ewma_; }
    double   accept_prob_ewma() const noexcept { return accept_prob_ewma_; }
    uint32_t last_chosen_k() const noexcept { return last_chosen_k_; }
    uint64_t total_steps() const noexcept { return total_steps_; }
    uint64_t total_lookups() const noexcept { return total_lookups_; }
    uint64_t total_misses() const noexcept { return total_misses_; }

    // Stage B W3: Deterministic TP=2 NVMe-aware verify cost curve `ver_ms_at(M, ewma_cold_miss)`
    // and Multi-User Knapsack K-Allocator integration (Credit: Carsen Klock / metaspartan RAD).
    KnapsackPhysics knapsack_physics() const noexcept {
        KnapsackPhysics phys{};
        phys.avg_resident_cap   = cfg_.avg_resident_cap;
        phys.min_layer_cap      = cfg_.min_layer_cap;
        phys.expert_slot_bytes  = cfg_.expert_slot_bytes;
        phys.nvme_bw_gbs        = cfg_.nvme_bw_gbs;
        phys.dram_bw_gbs        = cfg_.dram_bw_gbs;
        phys.nvme_base_lat_ms   = cfg_.nvme_base_lat_ms;
        phys.overlap_efficiency = cfg_.overlap_efficiency;
        phys.role_major_pipe    = cfg_.role_major_pipe;
        phys.split_row_limit    = cfg_.split_row_limit;
        return phys;
    }

    double ver_ms_at(uint32_t verify_rows_m, uint32_t active_reqs, double p_cold_override = -1.0) const noexcept {
        const double pc = (p_cold_override >= 0.0 && std::isfinite(p_cold_override))
            ? std::clamp(p_cold_override, 0.0, 1.0)
            : p_cold_ewma_;
        return KnapsackKAllocator::ver_ms_at(verify_rows_m, active_reqs, pc, knapsack_physics());
    }

    KnapsackAllocation choose_knapsack_k(
        const KnapsackStreamInput* streams,
        size_t n_streams,
        uint32_t max_verify_rows = 64u
    ) const noexcept {
        KnapsackConfig kcfg{};
        kcfg.enabled                 = knapsack_enabled_;
        kcfg.max_verify_rows         = std::max<uint32_t>(1u, max_verify_rows);
        kcfg.enforce_single_pass_cap = cfg_.enforce_single_pass_cap;
        kcfg.physics                 = knapsack_physics();
        KnapsackKAllocator alloc(kcfg);
        return alloc.allocate(streams, n_streams, p_cold_ewma_);
    }

    // The K=0 probe for a knapsack plan. The knapsack prices each request by its own acceptance, which only drafts
    // refresh, so a plan without drafts would repeat for good. When the last draft is `k0_probe_steps` steps old, one
    // request drafts one token. As long as its probes are accepted the same request goes on, so that it soon leaves
    // K=0; otherwise the next id takes over. Raises that entry of `slot_k` to 1 and returns its index, or returns -1.
    // `streams[i].max_k` must respect the context and the token limit of the request. Uses only committed state, so
    // every rank decides alike and the sampled distribution does not change.
    int reserve_probe_row(const KnapsackStreamInput* streams, int* slot_k, size_t n, int verify_limit) noexcept {
        if (cfg_.k0_probe_steps == 0u || steps_since_draft_ + 1u < cfg_.k0_probe_steps) return -1;
        if (n == 0u || verify_limit < 0 || n >= static_cast<size_t>(verify_limit)) return -1;
        int best = -1;
        for (size_t i = 0u; i < n; ++i) {
            if (slot_k[i] > 0) return -1; // The plan drafts already
            // Cyclic order of the ids from `probe_from_id_` on (unsigned difference).
            if (streams[i].max_k > 0u &&
                (best < 0 || streams[i].request_id - probe_from_id_ < streams[best].request_id - probe_from_id_)) {
                best = static_cast<int>(i);
            }
        }
        if (best < 0) return -1;
        slot_k[best]   = 1;
        probe_from_id_ = streams[best].request_id;
        k0_probe_      = true; // observe_step() starts the wait again even if the drafter proposes nothing
        return best;
    }

    void set_knapsack_enabled(bool on) noexcept { knapsack_enabled_ = on; }
    bool knapsack_enabled() const noexcept { return knapsack_enabled_; }

    void set_dead_rows_cfg(const DeadRowsTauConfig& c) noexcept { dead_rows_cfg_ = c; }
    const DeadRowsTauConfig& dead_rows_cfg() const noexcept { return dead_rows_cfg_; }

    void set_copy_first_cfg(const ds41::copy_first::CopyFirstConfig& c) noexcept { copy_first_cfg_ = c; }
    const ds41::copy_first::CopyFirstConfig& copy_first_cfg() const noexcept { return copy_first_cfg_; }

    // Canonical lockstep state digest across both ranks (identical inputs -> bit-identical digest!).
    uint64_t digest_u64() const noexcept {
        uint64_t h = detail::kFnvOffset;
        auto mix_f64 = [&h](double v) noexcept {
            const double canon = (v == 0.0) ? 0.0 : v;
            uint64_t bits = 0ULL;
            std::memcpy(&bits, &canon, sizeof(bits));
            h = detail::fnv_mix_u64(h, bits);
        };
        h = detail::fnv_mix_u32(h, cfg_.base_max_k);
        h = detail::fnv_mix_u32(h, cfg_.avg_resident_cap);
        h = detail::fnv_mix_u32(h, cfg_.min_layer_cap);
        h = detail::fnv_mix_u32(h, cfg_.split_row_limit);
        h = detail::fnv_mix_u32(h, last_active_reqs_);
        h = detail::fnv_mix_u32(h, last_chosen_k_);
        h = detail::fnv_mix_u32(h, steps_since_drop_);
        h = detail::fnv_mix_u32(h, steps_since_draft_);
        h = detail::fnv_mix_u32(h, cfg_.k0_probe_steps);
        h = detail::fnv_mix_u32(h, (k0_probe_ ? 1u : 0u) | (has_observed_misses_ ? 2u : 0u) |
                                       (knapsack_enabled_ ? 4u : 0u));
        h = detail::fnv_mix_u64(h, probe_from_id_);
        h = detail::fnv_mix_u64(h, total_steps_);
        h = detail::fnv_mix_u64(h, total_lookups_);
        h = detail::fnv_mix_u64(h, total_misses_);
        mix_f64(p_cold_ewma_);
        mix_f64(accept_prob_ewma_);
        mix_f64(accept_acc_ewma_);
        mix_f64(accept_rej_ewma_);
        return h;
    }

private:
    DynamicKConfig cfg_{};
    double         p_cold_ewma_         = 0.02;
    double         accept_prob_ewma_    = 0.80;
    double         accept_acc_ewma_     = 0.80;
    double         accept_rej_ewma_     = 0.20;
    bool           has_observed_misses_ = false;
    uint32_t       last_active_reqs_    = 0u;
    uint32_t       last_chosen_k_       = 5u;
    uint32_t       steps_since_drop_    = 0u;
    uint32_t       steps_since_draft_   = 0u;
    bool           k0_probe_            = false;
    uint64_t       probe_from_id_       = 0ULL; // First candidate of the next probe among concurrent requests
    uint64_t       total_steps_         = 0ULL;
    uint64_t       total_lookups_       = 0ULL;
    uint64_t       total_misses_        = 0ULL;
    bool           knapsack_enabled_    = true;
    DeadRowsTauConfig dead_rows_cfg_{};
    ds41::copy_first::CopyFirstConfig copy_first_cfg_{};
};

} // namespace ds41::tp2
