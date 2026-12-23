#pragma once
// ============================================================================
// include/ds41_request_spec_state.hpp — Pass 19A Per-Request Speculation State
//   Strictly isolated per-request adaptive state for `BINV = 1` (`T = 1.0` 8/8
//   and solo-vs-concurrent byte-identical determinism!).
//
// Design Invariants:
//   1. Every mutable speculation calibrator that affects drafted proposals or
//      acceptance trajectories (`proposal_scale_ctrl`, `proposal_step_id`,
//      `prop_cal_updated`, `beta_sam_cal`, and private `local_tage_ras` in
//      `BINV = 1`) lives exclusively inside `RequestSpecState` owned by each
//      active request slot (`ActiveReq`).
//   2. Cleanly initialized on request admission/reset with zero carryover from
//      prior or co-batched requests.
//   3. Frozen once at draft start (`freeze_for_draft`), immutable throughout
//      draft + target forward + verify, and updated at most once post-verify
//      (`finish_step_proposal_cal` / `observe_sam_mix_outcome`).
//   4. Keyed deterministically with per-request Philox RNG
//      `(request_seed, logical_step, branch_path, domain_salt)`.
//   5. In `BINV = 1`, uses `StaticSpecCostTable` with zero dependence on
//      co-batched `num_free_fork_slots` or wall-clock EMA `ms`.
// ============================================================================

#include "ds41_block_verify.hpp"
#include "ds41_c1_tree_cost_v2.hpp"
#include "ds41_moe_tetris.hpp"
#include "ds41_ot_fork_exact.hpp"
#include "ds41_oco_sam_hfd.hpp"
#include "ds41_spec_fork_exact.hpp"
#include "ds41_stochastic_sam.hpp"
#include "ds41_tage_ras.hpp"
#include "ds41_top16_bayes_weights.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace ds41 {

// Static deterministic cost table for BINV=1 (zero wall-clock EMA ms dependence!)
// Pass 26C + Pass 27A: Recalibrated to live 4-Spark GB10 measured Gumbel latency curve
//   (`T(M_prim, F) = base_step_ms + per_row_ms * M_prim + fork_row_ms * F`):
//   live M=4 -> 36.0 ms, M=6 -> 39.8 ms, M=8 -> 43.0 ms (floor ~29.0 ms, row ~1.75 ms),
//   plus Wave 9A Golden Teacher Shared-KV sibling fork (U_sib(8) = 16.19 -> 1.11 ms -> ~1.20 ms),
//   env-overridable via DS41_C1_TREE_FLOOR_MS / DS41_C1_TREE_ROW_MS / DS41_C1_TREE_FORK_MS.
struct StaticSpecCostTable {
    static constexpr double kDefaultFloorMs = 29.0;
    static constexpr double kDefaultRowMs   = 1.75;
    static constexpr double kDefaultForkMs  = 1.20;

    double base_step_ms   = kDefaultFloorMs;
    double per_row_ms     = kDefaultRowMs;
    double fork_row_ms    = kDefaultForkMs;
    double draft_base_ms  = 2.10;
    double draft_per_k_ms = 0.25;

    static constexpr int32_t kPositions[5] = {8192, 16384, 32768, 65536, 131072};
    int64_t long_floor_us[4] = {44000, 58000, 80000, 122000};

    static StaticSpecCostTable from_env(const tp3_cost::Scale& scale = {}) noexcept {
        StaticSpecCostTable tbl{};
        if (scale.on()) {
            const double four_rank_floor = tbl.base_step_ms;
            tbl.per_row_ms   *= scale.more_rows;
            tbl.base_step_ms  = (kDefaultFloorMs + kDefaultRowMs) * scale.first_row - tbl.per_row_ms;
            tbl.fork_row_ms  *= scale.expert;
            for (int64_t& us : tbl.long_floor_us) {
                us = std::llround((tbl.base_step_ms + (us / 1000.0 - four_rank_floor) * scale.context) * 1000.0);
            }
        }
        auto parse_env = [](const char* name, double lo, double hi, double& dst) noexcept {
            if (const char* v = std::getenv(name); v && v[0] != '\0') {
                char* end = nullptr;
                const double parsed = std::strtod(v, &end);
                if (end != v && std::isfinite(parsed) && parsed >= lo && parsed <= hi) {
                    dst = parsed;
                }
            }
        };
        parse_env("DS41_C1_TREE_FLOOR_MS", 1.0, 200.0, tbl.base_step_ms);
        parse_env("DS41_C1_TREE_ROW_MS",   0.1,  20.0, tbl.per_row_ms);
        parse_env("DS41_C1_TREE_FORK_MS",  0.05, 20.0, tbl.fork_row_ms);
        constexpr const char* names[] = {
            "DS41_C1_TREE_KV_FLOOR_16K_MS", "DS41_C1_TREE_KV_FLOOR_32K_MS",
            "DS41_C1_TREE_KV_FLOOR_64K_MS", "DS41_C1_TREE_KV_FLOOR_128K_MS"
        };
        int64_t prev = std::llround(tbl.base_step_ms * 1000.0);
        for (int i = 0; i < 4; ++i) {
            double ms = tbl.long_floor_us[i] / 1000.0;
            parse_env(names[i], 1.0, 1000.0, ms);
            // Preserve a nondecreasing curve even with partial overrides.
            const int64_t us = std::llround(ms * 1000.0);
            tbl.long_floor_us[i] = prev = (us < prev) ? prev : us;
        }
        return tbl;
    }

    int64_t floor_us(int32_t kv_pos) const noexcept {
        int64_t left = std::llround(base_step_ms * 1000.0);
        if (kv_pos <= kPositions[0]) return left;
        for (int i = 0; i < 4; ++i) {
            const int64_t right = long_floor_us[i];
            if (kv_pos <= kPositions[i + 1]) {
                const int64_t width = kPositions[i + 1] - kPositions[i];
                const int64_t offset = kv_pos - kPositions[i];
                return ((width - offset) * left + offset * right + width / 2) / width;
            }
            left = right;
        }
        return left;
    }

    top16_bayes::RenewalCostUs renewal_cost_us(int32_t kv_pos, double cont_row_ms) const noexcept {
        return {floor_us(kv_pos), std::llround(per_row_ms * 1000.0),
                std::llround(fork_row_ms * 1000.0), std::llround(cont_row_ms * 1000.0)};
    }

    uint64_t tree_cost_digest(bool ratio_plan, double cont_row_ms) const noexcept {
        // Hash effective integer prices in a fixed order for rank agreement.
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t value) { h = (h ^ value) * 1099511628211ULL; };
        mix(29u);
        mix(ratio_plan);
        for (int32_t pos : kPositions) {
            mix(pos);
            mix(floor_us(pos));
        }
        const auto cost = renewal_cost_us(0, cont_row_ms);
        mix(cost.primary_us);
        mix(cost.fork_us);
        mix(cost.continuation_us);
        return h;
    }

    double step_ms(int32_t primary_rows, int32_t fork_rows = 0, int32_t kv_pos = 0) const noexcept {
        const int32_t eff_p = (primary_rows > 0) ? primary_rows : 0;
        const int32_t eff_f = (fork_rows > 0) ? fork_rows : 0;
        return (kv_pos <= kPositions[0] ? base_step_ms : floor_us(kv_pos) / 1000.0)
             + per_row_ms  * static_cast<double>(eff_p)
             + fork_row_ms * static_cast<double>(eff_f);
    }

    void fill_ms_by_m(float out_ms[9]) const noexcept {
        for (int32_t m = 0; m <= 8; ++m) {
            out_ms[m] = static_cast<float>(step_ms(m, 0));
        }
    }

    double draft_ms(int32_t k_slot) const noexcept {
        const int32_t k_eff = (k_slot > 0) ? k_slot : 0;
        return draft_base_ms + draft_per_k_ms * static_cast<double>(k_eff);
    }
};

// Frozen draft-start snapshot of per-request speculation state.
struct RequestSpecStateSnapshot {
    uint64_t logical_step    = 0u;
    uint64_t verify_step     = 0u;
    uint64_t step_seed       = 0u;
    float    base_scale      = 1.0f;
    float    mk_scale        = 1.0f;
    uint64_t prop_scales_u64 = 0ULL;
    bool     prop_step_active = false;
    float    oco_inv_tau     = 1.0f; // Pass 25B: frozen per-request OCO proposal inv-temp
    bool     hfd_allow       = true; // Pass 25B: frozen per-request HFD think-guard allow
    bool     frozen          = false;
    uint64_t state_hash      = 0ULL;
};

struct RequestSpecState {
    uint64_t logical_step     = 0u;
    uint64_t verify_step      = 0u;
    uint64_t proposal_step_id = 0u;
    bool     prop_cal_updated = false;
    bool     step_frozen      = false;

    ds41::spec_fork::OnlineProposalScaleController proposal_scale_ctrl{};
    ds41::ot_fork::BetaSamCalibrator               beta_sam_cal{};
    std::unique_ptr<ds41::tage_ras::TageRasPredictor> local_tage_ras;
    ds41::p25b::OcoGumbelCalibrator                oco_cal{};         // Pass 25B: Per-request Gumbel-Cal OCO
    ds41::p25b::HfdThinkGuard                      hfd_guard{};       // Pass 25B: Per-request HFD <think> guard
    ds41::moe_tetris::RequestExpertAffinity        expert_affinity{}; // Pass 27A: Per-request 384-bit MoE-TETRIS affinity
    ds41::c1::TreeRenewalState                     tree_v2_state{};   // Opt-in DS41_C1_TREE_COST_V2 per-request renewal state

    RequestSpecStateSnapshot frozen_snap{};
    StaticSpecCostTable      static_cost{};

    // Initialize / reset cleanly on request admission or slot reset.
    void reset(
        const ds41::bverify::ProposalCalibratorConfig& prop_cfg = ds41::bverify::ProposalCalibratorConfig{},
        bool enable_local_tage_ras = false,
        const ds41::tage_ras::TageRasConfig& tage_cfg = ds41::tage_ras::TageRasConfig{},
        const ds41::p25b::OcoGumbelConfig& oco_cfg = ds41::p25b::OcoGumbelConfig{},
        const ds41::p25b::HfdThinkGuardConfig& hfd_guard_cfg = ds41::p25b::HfdThinkGuardConfig{},
        const StaticSpecCostTable& cost = StaticSpecCostTable{},
        const ds41::c1::TreeCostV2Config& tree_v2_cfg = ds41::c1::TreeCostV2Config{}
    ) {
        static_cost = cost;
        logical_step     = 0u;
        verify_step      = 0u;
        proposal_step_id = 0u;
        prop_cal_updated = false;
        step_frozen      = false;
        proposal_scale_ctrl = ds41::spec_fork::OnlineProposalScaleController(prop_cfg);
        beta_sam_cal.reset();
        oco_cal.reset(oco_cfg);
        hfd_guard.reset(hfd_guard_cfg);
        expert_affinity.reset();
        tree_v2_state.reset(tree_v2_cfg);
        if (enable_local_tage_ras && tage_cfg.enabled) {
            if (!local_tage_ras) {
                local_tage_ras = std::make_unique<ds41::tage_ras::TageRasPredictor>(tage_cfg);
            } else {
                local_tage_ras->set_config(tage_cfg);
                local_tage_ras->reset_all();
            }
        } else {
            local_tage_ras.reset();
        }
        frozen_snap = RequestSpecStateSnapshot{};
    }

    // Deterministic per-request Philox step seed keyed strictly by
    // (request_seed, logical_step_idx, branch_path, domain_salt).
    // Note: when branch_path == 0 && domain_salt == kDomainVerifyUniform, this
    // matches `ds41::bverify::derive_step_seed(request_seed, logical_step_idx)` bit-for-bit!
    static uint64_t derive_request_step_seed(
        uint64_t request_seed,
        uint64_t logical_step_idx,
        uint32_t branch_path = 0u,
        uint32_t domain_salt = ds41::bverify::kDomainVerifyUniform
    ) noexcept {
        if (branch_path == 0u && domain_salt == ds41::bverify::kDomainVerifyUniform) {
            return ds41::bverify::derive_step_seed(request_seed, logical_step_idx);
        }
        uint64_t z = request_seed
            ^ (logical_step_idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL)
            ^ (static_cast<uint64_t>(branch_path) * 0x94D049BB133111EBULL)
            ^ (static_cast<uint64_t>(domain_salt) << 32);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    // Freeze mutable speculation state at draft start (immutable until post-verify update!).
    // Returns frozen snapshot including per-request Philox step seed and proposal scales.
    RequestSpecStateSnapshot freeze_for_draft(
        uint64_t request_seed,
        bool use_exact_verify,
        bool proposal_cal_enabled
    ) noexcept {
        ++logical_step;
        prop_cal_updated = false;
        step_frozen      = true;

        RequestSpecStateSnapshot snap{};
        snap.logical_step = logical_step;
        if (use_exact_verify) {
            ++verify_step;
            snap.verify_step = verify_step;
            snap.step_seed   = derive_request_step_seed(request_seed, verify_step);
        } else {
            snap.verify_step = verify_step;
            snap.step_seed   = request_seed;
        }

        if (proposal_cal_enabled) {
            const uint64_t sid = ++proposal_step_id;
            const auto& sc = proposal_scale_ctrl.begin_step(sid);
            snap.base_scale       = sc.base_scale;
            snap.mk_scale         = sc.mk_scale;
            snap.prop_scales_u64  = proposal_scale_ctrl.broadcast_u64();
            snap.prop_step_active = true;
        } else {
            snap.base_scale       = 1.0f;
            snap.mk_scale         = 1.0f;
            snap.prop_scales_u64  = ds41::spec_fork::pack_scales_u64({1.0f, 1.0f});
            snap.prop_step_active = false;
        }
        oco_cal.freeze_for_step();
        snap.oco_inv_tau = oco_cal.proposal_inv_temp(0);
        snap.hfd_allow   = hfd_guard.freeze_for_step(use_exact_verify);
        snap.frozen      = true;
        snap.state_hash  = state_hash_u64();
        frozen_snap      = snap;
        return snap;
    }

    // Compute strictly causal optimal SAM mixture weight alpha* using this request's
    // private BetaSamCalibrator AND the actual DSpark probability r_dspark_s!
    double compute_sam_mix_alpha(
        int32_t match_order,
        double r_dspark_s,
        bool cross_session,
        double max_alpha = 1.0,
        double w_prior = 1.0
    ) const noexcept {
        const double p_hat = beta_sam_cal.estimate_p_sam(match_order, cross_session);
        return ds41::stoch_sam::compute_causal_optimal_sam_alpha(p_hat, r_dspark_s, w_prior, max_alpha);
    }

    // Strictly post-verify single update for proposal scale calibrator (idempotent per step;
    // closes active step even on fallback / non-updated steps!).
    bool finish_step_proposal_cal(
        const ds41::bverify::BlockAcceptanceTelemetry* tel_opt = nullptr,
        const ds41::spec_fork::SelectiveForkVerifyResult* fork_opt = nullptr,
        int32_t fork_k_slot = 0
    ) noexcept {
        bool updated = false;
        if (frozen_snap.prop_step_active && !prop_cal_updated) {
            if (fork_opt != nullptr && fork_k_slot > 0) {
                updated = proposal_scale_ctrl.end_step_from_fork_result(
                    proposal_step_id, *fork_opt, fork_k_slot);
                prop_cal_updated = true;
            } else if (tel_opt != nullptr) {
                updated = proposal_scale_ctrl.end_step_and_update(proposal_step_id, *tel_opt);
                prop_cal_updated = true;
            } else if (proposal_scale_ctrl.is_step_active()) {
                (void)proposal_scale_ctrl.end_follower_step(proposal_step_id);
                prop_cal_updated = true;
            }
        }
        oco_cal.end_step();
        step_frozen = false;
        frozen_snap.frozen = false;
        return updated;
    }

    // Strictly post-verify single update for this request's private BetaSamCalibrator.
    bool observe_sam_mix_outcome(
        int32_t match_order,
        bool cross_session,
        double verified_p_s
    ) noexcept {
        return beta_sam_cal.observe_verified_sam_prob(match_order, cross_session, verified_p_s);
    }

    // Deterministic FNV-1a 64-bit hash of ALL mutable per-request speculation state.
    // Used in BINV=1 tests to assert solo == concurrent state bit-exactness every step!
    uint64_t state_hash_u64() const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix_bytes = [&h](const void* ptr, size_t n) noexcept {
            const auto* p = static_cast<const uint8_t*>(ptr);
            for (size_t i = 0; i < n; ++i) {
                h ^= static_cast<uint64_t>(p[i]);
                h *= 1099511628211ULL;
            }
        };
        mix_bytes(&logical_step, sizeof(logical_step));
        mix_bytes(&verify_step, sizeof(verify_step));
        mix_bytes(&proposal_step_id, sizeof(proposal_step_id));
        const float bs = proposal_scale_ctrl.calibrator().base_scale();
        const float ms = proposal_scale_ctrl.calibrator().mk_scale();
        const uint64_t steps_obs = proposal_scale_ctrl.calibrator().steps_observed();
        const uint64_t upds = proposal_scale_ctrl.calibrator().updates_applied();
        mix_bytes(&bs, sizeof(bs));
        mix_bytes(&ms, sizeof(ms));
        mix_bytes(&steps_obs, sizeof(steps_obs));
        mix_bytes(&upds, sizeof(upds));
        for (int32_t i = 0; i < ds41::ot_fork::BetaSamCalibrator::kNumBuckets; ++i) {
            mix_bytes(&beta_sam_cal.alpha_post[i], sizeof(double));
            mix_bytes(&beta_sam_cal.beta_post[i], sizeof(double));
            mix_bytes(&beta_sam_cal.obs_count[i], sizeof(uint64_t));
        }
        const uint32_t tr_len = local_tage_ras ? local_tage_ras->slot_length(0) : 0u;
        mix_bytes(&tr_len, sizeof(tr_len));
        const uint64_t oco_h = oco_cal.digest_u64();
        const uint64_t hfd_h = hfd_guard.digest_u64();
        const uint64_t tet_h = expert_affinity.digest_u64();
        mix_bytes(&oco_h, sizeof(oco_h));
        mix_bytes(&hfd_h, sizeof(hfd_h));
        mix_bytes(&tet_h, sizeof(tet_h));
        if (tree_v2_state.active) {
            const uint64_t tv2_h = tree_v2_state.digest_u64();
            mix_bytes(&tv2_h, sizeof(tv2_h));
        }
        return h;
    }
};

} // namespace ds41
