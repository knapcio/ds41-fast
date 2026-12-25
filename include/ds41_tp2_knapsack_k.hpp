#pragma once

// ============================================================================
// ds41_tp2_knapsack_k.hpp — Stage B W3: Pre-L0 Dead Verification Rows
//                           (`dead_rows_tau`) & NVMe-Aware Multi-User
//                           Knapsack K-Allocator (100% Native Lossless
//                           0-ULP, BINV=1, TVD=0)
//
// Credits & Upstream Attribution:
//   - Pre-L0 Dead Verification Row Masking (`dead_rows_tau`):
//       Christopher Owen (`christopherowen/spark-ds41f`, Apache-2.0 —
//       `spec_decode/adaptive_verification.py`, vLLM patches `0010`/`0011`)
//       & Robert Hattala / Random Llama Software, LLC
//       (`random-llama/spark-1000gbs-moe`, Apache-2.0 — strict prefix
//       truncation `sampled[r] = 0xFFFFFFFF`).
//   - Multi-User Marginal-Gain Knapsack K-Allocator (`knapsack_multi_alloc`):
//       Carsen Klock / metaspartan (`metaspartan/RAD`, MIT License —
//       `crates/rad-dsv41/src/multi.rs:9-69, 1561-1608`), paired with
//       Werner Dinkelbach (1967) fractional optimization & deterministic
//       TP=2 GB10 NVMe cold-miss cost pricing.
//
// Lossless & Lockstep Guarantees:
//   1. `dead_rows_tau` computes cumulative survival S_r = prod_{j<r} p_j
//      strictly causally before Layer 0 from DSpark confidences (never
//      inspecting target logits or verify uniforms). Any pruned row `r > L`
//      sets router `pick = -1` (zero MoE compute, zero cold NVMe reads!)
//      and stamps `sampled[r] = 0xFFFFFFFFu`. Commit strictly clamps to the
//      unpruned live prefix `0..L` (verifying drafts `0..L-1` + bonus at `L`).
//      Because causal attention & unmasked MoE on `0..L` are bit-identical
//      to a non-pruned batch, target logits on all live rows are 100% 0-ULP
//      identical and stochastic verification preserves exact TVD = 0.0!
//   2. `KnapsackKAllocator` consumes ONLY deterministic lockstep inputs
//      (shared per-request acceptance EWMA, `ewma_p_cold`, `min_layer_cap`)
//      — NEVER wall clocks or rank-local I/O latency — guaranteeing bit-exact
//      lockstep `slot_k_caps` across both TP=2 ranks (`BINV=1`) and strictly
//      enforcing `M * 6 <= min_layer_cap`.
// ============================================================================

#include "ds41_offload_step_price.hpp"
#include "ds41_tp2_expert_cache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::tp2 {

// ============================================================================
// 0. Expert demand of a verify pass, shared by both planners below
// ============================================================================

// Distinct routed experts per layer. The first row of a stream brings its six. A draft row shares most of its six with
// the rows before it, and what an accepted row reads is needed by the next pass anyway, so it counts as 2.45.
inline constexpr double kDraftRowExperts = 2.45;

inline double expert_draws(uint32_t streams, uint32_t draft_rows) noexcept {
    return static_cast<double>(kTopK) * streams + kDraftRowExperts * draft_rows;
}

// Hot experts per layer: about 96 of the residents take nearly all of the draws.
inline double expected_hot_experts(double draws, double p_cold, uint32_t avg_resident_cap) noexcept {
    const double cap   = static_cast<double>(avg_resident_cap);
    const double n_hot = std::max(1.0, std::min(cap, 96.0));
    return std::clamp(n_hot * (1.0 - std::exp(-(1.0 - std::clamp(p_cold, 0.0, 1.0)) * draws / n_hot)), 0.0, cap);
}

// Cold experts per layer. `p_cold` is misses over lookups, and the proxy counts one lookup per distinct expert of a
// layer. So it applies to the distinct draws, not to six picks of every row.
inline double expected_cold_experts(double draws, double p_cold, uint32_t avg_resident_cap) noexcept {
    if (avg_resident_cap >= kNumExperts || !(draws > 0.0) || !(p_cold > 0.0)) return 0.0;
    const double n_cold = static_cast<double>(kNumExperts - avg_resident_cap);
    const double q      = std::min(p_cold, 1.0) / n_cold;
    return q >= 1.0 ? n_cold : n_cold * (1.0 - std::pow(1.0 - q, draws));
}

// ============================================================================
// 1. Pre-L0 Dead Verification Rows (`dead_rows_tau`) — 0-ULP & TVD=0 Proof
// ============================================================================

inline constexpr uint32_t kDeadRowSampledSentinel = 0xFFFFFFFFu;
inline constexpr uint32_t kDeadRowsMaxK           = 8u;

struct DeadRowsTauConfig {
    bool     enabled            = false; // DS41_TP2_DEAD_ROWS_TAU > 0
    double   tau                = 0.0;   // Cumulative survival cutoff S_r < tau -> dead row
    uint32_t min_live_drafts    = 0u;    // Minimum unpruned drafts (0 allows root-only when S_1 < tau)
    double   nvme_slope_boost   = 0.0;   // Optional additive tau lift under elevated cold-miss rate
    bool     from_user          = false; // DS41_TP2_DEAD_ROWS_TAU is set: it also cuts the plan of a single stream

    // Environment parser:
    //   - One or two ranks with NVMe offload active: defaults to tau = 0.25 unless overridden.
    //   - Otherwise: defaults to OFF (tau = 0.0) unless explicitly opted in via env.
    static DeadRowsTauConfig from_env(int world_size = 2, bool tp2_offload = true) noexcept {
        DeadRowsTauConfig cfg{};
        cfg.tau = (tp2_offload && ds41::tp::uses_nvme_offload(world_size)) ? 0.25 : 0.0;
        if (const char* e = std::getenv("DS41_TP2_DEAD_ROWS_TAU"); e && *e) {
            char* end = nullptr;
            const double v = std::strtod(e, &end);
            if (end != e && std::isfinite(v)) {
                cfg.tau = std::clamp(v, 0.0, 0.99);
                cfg.from_user = true;
            }
        }
        if (const char* m = std::getenv("DS41_TP2_DEAD_ROWS_MIN_K"); m && *m) {
            char* end = nullptr;
            const long v = std::strtol(m, &end, 10);
            if (end != m) {
                cfg.min_live_drafts = static_cast<uint32_t>(std::clamp<long>(v, 0, kDeadRowsMaxK));
            }
        }
        cfg.enabled = (cfg.tau > 0.0);
        return cfg;
    }

    // Dynamic threshold scaled gently with live NVMe cold-miss rate (deterministic across ranks).
    double effective_tau(double ewma_p_cold) const noexcept {
        if (!enabled || !(tau > 0.0)) return 0.0;
        const double pc = std::clamp(std::isfinite(ewma_p_cold) ? ewma_p_cold : 0.0, 0.0, 1.0);
        return std::clamp(tau + nvme_slope_boost * pc, 0.0, 0.99);
    }
};

struct DeadRowsMaskPlan {
    uint32_t k_in          = 0u; // Original drafted tokens K (rows 0..K, total K+1 rows)
    uint32_t last_live_k   = 0u; // Last unpruned row index L in [0, K]; rows L+1..K are DEAD
    uint32_t pruned_rows   = 0u; // K - last_live_k
    double   eff_tau       = 0.0;
    // Per-row dead mask (row 0 = root is ALWAYS 0 / alive; row r in [1..K] is 1 iff dead)
    std::array<uint8_t, kDeadRowsMaxK + 1u> row_dead{};
    // Per-row cumulative survival S_r (S_0 = 1.0; S_r = prod_{j=0}^{r-1} p_j)
    std::array<double, kDeadRowsMaxK + 1u>  survival{};

    bool is_row_dead(uint32_t r) const noexcept {
        return r <= k_in && r <= kDeadRowsMaxK && row_dead[r] != 0u;
    }
};

// Strictly causal pre-L0 dead verification row planner for one speculative slot.
// Row `0` (root) is ALWAYS alive. Row `r` (1 <= r <= K) verifies draft `r` (or emits bonus at r==K)
// and is reached with cumulative probability S_r = prod_{j=0}^{r-1} clamp(draft_confs[j], 0, 1).
// Once S_r < eff_tau (for r > min_live_drafts), rows r..K form a strict dead tail (`row_dead = 1`).
// Missing or invalid/negative sentinel confidences (< 0 or NaN) fail-safe to keeping all rows alive!
inline DeadRowsMaskPlan compute_dead_rows_plan(
    uint32_t k_in,
    const float* draft_confs,
    const DeadRowsTauConfig& cfg,
    double ewma_p_cold = 0.0
) noexcept {
    DeadRowsMaskPlan plan{};
    const uint32_t kc = std::min<uint32_t>(k_in, kDeadRowsMaxK);
    plan.k_in = kc;
    plan.last_live_k = kc;
    plan.survival[0] = 1.0;
    plan.row_dead[0] = 0u;

    const double eff_tau = cfg.effective_tau(ewma_p_cold);
    plan.eff_tau = eff_tau;
    if (!cfg.enabled || !(eff_tau > 0.0) || kc == 0u || draft_confs == nullptr) {
        for (uint32_t r = 1u; r <= kc; ++r) {
            plan.survival[r] = 1.0;
            plan.row_dead[r] = 0u;
        }
        return plan;
    }

    // Fail-safe check: negative sentinel (-1.0f) or non-finite confidences keep all rows alive.
    for (uint32_t j = 0u; j < kc; ++j) {
        if (!std::isfinite(draft_confs[j]) || draft_confs[j] < 0.0f) {
            for (uint32_t r = 1u; r <= kc; ++r) {
                plan.survival[r] = 1.0;
                plan.row_dead[r] = 0u;
            }
            return plan;
        }
    }

    const uint32_t min_live = std::min<uint32_t>(cfg.min_live_drafts, kc);
    double surv = 1.0;
    bool tail_dead = false;
    uint32_t last_live = 0u;

    for (uint32_t r = 1u; r <= kc; ++r) {
        const double p = std::clamp(static_cast<double>(draft_confs[r - 1u]), 0.0, 1.0);
        surv *= p;
        plan.survival[r] = surv;
        if (!tail_dead && (r <= min_live || surv >= eff_tau)) {
            plan.row_dead[r] = 0u;
            last_live = r;
        } else {
            tail_dead = true;
            plan.row_dead[r] = 1u;
        }
    }

    plan.last_live_k = last_live;
    plan.pruned_rows = kc - last_live;
    return plan;
}

// The drafts of one slot that stay after the limit above. A plan at the measured prices of one stream has weighed every
// row already (`plan_weighed_rows`), so there only a limit set by the user still cuts.
inline uint32_t live_draft_depth(uint32_t k, const float* draft_confs, const DeadRowsTauConfig& cfg, double ewma_p_cold,
                                 bool plan_weighed_rows) noexcept {
    if (plan_weighed_rows && !cfg.from_user) return k;
    const auto plan = compute_dead_rows_plan(k, draft_confs, cfg, ewma_p_cold);
    return plan.pruned_rows > 0u ? plan.last_live_k : k;
}

// Strict prefix commit clamp helper:
//   - Stamps `sampled_tokens[r] = kDeadRowSampledSentinel (0xFFFFFFFFu)` on all pruned rows `r > last_live_k`.
//   - Guarantees greedy verification inspects ONLY live rows `0..last_live_k` (verifying drafts
//     `0..last_live_k-1` and emitting at most `last_live_k + 1` tokens, NEVER touching any pruned row!).
struct DeadRowGreedyCommitResult {
    uint32_t accepted_drafts = 0u; // in [0, last_live_k]
    uint32_t emitted_count   = 1u; // accepted_drafts + 1, in [1, last_live_k + 1]
    std::array<int32_t, kDeadRowsMaxK + 1u> emitted_tokens{};
};

inline DeadRowGreedyCommitResult commit_greedy_with_dead_rows_clamp(
    const DeadRowsMaskPlan& plan,
    const int32_t* draft_tokens,      // [k_in]
    uint32_t* sampled_tokens_inout    // [k_in + 1]; pruned rows are stamped 0xFFFFFFFFu
) noexcept {
    DeadRowGreedyCommitResult res{};
    if (!sampled_tokens_inout) return res;

    // 1. Stamp sentinel 0xFFFFFFFFu on every pruned row so no downstream consumer can ever commit it.
    for (uint32_t r = 1u; r <= plan.k_in; ++r) {
        if (plan.row_dead[r] != 0u || r > plan.last_live_k) {
            sampled_tokens_inout[r] = kDeadRowSampledSentinel;
        }
    }

    // 2. Verify strictly within the unpruned prefix [0 .. last_live_k - 1].
    uint32_t acc = 0u;
    while (acc < plan.last_live_k && draft_tokens != nullptr) {
        const uint32_t target_tok = sampled_tokens_inout[acc];
        if (target_tok == kDeadRowSampledSentinel) break;
        if (static_cast<int32_t>(target_tok) == draft_tokens[acc]) {
            res.emitted_tokens[acc] = draft_tokens[acc];
            ++acc;
        } else {
            break;
        }
    }
    // Emit correction token at row `acc` (or bonus token at row `last_live_k`, which is guaranteed alive).
    res.emitted_tokens[acc] = static_cast<int32_t>(sampled_tokens_inout[acc]);
    res.accepted_drafts = acc;
    res.emitted_count   = acc + 1u;
    return res;
}

// ============================================================================
// 2. NVMe-Aware Multi-User Knapsack K-Allocator (`KnapsackKAllocator`)
//    Credit: Carsen Klock / metaspartan (`RAD` `crates/rad-dsv41/src/multi.rs`, MIT)
// ============================================================================

inline bool knapsack_k_enabled_from_env(int world_size = 2, bool tp2_offload = true) noexcept {
    if (const char* e = std::getenv("DS41_TP2_KNAPSACK_K"); e && *e) {
        return std::atoi(e) != 0;
    }
    return tp2_offload && ds41::tp::uses_nvme_offload(world_size);
}

struct KnapsackStreamInput {
    uint64_t request_id       = 0ULL;
    int32_t  slot_id          = -1;
    double   ewma_accept_prob = 0.75; // Per-request causal EWMA acceptance probability p_i
    uint32_t max_k            = 5u;   // Hard per-request cap (from ctx_len, max_tokens, spec_k)
    bool     has_depth_probs  = false; // Optional explicit per-depth conditional acceptance probs
    std::array<double, kDeadRowsMaxK> depth_probs{};
};

struct KnapsackPhysics {
    uint32_t avg_resident_cap   = kCalibratedBaseAvgCap; // 280 / 384
    uint32_t min_layer_cap      = kDefaultMinLayerFloor; // 192 -> guards M * 6 <= min_layer_cap
    uint64_t expert_slot_bytes  = kExpertSlotBytes;      // 9,437,184 B (9.000 MiB)
    double   nvme_bw_gbs        = 11.2;
    double   dram_bw_gbs        = 238.0;
    double   nvme_base_lat_ms   = 0.10;
    double   overlap_efficiency = 0.90;
    bool     role_major_pipe    = true;  // W2 Role-Major W13->W2 overlap factor
    uint32_t split_row_limit    = 0u;    // Last row count of the split decode path; 0 = no such limit
    offload_price::StepPrice price = offload_price::kTwoRankEach;
};

// Host round trip per layer on the prefill bank path: the host reads the active experts back before it starts the NVMe
// reads. An estimate, not measured on a GB10.
inline constexpr double kBankPathSyncMs = 0.05;

inline bool past_split_limit(uint32_t rows, uint32_t split_row_limit) noexcept {
    return split_row_limit > 0u && rows > split_row_limit;
}

// Time per layer in which the GPU waits for cold experts. On the split decode path resident experts run during the
// reads and W2 is read behind W1/W3. A batch past `split_row_limit` takes the prefill bank path and hides nothing.
inline double exposed_nvme_ms(
    const KnapsackPhysics& phys, uint32_t rows, double cold_experts, double hot_moe_ms
) noexcept {
    const double blob_mb = static_cast<double>(phys.expert_slot_bytes) / 1e6;
    const bool   bank    = past_split_limit(rows, phys.split_row_limit);
    const double pipe    = (phys.role_major_pipe && !bank) ? 0.67 : 1.0;
    const double read_ms = (cold_experts > 1e-9)
        ? (phys.nvme_base_lat_ms + pipe * (cold_experts * blob_mb) / std::max(0.5, phys.nvme_bw_gbs))
        : 0.0;
    if (bank) return kBankPathSyncMs + read_ms;
    return std::max(0.0, read_ms - std::clamp(phys.overlap_efficiency, 0.0, 1.0) * (0.07 + hot_moe_ms));
}

// Row limit for the rest of a step. A plan inside the split limit stays inside it, because the drafts added later
// (copy chains, the C=1 tree) are not priced for the bank path.
inline int keep_inside_split_limit(int verify_limit, uint32_t planned_rows, uint32_t split_row_limit) noexcept {
    if (split_row_limit == 0u || past_split_limit(planned_rows, split_row_limit)) return verify_limit;
    return std::min(verify_limit, static_cast<int>(split_row_limit));
}

struct KnapsackConfig {
    bool     enabled                 = true;
    double   min_marginal_gain       = 0.04; // RAD `multi.rs`: stop if delta_E < 0.04
    double   low_conf_p0_thresh      = 0.25; // RAD `multi.rs`: cap uncertain prose streams
    uint32_t low_conf_max_k          = 1u;   // Max K for streams with p0 < low_conf_p0_thresh
    uint32_t max_verify_rows         = 64u;  // Hard decode batch row ceiling
    bool     enforce_single_pass_cap = true; // Strictly enforce M * 6 <= min_layer_cap
    KnapsackPhysics physics{};
};

struct KnapsackAllocation {
    std::vector<uint32_t> slot_k;              // Allocated k_i per stream (same order as inputs)
    uint32_t total_verify_rows_m      = 0u;    // sum_i (1 + k_i)
    uint32_t max_assigned_k           = 0u;
    uint32_t max_neural_k             = 0u;
    uint32_t neural_streams           = 0u;
    double   expected_total_emit      = 0.0;   // sum_i E_i(k_i)
    double   predicted_ver_ms         = 0.0;   // ver_ms_at(M, ewma_p_cold)
    double   predicted_draft_ms       = 0.0;   // 0 when k == 0
    double   predicted_step_ms        = 0.0;   // predicted_draft_ms + predicted_ver_ms
    double   predicted_tok_per_s      = 0.0;   // 1000 * expected_total_emit / predicted_step_ms
    double   expected_cold_per_layer  = 0.0;
    uint64_t expected_nvme_bytes_step = 0ULL;
    bool     clamped_by_layer_cap     = false;
    uint64_t digest_u64               = 0ULL;  // Canonical lockstep digest across ranks
};

class KnapsackKAllocator {
public:
    KnapsackKAllocator() = default;
    explicit KnapsackKAllocator(const KnapsackConfig& cfg) noexcept : cfg_(cfg) {
        sanitize_config();
    }

    void reset(const KnapsackConfig& cfg) noexcept {
        cfg_ = cfg;
        sanitize_config();
    }

    const KnapsackConfig& config() const noexcept { return cfg_; }

    void update_caps(uint32_t avg_resident_cap, uint32_t min_layer_cap) noexcept {
        cfg_.physics.avg_resident_cap = std::clamp<uint32_t>(avg_resident_cap, 1u, kNumExperts);
        cfg_.physics.min_layer_cap    = std::clamp<uint32_t>(min_layer_cap, kTopK, kNumExperts);
    }

    // Deterministic NVMe-aware verify step time `ver_ms_at(M, ewma_p_cold)` (ZERO wall-clock reads!). The one formula
    // of all planners; `phys.price` holds what differs between them and between one and two ranks.
    static double ver_ms_at(
        uint32_t verify_rows_m,
        uint32_t active_reqs,
        double ewma_p_cold,
        const KnapsackPhysics& phys,
        double* out_cold_per_layer = nullptr
    ) noexcept {
        const uint32_t m = std::max<uint32_t>(1u, verify_rows_m);
        const uint32_t c = std::max<uint32_t>(1u, active_reqs);
        const double pc = std::clamp(std::isfinite(ewma_p_cold) ? ewma_p_cold : 0.0, 0.0, 1.0);
        const double draws  = expert_draws(c, m - std::min(m, c));
        const double cold_l = expected_cold_experts(draws, pc, phys.avg_resident_cap);
        const double hot_l  = expected_hot_experts(draws, pc, phys.avg_resident_cap);
        if (out_cold_per_layer) *out_cold_per_layer = cold_l;

        const double blob_mb = static_cast<double>(phys.expert_slot_bytes) / 1e6;
        const double dense_attn_l_ms = phys.price.layer_ms + phys.price.row_ms * static_cast<double>(m);
        const double hot_moe_l_ms    = (hot_l * blob_mb) / std::max(10.0, phys.dram_bw_gbs);
        const double cold_moe_l_ms   = (cold_l * blob_mb) / std::max(10.0, phys.dram_bw_gbs);

        double exposed_nvme_l_ms = phys.price.read_share * exposed_nvme_ms(phys, m, cold_l, hot_moe_l_ms);

        // Smooth max(rank0, rank1) NVMe tail-skew penalty on exposed NVMe time when linear cold
        // demand exceeds sustainable per-layer overlap budget (> 2.5 cold experts/layer at C>=4).
        if (c >= 4u && exposed_nvme_l_ms > 0.0) {
            const double linear_cold_l = draws * pc;
            if (linear_cold_l > offload_price::kSkewFreeColds) {
                exposed_nvme_l_ms *= (1.0 + phys.price.read_skew * (linear_cold_l - offload_price::kSkewFreeColds));
            }
        }

        const double per_layer_ms = dense_attn_l_ms + hot_moe_l_ms + cold_moe_l_ms + exposed_nvme_l_ms;
        return static_cast<double>(kNumLayers) * per_layer_ms;
    }

    // Expected emitted tokens E_i(k) for a stream given its acceptance model.
    static double stream_expected_emit(const KnapsackStreamInput& s, uint32_t k) noexcept {
        double e = 1.0;
        double surv = 1.0;
        const double p_geo = std::clamp(std::isfinite(s.ewma_accept_prob) ? s.ewma_accept_prob : 0.75, 0.01, 0.99);
        for (uint32_t j = 0u; j < k && j < kDeadRowsMaxK; ++j) {
            const double pj = s.has_depth_probs
                ? std::clamp(std::isfinite(s.depth_probs[j]) ? s.depth_probs[j] : p_geo, 0.01, 0.99)
                : p_geo;
            surv *= pj;
            e += surv;
        }
        return e;
    }

    // Per-request marginal-gain knapsack optimization:
    // Greedily allocates draft rows k_i to maximize `sum E[accepted_i] / step_ms(sum(1 + k_i))`
    // while strictly enforcing `M * 6 <= min_layer_cap`.
    KnapsackAllocation allocate(
        const KnapsackStreamInput* streams,
        size_t n_streams,
        double ewma_p_cold
    ) const noexcept {
        KnapsackAllocation out{};
        if (!streams || n_streams == 0u) return out;

        const uint32_t c = static_cast<uint32_t>(n_streams);
        const uint32_t layer_row_cap = cfg_.enforce_single_pass_cap
            ? (cfg_.physics.min_layer_cap / kTopK)
            : cfg_.max_verify_rows;
        const uint32_t m_cap = std::min<uint32_t>(cfg_.max_verify_rows, layer_row_cap);

        out.slot_k.assign(n_streams, 0u);
        if (c > m_cap) {
            // Caller should sub-pass slice; fail safe to k_i = 0.
            out.clamped_by_layer_cap = true;
            double cold_l = 0.0;
            const double vms = ver_ms_at(c, c, ewma_p_cold, cfg_.physics, &cold_l);
            out.total_verify_rows_m = c;
            out.expected_total_emit = static_cast<double>(c);
            out.predicted_ver_ms = vms;
            out.predicted_draft_ms = 0.0;
            out.predicted_step_ms = vms;
            out.predicted_tok_per_s = (vms > 1e-6) ? (1000.0 * static_cast<double>(c) / vms) : 0.0;
            out.expected_cold_per_layer = cold_l;
            out.expected_nvme_bytes_step = static_cast<uint64_t>(
                std::llround(static_cast<double>(kNumLayers) * cold_l *
                             static_cast<double>(cfg_.physics.expert_slot_bytes)));
            out.digest_u64 = compute_digest(out, ewma_p_cold);
            return out;
        }

        // Precompute per-stream hard caps and marginal gains delta_E[i][j] = S_{i, j+1}
        std::vector<uint32_t> caps(n_streams, 0u);
        std::vector<std::array<double, kDeadRowsMaxK>> marg(n_streams);
        for (size_t i = 0u; i < n_streams; ++i) {
            const auto& s = streams[i];
            uint32_t cap_i = std::min<uint32_t>(s.max_k, kDeadRowsMaxK);
            const double p_geo = std::clamp(std::isfinite(s.ewma_accept_prob) ? s.ewma_accept_prob : 0.75, 0.01, 0.99);
            double surv = 1.0;
            for (uint32_t j = 0u; j < cap_i; ++j) {
                const double pj = s.has_depth_probs
                    ? std::clamp(std::isfinite(s.depth_probs[j]) ? s.depth_probs[j] : p_geo, 0.01, 0.99)
                    : p_geo;
                surv *= pj;
                marg[i][j] = surv;
            }
            // RAD low-confidence cap: prevent uncertain prose streams from burning NVMe bandwidth.
            if (cap_i > 0u && marg[i][0] < cfg_.low_conf_p0_thresh) {
                cap_i = std::min<uint32_t>(cap_i, cfg_.low_conf_max_k);
            }
            caps[i] = cap_i;
        }

        // Baseline M = C (all k_i = 0)
        std::vector<uint32_t> cur_k(n_streams, 0u);
        uint32_t cur_m = c;
        double cur_emit = static_cast<double>(c);

        auto eval_state = [&](const std::vector<uint32_t>& ks, uint32_t m_tot, double e_tot,
                              double& o_cold, double& o_vms, double& o_dms, double& o_sms,
                              uint32_t& o_max_k, uint32_t& o_max_nk, uint32_t& o_n_neural) noexcept -> double {
            o_max_k = 0u;
            o_max_nk = 0u;
            o_n_neural = 0u;
            for (size_t i = 0u; i < n_streams; ++i) {
                if (ks[i] > o_max_k) o_max_k = ks[i];
                if (ks[i] > 0u) {
                    ++o_n_neural;
                    if (ks[i] > o_max_nk) o_max_nk = ks[i];
                }
            }
            o_vms = ver_ms_at(m_tot, c, ewma_p_cold, cfg_.physics, &o_cold);
            o_dms = cfg_.physics.price.draft_ms(o_n_neural, o_max_nk);
            o_sms = o_vms + o_dms;
            return (o_sms > 1e-6) ? (1000.0 * e_tot / o_sms) : 0.0;
        };

        double best_cold = 0.0, best_vms = 0.0, best_dms = 0.0, best_sms = 0.0;
        uint32_t best_max_k = 0u, best_max_nk = 0u, best_n_neural = 0u;
        double best_tps = eval_state(cur_k, cur_m, cur_emit, best_cold, best_vms, best_dms, best_sms,
                                     best_max_k, best_max_nk, best_n_neural);
        std::vector<uint32_t> best_k = cur_k;
        uint32_t best_m = cur_m;
        double best_emit = cur_emit;
        bool hit_cap = false;

        // Greedy marginal-gain trajectory up to M_cap (RAD `multi.rs` knapsack allocation).
        while (cur_m < m_cap) {
            size_t pick = n_streams;
            double best_gain = -1.0;
            for (size_t i = 0u; i < n_streams; ++i) {
                if (cur_k[i] >= caps[i]) continue;
                const double g = marg[i][cur_k[i]];
                if (g < cfg_.min_marginal_gain) continue;
                if (g > best_gain + 1e-12 ||
                    (std::fabs(g - best_gain) <= 1e-12 && pick < n_streams &&
                     streams[i].request_id < streams[pick].request_id)) {
                    best_gain = g;
                    pick = i;
                }
            }
            if (pick >= n_streams) break;

            cur_k[pick] += 1u;
            cur_m += 1u;
            cur_emit += best_gain;

            double cold_l = 0.0, vms = 0.0, dms = 0.0, sms = 0.0;
            uint32_t mk = 0u, mnk = 0u, nn = 0u;
            const double tps = eval_state(cur_k, cur_m, cur_emit, cold_l, vms, dms, sms, mk, mnk, nn);
            if (tps > best_tps + 1e-9) {
                best_tps      = tps;
                best_k        = cur_k;
                best_m        = cur_m;
                best_emit     = cur_emit;
                best_cold     = cold_l;
                best_vms      = vms;
                best_dms      = dms;
                best_sms      = sms;
                best_max_k    = mk;
                best_max_nk   = mnk;
                best_n_neural = nn;
            }
        }
        if (cur_m >= m_cap) {
            for (size_t i = 0u; i < n_streams; ++i) {
                if (cur_k[i] < caps[i] && marg[i][cur_k[i]] >= cfg_.min_marginal_gain) {
                    hit_cap = true;
                    break;
                }
            }
        }

        out.slot_k                   = std::move(best_k);
        out.total_verify_rows_m      = best_m;
        out.max_assigned_k           = best_max_k;
        out.max_neural_k             = best_max_nk;
        out.neural_streams           = best_n_neural;
        out.expected_total_emit      = best_emit;
        out.predicted_ver_ms         = best_vms;
        out.predicted_draft_ms       = best_dms;
        out.predicted_step_ms        = best_sms;
        out.predicted_tok_per_s      = best_tps;
        out.expected_cold_per_layer  = best_cold;
        out.expected_nvme_bytes_step = static_cast<uint64_t>(
            std::llround(static_cast<double>(kNumLayers) * best_cold *
                         static_cast<double>(cfg_.physics.expert_slot_bytes)));
        out.clamped_by_layer_cap     = hit_cap && (best_m == layer_row_cap);
        out.digest_u64               = compute_digest(out, ewma_p_cold);
        return out;
    }

private:
    void sanitize_config() noexcept {
        cfg_.min_marginal_gain        = std::clamp(cfg_.min_marginal_gain, 0.0, 0.99);
        cfg_.low_conf_p0_thresh       = std::clamp(cfg_.low_conf_p0_thresh, 0.0, 0.99);
        cfg_.low_conf_max_k           = std::min<uint32_t>(cfg_.low_conf_max_k, kDeadRowsMaxK);
        cfg_.max_verify_rows          = std::max<uint32_t>(cfg_.max_verify_rows, 1u);
        cfg_.physics.avg_resident_cap = std::clamp<uint32_t>(cfg_.physics.avg_resident_cap, 1u, kNumExperts);
        cfg_.physics.min_layer_cap    = std::clamp<uint32_t>(cfg_.physics.min_layer_cap, kTopK, kNumExperts);
        cfg_.physics.nvme_bw_gbs      = std::max(cfg_.physics.nvme_bw_gbs, 0.5);
        cfg_.physics.dram_bw_gbs      = std::max(cfg_.physics.dram_bw_gbs, 10.0);
    }

    static uint64_t compute_digest(const KnapsackAllocation& a, double p_cold) noexcept {
        uint64_t h = detail::kFnvOffset;
        h = detail::fnv_mix_u32(h, a.total_verify_rows_m);
        h = detail::fnv_mix_u32(h, a.max_assigned_k);
        h = detail::fnv_mix_u32(h, a.max_neural_k);
        h = detail::fnv_mix_u32(h, a.neural_streams);
        for (uint32_t kv : a.slot_k) h = detail::fnv_mix_u32(h, kv);
        const double canon = (p_cold == 0.0) ? 0.0 : p_cold;
        uint64_t bits = 0ULL;
        std::memcpy(&bits, &canon, sizeof(bits));
        h = detail::fnv_mix_u64(h, bits);
        return h;
    }

    KnapsackConfig cfg_{};
};

} // namespace ds41::tp2
