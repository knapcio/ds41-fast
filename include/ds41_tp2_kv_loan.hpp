#pragma once

// ============================================================================
// include/ds41_tp2_kv_loan.hpp — Elastic Revocable CUDA VMM Idle-KV Loan
//   Lockstep 2-Rank State Machine (`IDLE_LOANED <-> RECLAIMING <-> KV_OWNED`)
//
// Pure C++17 header-only library (`namespace ds41::tp2_kv_loan`).
// Zero CUDA dependency.
//
// Design invariants:
//   1. Safely loans idle VMM KV slabs (`1.5–2.0 GiB`, `+4..6` experts/layer)
//      to the TP=2 expert cache during short-context decode.
//   2. Atomically and deterministically reclaims loaned slabs across both ranks
//      (`IDLE_LOANED -> RECLAIMING -> KV_OWNED`) BEFORE long-context prefill
//      or KV growth exceeds the hysteresis trigger.
//   3. Strict hysteresis (`kv_reclaim_trigger_tokens` vs `kv_reloan_below_tokens`,
//      cooldown steps, and memory headroom hysteresis) prevents map/unmap thrash.
//   4. Emergency memory-pressure immediate revoke triggers whenever
//      `!has_mem_avail` or `mem_available_mib < effective_min_free_mib + pressure_margin_mib`
//      honoring `kHardMinFreeRamMiB` / `DS41_MIN_FREE_MIB` (>= 3,072 MiB) fail-closed!
//   5. Lockstep 2-rank vote & FNV-1a startup-agreement digest fold guarantee
//      ranks 0 and 1 can never diverge on loan state or slot counts.
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp2_memory_budget.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

namespace ds41::tp2_kv_loan {

inline constexpr uint64_t kDefaultLoanBudgetMiB       = 1536ULL; // 1.5 GiB (+4..5 experts/layer)
inline constexpr uint64_t kMaxLoanBudgetMiB           = 2048ULL; // 2.0 GiB (+6 experts/layer)
inline constexpr uint32_t kMinLoanExpertsPerLayer     = 4u;
inline constexpr uint32_t kMaxLoanExpertsPerLayer     = 6u;
inline constexpr uint32_t kDefaultReclaimTriggerToks  = 65536u;  // >= 64K triggers reclaim
inline constexpr uint32_t kDefaultReloanBelowToks     = 32768u;  // < 32K allows re-loan (32K hysteresis band)
inline constexpr uint32_t kDefaultReloanCooldownSteps = 16u;
inline constexpr uint64_t kDefaultPressureMarginMiB   = 512ULL;  // revoke margin above floor
inline constexpr uint64_t kDefaultReloanHeadroomMiB   = 512ULL;  // extra hysteresis above revoke margin
inline constexpr uint64_t kKvLoanStartupSeed          = 0x4B564C4F414E32ULL; // "KVLOAN2"

enum class KvLoanState : uint8_t {
    KV_OWNED    = 0,
    IDLE_LOANED = 1,
    RECLAIMING  = 2,
    FAULTED     = 3,
};

enum class RevokeReason : uint8_t {
    None                 = 0,
    LongContextPrefill   = 1,
    KvGrowthThreshold    = 2,
    EmergencyMemPressure = 3,
    PeerDisagreement     = 4,
    ReclaimHwFailure     = 5,
};

struct KvLoanConfig {
    bool     enabled                  = true;
    uint64_t loan_budget_mib          = kDefaultLoanBudgetMiB;     // 1536..2048 MiB
    uint64_t expert_slot_bytes        = ds41::tp2_budget::kTp2ExpertStreamSlotBytes; // 9.000 MiB
    uint32_t max_loan_slots_per_layer = 5u;                        // 4..6 experts/layer
    uint64_t configured_min_free_mib  = 0ULL;                      // 0 -> kHardMinFreeRamMiB (8192), else max(cfg, 3072)
    uint64_t pressure_margin_mib      = kDefaultPressureMarginMiB;
    uint64_t reloan_headroom_mib      = kDefaultReloanHeadroomMiB;
    uint32_t kv_reclaim_trigger_tokens = kDefaultReclaimTriggerToks;
    uint32_t kv_reloan_below_tokens   = kDefaultReloanBelowToks;
    uint32_t reloan_cooldown_steps    = kDefaultReloanCooldownSteps;

    uint64_t effective_min_free_mib() const noexcept {
        return ds41::resolve_min_free_ram_mib(configured_min_free_mib);
    }

    uint32_t effective_loan_slots_per_layer() const noexcept {
        if (!enabled || expert_slot_bytes == 0ULL || loan_budget_mib == 0ULL) return 0u;
        const uint64_t budget_bytes = ds41::tp2_budget::bytes_from_mib(loan_budget_mib);
        const uint64_t per_40l      = static_cast<uint64_t>(ds41::tp2_budget::kTp2NumLayers) * expert_slot_bytes;
        const uint32_t by_budget    = static_cast<uint32_t>(budget_bytes / per_40l);
        return std::min(max_loan_slots_per_layer, by_budget);
    }

    bool valid() const noexcept {
        if (!enabled) return true;
        if (loan_budget_mib < 1024ULL || loan_budget_mib > 4096ULL) return false;
        if (expert_slot_bytes == 0ULL) return false;
        if (kv_reloan_below_tokens >= kv_reclaim_trigger_tokens) return false;
        if (effective_min_free_mib() < ds41::kMinAllowedFreeRamMiB) return false;
        return max_loan_slots_per_layer > 0u && effective_loan_slots_per_layer() > 0u;
    }

    static KvLoanConfig from_env(uint64_t cfg_min_free_mib = 0ULL) noexcept {
        KvLoanConfig c{};
        c.configured_min_free_mib = cfg_min_free_mib;
        if (const char* en = std::getenv("DS41_EXPERT_KV_LOAN")) {
            c.enabled = ds41::parse_bool_with_default(en, true);
        }
        if (const char* lm = std::getenv("DS41_EXPERT_KV_LOAN_MIB")) {
            char* end = nullptr;
            unsigned long long v = std::strtoull(lm, &end, 10);
            if (end != lm && (!end || *end == '\0')) {
                c.loan_budget_mib = std::max<uint64_t>(0ULL, std::min<uint64_t>(v, 4096ULL));
                if (c.loan_budget_mib == 0ULL) c.enabled = false;
            }
        }
        if (const char* mf = std::getenv("DS41_MIN_FREE_MIB")) {
            char* end = nullptr;
            unsigned long long v = std::strtoull(mf, &end, 10);
            if (end != mf && (!end || *end == '\0') && v <= 0xFFFFFFFFULL) { // "-1" parses as 2^64 - 1
                c.configured_min_free_mib = static_cast<uint64_t>(v);
            }
        }
        return c;
    }
};

constexpr uint64_t fold_fnv1a(uint64_t h, uint64_t v) noexcept {
    for (unsigned i = 0u; i < 8u; ++i) {
        h ^= (v >> (i * 8u)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

// Startup agreement digest fold covering all TP=2 Elastic KV Loan config fields.
// Produces distinct non-zero values for enabled vs disabled or any threshold mismatch.
inline constexpr uint64_t startup_digest_fold(uint64_t h, const KvLoanConfig& cfg) noexcept {
    h = fold_fnv1a(h ? h : 14695981039346656037ULL, kKvLoanStartupSeed);
    h = fold_fnv1a(h, cfg.enabled ? 1ULL : 0ULL);
    h = fold_fnv1a(h, cfg.loan_budget_mib);
    h = fold_fnv1a(h, cfg.expert_slot_bytes);
    h = fold_fnv1a(h, static_cast<uint64_t>(cfg.max_loan_slots_per_layer));
    h = fold_fnv1a(h, cfg.effective_min_free_mib());
    h = fold_fnv1a(h, cfg.pressure_margin_mib);
    h = fold_fnv1a(h, cfg.reloan_headroom_mib);
    h = fold_fnv1a(h, static_cast<uint64_t>(cfg.kv_reclaim_trigger_tokens));
    h = fold_fnv1a(h, static_cast<uint64_t>(cfg.kv_reloan_below_tokens));
    h = fold_fnv1a(h, static_cast<uint64_t>(cfg.reloan_cooldown_steps));
    return (h == 0ULL) ? 1ULL : h;
}

struct KvLoanDemandInput {
    uint32_t active_kv_tokens        = 0u;
    uint32_t pending_prefill_tokens  = 0u;
    uint64_t observed_mem_avail_mib  = 0ULL;
    bool     has_mem_avail           = false;
    bool     long_prefill_incoming   = false;
    uint32_t in_use_loaned_slots     = 0u; // non-zero while active decode batch references loaned slots
};

struct KvLoanRankProposal {
    KvLoanState  current_state           = KvLoanState::KV_OWNED;
    KvLoanState  target_state            = KvLoanState::KV_OWNED;
    uint32_t     target_slots_per_layer  = 0u;
    uint32_t     in_use_loaned_slots     = 0u; // Included in voted state so both ranks take identical branch
    RevokeReason reason                  = RevokeReason::None; // Diagnostic only (NEVER hashed into proposal_digest!)
    bool         emergency_revoke        = false;              // Diagnostic only (NEVER hashed into proposal_digest!)
    bool         can_commit_immediately  = false;              // (in_use_loaned_slots == 0u) when revoking/reclaiming
    uint64_t     proposal_digest         = 0ULL;
};

struct KvLoanLockstepVote {
    bool         agreed                  = false;
    KvLoanState  agreed_target_state     = KvLoanState::KV_OWNED;
    uint32_t     agreed_slots_per_layer  = 0u;
    uint32_t     max_in_use_loaned_slots = 0u;
    bool         all_ranks_drained       = false; // True iff BOTH ranks voted in_use_loaned_slots == 0
    RevokeReason reason                  = RevokeReason::None;
};

class Tp2ElasticKvLoanStateMachine {
public:
    bool init(const KvLoanConfig& cfg, const uint32_t (&base_layer_caps)[ds41::tp2_budget::kTp2NumLayers]) noexcept {
        clear();
        if (!cfg.valid()) return false;
        for (int l = 0; l < ds41::tp2_budget::kTp2NumLayers; ++l) {
            if (base_layer_caps[l] > ds41::tp2_budget::kTp2MaxLayerCap) return false;
            base_caps_[static_cast<size_t>(l)] = base_layer_caps[l];
            effective_caps_[static_cast<size_t>(l)] = base_layer_caps[l];
        }
        cfg_ = cfg;
        state_ = KvLoanState::KV_OWNED;
        loaned_slots_per_layer_ = 0u;
        cooldown_remaining_ = 0u;
        initialized_ = true;
        return true;
    }

    void clear() noexcept {
        initialized_ = false;
        cfg_ = KvLoanConfig{};
        state_ = KvLoanState::KV_OWNED;
        last_revoke_reason_ = RevokeReason::None;
        loaned_slots_per_layer_ = 0u;
        loaned_total_slots_ = 0u;
        loaned_bytes_ = 0ULL;
        cooldown_remaining_ = 0u;
        total_loans_granted_ = 0ULL;
        total_reclaims_completed_ = 0ULL;
        emergency_revokes_ = 0ULL;
        base_caps_.fill(0u);
        effective_caps_.fill(0u);
    }

    bool         initialized() const noexcept { return initialized_; }
    KvLoanState  state() const noexcept { return state_; }
    RevokeReason last_revoke_reason() const noexcept { return last_revoke_reason_; }
    uint32_t     loaned_slots_per_layer() const noexcept { return loaned_slots_per_layer_; }
    uint32_t     loaned_total_slots() const noexcept { return loaned_total_slots_; }
    uint64_t     loaned_bytes() const noexcept { return loaned_bytes_; }
    uint32_t     cooldown_remaining() const noexcept { return cooldown_remaining_; }
    uint64_t     total_loans_granted() const noexcept { return total_loans_granted_; }
    uint64_t     total_reclaims_completed() const noexcept { return total_reclaims_completed_; }
    uint64_t     emergency_revokes() const noexcept { return emergency_revokes_; }
    const KvLoanConfig& config() const noexcept { return cfg_; }

    uint32_t effective_layer_cap(int layer) const noexcept {
        if (layer < 0 || layer >= ds41::tp2_budget::kTp2NumLayers) return 0u;
        return effective_caps_[static_cast<size_t>(layer)];
    }

    uint64_t state_digest_u64() const noexcept {
        uint64_t h = startup_digest_fold(0ULL, cfg_);
        h = fold_fnv1a(h, static_cast<uint64_t>(state_));
        h = fold_fnv1a(h, static_cast<uint64_t>(loaned_slots_per_layer_));
        h = fold_fnv1a(h, static_cast<uint64_t>(loaned_total_slots_));
        h = fold_fnv1a(h, loaned_bytes_);
        h = fold_fnv1a(h, static_cast<uint64_t>(cooldown_remaining_));
        for (uint32_t cap : effective_caps_) {
            h = fold_fnv1a(h, static_cast<uint64_t>(cap));
        }
        return (h == 0ULL) ? 1ULL : h;
    }

    // Cluster-wide deterministic input all-reduce helper (recommended before evaluate_step).
    static KvLoanDemandInput reduce_cluster_demand(
        const KvLoanDemandInput& rank0,
        const KvLoanDemandInput& rank1
    ) noexcept {
        KvLoanDemandInput out{};
        out.active_kv_tokens       = std::max(rank0.active_kv_tokens, rank1.active_kv_tokens);
        out.pending_prefill_tokens = std::max(rank0.pending_prefill_tokens, rank1.pending_prefill_tokens);
        out.has_mem_avail          = rank0.has_mem_avail && rank1.has_mem_avail;
        out.observed_mem_avail_mib = out.has_mem_avail
                                         ? std::min(rank0.observed_mem_avail_mib, rank1.observed_mem_avail_mib)
                                         : 0ULL;
        out.long_prefill_incoming  = rank0.long_prefill_incoming || rank1.long_prefill_incoming;
        out.in_use_loaned_slots    = std::max(rank0.in_use_loaned_slots, rank1.in_use_loaned_slots);
        return out;
    }

    // Step 1 (Local Deterministic Proposal): evaluates memory floor, KV demand,
    // long-context prefill arrival, and hysteresis without mutating physical state yet.
    KvLoanRankProposal evaluate_step(const KvLoanDemandInput& in) const noexcept {
        KvLoanRankProposal p{};
        p.current_state          = state_;
        p.target_state           = state_;
        p.target_slots_per_layer = loaned_slots_per_layer_;
        p.in_use_loaned_slots    = in.in_use_loaned_slots;

        if (!initialized_ || !cfg_.enabled || state_ == KvLoanState::FAULTED) {
            p.target_state = (state_ == KvLoanState::FAULTED) ? KvLoanState::FAULTED : KvLoanState::KV_OWNED;
            p.target_slots_per_layer = 0u;
            p.can_commit_immediately = (in.in_use_loaned_slots == 0u);
            p.proposal_digest = compute_proposal_digest_(p);
            return p;
        }

        const uint64_t eff_floor_mib   = cfg_.effective_min_free_mib();
        const uint64_t revoke_floor    = eff_floor_mib + cfg_.pressure_margin_mib;
        const bool     pressure_breach = (!in.has_mem_avail) || (in.observed_mem_avail_mib < revoke_floor);
        const uint64_t projected_toks  = static_cast<uint64_t>(in.active_kv_tokens) +
                                         static_cast<uint64_t>(in.pending_prefill_tokens);
        const bool     kv_trigger      = in.long_prefill_incoming ||
                                         (projected_toks >= static_cast<uint64_t>(cfg_.kv_reclaim_trigger_tokens));

        if (state_ == KvLoanState::IDLE_LOANED) {
            if (pressure_breach) {
                p.target_state = KvLoanState::RECLAIMING;
                p.target_slots_per_layer = 0u;
                p.reason = RevokeReason::EmergencyMemPressure;
                p.emergency_revoke = true;
                p.can_commit_immediately = (in.in_use_loaned_slots == 0u);
            } else if (kv_trigger) {
                p.target_state = KvLoanState::RECLAIMING;
                p.target_slots_per_layer = 0u;
                p.reason = in.long_prefill_incoming ? RevokeReason::LongContextPrefill
                                                    : RevokeReason::KvGrowthThreshold;
                p.can_commit_immediately = (in.in_use_loaned_slots == 0u);
            }
        } else if (state_ == KvLoanState::RECLAIMING) {
            p.target_state = (in.in_use_loaned_slots == 0u) ? KvLoanState::KV_OWNED : KvLoanState::RECLAIMING;
            p.target_slots_per_layer = 0u;
            p.reason = last_revoke_reason_;
            p.emergency_revoke = (last_revoke_reason_ == RevokeReason::EmergencyMemPressure);
            p.can_commit_immediately = (in.in_use_loaned_slots == 0u);
        } else if (state_ == KvLoanState::KV_OWNED) {
            const uint32_t max_loan_per_layer = cfg_.effective_loan_slots_per_layer();
            const uint64_t loan_need_mib = ds41::tp2_budget::mib_ceil(
                static_cast<uint64_t>(max_loan_per_layer) *
                static_cast<uint64_t>(ds41::tp2_budget::kTp2NumLayers) *
                cfg_.expert_slot_bytes);
            const uint64_t safe_grant_floor = revoke_floor + cfg_.reloan_headroom_mib + loan_need_mib;

            const bool mem_ok_to_loan = in.has_mem_avail && (in.observed_mem_avail_mib >= safe_grant_floor);
            const bool ctx_ok_to_loan = !in.long_prefill_incoming &&
                                        (projected_toks < static_cast<uint64_t>(cfg_.kv_reloan_below_tokens));
            const bool cooldown_done  = (cooldown_remaining_ == 0u);

            if (max_loan_per_layer > 0u && mem_ok_to_loan && ctx_ok_to_loan && cooldown_done) {
                p.target_state = KvLoanState::IDLE_LOANED;
                p.target_slots_per_layer = max_loan_per_layer;
            }
        }

        p.proposal_digest = compute_proposal_digest_(p);
        return p;
    }

    // Step 2 (2-Rank Lockstep Agreement): both ranks MUST agree on current_state,
    // target_state, target_slots_per_layer, drain readiness (`can_commit_immediately`),
    // and proposal_digest (which intentionally excludes rank-local `reason` to prevent
    // `EmergencyMemPressure` vs `PeerDisagreement` livelock in `RECLAIMING`!).
    static KvLoanLockstepVote evaluate_lockstep_vote(
        const KvLoanRankProposal& rank0,
        const KvLoanRankProposal& rank1,
        bool transport_ok
    ) noexcept {
        KvLoanLockstepVote v{};
        v.max_in_use_loaned_slots = std::max(rank0.in_use_loaned_slots, rank1.in_use_loaned_slots);
        v.all_ranks_drained = (rank0.in_use_loaned_slots == 0u && rank1.in_use_loaned_slots == 0u &&
                               rank0.can_commit_immediately && rank1.can_commit_immediately);
        if (!transport_ok) {
            v.agreed = false;
            v.agreed_target_state = KvLoanState::RECLAIMING;
            v.all_ranks_drained = false;
            v.reason = RevokeReason::PeerDisagreement;
            return v;
        }

        const RevokeReason merged_reason = merge_revoke_reason_(rank0.reason, rank1.reason);
        if (rank0.current_state != rank1.current_state ||
            rank0.target_state != rank1.target_state ||
            rank0.target_slots_per_layer != rank1.target_slots_per_layer ||
            rank0.can_commit_immediately != rank1.can_commit_immediately ||
            rank0.proposal_digest != rank1.proposal_digest) {
            v.agreed = false;
            v.agreed_target_state = (rank0.current_state == KvLoanState::IDLE_LOANED ||
                                     rank1.current_state == KvLoanState::IDLE_LOANED ||
                                     rank0.current_state == KvLoanState::RECLAIMING ||
                                     rank1.current_state == KvLoanState::RECLAIMING)
                                        ? KvLoanState::RECLAIMING
                                        : KvLoanState::KV_OWNED;
            v.agreed_slots_per_layer = 0u;
            v.all_ranks_drained = false;
            v.reason = (merged_reason == RevokeReason::EmergencyMemPressure)
                           ? RevokeReason::EmergencyMemPressure
                           : RevokeReason::PeerDisagreement;
            return v;
        }
        v.agreed = true;
        v.agreed_target_state = rank0.target_state;
        v.agreed_slots_per_layer = rank0.target_slots_per_layer;
        v.reason = merged_reason;
        return v;
    }

    // Step 3 (Atomic Commit): transitions state deterministically after physical
    // VMM map/unmap & stream sync complete (`hw_sync_ok` must be true).
    // Strictly branches on the VOTED `vote.all_ranks_drained` flag (NEVER on
    // unvoted local `in_use_loaned_slots`) so Rank 0 and Rank 1 can NEVER diverge!
    bool commit_transition(
        const KvLoanLockstepVote& vote,
        uint32_t /*local_in_use_loaned_slots*/,
        bool hw_sync_ok
    ) noexcept {
        if (!initialized_ || state_ == KvLoanState::FAULTED) return false;
        if (!hw_sync_ok) {
            state_ = KvLoanState::FAULTED;
            last_revoke_reason_ = RevokeReason::ReclaimHwFailure;
            return false;
        }

        if (!vote.agreed) {
            // Fail closed on rank disagreement: if currently loaned, BOTH ranks enter RECLAIMING.
            // On subsequent steps, once both ranks drain (`in_use_loaned_slots == 0`), both compute
            // the identical reason-independent proposal_digest and transition RECLAIMING -> KV_OWNED!
            if (state_ == KvLoanState::IDLE_LOANED) {
                state_ = KvLoanState::RECLAIMING;
                last_revoke_reason_ = vote.reason;
                if (vote.reason == RevokeReason::EmergencyMemPressure) {
                    ++emergency_revokes_;
                }
            }
            return false;
        }

        const KvLoanState target = vote.agreed_target_state;

        if (state_ == KvLoanState::KV_OWNED) {
            if (target == KvLoanState::IDLE_LOANED && vote.agreed_slots_per_layer > 0u) {
                apply_loan_caps_(vote.agreed_slots_per_layer);
                state_ = KvLoanState::IDLE_LOANED;
                last_revoke_reason_ = RevokeReason::None;
                ++total_loans_granted_;
            } else {
                if (cooldown_remaining_ > 0u) --cooldown_remaining_;
            }
            return true;
        }

        if (state_ == KvLoanState::IDLE_LOANED) {
            if (target == KvLoanState::RECLAIMING) {
                last_revoke_reason_ = vote.reason;
                if (vote.reason == RevokeReason::EmergencyMemPressure) {
                    ++emergency_revokes_;
                }
                if (vote.all_ranks_drained && vote.max_in_use_loaned_slots == 0u) {
                    restore_base_caps_();
                    state_ = KvLoanState::KV_OWNED;
                    cooldown_remaining_ = cfg_.reloan_cooldown_steps;
                    ++total_reclaims_completed_;
                } else {
                    state_ = KvLoanState::RECLAIMING;
                }
            }
            return true;
        }

        if (state_ == KvLoanState::RECLAIMING) {
            if (vote.all_ranks_drained && vote.max_in_use_loaned_slots == 0u &&
                target == KvLoanState::KV_OWNED) {
                restore_base_caps_();
                state_ = KvLoanState::KV_OWNED;
                cooldown_remaining_ = cfg_.reloan_cooldown_steps;
                ++total_reclaims_completed_;
            }
            return true;
        }

        return false;
    }

private:
    static uint32_t revoke_reason_priority_(RevokeReason r) noexcept {
        switch (r) {
            case RevokeReason::ReclaimHwFailure:     return 5u;
            case RevokeReason::EmergencyMemPressure: return 4u;
            case RevokeReason::LongContextPrefill:   return 3u;
            case RevokeReason::KvGrowthThreshold:    return 2u;
            case RevokeReason::PeerDisagreement:     return 1u;
            case RevokeReason::None:                 return 0u;
        }
        return 0u;
    }

    static RevokeReason merge_revoke_reason_(RevokeReason a, RevokeReason b) noexcept {
        return (revoke_reason_priority_(a) >= revoke_reason_priority_(b)) ? a : b;
    }

    // Hashes ONLY agreed transition target state/slots & drain readiness.
    // Deliberately excludes local `reason` & `emergency_revoke` to prevent RECLAIMING livelock!
    static uint64_t compute_proposal_digest_(const KvLoanRankProposal& p) noexcept {
        uint64_t h = 14695981039346656037ULL;
        h = fold_fnv1a(h, static_cast<uint64_t>(p.current_state));
        h = fold_fnv1a(h, static_cast<uint64_t>(p.target_state));
        h = fold_fnv1a(h, static_cast<uint64_t>(p.target_slots_per_layer));
        h = fold_fnv1a(h, p.can_commit_immediately ? 1ULL : 0ULL);
        return (h == 0ULL) ? 1ULL : h;
    }

    void apply_loan_caps_(uint32_t per_layer_slots) noexcept {
        uint32_t total_added = 0u;
        for (int l = 0; l < ds41::tp2_budget::kTp2NumLayers; ++l) {
            const uint32_t base = base_caps_[static_cast<size_t>(l)];
            const uint32_t room = ds41::tp2_budget::kTp2MaxLayerCap - base;
            const uint32_t add  = std::min(per_layer_slots, room);
            effective_caps_[static_cast<size_t>(l)] = base + add;
            total_added += add;
        }
        loaned_slots_per_layer_ = per_layer_slots;
        loaned_total_slots_     = total_added;
        loaned_bytes_           = static_cast<uint64_t>(total_added) * cfg_.expert_slot_bytes;
    }

    void restore_base_caps_() noexcept {
        effective_caps_         = base_caps_;
        loaned_slots_per_layer_ = 0u;
        loaned_total_slots_     = 0u;
        loaned_bytes_           = 0ULL;
    }

    bool         initialized_              = false;
    KvLoanConfig cfg_{};
    KvLoanState  state_                    = KvLoanState::KV_OWNED;
    RevokeReason last_revoke_reason_       = RevokeReason::None;
    uint32_t     loaned_slots_per_layer_   = 0u;
    uint32_t     loaned_total_slots_       = 0u;
    uint64_t     loaned_bytes_             = 0ULL;
    uint32_t     cooldown_remaining_       = 0u;
    uint64_t     total_loans_granted_      = 0ULL;
    uint64_t     total_reclaims_completed_ = 0ULL;
    uint64_t     emergency_revokes_        = 0ULL;
    std::array<uint32_t, ds41::tp2_budget::kTp2NumLayers> base_caps_{};
    std::array<uint32_t, ds41::tp2_budget::kTp2NumLayers> effective_caps_{};
};

} // namespace ds41::tp2_kv_loan
