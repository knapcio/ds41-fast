#pragma once

// ============================================================================
// include/ds41_predraft_compact.hpp — Pass 27D:
//   Level-1 Exact Whole-Slot DSpark Compaction (`DS41_DSPARK_SLOT_COMPACT=1`)
//   & Level-3 Opt-In Short-Block Multi-User Proposal (`DS41_DSPARK_C16_BLK=0|2|3`)
//
// Strictly lossless target output (`BINV=1`, `TVD=0.0`):
//   - Level-1 Exact Whole-Slot DSpark Compaction computes strictly-causal
//     pre-draft slot eligibility BEFORE assigning `neural_idx`:
//       * Excludes any slot that StragglerSync (`k_lead_cap == 0`) or zero
//         remaining draft budget (`remaining_tokens <= 1`, `max_k_pos == 0`,
//         `base_k_cap <= 0`, `next_pos <= 0`) will immediately assign `k = 0`.
//       * Keeps every excluded slot's mandatory verification root row so all
//         active slots still emit >= 1 exact target token per step.
//       * Preserves 100% exact 5-slot bidirectional DSpark attention for all
//         drafted slots (`0.00` acceptance loss).
//       * Under Block/Token verify + `BINV=1` (`binv_exact_bv_step == true`),
//         NEVER conditions on co-batched peers' `remaining_tokens` or batch
//         size `B`, so C1 solo == C8/C16 concurrent trajectories stay bit-exact!
//   - Level-3 Opt-In Short-Block Multi-User Proposal (`DS41_DSPARK_C16_BLK`):
//       * Default `0` = standard block size 5.
//       * For `B >= 8` (and `!binv_exact_bv_step`), `2` or `3` caps multi-user
//         draft depth to `2` or `3` for clean live A/B gating on 4 Sparks.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace ds41::predraft_p27d {

inline constexpr int kStandardDsparkBlk   = 5;
inline constexpr int kC16ShortBlkMinBatch = 8;

inline bool parse_dspark_slot_compact_str(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return true; // Default ON
    if (std::strcmp(raw, "0") == 0 ||
        std::strcmp(raw, "off") == 0 ||
        std::strcmp(raw, "OFF") == 0 ||
        std::strcmp(raw, "false") == 0 ||
        std::strcmp(raw, "FALSE") == 0) {
        return false;
    }
    return std::atoi(raw) != 0 ||
           std::strcmp(raw, "on") == 0 ||
           std::strcmp(raw, "ON") == 0 ||
           std::strcmp(raw, "true") == 0 ||
           std::strcmp(raw, "TRUE") == 0;
}

inline bool env_dspark_slot_compact() noexcept {
    return parse_dspark_slot_compact_str(std::getenv("DS41_DSPARK_SLOT_COMPACT"));
}

// Allowed values: 0 (disabled / standard 5), 2, or 3. Invalid values fail-safe to 0.
inline int parse_dspark_c16_blk_str(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return 0;
    char* end_p = nullptr;
    const long v = std::strtol(raw, &end_p, 10);
    if (!end_p || end_p == raw) return 0;
    while (*end_p == ' ' || *end_p == '\t') ++end_p;
    if (*end_p != '\0') return 0;
    if (v == 2L || v == 3L) return static_cast<int>(v);
    return 0;
}

inline int env_dspark_c16_blk() noexcept {
    return parse_dspark_c16_blk_str(std::getenv("DS41_DSPARK_C16_BLK"));
}

// Resolves active Level-3 short-block cap for a decode batch of size `batch_size`.
// Returns 2 or 3 when active; returns 0 when standard block size 5 applies.
inline int resolve_c16_short_blk(
    int batch_size,
    int requested_c16_blk,
    bool binv_exact_bv_step
) noexcept {
    if (binv_exact_bv_step) return 0;
    if (batch_size < kC16ShortBlkMinBatch) return 0;
    if (requested_c16_blk == 2 || requested_c16_blk == 3) {
        return requested_c16_blk;
    }
    return 0;
}

// Helper for resolving DSpark body `blk` size when Level-3 short-block is active.
inline int resolve_dspark_body_blk(
    int B,
    int K,
    bool use_causal_refiner,
    int requested_c16_blk,
    int max_batch_tokens,
    bool wide_step = false // the step has kC16ShortBlkMinBatch chats or more, although only B of them draft
) noexcept {
    if (use_causal_refiner) return kStandardDsparkBlk;
    const int short_blk = ((wide_step || B >= kC16ShortBlkMinBatch) && (requested_c16_blk == 2 || requested_c16_blk == 3))
        ? requested_c16_blk
        : 0;
    int blk = (short_blk > 0 && K <= short_blk)
        ? short_blk
        : ((K <= kStandardDsparkBlk) ? kStandardDsparkBlk : K);
    if (B > 0 && max_batch_tokens > 0 && B * blk > max_batch_tokens) {
        blk = K;
    }
    return blk;
}

// Short block by chats (`DS41_DSPARK_BLK_BY_CHATS`, one and two nodes only). The drafter sees only the chats that draft.
// With NVMe offload the row limit leaves few of them: at W=2, 8 chats share 13 verify rows, so at most 5 draft, and the
// test for 8 above never passes. Their depth is capped to the short block all the same (the compaction plan below counts
// every chat), so the body computed noise rows for drafts that nobody could ask for. With the switch, rank 0 tells every
// rank that the step has 8 chats or more.
// Only proposals change: the target verifier still decides every token.
inline bool parse_dspark_blk_by_chats_str(const char* raw, bool default_on) noexcept {
    if (!raw || raw[0] == '\0') return default_on;
    return std::strcmp(raw, "1") == 0;
}

inline bool env_dspark_blk_by_chats(int world_size) noexcept {
    return world_size <= 2 && parse_dspark_blk_by_chats_str(std::getenv("DS41_DSPARK_BLK_BY_CHATS"), false);
}

// Rank 0: does this draft command carry the wide-step mark? `chats` = requests in the step, `drafting` = those that go
// to the drafter, `max_k` = their largest depth, `step_blk` = short block of this step (0 = lifted).
inline bool wide_step_mark(bool on, int chats, int drafting, int max_k, int step_blk, bool binv_exact_bv_step) noexcept {
    const int short_blk = resolve_c16_short_blk(chats, step_blk, binv_exact_bv_step);
    return on && short_blk > 0 && drafting > 0 && drafting < kC16ShortBlkMinBatch && max_k <= short_blk;
}

// Startup agreement. Off leaves the digest unchanged.
inline uint64_t fold_dspark_blk_by_chats_agreement(uint64_t digest, bool on) noexcept {
    if (!on) return digest;
    constexpr uint32_t tag = 0x424B4348u; // "BKCH"
    for (int shift = 0; shift < 32; shift += 8) {
        digest ^= static_cast<uint64_t>((tag >> shift) & 0xFFu);
        digest *= 1099511628211ULL;
    }
    return digest;
}

// Protected slots (`DS41_DSPARK_K7_PROTECT_MASK`, default 1 since v0.13.0, `0` disables). DSpark was
// trained on blocks of five.
// In a block of 6..8, every row attends to every noise key, so slots 0..4 no longer see their trained
// context. With the mask, queries 0..4 see draft keys 0..4 only and queries 5..7 still see the whole
// block. Slots 0..4 then get the attention context of a K=5 draft. Offline replay at a fixed K=7:
// +0.063 accepted drafts per step on thinking (90% CI 0.047..0.079) and +0.040 on code (-0.012..0.093).
// Only proposals change: the target verifier still decides every token. All ranks must agree, because
// each rank computes its own heads.
inline bool parse_dspark_k7_protect_str(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return true;
    return std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 ||
           std::strcmp(raw, "yes") == 0 || std::strcmp(raw, "on") == 0;
}

inline bool env_dspark_k7_protect_mask() noexcept {
    return parse_dspark_k7_protect_str(std::getenv("DS41_DSPARK_K7_PROTECT_MASK"));
}

// Startup agreement. Off leaves the digest unchanged.
inline uint64_t fold_dspark_k7_protect_agreement(uint64_t digest, bool on) noexcept {
    if (!on) return digest;
    constexpr uint32_t tag = 0x4B375052u; // "K7PR"
    for (int shift = 0; shift < 32; shift += 8) {
        digest ^= static_cast<uint64_t>((tag >> shift) & 0xFFu);
        digest *= 1099511628211ULL;
    }
    return digest;
}

#ifdef __CUDACC__
#define DS41_PREDRAFT_HD __host__ __device__
#else
#define DS41_PREDRAFT_HD
#endif

// A rectangular K=7 draft must not let a five-row request see two
// additional noise keys. Carry its solo extent in the unused high bits of
// the existing window count. Zero high bits preserve the full-block ABI.
// Bits 0..7: window count, 8..15: extent, 16: protected slots.
inline constexpr int32_t kDsparkWindowProtectBit = 1 << 16;

DS41_PREDRAFT_HD inline constexpr int32_t pack_dspark_window(
    int count, int blk, int slot_k, bool protect = false) noexcept {
    const int extent = slot_k > kStandardDsparkBlk ? slot_k : kStandardDsparkBlk;
    const int32_t word = slot_k > 0 && extent < blk ? count | (extent << 8) : count;
    return protect && blk > kStandardDsparkBlk ? word | kDsparkWindowProtectBit : word;
}

struct DsparkWindow {
    int count;
    int extent;
    bool protect;

    // Number of leading draft keys that block row `query` attends to.
    DS41_PREDRAFT_HD constexpr int visible(int query) const noexcept {
        return protect && query < kStandardDsparkBlk && extent > kStandardDsparkBlk
            ? kStandardDsparkBlk : extent;
    }
};

DS41_PREDRAFT_HD inline constexpr DsparkWindow unpack_dspark_window(int32_t word, int blk) noexcept {
    const int extent = (word >> 8) & 255;
    return {word & 255, extent > 0 && extent < blk ? extent : blk, (word & kDsparkWindowProtectBit) != 0};
}
#undef DS41_PREDRAFT_HD

// StragglerSync lead parameters. The verify budget (ds41_spec.hpp) parses both variables with the
// functions below, so the two passes cannot disagree about a value.
struct StragglerLeadParams {
    int  lead_cutoff     = 0; // = GlobalScoredPrefixBudget::kDefaultLeadCutoff (off since v0.7.9)
    bool smooth_lead_cap = true;

    static int parse_lead_cutoff_str(const char* raw, int default_val = 0) noexcept {
        if (!raw || raw[0] == '\0') return default_val;
        char* end_p = nullptr;
        const long parsed = std::strtol(raw, &end_p, 10);
        if (!end_p || end_p == raw) return default_val;
        while (*end_p == ' ' || *end_p == '\t') ++end_p;
        if (*end_p != '\0') return default_val;
        if (parsed < 0L) return default_val;
        return static_cast<int>(std::min<long>(parsed, std::numeric_limits<int>::max()));
    }

    static bool parse_smooth_lead_cap_str(const char* raw, bool default_val = true) noexcept {
        if (!raw || raw[0] == '\0') return default_val;
        char* end_p = nullptr;
        const long parsed = std::strtol(raw, &end_p, 10);
        if (!end_p || end_p == raw) return default_val;
        while (*end_p == ' ' || *end_p == '\t') ++end_p;
        if (*end_p != '\0') return default_val;
        return parsed != 0L;
    }

    static StragglerLeadParams from_env() noexcept {
        StragglerLeadParams p{};
        p.lead_cutoff     = parse_lead_cutoff_str(std::getenv("DS41_B18_LEAD_CUTOFF"), p.lead_cutoff);
        p.smooth_lead_cap = parse_smooth_lead_cap_str(std::getenv("DS41_B18_SMOOTH_LEAD_CAP"), p.smooth_lead_cap);
        return p;
    }
};

// Bit-exact match to `GlobalScoredPrefixBudget::smooth_lead_depth_cap`.
inline int smooth_lead_depth_cap(
    int32_t lead_i,
    int k_max,
    int lead_cutoff = 16,
    bool smooth = true
) noexcept {
    if (k_max <= 0) return 0;
    if (lead_cutoff <= 0 || lead_i <= 0) return k_max;
    if (!smooth) {
        return (lead_i >= lead_cutoff) ? 0 : k_max;
    }
    const int32_t t1 = static_cast<int32_t>(lead_cutoff / 4);
    const int32_t t2 = static_cast<int32_t>((lead_cutoff * 2) / 4);
    const int32_t t3 = static_cast<int32_t>((lead_cutoff * 3) / 4);
    const int32_t t4 = static_cast<int32_t>(lead_cutoff);
    if (lead_i <= t1) return k_max;
    if (lead_i <= t2) return std::min(k_max, 3);
    if (lead_i <= t3) return std::min(k_max, 2);
    if (lead_i <= t4) return std::min(k_max, 1);
    return 0;
}

// Strictly-causal per-slot input (committed past state ONLY; zero future/drafter lookahead!).
struct PreDraftSlotInput {
    int32_t next_pos         = 0;
    int32_t max_model_len    = 0;
    int32_t remaining_tokens = 0; // max(0, max_tokens - generated)
    int32_t max_tokens       = 0; // max(0, max_tokens)
    int32_t base_k_cap       = 0; // min(target_ks[i], slot_k_caps[i]) before compaction
};

struct PreDraftCompactionPlan {
    std::vector<int32_t> effective_k_cap; // final pre-draft k cap per slot (0 => excluded from DSpark, keeps root)
    std::vector<int32_t> k_lead_cap;      // StragglerSync per-slot lead cap
    std::vector<int32_t> lead_tokens;     // comparable-peer lead_i
    std::vector<uint8_t> draft_eligible;  // 1 if slot may enter DSpark/copy draft, 0 if root-only

    int active_slots          = 0;
    int eligible_slots        = 0;
    int compacted_slots       = 0; // slots excluded specifically by Level-1 compaction (k_lead_cap==0 or zero budget)
    int straggler_zero_slots  = 0; // slots excluded specifically because k_lead_cap == 0
    int budget_zero_slots     = 0; // slots excluded because remaining_tokens <= 1 / max_k_pos == 0 / base_k_cap == 0
    int max_k_eligible        = 0;
    int c16_short_blk_applied = 0; // 0, 2, or 3
    int dspark_rows_before    = 0; // B_uncompacted * 5
    int dspark_rows_after     = 0; // B_eligible * eff_blk

    void clear() noexcept {
        effective_k_cap.clear();
        k_lead_cap.clear();
        lead_tokens.clear();
        draft_eligible.clear();
        active_slots          = 0;
        eligible_slots        = 0;
        compacted_slots       = 0;
        straggler_zero_slots  = 0;
        budget_zero_slots     = 0;
        max_k_eligible        = 0;
        c16_short_blk_applied = 0;
        dspark_rows_before    = 0;
        dspark_rows_after     = 0;
    }
};

// Computes deterministic, strictly-causal pre-draft whole-slot compaction + optional Level-3 C16 short-block cap.
// Reuses `plan`'s internal vectors when called across steps (zero steady-state heap allocs!).
inline void compute_predraft_compaction_plan(
    const PreDraftSlotInput* slots,
    int n_slots,
    int global_depth_cap,
    bool slot_compact_enabled,
    bool straggler_sync_active,
    bool binv_exact_bv_step,
    int requested_c16_blk,
    const StragglerLeadParams& sparams,
    PreDraftCompactionPlan& plan
) {
    plan.clear();
    if (!slots || n_slots <= 0) return;

    const size_t N = static_cast<size_t>(n_slots);
    plan.effective_k_cap.assign(N, 0);
    plan.k_lead_cap.assign(N, std::max(0, global_depth_cap));
    plan.lead_tokens.assign(N, 0);
    plan.draft_eligible.assign(N, 0u);
    plan.active_slots = n_slots;

    const int eff_short_blk = resolve_c16_short_blk(n_slots, requested_c16_blk, binv_exact_bv_step);
    plan.c16_short_blk_applied = eff_short_blk;

    // 1. Strictly-causal comparable-peer StragglerSync lead calculation
    //    (bit-exact match to GlobalScoredPrefixBudget::compute_straggler_slot_caps).
    //    NEVER runs under Block/Token verify + BINV=1 (`binv_exact_bv_step == true`).
    const bool run_straggler = (!binv_exact_bv_step) && straggler_sync_active && (n_slots >= 2);
    if (run_straggler) {
        const int depth_cap = std::max(0, global_depth_cap);
        for (int b = 0; b < n_slots; ++b) {
            const int32_t rem_b = std::max<int32_t>(0, slots[b].remaining_tokens);
            if (rem_b <= 0) continue;
            const int32_t max_b = std::max<int32_t>(0, slots[b].max_tokens);

            int32_t peer_max_rem = rem_b;
            for (int j = 0; j < n_slots; ++j) {
                if (j == b) continue;
                const int32_t rem_j = std::max<int32_t>(0, slots[j].remaining_tokens);
                if (rem_j <= rem_b) continue;
                bool comparable = false;
                if (max_b > 0) {
                    const int32_t max_j = std::max<int32_t>(0, slots[j].max_tokens);
                    if (max_j > 0) {
                        const int64_t hi = static_cast<int64_t>(std::max(max_b, max_j));
                        const int64_t lo = static_cast<int64_t>(std::min(max_b, max_j));
                        comparable = (hi * 4LL <= lo * 5LL);
                    }
                } else {
                    const int64_t cap = std::max<int64_t>(
                        static_cast<int64_t>(rem_b) * 2LL,
                        static_cast<int64_t>(rem_b) + 64LL);
                    comparable = (static_cast<int64_t>(rem_j) <= cap);
                }
                if (comparable && rem_j > peer_max_rem) {
                    peer_max_rem = rem_j;
                }
            }

            const int32_t lead_i = peer_max_rem - rem_b;
            plan.lead_tokens[static_cast<size_t>(b)] = lead_i;
            plan.k_lead_cap[static_cast<size_t>(b)] = smooth_lead_depth_cap(
                lead_i, depth_cap, sparams.lead_cutoff, sparams.smooth_lead_cap);
        }
    }

    // 2. Per-slot pre-draft eligibility and effective K cap.
    int uncompacted_draft_slots = 0;
    for (int b = 0; b < n_slots; ++b) {
        const auto& s = slots[b];
        const int32_t max_k_pos = std::max<int32_t>(0, (s.max_model_len - 1) - s.next_pos);
        const int32_t max_k_gen = std::max<int32_t>(0, s.remaining_tokens - 1);
        int32_t k_own = (s.next_pos > 0)
            ? std::min<int32_t>(std::max<int32_t>(0, s.base_k_cap), std::min<int32_t>(max_k_pos, max_k_gen))
            : 0;
        if (k_own > 0) {
            uncompacted_draft_slots++;
        } else {
            plan.budget_zero_slots++;
        }

        if (eff_short_blk > 0 && k_own > eff_short_blk) {
            k_own = eff_short_blk;
        }

        int32_t k_eff = k_own;
        if (slot_compact_enabled && run_straggler && k_eff > 0) {
            if (plan.k_lead_cap[static_cast<size_t>(b)] <= 0) {
                k_eff = 0;
                plan.straggler_zero_slots++;
            }
        }

        plan.effective_k_cap[static_cast<size_t>(b)] = k_eff;
        if (k_eff > 0) {
            plan.draft_eligible[static_cast<size_t>(b)] = 1u;
            plan.eligible_slots++;
            if (k_eff > plan.max_k_eligible) plan.max_k_eligible = k_eff;
        }
    }

    plan.compacted_slots = std::max(0, uncompacted_draft_slots - plan.eligible_slots);
    plan.dspark_rows_before = uncompacted_draft_slots * kStandardDsparkBlk;
    const int eff_blk_after = (eff_short_blk > 0) ? eff_short_blk : kStandardDsparkBlk;
    plan.dspark_rows_after = plan.eligible_slots * eff_blk_after;
}

} // namespace ds41::predraft_p27d
