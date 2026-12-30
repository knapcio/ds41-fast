#pragma once

#include "ds41_config.h"
#include "ds41_kv_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

namespace ds41::multislot_sync {

// ============================================================================
// Multi-slot decode synchronization fixes (A1 + A3):
//   A1 (`DS41_DSPARK_PROLOGUE_COMMIT_FIX`): Keep `pending_batch_win_commit_`
//      armed across `draft_dspark_block` entry so P17F folds it into the
//      coalesced metadata slab and captured DSpark graph prologue, while
//      preserving full safety flushes on prefill seeds, cache misses,
//      non-prologue fallbacks, C1 queueing, forward, checkpoint, restore,
//      prefix resume, and prefill slice resume.
//   A3 (`DS41_KV_BATCH_SNAPSHOT`, default ON since v0.11.0): Collapse
//      `B_snap > 1` per-slot speculative KV snapshots (`6 * B_snap` CUDA calls
//      + `B_snap` pageable stack H2Ds) into a single fused batch kernel with
//      by-value POD metadata.
//
// Master opt-in knob: `DS41_MULTISLOT_SYNC_OPT=1` (default 0; enables A1 alongside
// default-ON A3). Explicit per-feature env vars (`0` or `1`) override for
// isolated ABBA validation (e.g. `DS41_KV_BATCH_SNAPSHOT=0` disables A3 even when
// `DS41_MULTISLOT_SYNC_OPT=1`).
// ============================================================================

inline bool parse_env_bool_default_off(const char* val) noexcept {
    if (!val || val[0] == '\0') return false;
    return std::atoi(val) != 0;
}

inline bool parse_env_bool_default_on(const char* val) noexcept {
    if (!val || val[0] == '\0') return true;
    return std::strcmp(val, "1") == 0;
}

inline bool parse_opt_flag(const char* specific_val, const char* master_val) noexcept {
    if (specific_val && specific_val[0] != '\0') {
        return std::atoi(specific_val) != 0;
    }
    if (master_val && master_val[0] != '\0') {
        return std::atoi(master_val) != 0;
    }
    return false;
}

inline bool env_multislot_sync_opt() noexcept {
    return parse_env_bool_default_off(std::getenv("DS41_MULTISLOT_SYNC_OPT"));
}

inline bool env_dspark_prologue_commit_fix() noexcept {
    return parse_opt_flag(
        std::getenv("DS41_DSPARK_PROLOGUE_COMMIT_FIX"),
        std::getenv("DS41_MULTISLOT_SYNC_OPT"));
}

inline bool env_kv_batch_snapshot() noexcept {
    return parse_env_bool_default_on(std::getenv("DS41_KV_BATCH_SNAPSHOT"));
}

inline bool env_kv_solo_prep() noexcept {
    const char* v = std::getenv("DS41_KV_SOLO_PREP");
    return v && std::strcmp(v, "1") == 0;
}

// DS41_KV_SOLO_PREP: in a step of one chat on four ranks, the snapshot of its slot, and the copies of a fork beside it, take
// one launch each. The memory is the same afterwards, so the ranks do not have to agree.
constexpr bool solo_prep(bool enabled, int world_size, bool batch_snapshot, size_t snapshots, bool one_chat) noexcept {
    return enabled && world_size == 4 && batch_snapshot && snapshots == 1u && one_chat;
}

// Do all rows of a step belong to `slot` or to its forks? A worker sees only the rows.
inline bool rows_of_one_chat(const int32_t* slots, size_t rows, int32_t slot, const int32_t* forks, int num_forks) noexcept {
    return std::all_of(slots, slots + rows, [&](int32_t s) {
        return s == slot || std::find(forks, forks + num_forks, s) != forks + num_forks;
    });
}

// Three carry arrays and at most one partial page per source, including both optional shadows.
struct ForkCopies {
    struct Span {
        uint32_t* dst;
        const uint32_t* src;
        int words;
    };
    static constexpr int capacity = 3 + 4 * kNumKvSources;
    Span spans[capacity]; // only the first `count` are set
    int count = 0;

    bool add(void* dst, const void* src, size_t bytes) noexcept {
        if (count == capacity || !bytes || bytes % 4 || bytes / 4 > INT32_MAX) return false;
        spans[count++] = {static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src), int(bytes / 4)};
        return true;
    }
};
static_assert(std::is_trivially_copyable_v<ForkCopies> && sizeof(ForkCopies) <= 512);

inline bool env_multislot_sync_stats() noexcept {
    return parse_env_bool_default_off(std::getenv("DS41_MULTISLOT_SYNC_STATS"));
}

// Immutable startup snapshot of A1 + A3 toggles for reproducible qualification.
struct RuntimeConfig {
    bool prologue_commit_fix = false;
    bool kv_batch_snapshot   = true;

    static RuntimeConfig from_env() noexcept {
        RuntimeConfig cfg{};
        cfg.prologue_commit_fix = env_dspark_prologue_commit_fix();
        cfg.kv_batch_snapshot   = env_kv_batch_snapshot();
        return cfg;
    }
};

// ============================================================================
// A1: Pending DSpark Seed vs Deferred Batch Window Commit Policy & Telemetry
// ============================================================================

struct DsparkPendingState {
    bool prefill_seed = false;       // pending_dspark_seed_
    bool batch_prefill_seed = false; // !pending_batch_seed_slots_.empty()
    bool batch_win_commit = false;   // pending_batch_win_commit_

    constexpr bool has_prefill_seed() const noexcept {
        return prefill_seed || batch_prefill_seed;
    }
    constexpr bool has_any() const noexcept {
        return has_prefill_seed() || batch_win_commit;
    }
};

struct DsparkDraftEntryAction {
    bool flush_all_at_entry = false;
    bool keep_win_commit_for_prologue = false;
    bool reject_c1_queueing = false;
};

constexpr DsparkDraftEntryAction decide_dspark_draft_entry(
    const DsparkPendingState& st,
    bool prologue_commit_fix_enabled
) noexcept {
    DsparkDraftEntryAction act{};
    act.reject_c1_queueing = st.has_any();
    if (!st.has_any()) return act;
    if (!prologue_commit_fix_enabled) {
        act.flush_all_at_entry = true;
        return act;
    }
    if (st.has_prefill_seed()) {
        // Flush all pending state in chronological order when a prefill seed is present.
        act.flush_all_at_entry = true;
        return act;
    }
    act.keep_win_commit_for_prologue = st.batch_win_commit;
    return act;
}

enum class BatchWinFlushReason : uint8_t {
    OutsideDraft = 0,
    DraftEntry = 1,
    DraftMiss = 2,
    DraftNonPrologue = 3,
};

struct MultislotSyncStats {
    uint64_t a1_deferred_commits_requested = 0;
    uint64_t a1_staged_seed_used = 0;
    uint64_t a1_eager_flushed_at_entry = 0;
    uint64_t a1_flushed_on_miss = 0;
    uint64_t a1_flushed_non_prologue = 0;
    uint64_t a1_flushed_outside_draft = 0;
    uint64_t a1_graph_prologue_consumed = 0;
    uint64_t a1_invalidated_before_flush = 0;
    uint64_t a1_inflight_invalidated_on_err = 0;
    uint64_t a3_batched_snapshot_calls = 0;
    uint64_t a3_batched_snapshot_slots = 0;
    uint64_t a3_legacy_snapshot_calls = 0;

    void record_batch_win_flush(BatchWinFlushReason reason) noexcept {
        switch (reason) {
            case BatchWinFlushReason::DraftEntry:       ++a1_eager_flushed_at_entry; break;
            case BatchWinFlushReason::DraftMiss:        ++a1_flushed_on_miss; break;
            case BatchWinFlushReason::DraftNonPrologue: ++a1_flushed_non_prologue; break;
            case BatchWinFlushReason::OutsideDraft:
            default:                                    ++a1_flushed_outside_draft; break;
        }
    }

    uint64_t a1_total_resolved() const noexcept {
        return a1_eager_flushed_at_entry +
               a1_flushed_on_miss +
               a1_flushed_non_prologue +
               a1_flushed_outside_draft +
               a1_graph_prologue_consumed +
               a1_invalidated_before_flush;
    }
};

// Fail-closed startup digest fold for A1. When A1 is off (default), no A1-specific
// digest tag is folded. When A1 is on,
// all TP4 ranks must agree on A1 plus every effective policy that determines
// early-seed eligibility, coalesced P17F prologue selection, commit bucket
// size, sharded main_proj collectives, and dense FP4 readiness.
struct A1StartupAgreementConfig {
    bool prologue_commit_fix_on = false;
    bool p17f_fast_on = false;
    bool dspark_ring_graph_on = false;
    bool dspark_graph_on = false;
    bool tc_decode_gemv_on = false;
    bool dspark_win_kv_on = false;
    bool shard_main_proj_on = false;
    bool dspark_dense_fp4_want = false;
    bool dspark_dense_fp4_ready = false;
    bool defer_dspark_seed_on = false;
    bool dspark_mtp2_demand_prune_on = false;
    bool graph_ring_argmax_on = false;
    uint32_t early_work_effective_mask = 0u;
    int32_t c16_short_blk = 0;
};

inline uint64_t fold_a1_startup_agreement(
    uint64_t digest,
    const A1StartupAgreementConfig& cfg
) noexcept {
    if (!cfg.prologue_commit_fix_on) return digest;
    auto mix_u32 = [&](uint32_t v) noexcept {
        for (int shift = 0; shift < 32; shift += 8) {
            digest ^= static_cast<uint64_t>((v >> shift) & 0xFFu);
            digest *= 1099511628211ULL;
        }
    };
    const uint32_t flags = 0x41310000u |
        (cfg.p17f_fast_on ? (1u << 0) : 0u) |
        (cfg.dspark_ring_graph_on ? (1u << 1) : 0u) |
        (cfg.dspark_graph_on ? (1u << 2) : 0u) |
        (cfg.tc_decode_gemv_on ? (1u << 3) : 0u) |
        (cfg.dspark_win_kv_on ? (1u << 4) : 0u) |
        (cfg.shard_main_proj_on ? (1u << 5) : 0u) |
        (cfg.dspark_dense_fp4_want ? (1u << 6) : 0u) |
        (cfg.dspark_dense_fp4_ready ? (1u << 7) : 0u) |
        (cfg.defer_dspark_seed_on ? (1u << 8) : 0u) |
        (cfg.dspark_mtp2_demand_prune_on ? (1u << 9) : 0u) |
        (cfg.graph_ring_argmax_on ? (1u << 10) : 0u);
    mix_u32(flags);
    // Only bits 0, 1 and 4 (kEngramL14 | kDsparkSeed | kSeedWide) affect collective schedules;
    // bits 2..3 (kL1GapL2 | kSeamL2) are local prefetch hints.
    mix_u32(cfg.early_work_effective_mask & 0x13u);
    mix_u32(static_cast<uint32_t>(cfg.c16_short_blk));
    return digest;
}

// Unconditional startup agreement for DS41_DEFER_DSPARK_SEED (independent of A1).
// Leaves the incoming digest unchanged at the default (`defer_dspark_seed_on == true`)
// with no extra tag, and folds a distinct tag when explicitly disabled so
// mixed ranks fail closed instead of issuing mismatched prompt-end collectives.
inline uint64_t fold_defer_dspark_seed_agreement(
    uint64_t digest,
    bool defer_dspark_seed_on
) noexcept {
    if (defer_dspark_seed_on) return digest;
    constexpr uint32_t tag = 0x44534545u; // "DSEE"
    for (int shift = 0; shift < 32; shift += 8) {
        digest ^= static_cast<uint64_t>((tag >> shift) & 0xFFu);
        digest *= 1099511628211ULL;
    }
    return digest;
}

// Unconditional startup agreement for DS41_DSPARK_FAST_P17F (independent of A1).
// Leaves the digest unchanged at the default (`p17f_fast_on == true`), and folds a
// distinct tag when disabled so ranks cannot disagree on deferred vs eager verify commits.
inline uint64_t fold_dspark_fast_p17f_agreement(
    uint64_t digest,
    bool p17f_fast_on
) noexcept {
    if (p17f_fast_on) return digest;
    constexpr uint32_t tag = 0x50313746u; // "P17F"
    for (int shift = 0; shift < 32; shift += 8) {
        digest ^= static_cast<uint64_t>((tag >> shift) & 0xFFu);
        digest *= 1099511628211ULL;
    }
    return digest;
}

// Unconditional startup agreement for runtime collective-schedule flags that can
// alter TP4 collective participation or comm_seq_ independently of A1:
//   - early_work_effective_mask (may drop kDsparkSeed under TC GEMV / dense FP4)
//   - graph_engram_split_on (selects host allgather vs GPU-ring allgather on L14)
//   - graph_ring_argmax_on (selects GPU-ring argmax vs host allreduce_argmax)
//   - cuda_graph_on (determines graph capture/replay vs eager collective schedule)
struct RuntimeCollectiveAgreeConfig {
    bool defer_dspark_seed_on = true;
    bool p17f_fast_on = true;
    uint32_t early_work_effective_mask = 0u;
    bool graph_engram_split_on = false;
    bool graph_ring_argmax_on = true;
    bool cuda_graph_on = true;
    bool dspark_graph_on = true;
    bool dspark_ring_graph_on = true;
    bool dspark_mtp2_demand_prune_on = true;
    int32_t dspark_mk_int8_tristate = -1; // -1=unset, 0=off, 1=explicit on
    bool dspark_mk_int8_ready = false;
    bool dspark_direct_mr_on = true;
    bool dspark_dense_fp4_want = false;
    bool dspark_dense_fp4_ready = false;
    bool tc_decode_gemv_on = true;
    bool decode_fused_on = true;
    int32_t c16_short_blk = 0;
};

inline uint64_t fold_runtime_collective_agreement(
    uint64_t digest,
    const RuntimeCollectiveAgreeConfig& cfg
) noexcept {
    digest = fold_defer_dspark_seed_agreement(digest, cfg.defer_dspark_seed_on);
    digest = fold_dspark_fast_p17f_agreement(digest, cfg.p17f_fast_on);
    auto mix_u32 = [&](uint32_t v) noexcept {
        for (int shift = 0; shift < 32; shift += 8) {
            digest ^= static_cast<uint64_t>((v >> shift) & 0xFFu);
            digest *= 1099511628211ULL;
        }
    };
    const uint32_t mk_tri_enc =
        (cfg.dspark_mk_int8_tristate < 0) ? 0u : ((cfg.dspark_mk_int8_tristate == 0) ? 1u : 2u);
    const uint32_t flags = 0x52430000u | // "RC\0\0", low 16 bits reserved for flags
        (cfg.graph_engram_split_on ? (1u << 0) : 0u) |
        (cfg.graph_ring_argmax_on ? (1u << 1) : 0u) |
        (cfg.cuda_graph_on ? (1u << 2) : 0u) |
        (cfg.dspark_graph_on ? (1u << 3) : 0u) |
        (cfg.dspark_ring_graph_on ? (1u << 4) : 0u) |
        (cfg.dspark_mtp2_demand_prune_on ? (1u << 5) : 0u) |
        /* bit 6 reserved */
        (cfg.dspark_dense_fp4_want ? (1u << 7) : 0u) |
        (cfg.dspark_dense_fp4_ready ? (1u << 8) : 0u) |
        (cfg.dspark_direct_mr_on ? (1u << 9) : 0u) |
        ((mk_tri_enc & 3u) << 10) |
        (cfg.dspark_mk_int8_ready ? (1u << 12) : 0u) |
        (cfg.tc_decode_gemv_on ? (1u << 13) : 0u) |
        (cfg.decode_fused_on ? (1u << 14) : 0u);
    mix_u32(flags);
    // Only bits 0, 1 and 4 (kEngramL14 | kDsparkSeed | kSeedWide) affect collective schedules;
    // bits 2..3 (kL1GapL2 | kSeamL2) are local prefetch hints.
    mix_u32(cfg.early_work_effective_mask & 0x13u);
    mix_u32(static_cast<uint32_t>(cfg.c16_short_blk));
    return digest;
}

// ============================================================================
// A3: Batched Speculative KV Snapshot Metadata Packing (0-ULP Exact)
// ============================================================================

inline constexpr int kMaxBatchSnapSlots = kMaxActiveRequests; // Matches kMaxActiveRequests (64); 772 B by-value kernel arg

struct SpecSnapshotSlotDesc {
    int32_t slot_id = -1;
    int32_t base_pos = 0;
    int32_t snap_cnt = 0;
};

struct SpecSnapshotBatchMeta {
    int32_t count = 0;
    SpecSnapshotSlotDesc items[kMaxBatchSnapSlots]{};
};

static_assert(std::is_trivially_copyable<SpecSnapshotBatchMeta>::value,
              "SpecSnapshotBatchMeta must be trivially copyable for by-value CUDA launch");
static_assert(sizeof(SpecSnapshotBatchMeta) <= 1024u,
              "SpecSnapshotBatchMeta must stay compact (< 1 KiB)");

struct SpecSnapshotSlotPlan {
    int32_t slot_id = -1;
    int32_t base_pos = 0;
    int32_t snap_cnt = 0;
    int32_t last_k = 0;
};

// Validates all inputs upfront (fail-closed) and packs deduplicated per-slot
// snapshot descriptors into `out_plan` (`out_count <= count`). If a slot appears
// more than once, retains `max(snap_cnt)` for ring copy coverage and the final
// `max_draft_k` for host `slot_snap_k_` parity with the sequential loop.
inline bool pack_spec_snapshot_plan_fixed(
    const int32_t* slot_ids,
    const int32_t* max_draft_ks,
    int count,
    int max_slots,
    const int* slot_seq_lens,
    SpecSnapshotSlotPlan* out_plan,
    int out_cap,
    int& out_count
) noexcept {
    out_count = 0;
    if (count == 0) return true;
    if (count < 0 || !slot_ids || !max_draft_ks || !slot_seq_lens ||
        !out_plan || out_cap <= 0 || max_slots <= 0 || max_slots > 128) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        const int s = slot_ids[i];
        const int k = max_draft_ks[i];
        if (s < 0 || s >= max_slots || k < 0 || k > kv_layout::kMaxCopyK) {
            return false;
        }
    }
    int16_t slot_to_idx[128];
    for (int i = 0; i < max_slots; ++i) slot_to_idx[i] = -1;
    for (int i = 0; i < count; ++i) {
        const int32_t s = slot_ids[i];
        const int32_t k = max_draft_ks[i];
        const int32_t base_pos = static_cast<int32_t>(slot_seq_lens[s]);
        const int32_t snap_cnt = std::min<int32_t>(kv_layout::kMaxSpecSnapRing, k + 1);
        const int existing = static_cast<int>(slot_to_idx[s]);
        if (existing < 0) {
            if (out_count >= out_cap) return false;
            slot_to_idx[s] = static_cast<int16_t>(out_count);
            out_plan[out_count++] = SpecSnapshotSlotPlan{s, base_pos, snap_cnt, k};
        } else {
            auto& dst = out_plan[existing];
            if (snap_cnt > dst.snap_cnt) dst.snap_cnt = snap_cnt;
            dst.last_k = k;
        }
    }
    return true;
}

inline bool build_spec_snapshot_plan(
    const int32_t* slot_ids,
    const int32_t* max_draft_ks,
    int count,
    int max_slots,
    const int* slot_seq_lens,
    std::vector<SpecSnapshotSlotPlan>& out_plan
) {
    out_plan.clear();
    if (count == 0) return true;
    if (count < 0 || !slot_ids || !max_draft_ks || !slot_seq_lens || max_slots <= 0) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        const int s = slot_ids[i];
        const int k = max_draft_ks[i];
        if (s < 0 || s >= max_slots || k < 0 || k > kv_layout::kMaxCopyK) {
            return false;
        }
    }
    out_plan.reserve(static_cast<size_t>(std::min(count, max_slots)));
    std::vector<int32_t> slot_to_idx(static_cast<size_t>(max_slots), -1);
    for (int i = 0; i < count; ++i) {
        const int32_t s = slot_ids[i];
        const int32_t k = max_draft_ks[i];
        const int32_t base_pos = static_cast<int32_t>(slot_seq_lens[s]);
        const int32_t snap_cnt = std::min<int32_t>(kv_layout::kMaxSpecSnapRing, k + 1);
        const int existing = slot_to_idx[static_cast<size_t>(s)];
        if (existing < 0) {
            slot_to_idx[static_cast<size_t>(s)] = static_cast<int32_t>(out_plan.size());
            out_plan.push_back(SpecSnapshotSlotPlan{s, base_pos, snap_cnt, k});
        } else {
            auto& dst = out_plan[static_cast<size_t>(existing)];
            if (snap_cnt > dst.snap_cnt) dst.snap_cnt = snap_cnt;
            dst.last_k = k;
        }
    }
    return true;
}

inline SpecSnapshotBatchMeta pack_spec_snapshot_chunk(
    const SpecSnapshotSlotPlan* plan,
    int offset,
    int total_count
) noexcept {
    SpecSnapshotBatchMeta meta{};
    if (!plan || offset < 0 || offset >= total_count) return meta;
    const int n = std::min(kMaxBatchSnapSlots, total_count - offset);
    meta.count = n;
    for (int i = 0; i < n; ++i) {
        const auto& p = plan[offset + i];
        meta.items[i] = SpecSnapshotSlotDesc{p.slot_id, p.base_pos, p.snap_cnt};
    }
    return meta;
}

} // namespace ds41::multislot_sync
