#pragma once

// ============================================================================
// include/ds41_sync_opt.hpp — Opt-in 0-ULP host-GPU sync optimizations (A6/A7/A8)
//
// All switches default to 0 (off) for strict v0.8.0 parity and isolated ABBA:
//   - DS41_SYNC_OVERLAP_AUTOSEED=1   (A6): overlap K=0 auto_seed_dspark_win
//                                          behind ev_auto_seed_out_ + pinned
//                                          slot/pos staging.
//   - DS41_SYNC_ASYNC_CKPT=1         (A7): overlap deferred prompt-end ckpt 0
//                                          D2H on dedicated stream s_ckpt_
//                                          (never s_aux_) behind Step #1 draft,
//                                          with d_dspark_win_kv_ serialized via
//                                          stream_ D2D snapshot before ev_ckpt_ready_.
//   - DS41_SYNC_BATCH_PREFIX_SAMPLE=1 (A8): batch exact full-prompt prefix-cache
//                                          hit sampling into one
//                                          CMD_SAMPLE_FROM_HIDDEN_BATCH with
//                                          pinned output + single sync + single
//                                          allreduce_argmax.
// ============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace ds41::sync_opt {

inline bool parse_opt_in_flag(const char* v) noexcept {
    return (v != nullptr) && (std::strcmp(v, "1") == 0);
}

inline bool env_sync_overlap_autoseed() noexcept {
    return parse_opt_in_flag(std::getenv("DS41_SYNC_OVERLAP_AUTOSEED"));
}

inline bool env_sync_async_ckpt() noexcept {
    return parse_opt_in_flag(std::getenv("DS41_SYNC_ASYNC_CKPT"));
}

inline bool env_sync_batch_prefix_sample() noexcept {
    return parse_opt_in_flag(std::getenv("DS41_SYNC_BATCH_PREFIX_SAMPLE"));
}

// Opt-in (`DS41_DECODE_BLOCKING_SYNC=1`, default `0`): use `cudaEventBlockingSync`
// on targeted long decode/draft host output completion events (`ev_fwd_out_`,
// `ev_auto_seed_out_`, and `ev_decode_out_blocking_`) for A/B CPU-power testing
// without altering short inter-stream dependency events or default behavior.
inline bool env_decode_blocking_sync() noexcept {
    return parse_opt_in_flag(std::getenv("DS41_DECODE_BLOCKING_SYNC"));
}

inline constexpr unsigned decode_output_event_flags(
    bool blocking_sync,
    unsigned disable_timing_flag,
    unsigned blocking_sync_flag
) noexcept {
    return blocking_sync ? (disable_timing_flag | blocking_sync_flag) : disable_timing_flag;
}

// ----------------------------------------------------------------------------
// A6: Overlapped K=0 auto_seed_dspark_win eligibility predicate
// ----------------------------------------------------------------------------
inline constexpr bool should_overlap_auto_seed(
    bool env_enabled,
    bool auto_seed_dspark_win,
    int M,
    int max_seed_rows,
    bool do_head,
    bool skip_target_sample_eff,
    bool queue_c1,
    bool stage_seed,
    bool has_events_and_pinned,
    int world_size,
    bool ring_decode_ag_enabled,
    bool decode_direct_mr_enabled,
    bool has_check_queued_fault
) noexcept {
    if (!env_enabled || !auto_seed_dspark_win) return false;
    if (M <= 0 || max_seed_rows <= 0 || M > max_seed_rows) return false;
    if (!do_head || skip_target_sample_eff || queue_c1 || stage_seed) return false;
    if (!has_events_and_pinned) return false;
    if (world_size > 1 && !(ring_decode_ag_enabled && decode_direct_mr_enabled && has_check_queued_fault)) {
        return false;
    }
    return true;
}

// A vote of all ranks normally drains the ring first: it waits for the GPU stream and for every send. With
// `work_queued` that would also wait for the next draft or the DSpark seed, so the vote only probes the health of the
// ring. This needs host links that share no queue pair with the ring: SparkNet's host context, or Direct-MR.
inline constexpr bool vote_drains_ring(bool work_queued, bool sparknet_active, bool direct_mr_active) noexcept {
    return !(work_queued && (sparknet_active || direct_mr_active));
}

// ----------------------------------------------------------------------------
// A7: Dedicated s_ckpt_ async checkpoint pinned staging layout & FSM
// ----------------------------------------------------------------------------
struct AsyncCkptLayout {
    bool   valid = false;
    size_t ring_elems = 0u;
    size_t carry_elems = 0u;
    size_t hidden_elems = 0u;
    size_t tap_elems = 0u;
    size_t dspark_elems = 0u;
    int    dspark_num_layers = 0;

    size_t off_ring = 0u;
    size_t off_carry_ckv = 0u;
    size_t off_carry_cscore = 0u;
    size_t off_carry_pos = 0u;
    size_t off_last_hidden = 0u;
    size_t off_taps = 0u;
    size_t off_dspark_win = 0u;
    size_t total_bytes = 0u;
};

inline constexpr size_t align_up_64(size_t n) noexcept {
    return (n + 63u) & ~static_cast<size_t>(63u);
}

inline AsyncCkptLayout compute_async_ckpt_layout(
    int num_layers,
    int swa_window,
    int head_dim,
    int hidden_size,
    int num_taps,
    int dspark_num_layers
) noexcept {
    AsyncCkptLayout lay{};
    if (num_layers <= 0 || swa_window <= 0 || head_dim <= 0 || hidden_size <= 0 ||
        num_taps < 0 || dspark_num_layers < 0) {
        return lay;
    }
    constexpr size_t kMaxBytes = static_cast<size_t>(256u) * 1024u * 1024u; // sane 256 MiB ceiling
    const size_t ring_elems =
        static_cast<size_t>(num_layers) * static_cast<size_t>(swa_window) * static_cast<size_t>(head_dim);
    const size_t carry_elems = static_cast<size_t>(3u) * static_cast<size_t>(head_dim);
    const size_t hidden_elems = static_cast<size_t>(hidden_size);
    const size_t tap_elems = static_cast<size_t>(num_taps) * hidden_elems;
    const size_t dspark_elems =
        static_cast<size_t>(dspark_num_layers) * static_cast<size_t>(swa_window) * static_cast<size_t>(head_dim);

    size_t cur = 0u;
    auto push = [&](size_t bytes, size_t& out_off) noexcept -> bool {
        if (bytes > kMaxBytes) return false;
        const size_t aligned = align_up_64(cur);
        if (aligned < cur || bytes > kMaxBytes - aligned) return false;
        out_off = aligned;
        cur = aligned + bytes;
        return true;
    };

    if (!push(ring_elems * sizeof(uint16_t), lay.off_ring) ||
        !push(carry_elems * sizeof(float), lay.off_carry_ckv) ||
        !push(carry_elems * sizeof(float), lay.off_carry_cscore) ||
        !push(static_cast<size_t>(3u) * sizeof(int32_t), lay.off_carry_pos) ||
        !push(hidden_elems * sizeof(uint16_t), lay.off_last_hidden) ||
        !push(tap_elems * sizeof(uint16_t), lay.off_taps) ||
        !push(dspark_elems * sizeof(uint16_t), lay.off_dspark_win)) {
        return AsyncCkptLayout{};
    }

    lay.ring_elems = ring_elems;
    lay.carry_elems = carry_elems;
    lay.hidden_elems = hidden_elems;
    lay.tap_elems = tap_elems;
    lay.dspark_elems = dspark_elems;
    lay.dspark_num_layers = dspark_num_layers;
    lay.total_bytes = align_up_64(cur);
    lay.valid = (lay.total_bytes > 0u && lay.total_bytes <= kMaxBytes);
    return lay;
}

// Pure host-testable FSM tracking A7 pending async checkpoint lifecycle invariants.
struct AsyncCkptFsm {
    bool     active = false;
    int32_t  slot_id = -1;
    int32_t  seq_len = 0;
    bool     dspark_snapped_before_ready = false;
    uint64_t begun_count = 0u;
    uint64_t completed_count = 0u;
    uint64_t cancelled_count = 0u;

    // Returns true if an existing in-flight checkpoint must be joined before starting this one.
    bool needs_drain_before_begin() const noexcept { return active; }

    bool begin(int32_t slot, int32_t seq, bool snapped_dspark) noexcept {
        if (active || slot < 0 || seq <= 0) return false;
        active = true;
        slot_id = slot;
        seq_len = seq;
        dspark_snapped_before_ready = snapped_dspark;
        ++begun_count;
        return true;
    }

    bool finish() noexcept {
        if (!active) return false;
        active = false;
        slot_id = -1;
        seq_len = 0;
        dspark_snapped_before_ready = false;
        ++completed_count;
        return true;
    }

    bool cancel_if_matching(int32_t slot) noexcept {
        if (!active || slot_id != slot) return false;
        active = false;
        slot_id = -1;
        seq_len = 0;
        dspark_snapped_before_ready = false;
        ++cancelled_count;
        return true;
    }
};

// ----------------------------------------------------------------------------
// A8: Batched exact-prefix hit sampling bounds & wire framing
// ----------------------------------------------------------------------------
inline constexpr int kMaxBatchPrefixSampleRows = 64;

inline constexpr bool validate_batch_prefix_sample_count(uint32_t count, int max_slots) noexcept {
    return count >= 1u &&
           max_slots > 0 &&
           count <= static_cast<uint32_t>(kMaxBatchPrefixSampleRows) &&
           count <= static_cast<uint32_t>(max_slots);
}

inline constexpr int batch_prefix_sample_chunk_size(
    int remaining,
    int max_batch_tokens,
    int logits_buf_rows,
    int decode_graph_max_m
) noexcept {
    if (remaining <= 0) return 0;
    int cap = kMaxBatchPrefixSampleRows;
    if (max_batch_tokens > 0 && max_batch_tokens < cap) cap = max_batch_tokens;
    if (logits_buf_rows > 0 && logits_buf_rows < cap) cap = logits_buf_rows;
    if (decode_graph_max_m > 0 && decode_graph_max_m < cap) cap = decode_graph_max_m;
    if (cap <= 0) return 0;
    return (remaining < cap) ? remaining : cap;
}

// One hit has nothing to share a command or a sync with and stays on the one-slot path. A grammar
// mask covers one slot, so any masked hit keeps the whole step there.
inline constexpr bool use_batch_prefix_sample(bool enabled, int exact_hits, bool any_grammar) noexcept {
    return enabled && exact_hits >= 2 && !any_grammar;
}

// Per-row wire payload bytes in CMD_SAMPLE_FROM_HIDDEN_BATCH:
//   int32_t slot_id (4 B) + int32_t position (4 B) + WireSampleParams (24 B) = 32 B/row.
inline constexpr size_t kBatchPrefixSampleWireRowBytes = 32u;

inline constexpr size_t batch_prefix_sample_payload_bytes(uint32_t count) noexcept {
    return static_cast<size_t>(count) * kBatchPrefixSampleWireRowBytes;
}

// Fold A8 into StartupAgreement::binary_digest_u64 ONLY when enabled.
// Off adds no A8-specific contribution to the startup digest.
inline uint64_t fold_batch_prefix_sample_startup_agreement(
    uint64_t binary_digest_u64,
    bool enabled
) noexcept {
    if (!enabled) return binary_digest_u64;
    constexpr uint8_t kTag[4] = {'S', 'P', 'B', '1'};
    uint64_t h = binary_digest_u64;
    for (uint8_t b : kTag) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

// Fold A7 into StartupAgreement::binary_digest_u64 ONLY when enabled.
// Off adds no A7-specific contribution to the startup digest.
inline uint64_t fold_async_ckpt_startup_agreement(
    uint64_t binary_digest_u64,
    bool enabled
) noexcept {
    if (!enabled) return binary_digest_u64;
    constexpr uint8_t kTag[4] = {'A', 'C', 'K', '1'};
    uint64_t h = binary_digest_u64;
    for (uint8_t b : kTag) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

// Fold A6 into StartupAgreement::binary_digest_u64 ONLY when enabled, so that a cluster in which only
// some ranks overlap the seeding stops at startup. Off adds nothing to the startup digest.
inline uint64_t fold_overlap_autoseed_startup_agreement(
    uint64_t binary_digest_u64,
    bool enabled
) noexcept {
    if (!enabled) return binary_digest_u64;
    constexpr uint8_t kTag[4] = {'A', 'S', 'D', '1'};
    uint64_t h = binary_digest_u64;
    for (uint8_t b : kTag) {
        h ^= static_cast<uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace ds41::sync_opt
