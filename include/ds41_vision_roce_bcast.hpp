#pragma once

// ============================================================================
// include/ds41_vision_roce_bcast.hpp — WH-10 Opt-In Registered-Buffer RoCE
//                                      Broadcast for Vision BF16 Features
//
// Replaces the Rank-0 GPU -> D2H -> CPU TCP -> Worker H2D bounce for VL chunk
// BF16 embeddings (`[num_rows, 5120] BF16`) with Direct-MR registered-buffer
// 1-hop RoCE broadcast (`GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP`) while
// keeping `positions` and monotonic `vision_chunk_seq` on the existing TCP
// control FIFO so CMD_VISION_CHUNK / CMD_FORWARD ordering is 100% preserved.
//
// Opt-in via `DS41_VISION_ROCE_BCAST=1` (default `0` for clean A/B). A switchless 4-ring has its own
// switch, `DS41_RING4_VISION_ROCE=1` (default `1` on ring4; set `0` for TCP): there the bytes go around
// the ring in both directions (`kRingFlagRing4Split`). Without it a ring keeps TCP, also when DS41_VISION_ROCE_BCAST=1.
// Three ranks (TP=3) have DS41_TP3_VISION_ROCE=1 (default `0`): rank 0 writes the bytes straight to ranks 1 and
// 2, one hop each. The other two switches do nothing there, and this one does nothing with four ranks.
// Transport state separates availability from health:
//   - Disabled / Unavailable / Over chunk budget -> Legacy TCP fallback
//   - Ready                                      -> Direct-MR RoCE broadcast
//   - Faulted (sticky ring fault / poisoned mesh)-> Coordinated fatal error
//
// Cancellation contract:
//   `ds41_engine_cancel(request_id)` acquires `engine->mu` (same lock held by
//   `ds41_engine_step_early`), so ordinary request cancellation finishes any
//   already-published collective cleanly without poisoning a healthy cluster
//   and discards the request at the next step boundary. Unrecoverable failures
//   after metadata publication trigger coordinated abort.
//
// Zero overhead and zero behavioral change on text-only requests.
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_vision_inject.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

namespace ds41::vision_roce {

inline constexpr bool     kDefaultVisionRoceBcast        = false;
inline constexpr bool     kDefaultRing4VisionRoce        = true;
inline constexpr uint32_t kVisionRoceWireMagic           = 0x56524331u; // "VRC1"
inline constexpr uint32_t kVisionRoceMaxRows             = 16384u;      // Matches CMD_VISION_CHUNK wire cap
inline constexpr uint32_t kVisionRoceMaxChunks                 = 64u;
inline constexpr uint32_t kVisionStagedForwardDeadlineMs       = 5000u;   // Bounded wait for RoCE staged/suspended CMD_FORWARD
inline constexpr uint32_t kVisionLegacyPayloadDeadlineMs       = 60000u;  // Bounded per-rank TCP receive budget for legacy vision payload
inline constexpr uint32_t kVisionLegacyStagedForwardDeadlineMs = 180000u; // Complete serialized 3-rank legacy fanout budget (3 * 60s)
inline constexpr size_t   kVisionRowBytesBf16            = static_cast<size_t>(ds41::kHiddenSize) * sizeof(uint16_t);

// Strict opt-in parser: only literal "1" enables; unset, "", "0", or invalid -> false.
inline bool vision_roce_bcast_enabled_from_str(const char* val) noexcept {
    if (!val || val[0] == '\0') return kDefaultVisionRoceBcast;
    return std::strcmp(val, "1") == 0;
}

inline bool env_vision_roce_bcast() noexcept {
    return vision_roce_bcast_enabled_from_str(std::getenv("DS41_VISION_ROCE_BCAST"));
}

// Default ON on ring4 (set 0/false/no/off to disable).
inline bool env_ring4_vision_roce() noexcept {
    return ds41::parse_bool_with_default(std::getenv("DS41_RING4_VISION_ROCE"), kDefaultRing4VisionRoce);
}

// Three ranks. Same strict parser: only literal "1" enables.
inline bool env_tp3_vision_roce() noexcept {
    return vision_roce_bcast_enabled_from_str(std::getenv("DS41_TP3_VISION_ROCE"));
}
inline constexpr bool tp3_vision_roce_applies(int world_size) noexcept { return world_size == 3; }

// The switch of a cluster that is not a ring4: three ranks have their own one.
inline bool env_vision_roce_mesh(int world_size) noexcept {
    return tp3_vision_roce_applies(world_size) ? env_tp3_vision_roce() : env_vision_roce_bcast();
}

// DS41_VISION_ROCE_BCAST also turns on local async staging (effective_local_vision_staging below).
// DS41_TP3_VISION_ROCE changes the transport and nothing else.
inline bool env_vision_local_staging(int world_size) noexcept {
    return !tp3_vision_roce_applies(world_size) && env_vision_roce_bcast();
}

// Which of the switches counts depends on the topology, and none acts on another's. `bcast_env` comes from
// env_vision_roce_mesh.
inline constexpr bool vision_roce_requested(bool bcast_env, bool ring4_env, bool is_ring4) noexcept {
    return is_ring4 ? ring4_env : bcast_env;
}

// Local async vision admission & pinned injection-plan staging gate:
// - When running in a multi-rank cluster, requires the negotiated/effective
//   `cluster_vision_roce_active` capability (automatically disabled on ring4
//   or when Direct-MR is unavailable) so ring4 never alters local vision
//   execution while feature broadcast falls back to TCP.
// - In standalone single-rank mode (no active cluster), follows `env_requested`.
inline constexpr bool effective_local_vision_staging(
    bool env_requested,
    bool cluster_active,
    bool cluster_vision_roce_active,
    bool is_ring4 = false
) noexcept {
    return cluster_active ? (env_requested && cluster_vision_roce_active && !is_ring4) : env_requested;
}

// Separates startup/config availability from runtime transport health (P1-2).
enum class VisionTransportState : uint32_t {
    Disabled    = 0u, // DS41_VISION_ROCE_BCAST=0 -> Legacy TCP
    Unavailable = 1u, // Requested, but RoCE Direct-MR unavailable / not agreed -> Legacy TCP
    Ready       = 2u, // Agreed and ring/mesh healthy -> RoCE (or TCP if over chunk budget)
    Faulted     = 3u, // Sticky ring fault or poisoned mesh -> Coordinated fatal error
};

// 16-byte POD control-plane header carried inside CMD_VISION_CHUNK when
// StepCmdHeader::prompt_total_len == kVisionRoceWireMagic (positions follow,
// BF16 feature bytes travel on the Direct-MR RoCE ring instead of TCP).
struct WireVisionRoceHeader {
    uint32_t magic           = kVisionRoceWireMagic;
    uint32_t total_bytes     = 0u;
    uint32_t chunk_cap_bytes = 0u;
    uint32_t num_chunks      = 0u;
};
static_assert(sizeof(WireVisionRoceHeader) == 16u, "WireVisionRoceHeader must be 16 bytes");
static_assert(std::is_trivially_copyable<WireVisionRoceHeader>::value,
              "WireVisionRoceHeader must be trivially copyable");

enum class VisionBcastMode : uint32_t {
    EmptyNoop   = 0u,
    FallbackTcp = 1u,
    Roce        = 2u,
    FatalError  = 3u,
};

enum class VisionBcastReason : uint32_t {
    Ok               = 0u,
    ZeroPayload      = 1u,
    FlagDisabled     = 2u,
    RoceUnavailable  = 3u,
    InvalidChunkCap  = 4u,
    ExceedsMaxChunks = 5u,
    ExceedsMaxBytes  = 6u,
    TransportFaulted = 7u,
};

struct VisionBcastPlan {
    VisionBcastMode   mode            = VisionBcastMode::FallbackTcp;
    VisionBcastReason reason          = VisionBcastReason::FlagDisabled;
    size_t            total_bytes     = 0u;
    size_t            chunk_cap_bytes = 0u;
    uint32_t          num_chunks      = 0u;

    bool use_roce() const noexcept { return mode == VisionBcastMode::Roce; }
    bool is_noop() const noexcept  { return mode == VisionBcastMode::EmptyNoop; }
    bool is_fatal() const noexcept { return mode == VisionBcastMode::FatalError; }

    size_t chunk_offset(uint32_t ci) const noexcept {
        if (ci >= num_chunks || chunk_cap_bytes == 0u) return total_bytes;
        const size_t off = static_cast<size_t>(ci) * chunk_cap_bytes;
        return (off < total_bytes) ? off : total_bytes;
    }

    size_t chunk_bytes(uint32_t ci) const noexcept {
        const size_t off = chunk_offset(ci);
        if (off >= total_bytes) return 0u;
        return std::min(chunk_cap_bytes, total_bytes - off);
    }
};

// State-aware deterministic planner separating availability from health (P1-2):
//   - Zero payload           -> EmptyNoop (unless never called)
//   - Faulted                -> FatalError (NEVER silently falls back to TCP!)
//   - Disabled / Unavailable -> FallbackTcp
//   - Ready                  -> Roce if within chunk budget, else FallbackTcp
inline VisionBcastPlan plan_vision_roce_bcast_bytes_state(
    size_t total_bytes,
    size_t slot_cap_bytes,
    VisionTransportState state,
    uint32_t max_chunks = kVisionRoceMaxChunks
) noexcept {
    VisionBcastPlan p{};
    p.total_bytes = total_bytes;
    if (total_bytes == 0u) {
        p.mode   = VisionBcastMode::EmptyNoop;
        p.reason = VisionBcastReason::ZeroPayload;
        return p;
    }
    if (state == VisionTransportState::Faulted) {
        p.mode   = VisionBcastMode::FatalError;
        p.reason = VisionBcastReason::TransportFaulted;
        return p;
    }
    if (state == VisionTransportState::Disabled) {
        p.mode   = VisionBcastMode::FallbackTcp;
        p.reason = VisionBcastReason::FlagDisabled;
        return p;
    }
    if (state == VisionTransportState::Unavailable) {
        p.mode   = VisionBcastMode::FallbackTcp;
        p.reason = VisionBcastReason::RoceUnavailable;
        return p;
    }
    if (slot_cap_bytes == 0u || max_chunks == 0u) {
        p.mode   = VisionBcastMode::FallbackTcp;
        p.reason = VisionBcastReason::InvalidChunkCap;
        return p;
    }
    if (total_bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        p.mode   = VisionBcastMode::FallbackTcp;
        p.reason = VisionBcastReason::ExceedsMaxBytes;
        return p;
    }

    const size_t eff_cap = std::min(slot_cap_bytes, static_cast<size_t>(std::numeric_limits<uint32_t>::max()));
    const size_t chunks = (total_bytes / eff_cap) + ((total_bytes % eff_cap) != 0u ? 1u : 0u);
    if (chunks == 0u || chunks > static_cast<size_t>(max_chunks)) {
        p.mode   = VisionBcastMode::FallbackTcp;
        p.reason = VisionBcastReason::ExceedsMaxChunks;
        return p;
    }

    p.mode            = VisionBcastMode::Roce;
    p.reason          = VisionBcastReason::Ok;
    p.chunk_cap_bytes = eff_cap;
    p.num_chunks      = static_cast<uint32_t>(chunks);
    return p;
}

inline VisionBcastPlan plan_vision_roce_bcast_rows_state(
    uint32_t num_rows,
    size_t row_bytes,
    size_t slot_cap_bytes,
    VisionTransportState state,
    uint32_t max_chunks = kVisionRoceMaxChunks
) noexcept {
    if (num_rows == 0u || row_bytes == 0u) {
        VisionBcastPlan p{};
        p.mode   = VisionBcastMode::EmptyNoop;
        p.reason = VisionBcastReason::ZeroPayload;
        return p;
    }
    if (state == VisionTransportState::Faulted) {
        VisionBcastPlan p{};
        p.mode   = VisionBcastMode::FatalError;
        p.reason = VisionBcastReason::TransportFaulted;
        return p;
    }
    if (num_rows > kVisionRoceMaxRows ||
        static_cast<size_t>(num_rows) > (std::numeric_limits<size_t>::max() / row_bytes)) {
        VisionBcastPlan p{};
        p.mode   = VisionBcastMode::FallbackTcp;
        p.reason = VisionBcastReason::ExceedsMaxBytes;
        return p;
    }
    const size_t total_bytes = static_cast<size_t>(num_rows) * row_bytes;
    return plan_vision_roce_bcast_bytes_state(total_bytes, slot_cap_bytes, state, max_chunks);
}

// Convenience wrappers for healthy states (Disabled / Unavailable / Ready).
inline VisionBcastPlan plan_vision_roce_bcast_bytes(
    size_t total_bytes,
    size_t slot_cap_bytes,
    bool flag_enabled,
    bool roce_available,
    uint32_t max_chunks = kVisionRoceMaxChunks
) noexcept {
    const VisionTransportState st = !flag_enabled
        ? VisionTransportState::Disabled
        : (roce_available ? VisionTransportState::Ready : VisionTransportState::Unavailable);
    return plan_vision_roce_bcast_bytes_state(total_bytes, slot_cap_bytes, st, max_chunks);
}

inline VisionBcastPlan plan_vision_roce_bcast_rows(
    uint32_t num_rows,
    size_t row_bytes,
    size_t slot_cap_bytes,
    bool flag_enabled,
    bool roce_available,
    uint32_t max_chunks = kVisionRoceMaxChunks
) noexcept {
    const VisionTransportState st = !flag_enabled
        ? VisionTransportState::Disabled
        : (roce_available ? VisionTransportState::Ready : VisionTransportState::Unavailable);
    return plan_vision_roce_bcast_rows_state(num_rows, row_bytes, slot_cap_bytes, st, max_chunks);
}

inline WireVisionRoceHeader make_wire_roce_header(const VisionBcastPlan& plan) noexcept {
    WireVisionRoceHeader hdr{};
    hdr.magic           = kVisionRoceWireMagic;
    hdr.total_bytes     = static_cast<uint32_t>(plan.total_bytes);
    hdr.chunk_cap_bytes = static_cast<uint32_t>(plan.chunk_cap_bytes);
    hdr.num_chunks      = plan.num_chunks;
    return hdr;
}

// Fail-closed worker-side validation of WireVisionRoceHeader against CMD_VISION_CHUNK
// row count and local ring slot capacity.
inline bool validate_wire_roce_header(
    const WireVisionRoceHeader& hdr,
    uint32_t num_rows,
    size_t row_bytes,
    size_t local_slot_cap_bytes,
    uint32_t max_chunks = kVisionRoceMaxChunks
) noexcept {
    if (hdr.magic != kVisionRoceWireMagic) return false;
    if (num_rows == 0u || num_rows > kVisionRoceMaxRows || row_bytes == 0u) return false;
    if (static_cast<size_t>(num_rows) > (std::numeric_limits<size_t>::max() / row_bytes)) return false;
    const size_t expected_bytes = static_cast<size_t>(num_rows) * row_bytes;
    if (expected_bytes == 0u || expected_bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    if (static_cast<size_t>(hdr.total_bytes) != expected_bytes) return false;
    if (hdr.chunk_cap_bytes == 0u || static_cast<size_t>(hdr.chunk_cap_bytes) > local_slot_cap_bytes) {
        return false;
    }
    const size_t cap = static_cast<size_t>(hdr.chunk_cap_bytes);
    const size_t expected_chunks = (expected_bytes / cap) + ((expected_bytes % cap) != 0u ? 1u : 0u);
    if (hdr.num_chunks == 0u || hdr.num_chunks > max_chunks ||
        static_cast<size_t>(hdr.num_chunks) != expected_chunks) {
        return false;
    }
    return true;
}

#ifdef __CUDACC__
// P0-3: Runtime-stream invalidation kernel launched before chunk 0 on workers.
static __global__ void ds41_vision_rx_begin_kernel(
    ds41::vision::VisionRxCompletion* __restrict__ comp,
    uint32_t expected_seq
) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && comp != nullptr) {
        comp->expected_seq  = expected_seq;
        comp->completed_seq = 0u;
        comp->status        = ds41::vision::kVisionRxPending;
        comp->reserved      = 0u;
    }
}

// P0-3: Runtime-stream completion kernel launched after the final chunk's wait + unpack on workers.
// Publishes `completed_seq = expected_seq` and `status = kVisionRxOk` ONLY if the ring remains healthy!
static __global__ void ds41_vision_rx_commit_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    ds41::vision::VisionRxCompletion* __restrict__ comp,
    uint32_t expected_seq
) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && comp != nullptr) {
        const bool ring_ok =
            (expected_seq != 0u) &&
            (ds == nullptr || ds->fault_cached == 0u) &&
            (ctrl != nullptr && ds41::comm::ds41_ring_load_fault_device(ctrl) == 0u);
        comp->expected_seq  = expected_seq;
        comp->completed_seq = ring_ok ? expected_seq : 0u;
        comp->status        = ring_ok ? ds41::vision::kVisionRxOk : ds41::vision::kVisionRxFault;
        comp->reserved      = 0u;
    }
}
#endif

// Host-side mirror of rt_vision_inject_mhc_kernel's fail-closed VisionRxCompletion guard (P0-3).
// Returns true iff injection ran; returns false and leaves `h4_out` completely untouched if the
// completion record is missing/pending/faulted/mismatched.
inline bool vision_inject_mhc_guarded_host(
    const uint16_t* vis_embeds_bf16,
    const uint32_t* chunk_rows,
    const uint32_t* embed_indices,
    uint16_t* h4_out,
    int K,
    int H,
    const ds41::vision::VisionRxCompletion* rx_comp,
    uint32_t rx_expected_seq
) noexcept {
    if (rx_comp != nullptr && !ds41::vision::vision_rx_completion_valid(*rx_comp, rx_expected_seq)) {
        return false;
    }
    if (!vis_embeds_bf16 || !chunk_rows || !embed_indices || !h4_out || K <= 0 || H <= 0) {
        return false;
    }
    for (int k = 0; k < K; ++k) {
        const uint32_t row  = chunk_rows[k];
        const uint32_t eidx = embed_indices[k];
        const uint16_t* src = vis_embeds_bf16 + static_cast<size_t>(eidx) * static_cast<size_t>(H);
        const size_t base   = static_cast<size_t>(row) * 4u * static_cast<size_t>(H);
        for (int s = 0; s < 4; ++s) {
            std::memcpy(h4_out + base + static_cast<size_t>(s) * static_cast<size_t>(H),
                        src, static_cast<size_t>(H) * sizeof(uint16_t));
        }
    }
    return true;
}

// Host-side multi-chunk Root-0 -> all workers (3 or 4 ranks) RoCE broadcast executor over GpuDirectRingControl.
// Mirrors ClusterMesh::ring_bcast_root0_bytes chunking, credit, and VisionRxCompletion semantics!
// When `pipeline_root_tx == true`, Rank 0 submits consecutive chunks back-to-back gated ONLY by
// 3-slot `ring_host_wait_send_credit` (matching production async GPU stream submission!) and waits
// for the final slot at the end, exercising real 3-slot wraparound concurrency under TSan.
// With three ranks every rank also releases every slot, the root right after its submit: it receives nothing.
inline bool ring_host_bcast_root0_bytes(
    ds41::comm::GpuDirectRingControl* ctrl,
    const uint8_t* src_root0,
    uint8_t* dst_worker,
    size_t total_bytes,
    size_t chunk_cap_bytes,
    uint32_t flags = ds41::comm::kRingFlagDefault,
    uint32_t timeout_ms = 5000u,
    uint32_t* chunks_executed_out = nullptr,
    bool pipeline_root_tx = false,
    ds41::vision::VisionRxCompletion* worker_comp_out = nullptr,
    uint32_t vision_seq = 0u
) noexcept {
    if (chunks_executed_out) *chunks_executed_out = 0u;
    if (worker_comp_out) {
        worker_comp_out->expected_seq  = vision_seq;
        worker_comp_out->completed_seq = 0u;
        worker_comp_out->status        = ds41::vision::kVisionRxPending;
        worker_comp_out->reserved      = 0u;
    }
    if (total_bytes == 0u) return true;
    if (!ctrl || chunk_cap_bytes == 0u ||
        !ds41::comm::ring_world_supported(static_cast<int>(ctrl->world_size)) ||
        ctrl->self_rank >= ctrl->world_size) {
        if (worker_comp_out) worker_comp_out->status = ds41::vision::kVisionRxFault;
        return false;
    }
    if (ds41::comm::ring_host_load_acquire_u32(&ctrl->fault) != 0u) {
        if (worker_comp_out) worker_comp_out->status = ds41::vision::kVisionRxFault;
        return false;
    }

    const int  world     = static_cast<int>(ctrl->world_size);
    const bool rx_credit = ds41::comm::ring_uses_rx_credit(world);
    const bool is_root = (ctrl->self_rank == 0u);
    if (is_root && !src_root0) return false;
    if (!is_root && !dst_worker) {
        if (worker_comp_out) worker_comp_out->status = ds41::vision::kVisionRxFault;
        return false;
    }

    const int pidx_from_root0 = is_root
        ? -1
        : ds41::comm::ring_peer_index(static_cast<int>(ctrl->self_rank), 0, world);

    uint32_t chunks = 0u;
    uint64_t pending_root_seqs[ds41::comm::kGpuDirectRingSlots]{0ull, 0ull, 0ull};
    uint32_t pending_root_cnt = 0u;
    for (size_t off = 0u; off < total_bytes; off += chunk_cap_bytes) {
        const size_t cnt = std::min(chunk_cap_bytes, total_bytes - off);
        uint64_t seq = 0ull;
        if (is_root) {
            if (!ds41::comm::ring_host_try_stage_and_submit_bytes(
                    ctrl, src_root0 + off,
                    ds41::comm::GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP,
                    static_cast<uint64_t>(cnt), flags, &seq)) {
                return false;
            }
            if (rx_credit) ds41::comm::ring_host_release_slot(ctrl, seq);
            if (!pipeline_root_tx) {
                if (!ds41::comm::ring_host_wait_slot(ctrl, seq, timeout_ms)) {
                    return false;
                }
            } else {
                pending_root_seqs[pending_root_cnt % ds41::comm::kGpuDirectRingSlots] = seq;
                ++pending_root_cnt;
            }
        } else {
            const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
            if (!ds41::comm::ring_host_wait_send_credit(ctrl, next_seq, timeout_ms)) {
                if (worker_comp_out) worker_comp_out->status = ds41::vision::kVisionRxFault;
                return false;
            }
            const ds41::comm::GpuDirectRingSlot& check_slot =
                ctrl->slots[ds41::comm::ring_slot_index(next_seq, ctrl->initial_seq)];
            if (cnt > check_slot.rx_capacity_bytes || !check_slot.rx_buf[pidx_from_root0]) {
                ds41::comm::ring_host_latch_fault_release_u32(&ctrl->fault, ds41::comm::kRingStatusInvalidBounds);
                if (worker_comp_out) worker_comp_out->status = ds41::vision::kVisionRxFault;
                return false;
            }
            if (!ds41::comm::ring_host_try_submit_slot(
                    ctrl, ds41::comm::GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP,
                    static_cast<uint64_t>(cnt), 1u, flags, &seq)) {
                if (worker_comp_out) worker_comp_out->status = ds41::vision::kVisionRxFault;
                return false;
            }
            if (!ds41::comm::ring_host_wait_slot(ctrl, seq, timeout_ms)) {
                if (worker_comp_out) worker_comp_out->status = ds41::vision::kVisionRxFault;
                return false;
            }
            const ds41::comm::GpuDirectRingSlot& done_slot =
                ctrl->slots[ds41::comm::ring_slot_index(seq, ctrl->initial_seq)];
            std::memcpy(dst_worker + off, done_slot.rx_buf[pidx_from_root0], cnt);
            if (rx_credit) ds41::comm::ring_host_release_slot(ctrl, seq);
        }
        ++chunks;
    }

    if (is_root && pipeline_root_tx && pending_root_cnt > 0u) {
        // Wait for the trailing <= 3 in-flight slots so Rank 0 observes any late transport fault.
        const uint32_t tail_n = std::min<uint32_t>(pending_root_cnt, ds41::comm::kGpuDirectRingSlots);
        for (uint32_t i = 0u; i < tail_n; ++i) {
            const uint64_t s = pending_root_seqs[(pending_root_cnt - tail_n + i) % ds41::comm::kGpuDirectRingSlots];
            if (!ds41::comm::ring_host_wait_slot(ctrl, s, timeout_ms)) {
                return false;
            }
        }
    }

    if (!is_root && worker_comp_out) {
        const bool ok = (vision_seq != 0u) && (ds41::comm::ring_host_load_acquire_u32(&ctrl->fault) == 0u);
        worker_comp_out->expected_seq  = vision_seq;
        worker_comp_out->completed_seq = ok ? vision_seq : 0u;
        worker_comp_out->status        = ok ? ds41::vision::kVisionRxOk : ds41::vision::kVisionRxFault;
    }

    if (chunks_executed_out) *chunks_executed_out = chunks;
    return ds41::comm::ring_host_load_acquire_u32(&ctrl->fault) == 0u;
}

} // namespace ds41::vision_roce
