#pragma once

// ============================================================================
// include/ds41_engram_ingraph.hpp — Idea #2: In-Graph Device-Polled Engram Wait
//
// Eliminates the 3-segment CUDA graph split (`Seg A -> host wait/H2D/dequant ->
// Seg B -> host wait/H2D/dequant -> Seg C`) in `29_decode_forward.cuh` by
// publishing each layer's 264B raw MXFP8+UE8M0 rows directly into a
// double-buffered pinned+mapped slot with a monotonic release sequence and an
// explicit terminal ERROR/ABORT sentinel.
//
// Safety contract (fail-closed, zero hangs):
//   1. Every 64-bit `state_seq` word packs `(seq << 2) | status`:
//        0 = kPending, 1 = kReady, 2 = kError, 3 = kTimeout.
//      Monotonic `seq >= 1` prevents any ABA / stale-slot read across wraps.
//   2. Double-buffered slots (`slot_idx = seq & 1u`) isolate step `t` from
//      step `t-1` and `t+1`. Host/worker never overwrites a slot while in use.
//   3. On ANY producer failure (NVMe, RoCE, cancel, L1->L14 cascade), the
//      worker publishes `pack_state(seq, SlotStatus::kError)` immediately so
//      the GPU wait kernel exits cleanly and records `kFaultError`.
//   4. Even if a producer hangs completely, the GPU wait kernel enforces a
//      bounded `%globaltimer` timeout (`DS41_ENGRAM_WAIT_TIMEOUT_MS`, default
//      5000 ms), exits cleanly, records `kFaultTimeout`, and the dequant kernel
//      zero-fills output so downstream kernels never read uninitialized memory.
//   5. Host checks both producer status and device fault flags after stream
//      sync and fails closed (poisons cluster, returns false) before any token
//      is emitted.
//   6. Strictly opt-in (`DS41_ENGRAM_INGRAPH_WAIT=1`, default `0`).
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::engram_ingraph {

inline constexpr int      kNumLayers       = 2;    // L1 (0), L14 (1)
inline constexpr int      kNumSlots        = 2;    // Double-buffered ping-pong slots
inline constexpr int      kMaxM            = 96;   // Matches kDecodeGraphMaxM
inline constexpr int      kRowsPerToken    = 24;   // kEngramRowsPerLayer (3 n-grams x 8 heads)
inline constexpr size_t   kRowBytes        = 264u; // 256 FP8 + 8 UE8M0
inline constexpr size_t   kHeadDim         = 256u; // kEngramHeadDim
inline constexpr size_t   kSlotMaxRows     = static_cast<size_t>(kMaxM) * static_cast<size_t>(kRowsPerToken); // 2304
inline constexpr size_t   kSlotRawBytes    = kSlotMaxRows * kRowBytes; // 608,256 B
inline constexpr size_t   kSlotStrideBytes = (kSlotRawBytes + 4095u) & ~size_t(4095u); // 610,304 B (4 KiB aligned)

inline constexpr uint32_t kFaultNone        = 0u;
inline constexpr uint32_t kFaultError       = 1u; // Producer published terminal kError sentinel
inline constexpr uint32_t kFaultTimeout     = 2u; // Device %globaltimer exceeded timeout_ns
inline constexpr uint32_t kFaultInvalidArgs = 3u; // Invalid sequence or null slot

inline constexpr uint64_t kDefaultTimeoutMs = 5000ULL;
inline constexpr uint64_t kMinTimeoutMs     = 1ULL;
inline constexpr uint64_t kMaxTimeoutMs     = 60000ULL;

// Startup agreement digest tag folded ONLY when DS41_ENGRAM_INGRAPH_WAIT=1
// so default=0 preserves byte-identical startup digest with stock v0.8.0.
inline constexpr uint32_t kStartupDigestTag = 0x49475731u; // "IGW1"
inline constexpr uint64_t kFaultAgreeTag    = 0x4947464147524545ULL; // "IGFAGREE"
inline constexpr uint64_t kMaxSeq           = (1ULL << 62u) - 1ULL;

#if defined(__CUDACC__)
#define DS41_ENGRAM_IG_HD __host__ __device__
#else
#define DS41_ENGRAM_IG_HD
#endif

enum class SlotStatus : uint8_t {
    kPending = 0u,
    kReady   = 1u,
    kError   = 2u,
    kTimeout = 3u,
};

DS41_ENGRAM_IG_HD inline constexpr uint64_t next_seq(uint64_t cur) noexcept {
    return (cur >= kMaxSeq) ? 1ULL : (cur + 1ULL);
}

DS41_ENGRAM_IG_HD inline constexpr uint64_t pack_state(uint64_t seq, SlotStatus st) noexcept {
    return ((seq & kMaxSeq) << 2u) | (static_cast<uint64_t>(st) & 3ULL);
}

DS41_ENGRAM_IG_HD inline constexpr uint64_t unpack_seq(uint64_t word) noexcept {
    return (word >> 2u) & kMaxSeq;
}

DS41_ENGRAM_IG_HD inline constexpr SlotStatus unpack_status(uint64_t word) noexcept {
    return static_cast<SlotStatus>(word & 3ULL);
}

DS41_ENGRAM_IG_HD inline constexpr uint32_t slot_index_for_seq(uint64_t seq) noexcept {
    return static_cast<uint32_t>(seq & static_cast<uint64_t>(kNumSlots - 1));
}

// Host-side atomic CAS publication: only transitions `pack_state(seq, kPending)` -> `new_status`.
// Prevents a late worker finishing after cancellation/timeout from overwriting a terminal `kError`
// sentinel back to `kReady`. Returns true if this caller won the transition.
inline bool cas_publish_state_host(uint64_t* state_seq_ptr, uint64_t seq, SlotStatus new_status) noexcept {
    if (!state_seq_ptr || seq == 0ULL) return false;
    uint64_t expected = pack_state(seq, SlotStatus::kPending);
    const uint64_t desired = pack_state(seq, new_status);
    return __atomic_compare_exchange_n(
        state_seq_ptr, &expected, desired, /*weak=*/false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}

// P0.1: Select actual raw 264B source pointer for legacy `fetch_rows_impl` consumer when the
// producer gathered into a mapped double-buffered slot for `gathered_ingraph_seq`.
inline const uint8_t* select_legacy_raw_base(
    uint64_t gathered_ingraph_seq,
    const uint8_t* mapped_raw_slots,
    const uint8_t* legacy_raw_buf
) noexcept {
    if (gathered_ingraph_seq != 0ULL && mapped_raw_slots != nullptr) {
        return mapped_raw_slots +
               static_cast<size_t>(slot_index_for_seq(gathered_ingraph_seq)) * kSlotStrideBytes;
    }
    return legacy_raw_buf;
}

inline bool parse_enabled(const char* env_val) noexcept {
    if (!env_val || env_val[0] == '\0') return false; // Strictly opt-in (default 0)
    return std::atoi(env_val) != 0;
}

inline bool enabled_from_env() noexcept {
    return parse_enabled(std::getenv("DS41_ENGRAM_INGRAPH_WAIT"));
}

inline uint64_t parse_timeout_ms(const char* env_val) noexcept {
    if (!env_val || env_val[0] == '\0') return kDefaultTimeoutMs;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(env_val, &end, 10);
    if (end == env_val || v == 0ULL) return kDefaultTimeoutMs;
    if (v < kMinTimeoutMs) return kMinTimeoutMs;
    if (v > kMaxTimeoutMs) return kMaxTimeoutMs;
    return static_cast<uint64_t>(v);
}

inline uint64_t timeout_ns_from_env() noexcept {
    return parse_timeout_ms(std::getenv("DS41_ENGRAM_WAIT_TIMEOUT_MS")) * 1000000ULL;
}

// Deterministic cluster-wide gate for activating in-graph Engram wait on a decode batch
// inside ExternalEngramStore::start_prefetch_for_batch().
inline constexpr bool can_arm_ingraph_batch(
    bool ingraph_enabled,
    bool decode_compact,
    bool async_roce_ready,
    int M,
    bool l1_active_packed,
    bool l14_active_packed,
    bool slots_allocated,
    bool quarantined = false
) noexcept {
    return ingraph_enabled &&
           !quarantined &&
           decode_compact &&
           async_roce_ready &&
           (M > 0 && M <= kMaxM) &&
           l1_active_packed &&
           l14_active_packed &&
           slots_allocated;
}

// Deterministic cluster-wide gate inside Ds41Tp4Runtime::forward_tokens().
inline constexpr bool should_use_ingraph_decode(
    bool ingraph_enabled,
    bool use_engram_split,
    bool has_query_hook,
    bool has_dispatch_buf,
    int M
) noexcept {
    return ingraph_enabled &&
           use_engram_split &&
           has_query_hook &&
           has_dispatch_buf &&
           (M > 0 && M <= kMaxM);
}

// Cacheline-isolated per-slot control block in pinned+mapped host memory.
struct alignas(64) EngramMappedSlotCtrl {
    uint64_t state_seq;      // Packed `(seq << 2) | SlotStatus` (release by producer, acquire.sys by GPU)
    uint32_t expected_rows;  // M * 24 (diagnostics / bounds verification)
    uint32_t pad0;
    uint64_t host_pub_ns;    // Optional host steady_clock ns when published (diagnostics)
    uint64_t reserved[5];
};
static_assert(sizeof(EngramMappedSlotCtrl) == 64u, "EngramMappedSlotCtrl must be 64 bytes");

// Cacheline-isolated per-layer device wait telemetry + fault status in pinned+mapped memory.
struct alignas(64) EngramWaitTelemetry {
    uint64_t wait_start_ns;  // GPU %globaltimer at wait kernel entry
    uint64_t wait_end_ns;    // GPU %globaltimer at wait kernel exit
    uint64_t seq_observed;   // Last state_seq word observed on exit
    uint32_t fault;          // kFaultNone / kFaultError / kFaultTimeout / kFaultInvalidArgs
    uint32_t polls;          // Number of poll iterations before exit
    uint64_t reserved[4];
};
static_assert(sizeof(EngramWaitTelemetry) == 64u, "EngramWaitTelemetry must be 64 bytes");

// Fixed-address pinned+mapped step dispatch block captured into the unified CUDA graph.
// Written by host right before `cudaGraphLaunch(exec_full, stream_)` (zero extra DMA!).
struct alignas(64) EngramStepDispatch {
    uint64_t wait_seq[kNumLayers]; // [0]=L1 target seq, [1]=L14 target seq (0 = skip)
    uint64_t timeout_ns;           // GPU %globaltimer timeout in ns
    uint32_t l14_early_kv;         // 1 if L14 polls hoisted KV ctrl instead of raw ctrl
    uint32_t M;                    // Current decode batch size (diagnostics)
    uint64_t reserved[4];
};
static_assert(sizeof(EngramStepDispatch) == 64u, "EngramStepDispatch must be 64 bytes");

// Descriptor returned by `EngramRuntimeProvider::query_ingraph_step(...)`.
// All pointers are fixed for the lifetime of ExternalEngramStore -> 100% CUDA Graph invariant!
struct EngramInGraphStepDesc {
    uint64_t seq = 0ULL;
    const EngramMappedSlotCtrl* d_ctrl[kNumLayers] = {nullptr, nullptr};
    const uint8_t*              d_raw[kNumLayers]  = {nullptr, nullptr};
    EngramWaitTelemetry*        d_telem[kNumLayers] = {nullptr, nullptr};
    const EngramWaitTelemetry*  h_telem[kNumLayers] = {nullptr, nullptr};
};

// Pure host-side helper matching device wait decision logic (for unit tests + state auditing).
inline constexpr uint32_t evaluate_poll_word(
    uint64_t observed_word,
    uint64_t target_seq,
    bool timed_out,
    bool& out_done
) noexcept {
    if (unpack_seq(observed_word) == target_seq) {
        const SlotStatus st = unpack_status(observed_word);
        if (st == SlotStatus::kReady) {
            out_done = true;
            return kFaultNone;
        }
        if (st == SlotStatus::kError) {
            out_done = true;
            return kFaultError;
        }
    }
    if (timed_out) {
        out_done = true;
        return kFaultTimeout;
    }
    out_done = false;
    return kFaultNone;
}

} // namespace ds41::engram_ingraph
