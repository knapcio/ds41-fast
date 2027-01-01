#pragma once

#include "ds41_arm64_wfet.hpp"
#include "ds41_early_work.hpp"
#include "ds41_rdma.hpp"
#include "ds41_sched_fifo_guard.hpp"
#include "ds41_tp_layout.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <algorithm>
#include <vector>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

#ifdef __CUDACC__
#define DS41_RING_HD __host__ __device__
#else
#define DS41_RING_HD
#endif

// feature-detection macros for engine & microbench integration.
#define DS41_RING_HAS_1THREAD_WAIT 1
#define DS41_RING_HAS_ALLGATHER_BYTES 1
#define DS41_RING_HAS_SEQ_LAG 1
#define DS41_RING_HAS_AG_SELF_SKIP 1
#define DS41_RING_HAS_DEV_STATE 1
#define DS41_RING_HAS_1CTA_FASTPATH 1
#define DS41_RING_HAS_1CTA_BYTES_FASTPATH 1
#define DS41_RING_HAS_ALLTOALL_DIRECT_MR 1
#define DS41_RING_HAS_12MIB_SLOT 1
#define DS41_RING_HAS_1CTA_BYTES_32K 1
#define DS41_RING_HAS_WAIT_L2_PREFETCH 1
#define DS41_RING_HAS_GLOBAL_PHASE_ISO 1
#define DS41_RING_HAS_ALLTOALL_VAR_BYTES 1
#define DS41_RING_HAS_WORMHOLE_4WAVE 1
#define DS41_RING_HAS_FUSED_IDX_A2A 1
#define DS41_RING_HAS_WORMHOLE_2WAVE 1
#define DS41_RING_HAS_DECODE_DIRECT_MR 1
#define DS41_RING_HAS_BCAST_ROOT0_BYTES 1

namespace ds41::comm {

// ============================================================================
// Pass 6-Ring: GPU-Polled 1-Hop Direct-4 RoCE Ring (CUDA-Graph-Capturable)
//
// Eliminates all 80x per-step `cudaStreamSynchronize` calls on GB10 unified
// Grace+Blackwell coherent memory:
//   1. GPU writes payload into `ring_slot[slot_idx].tx_buf` and releases
//      `slot.gpu_ready_seq = seq` via `__threadfence_system()` +
//      `atomicExch_system()`.
//   2. One pinned Cortex-X925 CPU RDMA proxy spins on `slot.gpu_ready_seq`,
//      posts direct 3-peer RoCE transfers (`rank^1, rank^2, rank^3`) with
//      50/50 dual-rail RSBAL across `rocep1s0f0` and `roceP2p1s0f0` (and
//      inline fast-path hint for <= 256 B), waits for all 3 peers, issues
//      an outer-shareable DMA barrier, and releases `slot.cpu_done_seq = seq`.
//   3. GPU wait+reduce/unpack kernel polls `slot.cpu_done_seq >= seq` with
//      `__nanosleep(64)` backoff and L1-bypassing coherent loads (`__ldcv`),
//      reduces exact canonical `((r0+r1)+(r2+r3))` FP32 (or unpacks BF16-AG /
//      FP8 SP collectives) inside the SAME CUDA Graph!
// ============================================================================

inline constexpr uint32_t kGpuDirectRingSlots          = 3u;
inline constexpr uint32_t kGpuDirectRingWorldSize      = 4u;
inline constexpr uint32_t kGpuDirectRingPeers          = 3u;
inline constexpr size_t   kGpuDirectRingCacheLine      = 128u;
inline constexpr size_t   kGpuDirectRingPageAlign      = 4096u;
inline constexpr size_t   kGpuDirectRingInlineMaxBytes   = 256u;
inline constexpr size_t   kGpuDirectRingRsbalMinBytes    = 24576u;  // 24 KiB: M=1 (20 KiB) stays single-rail, M>=2 (40 KiB+) dual-rail!
inline constexpr size_t   kGpuDirectRing2RsbalMinBytes   = 4096u;   // 4 KiB on W=2: M=1 (20 KiB) FP32 AR stripes 50/50 across both rails!
inline constexpr size_t   kGpuDirectRingQuadRailMinBytes = 16384u;  // 16 KiB on W=2 quad-rail: 4 KiB/rail across 4 rails!
inline constexpr size_t   kGpuDirectRingPairwiseMinBytes = 524288u; // 512 KiB: >512 KiB prefill RS/AG uses 3 conflict-free pairwise phases!

DS41_RING_HD inline constexpr size_t ring_default_rsbal_min_bytes(int world) noexcept {
    return world == 2 ? kGpuDirectRing2RsbalMinBytes : kGpuDirectRingRsbalMinBytes;
}
inline constexpr uint64_t kGpuDirectRingIdleSpinNs        = 2000000ull;  // 2 ms unit-test backoff threshold
inline constexpr uint64_t kGpuDirectRingEngineIdleSpinNs  = 50000000ull; // 50 ms active spin before sleep (stays hot across prefill/decode layers!)
inline constexpr uint64_t kGpuDirectRingRsagHelperSpinNs  = kGpuDirectRingEngineIdleSpinNs; // 50 ms default RSAG helper idle spin window
inline constexpr uint32_t kGpuDirectRingIdleSleepUs       = 50u;

// Parses DS41_RING_RSAG_HELPER_SPIN_MS (0..5000 ms; unset/empty/malformed -> fallback, default 50 ms)
// so RSAG helper pool idle spin can be tuned independently of proxy DS41_RING_IDLE_SPIN_MS.
inline uint64_t parse_rsag_helper_spin_ns_str(
    const char* env, uint64_t fallback = kGpuDirectRingRsagHelperSpinNs
) noexcept {
    if (!env || env[0] == '\0' || env[0] < '0' || env[0] > '9') return fallback;
    char* end = nullptr;
    unsigned long long ms = std::strtoull(env, &end, 10);
    if (!end || end == env || *end != '\0' || ms > 5000ull) return fallback;
    return static_cast<uint64_t>(ms) * 1000000ull;
}

inline uint64_t parse_rsag_helper_spin_ns_env(
    uint64_t fallback = kGpuDirectRingRsagHelperSpinNs
) noexcept {
    return parse_rsag_helper_spin_ns_str(std::getenv("DS41_RING_RSAG_HELPER_SPIN_MS"), fallback);
}
inline constexpr size_t   kGpuDirectRingWoA2aRowBytes     = 2112u; // wo_a FP8 (2048) + UE8M0 scales (64)
inline constexpr size_t   kGpuDirectRingMoeAgRowBytes     = 5280u; // MoE x_fp8 (5120) + UE8M0 scales (160)
// 12 MiB per-slot RX capacity (1-chunk 10 MiB 4-band W2 RS & 10.4 MiB packed MoE AG!),
// 32 KiB 1-CTA byte AllGather cap (BlockVerify 6 KiB & TP4 Indexer 24 KiB), and wait-warp L2 prefetch bounds.
inline constexpr size_t   kRingSlotTxBytes                = 36u * 1024u * 1024u; // 36 MiB/slot (3 x 12 MiB RS or 4 x 9 MiB A2A!)
inline constexpr size_t   kRingSlotRxBytes                = 12u * 1024u * 1024u; // 12 MiB/peer/slot (single-chunk 4-band W2 & packed MoE AG!)
inline constexpr size_t   kRingSlotAuxBytes               = 3u * 1024u * 1024u;  // 3 MiB own BF16 quarter aux (covers full 12 MiB slot!)
inline constexpr size_t   kGpuDirectRing1CtaBytesMax         = 32768u;              // 32 KiB 1-CTA byte AllGather fast-path cap
inline constexpr size_t   kGpuDirectRing1CtaF32MaxElems      = 10240u;              // 40 KiB (M<=2 @ H=5120) 1-CTA FP32 AllReduce cap
inline constexpr size_t   kGpuDirectRing1CtaBf16MaxElems     = 20480u;              // 40 KiB/rank 1-CTA BF16 AllGather cap
inline constexpr size_t   kGpuDirectRing1CtaOverrideMaxBytes = 65536u;              // 64 KiB safe upper cap for opt-in override
inline constexpr size_t   kGpuDirectRingWaitL2PfMaxBytes  = 8u * 1024u * 1024u;  // 8 MiB per wait-warp L2 prefetch span (<= 16 MiB across 2 spans)
inline constexpr uint32_t kGpuDirectRingWaitL2PfPollLines = 64u;                 // Check wait flag every 64 cache lines (8 KiB) per warp
// Native 4-Wave Cut-Through Wormhole RoCE geometry on H = 5120.
inline constexpr uint32_t kRingWormholeHiddenSize         = 5120u;
inline constexpr uint32_t kRingWormholeNumWaves           = 4u;
inline constexpr uint32_t kRingWormholeWaveCols           = 1280u;
inline constexpr uint32_t kRingWormholeSubQuarterCols     = 320u;
inline constexpr uint32_t kRingWormholeLowMMaxM           = 8u;
// 4-Wave Wormhole High-M capacity decoupled from ds41::kMaxVerifyRows (192):
// fits inside existing 36 MiB TX / 6 MiB half-RX / 3 MiB AUX ring buffers up to 512 rows.
// 2-Wave Wormhole stays strictly at its validated limits below.
inline constexpr uint32_t kRingWormholeHighMMaxM          = 512u;
// 2-Wave LPT-1K Cut-Through Wormhole RoCE geometry on H = 5120.
//   - Symmetric 2560 + 2560 (subq = 640 + 640 cols): default for M = 9..32
//   - Asymmetric 4096 + 1024 (subq = 1024 + 256 cols): optional for M = 6..8 (Wave-0 RS = 24..32 KiB dual-rail!)
inline constexpr uint32_t kRingWormhole2WaveNumWaves      = 2u;
inline constexpr uint32_t kRingWormhole2WaveSymW0Cols     = 2560u;
inline constexpr uint32_t kRingWormhole2WaveAsymW0Cols    = 4096u;
//   - Striped 3840 + 1280 (DS41_C1_RDMA_STRIPE, M = 4..8): wave 0 is RS_F32 + AG_BF16 as above
//     (subq = 960). The last 1280 columns go to all three peers in ONE FP32 hop. Their consumer
//     sums ((r0+r1)+(r2+r3)) and rounds once to BF16, as Grace does for wave 0. The column count
//     alone selects the tail protocol, on the wire and in every consumer.
inline constexpr uint32_t kRingWormhole2WaveStripeW0Cols  = 3840u;

DS41_RING_HD inline constexpr bool ring_wormhole_2wave_tail_1hop(uint32_t w0_cols) noexcept {
    return w0_cols == kRingWormhole2WaveStripeW0Cols;
}

DS41_RING_HD inline constexpr bool ring_wormhole_2wave_valid_w0_cols(uint32_t w0_cols) noexcept {
    return (w0_cols == kRingWormhole2WaveSymW0Cols) || (w0_cols == kRingWormhole2WaveAsymW0Cols) ||
           ring_wormhole_2wave_tail_1hop(w0_cols);
}

// Bytes one peer writes for wave 1 in the FP32 half of `rx_buf`: a quarter of the wave, or all
// of it when the tail goes in one hop. It follows wave 0's Round-1 quarter.
DS41_RING_HD inline constexpr size_t ring_wormhole_2wave_w1_f32_rx_bytes(size_t M, uint32_t w0_cols) noexcept {
    const size_t cols = static_cast<size_t>(kRingWormholeHiddenSize - w0_cols);
    return M * (ring_wormhole_2wave_tail_1hop(w0_cols) ? cols : (cols >> 2)) * sizeof(float);
}
DS41_RING_HD inline constexpr size_t ring_wormhole_2wave_w1_f32_rx_offset(
    size_t rx_capacity_bytes, size_t M, uint32_t w0_cols
) noexcept {
    return ((rx_capacity_bytes / 2u) & ~static_cast<size_t>(127u)) +
           M * static_cast<size_t>(w0_cols >> 2) * sizeof(float);
}
DS41_RING_HD inline constexpr bool ring_wormhole_2wave_rx_fits(
    size_t rx_capacity_bytes, size_t M, uint32_t w0_cols
) noexcept {
    const size_t r1_base = (rx_capacity_bytes / 2u) & ~static_cast<size_t>(127u);
    // Both BF16 quarters together are at most M * (H / 4) elements.
    return (ring_wormhole_2wave_w1_f32_rx_offset(rx_capacity_bytes, M, w0_cols) +
                ring_wormhole_2wave_w1_f32_rx_bytes(M, w0_cols) <= rx_capacity_bytes) &&
           (M * static_cast<size_t>(kRingWormholeWaveCols) * sizeof(uint16_t) <= r1_base);
}

DS41_RING_HD inline constexpr uint32_t ring_wormhole_2wave_pack_meta(uint32_t M, uint32_t w0_cols) noexcept {
    return (M & 0xFFFFu) | ((w0_cols & 0xFFFFu) << 16);
}

DS41_RING_HD inline constexpr uint32_t ring_wormhole_2wave_unpack_M(uint32_t reserved0) noexcept {
    return reserved0 & 0xFFFFu;
}

DS41_RING_HD inline constexpr uint32_t ring_wormhole_2wave_unpack_w0_cols(uint32_t reserved0) noexcept {
    const uint32_t raw = (reserved0 >> 16) & 0xFFFFu;
    return (raw == 0u) ? kRingWormhole2WaveSymW0Cols : raw;
}

DS41_RING_HD inline constexpr size_t ring_wormhole_2wave_tx_index(
    int M, int tok, int col, int w0_cols
) noexcept {
    if (col < w0_cols) {
        const int w0_subq = w0_cols >> 2;
        const int q       = col / w0_subq;
        const int c_in_q  = col - q * w0_subq;
        return (static_cast<size_t>(q) * static_cast<size_t>(M) + static_cast<size_t>(tok)) *
                   static_cast<size_t>(w0_subq) +
               static_cast<size_t>(c_in_q);
    }
    const int w1_cols = static_cast<int>(kRingWormholeHiddenSize) - w0_cols;
    const int w1_subq = w1_cols >> 2;
    const int rem     = col - w0_cols;
    const int q       = rem / w1_subq;
    const int c_in_q  = rem - q * w1_subq;
    return static_cast<size_t>(M) * static_cast<size_t>(w0_cols) +
           (static_cast<size_t>(q) * static_cast<size_t>(M) + static_cast<size_t>(tok)) *
               static_cast<size_t>(w1_subq) +
           static_cast<size_t>(c_in_q);
}

struct Ring1CtaPolicy {
    bool   override_active = false; // false => exact shipped per-op caps (32 KiB byte AG, 40 KiB FP32 AR & BF16 AG)
    size_t max_bytes       = 0u;    // active byte cap when override_active == true (0 => multi-CTA everywhere)
};

// Parses `DS41_RING_1CTA_MAX_BYTES`:
//   - unset, empty, or "0": shipped per-op defaults (override_active = false)
//   - "off", "none", "disable": disable 1-CTA fast-path (override_active = true, max_bytes = 0)
//   - integer in [1, 65536]: override 1-CTA crossover byte limit across byte AG, FP32 AR, BF16 AG
//   - invalid value: sets *valid_out = false and preserves shipped defaults.
inline Ring1CtaPolicy parse_ring_1cta_max_bytes_str(const char* env, bool* valid_out = nullptr) noexcept {
    if (valid_out) *valid_out = true;
    Ring1CtaPolicy pol{};
    if (!env || env[0] == '\0') return pol;
    while (*env != '\0' && (*env == ' ' || *env == '\t')) ++env;
    if (*env == '\0') return pol;

    auto ieq_trimmed = [](const char* s, const char* target) noexcept {
        while (*s != '\0' && *target != '\0') {
            char a = *s;
            char b = *target;
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (b >= 'A' && b <= 'Z') b = static_cast<char>(b - 'A' + 'a');
            if (a != b) return false;
            ++s;
            ++target;
        }
        if (*target != '\0') return false;
        while (*s == ' ' || *s == '\t') ++s;
        return *s == '\0';
    };

    if (ieq_trimmed(env, "off") || ieq_trimmed(env, "none") || ieq_trimmed(env, "disable")) {
        pol.override_active = true;
        pol.max_bytes       = 0u;
        return pol;
    }
    if (env[0] < '0' || env[0] > '9') {
        if (valid_out) *valid_out = false;
        return pol;
    }
    char* end = nullptr;
    const unsigned long long val = std::strtoull(env, &end, 10);
    if (!end || end == env) {
        if (valid_out) *valid_out = false;
        return pol;
    }
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0' || val > static_cast<unsigned long long>(kGpuDirectRing1CtaOverrideMaxBytes)) {
        if (valid_out) *valid_out = false;
        return pol;
    }
    if (val == 0ull) return pol; // 0 = shipped per-op defaults
    pol.override_active = true;
    pol.max_bytes       = static_cast<size_t>(val);
    return pol;
}

inline Ring1CtaPolicy ring_1cta_policy_from_env() noexcept {
    static const Ring1CtaPolicy pol = []() noexcept {
        const char* raw = std::getenv("DS41_RING_1CTA_MAX_BYTES");
        bool valid = true;
        const Ring1CtaPolicy p = parse_ring_1cta_max_bytes_str(raw, &valid);
        if (!valid) {
            std::fprintf(stderr,
                "[ds41_ring] invalid DS41_RING_1CTA_MAX_BYTES='%s' (expected 0, off, or 1..%zu); keeping default\n",
                raw ? raw : "", kGpuDirectRing1CtaOverrideMaxBytes);
        }
        return p;
    }();
    return pol;
}

DS41_RING_HD inline constexpr bool ring_use_1cta_bytes_fastpath(size_t byte_count) noexcept {
    return byte_count > 0u && byte_count <= kGpuDirectRing1CtaBytesMax;
}

DS41_RING_HD inline constexpr bool ring_use_1cta_bytes_fastpath(size_t byte_count, Ring1CtaPolicy pol) noexcept {
    if (pol.override_active) {
        return byte_count > 0u && byte_count <= pol.max_bytes;
    }
    return ring_use_1cta_bytes_fastpath(byte_count);
}

DS41_RING_HD inline constexpr bool ring_use_1cta_f32_reduce(size_t elem_count, Ring1CtaPolicy pol) noexcept {
    if (elem_count == 0u) return false;
    if (pol.override_active) {
        return elem_count <= (pol.max_bytes / sizeof(float));
    }
    return elem_count <= kGpuDirectRing1CtaF32MaxElems;
}

DS41_RING_HD inline constexpr bool ring_use_1cta_bf16_ag(size_t elem_count, Ring1CtaPolicy pol) noexcept {
    if (elem_count == 0u) return false;
    if (pol.override_active) {
        return elem_count <= (pol.max_bytes / sizeof(uint16_t));
    }
    return elem_count <= kGpuDirectRing1CtaBf16MaxElems;
}

DS41_RING_HD inline constexpr uint32_t ring_1cta_bytes_threads(size_t byte_count) noexcept {
    return (byte_count <= 512u) ? 32u : ((byte_count <= 4096u) ? 256u : 512u);
}

// Operation codes for GPU -> CPU proxy ring dispatch.
enum class GpuDirectRingOp : uint32_t {
    NONE                  = 0u,
    // Small decode M <= 8: 1-round direct all-exchange of FP32 to 3 peers;
    // GPU sums canonical ((r0 + r1) + (r2 + r3)) in FP32 (optional BF16 out).
    ALLREDUCE_F32_1HOP    = 1u,
    // Exact BF16 1-round all-exchange to 3 peers; GPU upcasts to FP32, sums
    // canonical ((r0 + r1) + (r2 + r3)), and rounds via __float2bfloat16_rn.
    ALLREDUCE_BF16_1HOP   = 2u,
    // Medium/wide decode M = 9..96+: 2-round 1.125*S exact 0-ULP FP32 ReduceScatter
    // + BF16 AllGather. Round 1 exchanges FP32 quarters -> CPU canonical NEON 4-way
    // FP32 sum + exact RNE BF16 pack into `aux_buf` -> Round 2 broadcasts BF16
    // quarters into peers' `rx_buf[0..2]` -> GPU unpacks all 4 quarters!
    RS_F32_AG_BF16_2ROUND = 3u,
    // Sequence-Parallel prefill `wo_a` All-to-All (e.g. 2,112 B/row):
    // `tx_buf` holds 4 contiguous slices of `slice_bytes = elem_count * dtype_bytes`
    // indexed by destination rank [0..3]. Proxy sends slice `p` to peer `p` and
    // receives peer `p`'s slice for `rank` into `rx_buf[ring_peer_index(rank, p)]`.
    // Self slice remains untouched at `tx_buf + rank * slice_bytes`.
    ALLTOALL_FP8_1HOP     = 4u,
    // Sequence-Parallel prefill MoE input AllGather (e.g. 5,280 B/row):
    // `tx_buf` holds local rank's slice of `slice_bytes = elem_count * dtype_bytes`.
    // Proxy broadcasts `tx_buf` to all 3 peers and receives peer `p`'s slice into
    // `rx_buf[ring_peer_index(rank, p)]`.
    ALLGATHER_FP8_1HOP    = 5u,
    // Async GPU-Polled Overlapped Prefill FP32 ReduceScatter -> RNE BF16:
    // `elem_count` = FP32 elements per quarter in this chunk (`dtype_bytes = 4`).
    // `tx_buf` holds 3 contiguous peer quarters indexed by `k = 0..2` (`peer = rank^(k+1)`),
    // skipping own quarter `Q_rank` (read directly from HBM by the reduce kernel!).
    // Proxy transfers `tx_buf + k*q_bytes` -> peer's `rx_buf[k]` using pairwise 1-factorization
    // pacing when `q_bytes > pairwise_min_bytes` (zero CRS812 incast!).
    PREFILL_RS_F32_TO_BF16 = 6u,
    // TP4 Sharded Replicated Reads 1-Hop BF16 AllGather (0-ULP exact, CUDA-Graph-capturable):
    // `elem_count` = BF16 elements per rank (`dtype_bytes = 2`, wire = `elem_count * 2` B/peer).
    // `tx_buf` holds local rank's `elem_count` BF16 slice. Proxy issues staggered 1-hop Direct-MR
    // RDMA_WRITE from `tx_buf` to peers' `rx_buf[pidx]` + inline `peer_rx_flag[pidx][rail]`.
    // GPU polls `peer_rx_flag[0..2]` directly and unpacks all 4 ranks' slices into `[4, elem_count]`
    // or `[rows, 4 * cols_per_rank]` BF16 with 0 bit diffs!
    ALLGATHER_BF16_1HOP   = 7u,
    // Async 0-Drop Direct-MR 1-Hop Byte AllGather for Prefill (CUDA-Graph-capturable):
    // `elem_count` = `chunk_bytes` (`dtype_bytes = 1`).
    // `tx_buf` holds local rank's `chunk_bytes` byte slice.
    // Direct-MR path:
    //   - `chunk_bytes > pairwise_min_bytes` (default 512 KiB): 3-phase 1-factorization pairwise
    //     pacing (`peer = rank ^ (k+1)`, wait `peer_rx_flag[k]` after phases 0 & 1, skip wait
    //     after phase 2 -> 1 sender/receiver on CRS812 -> ZERO packet drops & 44.5 GB/s bidir!).
    //   - `chunk_bytes <= pairwise_min_bytes`: single-shot staggered `(rank+1)%4, +2, +3` with
    //     zero CPU RX wait.
    ALLGATHER_BYTES_1HOP  = 8u,
    // Variable-Length 4-Rank Peer-to-Peer All-to-All (for CDFP-16 Round-2 Sparse Patches):
    // `elem_count` = `max_slice_bytes` (fixed stride in `tx_buf` between the 3 peer slices `k=0..2`,
    // where `peer = self_rank ^ (k + 1)`, and max byte capacity per peer, `dtype_bytes = 1`).
    // Each outgoing slice `tx_buf + k * max_slice_bytes` starts with a 16-byte `RingVarSliceHeader`
    // carrying `magic = kRingVarSliceMagic` and `total_bytes in [16, max_slice_bytes]`.
    // Direct-MR: 3-phase K4 1-factorization pairwise RDMA_WRITE of exact `total_bytes[k]` with
    //            deterministic `dual` derived from `(rsbal_enabled, slot.flags)` -> 0% switch incast,
    //            0 `packet_seq_err`, 0 deadlock even for 16B..12MiB asymmetric payloads!
    // Legacy/Sim: 16B header exchange followed by symmetric `max(tx_body, rx_body)` chunked exchange!
    ALLTOALL_VAR_BYTES_1HOP = 9u,
    // Native 4-Wave Cut-Through Wormhole RoCE Decode AllReduce (0-ULP canonical):
    //   - WORMHOLE_LOW_M_1HOP_AR (M <= 8, C1 decode):
    //     `tx_buf` holds [4 waves][M][1280] FP32. Producer GPU kernel releases `gpu_wave_ready_seq[w]`
    //     as each 1280-col wave finishes (~25/50/75/100%). Proxy immediately posts staggered cyclic
    //     1-hop Direct-MR RDMA_WRITEs for wave w into peers' `rx_buf[pidx] + w*wave_bytes` +
    //     inline `peer_wave_rx_flag[pidx][w][rail]`.
    //   - WORMHOLE_HIGH_M_RS_F32_AG_BF16 (M = 9..96, C2..C16 decode):
    //     `tx_buf` holds [4 waves][4 owner_ranks][M][320] FP32. Non-blocking per-wave proxy state
    //     machine runs Round-1 symmetric 320-col FP32 RS (0% 3-to-1 switch incast) -> canonical
    //     0-ULP NEON `((r0+r1)+(r2+r3))` + RNE BF16 pack into `aux_buf` -> Round-2 BF16 AG!
    WORMHOLE_LOW_M_1HOP_AR         = 10u,
    WORMHOLE_HIGH_M_RS_F32_AG_BF16 = 11u,
    // 2-Wave LPT-1K Cut-Through Wormhole RoCE (0-ULP canonical RS_F32 + AG_BF16):
    //   Supports symmetric 2560+2560 (w0_cols=2560, subq=640+640; M=9..32) and optional
    //   asymmetric 4096+1024 (w0_cols=4096, subq=1024+256; M=6..8, Wave-0 RS >= 24 KiB dual-rail).
    //   w0_cols=3840 (M=4..8) sends wave 1 as one FP32 hop instead, see kRingWormhole2WaveStripeW0Cols.
    //   `slot.reserved0 = ring_wormhole_2wave_pack_meta(M, w0_cols)`.
    //   Retains full out-of-order proxy state machine over waves {0, 1} without altering 4-wave 1280/320.
    WORMHOLE_2WAVE_RS_F32_AG_BF16  = 12u,
    // WH-10: Rank-0 -> Workers 1..3 1-Hop Registered-Buffer Direct-MR RoCE Byte Broadcast
    // (used for Vision BF16 feature distribution when DS41_VISION_ROCE_BCAST=1):
    //   - `elem_count` = chunk_bytes (`dtype_bytes = 1`).
    //   - Rank 0 stages payload into `slot.tx_buf[0..chunk_bytes)`.
    //   - Workers 1..3 send an 8-byte inline `phase_ready_flag[rank - 1] = seq` ACK to Rank 0
    //     proving their `slot.rx_buf[rank - 1]` is free of prior-op reads.
    //   - Rank 0 RDMA-writes `tx_buf` directly into each worker's `rx_buf[rank - 1]` + inline
    //     `peer_rx_flag[rank - 1][rail] = seq` (with dual-rail RSBAL when >= rsbal_min_bytes).
    //   - Workers wait ONLY on `peer_rx_flag[rank - 1][rail]` and unpack/consume bit-exact bytes!
    //   - With kRingFlagRing4Split on a switchless 4-ring the bytes go around the ring in both directions
    //     instead, see run_direct_ring4_bcast. Buffers and flags look the same to the GPU.
    BCAST_ROOT0_BYTES_1HOP         = 13u,
    // Three ranks only (DS41_TP3_QTAIL_HEADS): rank 2 computes the last query heads of ranks 0 and 1 and
    // sends each its own. `elem_count` = BF16 values per peer. `tx_buf` of rank 2 holds one part per peer
    // in ring_peer_index order: first the heads of rank 0, then those of rank 1. Ranks 0 and 1 submit the
    // op too, without a payload, and wait for rank 2 only. Rank 2 has nothing to wait for, so its producer
    // releases the slot of the op before (ds41_ring_release_prev_slot).
    QTAIL_ROOT2_BF16               = 14u,
    // Three ranks only (DS41_TP3_MOE_2WAVE_AR, ds41_tp3_moe_2wave.hpp): an FP32 AllReduce in one hop, sent
    // in two waves while the MoE W2 kernel still runs. `tx_buf` and each `rx_buf` hold [4][M][1280] FP32.
    // Wave 0 is columns 0..3839, wave 1 the rest. `slot.reserved0 = ring_wormhole_2wave_pack_meta(M, 3840)`.
    // Both waves of a peer use the same rails, in order, so peer_rx_flag of wave 1 covers both.
    MESH3_2WAVE_F32_1HOP           = 15u,
    // Arbitrary-owner 1-to-all byte broadcasts (generalizing BCAST_ROOT0_BYTES_1HOP to ranks 1..3
    // for zero-padding owner-run transfers such as compact Layer-20 checkpoint frontier gathers).
    BCAST_ROOT1_BYTES_1HOP         = 16u,
    BCAST_ROOT2_BYTES_1HOP         = 17u,
    BCAST_ROOT3_BYTES_1HOP         = 18u,
};

DS41_RING_HD inline constexpr GpuDirectRingOp ring_bcast_root_op(int root) noexcept {
    switch (root) {
        case 0: return GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP;
        case 1: return GpuDirectRingOp::BCAST_ROOT1_BYTES_1HOP;
        case 2: return GpuDirectRingOp::BCAST_ROOT2_BYTES_1HOP;
        case 3: return GpuDirectRingOp::BCAST_ROOT3_BYTES_1HOP;
        default: return GpuDirectRingOp::NONE;
    }
}

DS41_RING_HD inline constexpr bool ring_is_bcast_root_op(GpuDirectRingOp op) noexcept {
    return op == GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP ||
           op == GpuDirectRingOp::BCAST_ROOT1_BYTES_1HOP ||
           op == GpuDirectRingOp::BCAST_ROOT2_BYTES_1HOP ||
           op == GpuDirectRingOp::BCAST_ROOT3_BYTES_1HOP;
}

// The only sender of a one-to-all op, -1 if every rank sends.
DS41_RING_HD inline constexpr int ring_op_root(GpuDirectRingOp op) noexcept {
    switch (op) {
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP: return 0;
        case GpuDirectRingOp::BCAST_ROOT1_BYTES_1HOP: return 1;
        case GpuDirectRingOp::BCAST_ROOT2_BYTES_1HOP: return 2;
        case GpuDirectRingOp::BCAST_ROOT3_BYTES_1HOP: return 3;
        case GpuDirectRingOp::QTAIL_ROOT2_BF16:       return 2;
        default:                                      return -1;
    }
}

inline constexpr uint32_t kRingVarSliceMagic = 0x56415231u; // "VAR1"

struct alignas(16) RingVarSliceHeader {
    uint32_t magic;       // Must equal kRingVarSliceMagic
    uint32_t total_bytes; // Total bytes on wire INCLUDING this 16-byte header (>= 16, <= max_slice_bytes)
    uint32_t meta0;       // Application metadata (CDFP-16: n_uncert)
    uint32_t meta1;       // Application metadata (CDFP-16: n_esc32)
};
static_assert(sizeof(RingVarSliceHeader) == 16u, "RingVarSliceHeader must be 16 bytes");
static_assert(std::is_standard_layout<RingVarSliceHeader>::value,
              "RingVarSliceHeader must be standard-layout");

// Descriptor flags bitmask.
inline constexpr uint32_t kRingFlagNone          = 0u;
inline constexpr uint32_t kRingFlagRsbalDualRail = 1u << 0; // Enable 50/50 dual-rail split >= rsbal_min_bytes
inline constexpr uint32_t kRingFlagForceDualRail = 1u << 1; // Force 50/50 dual-rail split (>= 2 B)
inline constexpr uint32_t kRingFlagInlineHint    = 1u << 2; // Hint inline send fast-path when <= 256 B
inline constexpr uint32_t kRingFlagOutputBf16    = 1u << 3; // Consumer requests BF16 output
inline constexpr uint32_t kRingFlagRing4Paired   = 1u << 4; // PREFILL_RS on a switchless ring: ds41_ring4_paired_rs.hpp
inline constexpr uint32_t kRingFlagRing4Split    = 1u << 5; // BCAST_ROOT0_BYTES_1HOP on ring4: half CW, half CCW
// ALLGATHER_BYTES_1HOP that carries SWA boundary rows. A switchless four-rank ring delivers only the parts
// that ring4_opt::swa_boundary_needed names and leaves the rest of rx_buf as it was. Any other transport
// gathers everything.
inline constexpr uint32_t kRingFlagSwaBoundary   = 1u << 6;
inline constexpr uint32_t kRingFlagDefault       = kRingFlagRsbalDualRail | kRingFlagInlineHint;

// Local scheduling hint only. The producer strips it from the CPU descriptor.
inline constexpr uint32_t kRingLocalPdlConsumer = 1u << 31;

// P38A trace map for BINV M=6, H=5120. The timestamps measure stream
// intervals, including graph node gaps. Only one-hop and RSAG have splits.
//
// Before wait (mark_kernel at WoB or MoeAr -> wait_begin_ns)
//   * Producer Direct-MR: credit election (GPU atomicMax, system-acquire
//     send_done_seq/fault, GPU release/acquire for followers), TX stores,
//     device fence, CTA barrier and acq_rel arrival, last-CTA publication
//     are BEFORE the mark. No credit, copy or signal kernels in this case.
//   * Staged: wait_send_credit_1thread (or per-CTA credit without ds),
//     stage_tx_f32 (122880 B, float4 __stcg), signal_ready. FUSED_TX uses
//     stage_and_signal_f32 and two CTA barriers. Both publish the descriptor
//     after credit and stores via __threadfence_system + st.release.sys.
//   * Optional attention auxiliary event + paced L2 prefetch if ring hints
//     are disabled. The usual hints are merely armed here. Deferred task:
//     stamp_kernel, optional rt_mhc_rsqrt_kernel for uncached attention
//     (FP64 warp shuffles + CTA barrier), split40 projection including
//     Sinkhorn (see ds41_mhc_behind_ar.hpp), stamp_kernel. No device copy
//     or memset of coefficients. Stamps only run with detailed profiling.
//   * wait_peer_flags_1thread or wait_bf16ag_1thread enters, initializes
//     optional worker flag + barrier, snapshots config (GPU acquire, lazy
//     release), syncwarp, resolves seq/slot/direct eligibility, timestamps.
//
// Inside wait: optional PDL trigger, latched system-acquire rail flags,
// RSAG local_aux_ready_seq, fault ballot, backoff and optional L2 hints.
// Timeout sets atomicOr_system + system fence. Legacy waits on cpu_done_seq.
// Proxy work overlaps both intervals: one-hop posts three peer writes.
// RSAG receives three FP32 quarters, reduces in rank order (possibly two
// rail halves), packs BF16 into aux, DMA fence + release, posts three AGs.
//
// After wait (wait_end_ns -> end_kernel at FfnMhc or LayerEnd)
//   * Record seq, stop prefetch workers (CTA release/acquire + barrier
//     unless compact). Fused M=6 uses 60 x 64 threads: norm preload,
//     griddepcontrol.wait, epoch acquire, __ldcv ordered FP32 reduce + RNE
//     or BF16 quarter load, four residual updates, pre-mix, FP64 shuffle
//     sums of squares, scratch stores, CTA barrier, leader __threadfence
//     + atomicAdd per CTA. Last of ten per row sums 20 warps, resets
//     arrival, releases epoch. Followers acquire it. CTA barrier, PDL
//     trigger, H4 rsqrt, RMSNorm and MXFP8 quant. No intermediate sub_out.
//   * Unfused: reduce4_f32_vec or unpack_bf16ag_vec materializes FP32.
//     MoE boundaries (0,13,39) then run rt_mhc_post_update_kernel. An
//     unfused attention stamp precedes its separate post-update. With
//     deferral disabled, next-layer projection can also precede LayerEnd.
//
// Capture-time policy only. Operation, flags and sequence still come from
// the normal TP4 selector. No changes to the mapped descriptor.

// Which AllReduce of a step asks for an op. Attention and MoE are the two of a decode layer of the target model.
// Everything else, the draft model included, is Other. The producer that writes the send slot, the kernel that
// waits for the result and the fallback AllReduce must pass the same site: the site can change the op, and two
// ranks with different ops wait for different transfers.
enum class RingArSite : uint32_t { Other = 0u, Attention = 1u, Moe = 2u };

inline bool ring_p41a_enabled(const char* value) noexcept {
    return value && std::strcmp(value, "1") == 0;
}

DS41_RING_HD inline constexpr bool ring_p41a_shape(uint64_t elements) noexcept {
    return elements >= 1u * kRingWormholeHiddenSize && elements <= 8u * kRingWormholeHiddenSize &&
           elements % kRingWormholeHiddenSize == 0;
}

DS41_RING_HD inline constexpr bool ring_p41a_ar(GpuDirectRingOp op) noexcept {
    return op == GpuDirectRingOp::ALLREDUCE_F32_1HOP || op == GpuDirectRingOp::RS_F32_AG_BF16_2ROUND;
}

// Resolve the exact same single-slot op as a producer would. No TX
// publication on a miss, so the caller can still use the standard hook.
template<class Hooks>
inline GpuDirectRingOp ring_p41a_stage_op(const Hooks& hooks, bool binv, int rows, int hidden,
                                          RingArSite site, uint32_t& flags) {
    uint32_t op = 0;
    const size_t n = static_cast<size_t>(rows) * kRingWormholeHiddenSize;
    if (!binv || hidden != int(kRingWormholeHiddenSize) || !ring_p41a_shape(n) ||
        !hooks.decode_direct_mr_enabled || !hooks.direct_mr_ring_ctrl_dev ||
        !hooks.direct_mr_ring_dev_state || !hooks.direct_mr_finish_fused_mhc_epilogue ||
        !hooks.direct_mr_select_op || !hooks.direct_mr_select_op(n, true, site, op, flags) ||
        !ring_p41a_ar(static_cast<GpuDirectRingOp>(op))) return GpuDirectRingOp::NONE;
    return static_cast<GpuDirectRingOp>(op);
}

// Four equally sized, whole-vector quarters on the decode path.
DS41_RING_HD inline constexpr unsigned ring_p41a_quarter(unsigned i, unsigned qvec) noexcept {
    return i < 2 * qvec ? unsigned(i >= qvec) : 2u + unsigned(i >= 3 * qvec);
}

// Slot completion status codes.
inline constexpr uint32_t kRingStatusOk              = 0u;
inline constexpr uint32_t kRingStatusInvalidOp       = 1u;
inline constexpr uint32_t kRingStatusInvalidBounds   = 2u;
inline constexpr uint32_t kRingStatusTransportFailed = 3u;
inline constexpr uint32_t kRingStatusShutdown        = 4u;
inline constexpr uint32_t kRingStatusTimeout         = 5u;
inline constexpr uint32_t kRingStatusBadRow          = 8u; // written by the GPU: expert numbers no router can have sent

// For logs. Some GPU kernels (the timeout of a few waits, the CDFP16 bounds and header checks) still OR their code into
// the fault word, so two codes can mix: 2|5, 3|5 and 3|4 give 7, and 2|4 gives 6. A mix can also look like a single
// code: 1|2, 1|3 and 2|3 give 3, and 1|5 and 4|5 give 5.
inline constexpr const char* ring_status_name(uint32_t code) noexcept {
    switch (code) {
        case kRingStatusOk:              return "none";
        case kRingStatusInvalidOp:       return "invalid op";
        case kRingStatusInvalidBounds:   return "invalid bounds";
        case kRingStatusTransportFailed: return "transport failed";
        case kRingStatusShutdown:        return "shutdown";
        case kRingStatusTimeout:         return "timeout";
        case kRingStatusShutdown | kRingStatusInvalidBounds:
            return "mixed: shutdown and invalid bounds";
        case kRingStatusTimeout | kRingStatusTransportFailed:
            return "mixed: timeout and transport failed, or another pair";
        case kRingStatusBadRow:          return "damaged expert numbers in a received row";
        default:                         return code > kRingStatusBadRow && code < 2u * kRingStatusBadRow
                                             ? "mixed: damaged expert numbers and another fault" : "unknown";
    }
}

// ============================================================================
// P0-1: Cluster-Wide Collective & Ring Capability Agreement
//   Exchanged over TCP AFTER GpuDirectRingProxy initialization and BEFORE
//   marking ClusterMesh connected so all ranks execute the EXACT same
//   collective schedule even if one rank fails proxy init or differs in env!
// ============================================================================
inline constexpr uint32_t kClusterCapsMagic = 0x43415037u; // "CAP7"

enum ClusterCapFlags : uint32_t {
    kClusterCapNone          = 0u,
    kClusterCapRingDirect    = 1u << 0,
    kClusterCapDecodeRsag    = 1u << 1,
    kClusterCapBf16Ag        = 1u << 2,
    kClusterCapRsbal         = 1u << 3,
    kClusterCapRabenseifner  = 1u << 4,
    kClusterCapSpPrefill     = 1u << 5,
    kClusterCapSpW2Overlap   = 1u << 6,
    kClusterCapRingZeroCopy  = 1u << 7,
    kClusterCapRingPrefillRs = 1u << 8,
    kClusterCapRingDecodeAg  = 1u << 9,
    kClusterCapDsparkRing    = 1u << 10,
    kClusterCapCdfp16Rs      = 1u << 11,
    kClusterCapWormholeRoce  = 1u << 12,
    kClusterCapW2DirectMrCdfp16 = 1u << 13,
    kClusterCapRdmaCtrl         = 1u << 14,
    kClusterCapLptWormhole2W    = 1u << 15,
    kClusterCapVisionRoceBcast  = 1u << 16,
    kClusterCapGraphFoldShort    = 1u << 17,
    kClusterCapTp2WaveReset = 1u << 19,
};

inline constexpr uint32_t kClusterCapValidMask =
    kClusterCapRingDirect |
    kClusterCapDecodeRsag |
    kClusterCapBf16Ag |
    kClusterCapRsbal |
    kClusterCapRabenseifner |
    kClusterCapSpPrefill |
    kClusterCapSpW2Overlap |
    kClusterCapRingZeroCopy |
    kClusterCapRingPrefillRs |
    kClusterCapRingDecodeAg |
    kClusterCapDsparkRing |
    kClusterCapCdfp16Rs |
    kClusterCapWormholeRoce |
    kClusterCapW2DirectMrCdfp16 |
    kClusterCapRdmaCtrl |
    kClusterCapLptWormhole2W |
    kClusterCapGraphFoldShort |
    kClusterCapTp2WaveReset |
    kClusterCapVisionRoceBcast;

struct ClusterCollectiveCaps {
    uint32_t magic                  = kClusterCapsMagic;
    uint32_t flags                  = kClusterCapNone;
    uint64_t ring_max_elems         = 0u;
    uint32_t decode_rsag_min_bytes  = 0u;
    uint32_t decode_rsag_min_bytes_attn = 0u;
    uint64_t rabenseifner_min_elems = 0u;

    bool operator==(const ClusterCollectiveCaps& o) const noexcept {
        return magic == o.magic &&
               flags == o.flags &&
               ring_max_elems == o.ring_max_elems &&
               decode_rsag_min_bytes == o.decode_rsag_min_bytes &&
               decode_rsag_min_bytes_attn == o.decode_rsag_min_bytes_attn &&
               rabenseifner_min_elems == o.rabenseifner_min_elems;
    }
    bool operator!=(const ClusterCollectiveCaps& o) const noexcept { return !(*this == o); }
};

// The size never changes: the exchange has no deadline, so a rank of an older build must be able to read the
// whole record and refuse its magic.
static_assert(sizeof(ClusterCollectiveCaps) == 32, "ClusterCollectiveCaps must be 32 bytes");
static_assert(std::is_trivially_copyable<ClusterCollectiveCaps>::value,
              "ClusterCollectiveCaps must be trivially copyable");

// Deterministic cluster-wide capability reducer:
//   - Fails closed (returns false) on null pointers, invalid world_size, or bad magic/unknown flags.
//   - Boolean capabilities agree by bitwise AND across all ranks (if ANY rank failed proxy init
//     or disabled a feature, ALL ranks disable it identically!).
//   - `sp_w2_overlap` is cleared whenever `sp_prefill` is clear.
//   - `ring_max_elems` agrees by min across ranks (0 + clears `ring_direct` if any rank disabled it
//     or reported 0).
//   - `decode_rsag_min_bytes`, `decode_rsag_min_bytes_attn` and `rabenseifner_min_elems` agree by max across ranks.
inline bool agree_cluster_collective_caps(
    const ClusterCollectiveCaps* per_rank,
    int world_size,
    ClusterCollectiveCaps* agreed_out,
    bool* any_mismatch_out = nullptr
) noexcept {
    if (any_mismatch_out) *any_mismatch_out = false;
    if (!per_rank || !agreed_out || world_size <= 0) return false;

    for (int r = 0; r < world_size; ++r) {
        if (per_rank[r].magic != kClusterCapsMagic) return false;
        if ((per_rank[r].flags & ~kClusterCapValidMask) != 0u) return false;
    }

    ClusterCollectiveCaps out{};
    out.magic                  = kClusterCapsMagic;
    out.flags                  = per_rank[0].flags;
    out.ring_max_elems         = per_rank[0].ring_max_elems;
    out.decode_rsag_min_bytes  = per_rank[0].decode_rsag_min_bytes;
    out.decode_rsag_min_bytes_attn = per_rank[0].decode_rsag_min_bytes_attn;
    out.rabenseifner_min_elems = per_rank[0].rabenseifner_min_elems;

    bool mismatch = false;
    for (int r = 1; r < world_size; ++r) {
        const ClusterCollectiveCaps& cur = per_rank[r];
        if (cur != per_rank[0]) mismatch = true;
        out.flags &= cur.flags;
        if (cur.ring_max_elems < out.ring_max_elems) out.ring_max_elems = cur.ring_max_elems;
        if (cur.decode_rsag_min_bytes > out.decode_rsag_min_bytes) {
            out.decode_rsag_min_bytes = cur.decode_rsag_min_bytes;
        }
        if (cur.decode_rsag_min_bytes_attn > out.decode_rsag_min_bytes_attn) {
            out.decode_rsag_min_bytes_attn = cur.decode_rsag_min_bytes_attn;
        }
        if (cur.rabenseifner_min_elems > out.rabenseifner_min_elems) {
            out.rabenseifner_min_elems = cur.rabenseifner_min_elems;
        }
    }

    if ((out.flags & kClusterCapRingDirect) == 0u || out.ring_max_elems == 0u) {
        out.flags &= ~(kClusterCapRingDirect | kClusterCapRingZeroCopy |
                       kClusterCapRingPrefillRs | kClusterCapRingDecodeAg |
                       kClusterCapDsparkRing | kClusterCapCdfp16Rs |
                       kClusterCapWormholeRoce | kClusterCapW2DirectMrCdfp16 |
                       kClusterCapLptWormhole2W | kClusterCapVisionRoceBcast);
        out.ring_max_elems = 0u;
    }
    if ((out.flags & kClusterCapRingZeroCopy) == 0u) {
        out.flags &= ~(kClusterCapWormholeRoce | kClusterCapW2DirectMrCdfp16 |
                       kClusterCapLptWormhole2W | kClusterCapVisionRoceBcast);
    }
    if ((out.flags & kClusterCapWormholeRoce) == 0u) {
        out.flags &= ~kClusterCapLptWormhole2W;
    }
    if ((out.flags & kClusterCapSpPrefill) == 0u) {
        out.flags &= ~(kClusterCapSpW2Overlap | kClusterCapRingPrefillRs |
                       kClusterCapCdfp16Rs | kClusterCapW2DirectMrCdfp16);
    }
    if ((out.flags & kClusterCapRingPrefillRs) == 0u) {
        out.flags &= ~(kClusterCapCdfp16Rs | kClusterCapW2DirectMrCdfp16);
    }
    if (out != per_rank[0]) mismatch = true;

    *agreed_out = out;
    if (any_mismatch_out) *any_mismatch_out = mismatch;
    return true;
}

// ============================================================================
// ClusterMesh Ring Direct-4 Dispatch Policy (shared by ds41_engine.cu & host tests)
// ============================================================================
enum class RingDispatchMode : uint32_t {
    FALLBACK_HOST_SYNC  = 0u, // host-sync Rabenseifner / Direct 2-Round / Hypercube
    RING_ALLREDUCE_F32  = 1u, // GPU-polled 1-hop FP32 AllReduce (M <= 8 or !bf16_ag_exact)
    RING_RS_F32_AG_BF16 = 2u, // GPU-polled 2-round 1.125*S FP32-RS + BF16-AG (M = 9..96, exact 0-ULP)
};

// The ring runs four ranks behind a switch, three ranks on direct cables, or two ranks on a 1-peer link.
DS41_RING_HD inline constexpr bool ring_world_supported(int world) noexcept {
    return world == 2 || ds41::tp::ring_world(world);
}

// Revision of the two-rank wire rules (1-peer direct-MR, 64-element halves, receive credit). Enters the
// startup digest at world_size 2 only, leaving world_size 3 and 4 digests bit-identical.
inline constexpr uint64_t kRing2WireRev = 1ULL;

// Revision of the three-rank wire rules (peer order, 64-element thirds, receive credit). It enters the
// startup digest at world_size 3 only, so the four-rank digest does not change.
inline constexpr uint64_t kRing3WireRev = 1ULL;

// Smallest RS_F32_AG_BF16_2ROUND payload in elements. Below it one rank's part would be empty:
// quarters round down to 4 elements, halves and thirds to 64.
DS41_RING_HD inline constexpr size_t ring_rsag_floor(int world) noexcept {
    return world == 3 ? 192u : (world == 2 ? 128u : 16u);
}

// Smallest AllReduce in bytes that takes the two rounds of RS_F32_AG_BF16_2ROUND, per site.
struct DecodeRsagMinBytes {
    uint32_t shared = 65536u;
    uint32_t attn   = 65536u;

    constexpr uint32_t at(RingArSite site) const noexcept { return site == RingArSite::Attention ? attn : shared; }
    constexpr size_t min_elems(RingArSite site) const noexcept {
        return (static_cast<size_t>(at(site)) + sizeof(float) - 1u) / sizeof(float);
    }
};

// shared: DS41_DECODE_RSAG_MIN_BYTES, or its old name DS41_AR_DECODE_RSAG_MIN_BYTES if that is unset or empty.
// Four ranks start at 64 KiB, which puts 6 rows (122880 B) on two rounds. Three ranks have direct cables and a third
// is larger than a quarter, so the second round pays off later: 524288 B keeps 25 rows on one hop.
// attn: DS41_DECODE_RSAG_MIN_BYTES_ATTN. Three ranks start at 327680 B (16 rows): the prefetch in the attention wait is
// small, so the shorter wire time is a gain there, while the MoE wait needs the time for its prefetch. Without
// the variable four ranks use the shared value, also when it is overridden.
// Values below 64 are ignored, values above 4 GiB - 1 count as 4 GiB - 1.
inline DecodeRsagMinBytes decode_rsag_min_bytes(int world, const char* shared_env, const char* shared_env_old,
                                                const char* attn_env) noexcept {
    const auto parse = [](const char* text, uint32_t fallback) noexcept {
        const long long v = (text && text[0] != '\0') ? std::atoll(text) : 0LL;
        if (v < 64LL) return fallback;
        return v > static_cast<long long>(UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(v);
    };
    DecodeRsagMinBytes t;
    const uint32_t default_shared = (world == 2) ? 1048576u : ((world == 3) ? 524288u : 65536u);
    t.shared = parse((shared_env && shared_env[0] != '\0') ? shared_env : shared_env_old, default_shared);
    const uint32_t default_attn   = (world == 2) ? 655360u : ((world == 3) ? 327680u : t.shared);
    t.attn   = parse(attn_env, default_attn);
    return t;
}

// DS41_RING_WAIT_L2PF_AFTER_R1=1: with three ranks, the wait of a two-round MoE AllReduce starts its L2 prefetch after
// the first round. Off by default. Only a hint for the cache, so the ranks do not have to agree.
inline bool ring_wait_l2pf_after_r1(int world, const char* env) noexcept {
    return world == 3 && ds41::parse_bool_with_default(env, false);
}

// DS41_TP3_AG_CHUNK_KB: largest piece of a prefill all-gather with three ranks, in bytes. Unset, empty or not a
// number: 4096 KiB. 0: off, one ring slot per piece as before. Otherwise 256 to 12288 KiB. Four ranks: always 0.
// It sets the number of ring rounds, so the ranks agree on it at startup.
inline constexpr size_t kTp3AgChunkDefaultBytes = 4096u * 1024u;
inline size_t tp3_ag_chunk_bytes(int world, const char* env) noexcept {
    if (world != 3) return 0u;
    if (!env || env[0] == '\0') return kTp3AgChunkDefaultBytes;
    size_t kb = 0u;
    for (const char* p = env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return kTp3AgChunkDefaultBytes;
        kb = std::min<size_t>(kb * 10u + static_cast<size_t>(*p - '0'), 12288u);
    }
    return kb == 0u ? 0u : std::max<size_t>(kb, 256u) * 1024u;
}

// Bytes per round of an all-gather of `part_bytes` per rank. `slot_bytes`: what a ring slot takes. `ag_chunk`:
// tp3_ag_chunk_bytes(). With 0, and for a part that fits one piece, the slot decides. Otherwise the pieces are
// as equal as 4 KiB steps allow: a cut at 4 MiB would leave 16K prefill the same short last round of 266 KB as a
// cut at 12 MiB.
inline constexpr size_t ring_ag_round_bytes(size_t part_bytes, size_t slot_bytes, size_t ag_chunk) noexcept {
    constexpr size_t kStep = 4096u;
    const size_t cap = std::min(slot_bytes, ag_chunk) & ~(kStep - 1u);
    if (cap == 0u || part_bytes <= cap) return slot_bytes;
    const size_t rounds = (part_bytes + cap - 1u) / cap;
    return ((part_bytes + rounds - 1u) / rounds + kStep - 1u) & ~(kStep - 1u);
}

// How many rounds of an all-gather go out before the caller's own work, see ring_allgather_bytes(). Every round needs a
// slot of its own until it is unpacked, and with receive credits the peer may fill all of them. Without credits the
// producer stays one round ahead, as in the two-stage pipeline. `two_stage`: may it be ahead at all?
inline constexpr size_t ring_ag_rounds_ahead(size_t rounds, bool two_stage, bool rx_credit, size_t slots) noexcept {
    return std::min(rounds, !two_stage ? size_t{1} : rx_credit ? slots : size_t{2});
}

// Calls f(std::integral_constant<int, W>{}) for the running world size, so launch sites pick the
// `template <int W>` kernels in one place. The caller has already checked ring_world_supported.
template <class F>
inline decltype(auto) ring_dispatch_world(int world, F&& f) {
    if (world == 2) return f(std::integral_constant<int, 2>{});
    if (world == 3) return f(std::integral_constant<int, 3>{});
    return f(std::integral_constant<int, 4>{});
}

struct RingDispatchConfig {
    bool   ring_direct_enabled = true;
    bool   ring_proxy_running  = false;
    int    world_size          = static_cast<int>(kGpuDirectRingWorldSize);
    size_t ring_max_elems      = 512u * 5120u;    // Default M <= 512 (keeps L36..L39 non-SP tail on Direct-MR Ring!)
    size_t ring_rsag_min_elems = 8u * 5120u + 1u; // M > 8 (n > 40960) -> 2-round RS_F32_AG_BF16
    bool   ar_bf16_ag_enabled  = true;
    bool   decode_rsag_enabled = true;
};

inline RingDispatchMode select_ring_direct_mode(
    const RingDispatchConfig& cfg,
    size_t num_elems,
    bool bf16_ag_exact
) noexcept {
    if (!cfg.ring_direct_enabled || !cfg.ring_proxy_running ||
        !ring_world_supported(cfg.world_size) ||
        num_elems == 0u || num_elems > cfg.ring_max_elems) {
        return RingDispatchMode::FALLBACK_HOST_SYNC;
    }
    if (bf16_ag_exact && cfg.ar_bf16_ag_enabled && cfg.decode_rsag_enabled &&
        num_elems >= ring_rsag_floor(cfg.world_size) && num_elems >= cfg.ring_rsag_min_elems) {
        return RingDispatchMode::RING_RS_F32_AG_BF16;
    }
    return RingDispatchMode::RING_ALLREDUCE_F32;
}

// Peer order. ds41_tp_layout.hpp owns it, these are the names the ring code uses. Without a world
// argument: four ranks, the conflict-free 1-factorization of K4, no range checks.
DS41_RING_HD inline constexpr int ring_peer_rank(int self_rank, int peer_idx) noexcept {
    return ds41::tp::tp4_peer_rank(self_rank, peer_idx);
}

DS41_RING_HD inline constexpr int ring_peer_index(int self_rank, int peer_rank) noexcept {
    return ds41::tp::tp4_peer_index(self_rank, peer_rank);
}

// With a world argument (3 or 4), no range checks either: kernels use it. TP3 is a switchless triangle where every
// peer is one hop away: k = 0 is the next rank (port 0), k = 1 the previous rank (port 1).
// Unlike TP4 the order is not symmetric: rank r sits at index 1 - k of its k-th peer, so a TP3
// sender must address the remote `rx_buf` / flags with ring_peer_index(peer, self, 3).
DS41_RING_HD inline constexpr int ring_peer_rank(int self_rank, int peer_idx, int world) noexcept {
    if (world == 2) return ds41::tp::tp2_peer_rank(self_rank, peer_idx);
    return world == 3 ? ds41::tp::tp3_peer_rank(self_rank, peer_idx) : ds41::tp::tp4_peer_rank(self_rank, peer_idx);
}

DS41_RING_HD inline constexpr int ring_peer_index(int self_rank, int peer_rank, int world) noexcept {
    if (world == 2) return ds41::tp::tp2_peer_index(self_rank, peer_rank);
    return world == 3 ? ds41::tp::tp3_peer_index(self_rank, peer_rank) : ds41::tp::tp4_peer_index(self_rank, peer_rank);
}

// Receive credit. A slot is reused every kGpuDirectRingSlots ops, and a peer's RDMA write for seq + 3
// lands in the rx_buf that holds seq. Local send completion says nothing about that peer's reader, so
// with three ranks the reader publishes `rx_consumed_seq` when it is done, its proxy then grants the
// slot to both peers (phase_ready_flag), and no payload is posted without the grant.
//
// Four ranks keep their wire protocol: only bulk ops and BCAST wait for the receiver. The small ops
// rely on every rank consuming seq before it submits seq + 1, which keeps all peers within one op of
// each other. A four-rank producer that submits further ahead needs this credit too.
DS41_RING_HD inline constexpr bool ring_uses_rx_credit(int world) noexcept { return world == 2 || world == 3; }

// Per-op receive-credit policy (Direct-MR):
//   - W == 3: every op waits for the peer's phase_ready_flag credit.
//   - W == 4: only bulk ops and rooted ops (BCAST/QTAIL) wait for credit; small lockstep
//     decode collectives rely on every rank consuming seq before submitting seq + 1.
//   - W == 2: matches W == 4 for small lockstep decode collectives (non-bulk, root < 0,
//     per-peer wire bytes <= pairwise_min_bytes), removing the per-op phase_ready_flag RTT.
//     Bulk ops, rooted ops (BCAST_ROOT0), and oversized ops (> pairwise_min_bytes) keep
//     explicit phase_ready_flag credit. Local rx_consumed_seq tracking (ring_uses_rx_credit)
//     remains active on W == 2 for bulk/bcast and two-sided fallback safety.
DS41_RING_HD inline constexpr bool ring_op_is_bulk(GpuDirectRingOp op) noexcept {
    switch (op) {
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:
        case GpuDirectRingOp::PREFILL_RS_F32_TO_BF16:
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP:
        case GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP:
            return true;
        default:
            return false;
    }
}

DS41_RING_HD inline constexpr bool ring_uses_rx_credit_for_op(
    int world, GpuDirectRingOp op, size_t peer_bytes, size_t pairwise_min_bytes
) noexcept {
    if (world == 3) return true;
    if (world != 2) return false;
    if (ring_op_root(op) >= 0 || ring_op_is_bulk(op)) return true;
    return peer_bytes > pairwise_min_bytes;
}

// Wraparound-safe 64-bit sequence ordering: true iff `observed >= target` in modular 2^64 order.
DS41_RING_HD inline constexpr bool ring_seq_reached(uint64_t observed, uint64_t target) noexcept {
    return static_cast<int64_t>(observed - target) >= 0;
}

// Wraparound-safe strict 64-bit sequence ordering: true iff `a > b` in modular 2^64 order.
DS41_RING_HD inline constexpr bool ring_seq_gt(uint64_t a, uint64_t b) noexcept {
    return static_cast<int64_t>(a - b) > 0;
}

// Wraparound-safe 3-slot mapping relative to `initial_seq`:
// produces strict 0, 1, 2, 0, 1, 2, ... cadence even across UINT64_MAX -> 0 -> 1!
DS41_RING_HD inline constexpr uint32_t ring_slot_index(uint64_t seq, uint64_t initial_seq = 0ull) noexcept {
    return static_cast<uint32_t>(((seq - initial_seq) - 1ull) % static_cast<uint64_t>(kGpuDirectRingSlots));
}

// Deterministic Host+Device dual-rail decision shared by proxy & GPU wait kernels.
DS41_RING_HD inline constexpr bool ring_use_dual_rail(
    size_t wire_bytes, uint32_t flags, bool rsbal_enabled, size_t rsbal_min_bytes
) noexcept {
    if ((flags & kRingFlagForceDualRail) != 0u) return wire_bytes >= 2u;
    if (!rsbal_enabled) return false;
    if ((flags & kRingFlagRsbalDualRail) == 0u) return false;
    return wire_bytes >= rsbal_min_bytes && wire_bytes >= 2u;
}

// Deterministic Host+Device quad-rail decision for world == 2 when 4 rails are active (rsbal_mode >= 2).
// Requires wire_bytes >= rsbal_min_bytes && wire_bytes >= 16384u so quad-rail structurally implies dual-rail.
DS41_RING_HD inline constexpr bool ring_use_quad_rail(
    size_t wire_bytes, uint32_t flags, uint32_t rsbal_mode, size_t rsbal_min_bytes
) noexcept {
    if (rsbal_mode < 2u) return false;
    if ((flags & kRingFlagRsbalDualRail) == 0u) return false;
    return wire_bytes >= rsbal_min_bytes && wire_bytes >= kGpuDirectRingQuadRailMinBytes;
}

// ---- Native byte all-gather of the switchless four-rank ring (IRingTransport::is_ring4) ----
// Every rank sends the first half of its part clockwise and the rest counterclockwise, three hops each, so nothing
// needs the relay to the opposite rank. On a ring4, min_bytes defaults to 131072 and arrival_unpack defaults to on;
// waves remain opt-in (0). All three are ignored on switched clusters and three-rank rings.
inline constexpr size_t kRing4AgDefaultMinBytes      = 131072u;
inline constexpr bool   kRing4AgDefaultArrivalUnpack = true;

struct Ring4AgConfig {
    // DS41_RING4_AG_MIN_BYTES: all-gathers above this many bytes per rank take the native ring (default 131072 on
    // ring4). 0: the shared DS41_ROCE_PAIRWISE_MIN_BYTES decides, as for reduce-scatter, all-to-all and W2, which
    // this leaves alone.
    size_t min_bytes      = 0u;
    // DS41_RING4_AG_WAVE_KB * 1024: each half goes out in waves of this size, and a wave is forwarded as soon as
    // it is here. 0: a half is forwarded once it is complete.
    size_t wave_bytes     = 0u;
    // DS41_RING4_AG_ARRIVAL_UNPACK: unpack the opposite rank first (default 1 on ring4). Its two halves land after
    // the second hop, those of the neighbors after the third.
    bool   arrival_unpack = false;
};

inline constexpr size_t   kRing4AgMinWaveBytes  = 4096u;
inline constexpr size_t   kRing4AgMaxWaves      = 4096u; // per half; far below the 2^15 a wave flag can count
inline constexpr uint32_t kRing4AgWavesInFlight = 4u;    // unacknowledged waves per direction and rail

// Decimal digits only. Unset, empty, 0 or anything else: 0. Other values are clamped to [lo, hi].
inline size_t ring4_ag_parse(const char* env, size_t lo, size_t hi) noexcept {
    if (!env || env[0] == '\0') return 0u;
    size_t v = 0u;
    for (const char* p = env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return 0u;
        v = std::min<size_t>(v * 10u + static_cast<size_t>(*p - '0'), hi);
    }
    return v == 0u ? 0u : std::max(v, lo);
}

// Everything off without a ring4 transport, whatever the environment says.
inline Ring4AgConfig ring4_ag_config(bool is_ring4, const char* min_bytes_env, const char* wave_kb_env,
                                     const char* arrival_env) noexcept {
    Ring4AgConfig c{};
    if (!is_ring4) return c;
    c.min_bytes = (!min_bytes_env || min_bytes_env[0] == '\0')
        ? kRing4AgDefaultMinBytes
        : ring4_ag_parse(min_bytes_env, 4096u, 16u * 1024u * 1024u);
    c.wave_bytes     = ring4_ag_parse(wave_kb_env, 64u, 16u * 1024u) * 1024u;
    c.arrival_unpack = ds41::parse_bool_with_default(arrival_env, kRing4AgDefaultArrivalUnpack);
    return c;
}

// The proxy (which path) and the launcher (which unpack order) ask the same question. A part must fill both rails.
inline constexpr bool ring4_ag_native(bool is_ring4, size_t part_bytes, bool dual, size_t pairwise_min_bytes,
                                      size_t ag_min_bytes) noexcept {
    return is_ring4 && dual && part_bytes >= 64u && part_bytes > (ag_min_bytes != 0u ? ag_min_bytes : pairwise_min_bytes);
}

// Peer index (ring_peer_index) whose rows are unpacked i-th.
inline constexpr int ring4_ag_unpack_peer(int i, bool arrival) noexcept {
    return arrival && i < 2 ? 1 - i : i;
}

// The ranks must cut and count waves alike and take the same path, so both values are part of the startup agreement.
// Off leaves the digest as it was. The unpack order is local to a rank.
inline constexpr uint64_t ring4_ag_fold_startup_agreement(uint64_t digest, const Ring4AgConfig& c) noexcept {
    if (c.min_bytes == 0u && c.wave_bytes == 0u) return digest;
    for (const uint64_t v : {uint64_t{0x52344147'30303031ull}, uint64_t{c.min_bytes}, uint64_t{c.wave_bytes}}) { // "R4AG0001"
        for (int i = 0; i < 8; ++i) {
            digest ^= (v >> (8 * i)) & 0xFFull;
            digest *= 1099511628211ull;
        }
    }
    return digest;
}

// One half, cut into waves. The last one takes a rest of less than kRing4AgMinWaveBytes with it, so every wave
// fills both rails.
struct Ring4AgWaves {
    size_t bytes = 0u;
    size_t wave  = 0u;
    size_t count = 1u;
    constexpr size_t off(size_t w) const noexcept { return w * wave; }
    constexpr size_t len(size_t w) const noexcept { return w + 1u < count ? wave : bytes - off(w); }
};
inline constexpr Ring4AgWaves ring4_ag_waves(size_t half_bytes, size_t wave_bytes) noexcept {
    if (wave_bytes < kRing4AgMinWaveBytes || half_bytes <= wave_bytes) return {half_bytes, half_bytes, 1u};
    size_t count = (half_bytes + wave_bytes - 1u) / wave_bytes;
    if (half_bytes - (count - 1u) * wave_bytes < kRing4AgMinWaveBytes) --count;
    if (count > kRing4AgMaxWaves) return {half_bytes, half_bytes, 1u};
    return {half_bytes, wave_bytes, count};
}

// All waves of one half share a flag per rail. The last wave writes `seq`, the value every other op expects there.
// The ones before it write `seq - (left << 48)` with `left` waves to come: far behind every sequence number in use, so
// no wait on this cell takes it for a finished op, and never equal to what an older op left there.
inline constexpr uint64_t ring4_ag_wave_flag(uint64_t seq, size_t left) noexcept {
    return seq - (static_cast<uint64_t>(left) << 48);
}
inline constexpr size_t ring4_ag_waves_landed(uint64_t flag, uint64_t seq, size_t count) noexcept {
    if (ring_seq_reached(flag, seq)) return count;
    const uint64_t behind = seq - flag;
    const uint64_t left   = behind >> 48;
    return (behind & ((1ull << 48) - 1ull)) == 0ull && left < count ? count - static_cast<size_t>(left) : 0u;
}

// One direction of the split ring4 broadcast (kRingFlagRing4Split): the first half of a chunk travels
// 0 -> 1 -> 2 -> 3, the second half 0 -> 3 -> 2 -> 1. Each half is cut into segments, and a rank passes a
// segment on as soon as it has it. A segment has one flag per rail in peer_wave_rx_flag, 12 in total.
inline constexpr uint32_t kRing4BcastMaxSegs  = 6u;
inline constexpr size_t   kRing4BcastSegBytes = size_t{1} << 20;

struct Ring4BcastHalf {
    size_t   off       = 0u; // inside the chunk
    size_t   bytes     = 0u;
    size_t   seg_bytes = 0u; // of all segments but the last
    uint32_t n_segs    = 1u; // at least one, so that even an empty half sends its flag

    constexpr size_t seg_off(uint32_t i) const noexcept { return off + static_cast<size_t>(i) * seg_bytes; }
    constexpr size_t seg_len(uint32_t i) const noexcept {
        return i + 1u < n_segs ? seg_bytes : bytes - static_cast<size_t>(i) * seg_bytes;
    }
};

// `dir` 0 = clockwise, 1 = counterclockwise. Depends on the chunk size only, so all ranks agree.
inline constexpr Ring4BcastHalf ring4_bcast_half(size_t chunk_bytes, int dir) noexcept {
    const size_t half = chunk_bytes >= 4096u ? (chunk_bytes / 2u) & ~size_t{63} : chunk_bytes / 2u;
    Ring4BcastHalf h{};
    h.off   = dir == 0 ? 0u : half;
    h.bytes = dir == 0 ? half : chunk_bytes - half;
    const size_t want = (h.bytes + kRing4BcastSegBytes - 1u) / kRing4BcastSegBytes;
    h.n_segs = want <= 1u ? 1u : static_cast<uint32_t>(want < kRing4BcastMaxSegs ? want : kRing4BcastMaxSegs);
    h.seg_bytes = h.n_segs == 1u ? h.bytes : (h.bytes / h.n_segs + 4095u) & ~size_t{4095};
    return h;
}

// Host+Device quarter partition matching `ds41::comm::make_quarter_partition` identically.
struct RingQuarterPartition {
    size_t q_off[5];
    size_t q_len[4];
};

DS41_RING_HD inline RingQuarterPartition ring_make_quarter_partition(size_t num_elems) noexcept {
    const size_t q_base = (num_elems / 4u) & ~static_cast<size_t>(3u);
    RingQuarterPartition p{};
    p.q_off[0] = 0u;
    p.q_off[1] = q_base;
    p.q_off[2] = 2u * q_base;
    p.q_off[3] = 3u * q_base;
    p.q_off[4] = num_elems;
    p.q_len[0] = p.q_off[1] - p.q_off[0];
    p.q_len[1] = p.q_off[2] - p.q_off[1];
    p.q_len[2] = p.q_off[3] - p.q_off[2];
    p.q_len[3] = p.q_off[4] - p.q_off[3];
    return p;
}

// Parts of a three-rank vector start on multiples of 64 elements: a whole number of cache lines in
// BF16 and FP32, and half a part (one rail) is one too. A third of M * 5120 rounded down to 4 is only
// 4 mod 8 for M = 2, 5, 8, ..., where a kernel that loads 8 BF16 values at once would trap. Quarters
// of M * 5120 are multiples of 1280, so four ranks keep the original rule and wire layout.
inline constexpr size_t kRingThirdAlignElems = 64u;

// The partition for any supported world. Every part but the last is rounded down, the last takes the
// rest, so `q_len[world - 1]` is the longest. Two ranks: fewer than 128 elements all go to rank 1;
// for every M * 5120 (M >= 1), both halves are strictly equal (M * 2560). Three ranks: fewer than 192
// elements all go to rank 2.
inline RingQuarterPartition ring_make_partition(size_t num_elems, int world) noexcept {
    const size_t align = (world == 2 || world == 3) ? kRingThirdAlignElems : 4u;
    const size_t base = (num_elems / static_cast<size_t>(world)) & ~(align - 1u);
    RingQuarterPartition p{};
    for (int q = 0; q < world; ++q) {
        p.q_off[q] = static_cast<size_t>(q) * base;
        p.q_len[q] = q + 1 < world ? base : num_elems - p.q_off[q];
    }
    p.q_off[world] = num_elems;
    return p;
}

// 64-element aligned halves for world == 2 device code (splits M * 5120 into two equal M * 2560 halves).
struct RingHalfPartition {
    size_t off[2];
    size_t len[2];
};

DS41_RING_HD inline RingHalfPartition ring_make_half_partition(size_t num_elems) noexcept {
    const size_t base = (num_elems / 2u) & ~(kRingThirdAlignElems - 1u);
    RingHalfPartition p{};
    p.off[0] = 0u;
    p.off[1] = base;
    p.len[0] = base;
    p.len[1] = num_elems - base;
    return p;
}

// The same thirds for device code (ring_make_partition is host only).
struct RingThirdPartition {
    size_t off[3];
    size_t len[3];
};

DS41_RING_HD inline RingThirdPartition ring_make_third_partition(size_t num_elems) noexcept {
    const size_t base = (num_elems / 3u) & ~(kRingThirdAlignElems - 1u);
    RingThirdPartition p{};
    p.off[0] = 0u;
    p.off[1] = base;
    p.off[2] = 2u * base;
    p.len[0] = base;
    p.len[1] = base;
    p.len[2] = num_elems - 2u * base;
    return p;
}

// Per-rank parts of an RS_F32_AG_BF16_2ROUND payload: quarters at W == 4, thirds at W == 3, halves at W == 2.
template <int W>
struct RingRankPartition {
    static_assert(W == 4 || W == 3 || W == 2);
    std::conditional_t<W == 4, RingQuarterPartition,
        std::conditional_t<W == 3, RingThirdPartition, RingHalfPartition>> p;
    DS41_RING_HD explicit RingRankPartition(size_t num_elems) noexcept {
        if constexpr (W == 4) p = ring_make_quarter_partition(num_elems);
        else if constexpr (W == 3) p = ring_make_third_partition(num_elems);
        else p = ring_make_half_partition(num_elems);
    }
    DS41_RING_HD size_t len(int r) const noexcept {
        if constexpr (W == 4) return p.q_len[r];
        else return p.len[r];
    }
    DS41_RING_HD size_t off(int r) const noexcept {
        if constexpr (W == 4) return p.q_off[r];
        else return p.off[r];
    }
};

// Direct-MR RSAG: round-1 FP32 lands in the upper half of rx_buf, round-2 BF16 in the lower half.
// Round 2 needs half the bytes of round 1, so it fits whenever round 1 does.
DS41_RING_HD inline bool ring2_rsag_fits(size_t num_elems, size_t rx_capacity_bytes) noexcept {
    return ring_make_half_partition(num_elems).len[1] * sizeof(float) <= rx_capacity_bytes / 2u;
}

DS41_RING_HD inline bool ring3_rsag_fits(size_t num_elems, size_t rx_capacity_bytes) noexcept {
    return ring_make_third_partition(num_elems).len[2] * sizeof(float) <= rx_capacity_bytes / 2u;
}

// Outer-shareable DMA barrier for ARM64 Grace/GB10 host->GPU visibility.
inline void ring_host_to_gpu_dma_fence() noexcept {
#if defined(__aarch64__) && !defined(__CUDA_ARCH__)
    asm volatile("dmb osh" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

// Host-side acquire/release helpers on plain POD uint64_t doorbells (shared with CUDA device code).
inline uint64_t ring_host_load_acquire(const uint64_t* ptr) noexcept {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

inline void ring_host_store_release(uint64_t* ptr, uint64_t val) noexcept {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
    ds41::arm64_dsb_sy();
}

inline uint32_t ring_host_load_acquire_u32(const uint32_t* ptr) noexcept {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

inline void ring_host_store_release_u32(uint32_t* ptr, uint32_t val) noexcept {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
    ds41::arm64_dsb_sy();
}

inline uint32_t ring_host_or_release_u32(uint32_t* ptr, uint32_t mask) noexcept {
    const uint32_t prev = __atomic_fetch_or(ptr, mask, __ATOMIC_RELEASE);
    ds41::arm64_dsb_sy();
    return prev;
}

// Latch the first non-zero fault code (1..5) atomically without bitwise-ORing distinct codes.
inline uint32_t ring_host_latch_fault_release_u32(uint32_t* ptr, uint32_t code) noexcept {
    if (code == 0u) return ring_host_load_acquire_u32(ptr);
    uint32_t expected = 0u;
    if (__atomic_compare_exchange_n(ptr, &expected, code, false, __ATOMIC_RELEASE, __ATOMIC_ACQUIRE)) {
        ds41::arm64_dsb_sy();
        return 0u;
    }
    return expected;
}

// ============================================================================
// Overflow-Safe Transfer Bounds & SCHED_FIFO RT-Budget Guards
// ============================================================================
inline constexpr bool ring_span_fits(size_t cap, size_t off, size_t nbytes) noexcept {
    return off <= cap && nbytes <= (cap - off);
}

inline constexpr bool ring_u64_span_fits(uint64_t cap, uint64_t off, uint64_t nbytes) noexcept {
    return off <= cap && nbytes <= (cap - off);
}

inline constexpr bool ring_addr_span_valid(uint64_t base, uint64_t len) noexcept {
    return base != 0u && len > 0u && (len - 1u) <= (std::numeric_limits<uint64_t>::max() - base);
}

struct RingTransferSpan {
    size_t slab_bytes = 0u;
    size_t local_off  = 0u;
    size_t remote_off = 0u;
    size_t data_bytes = 0u;
    size_t flag_off   = 0u;
};

inline constexpr bool ring_transfer_span_valid(const RingTransferSpan& s) noexcept {
    if (s.slab_bytes == 0u) return false;
    if ((s.flag_off & (alignof(uint64_t) - 1u)) != 0u) return false;
    if (!ring_span_fits(s.slab_bytes, s.flag_off, sizeof(uint64_t))) return false;
    if (s.data_bytes == 0u) return true;
    if (s.data_bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) return false;
    return ring_span_fits(s.slab_bytes, s.local_off, s.data_bytes) &&
           ring_span_fits(s.slab_bytes, s.remote_off, s.data_bytes);
}

using ds41::sched_guard::SchedFifoGuardReason;
using ds41::sched_guard::sched_fifo_guard_reason_name;
using ds41::sched_guard::SchedFifoDecision;
using ds41::sched_guard::evaluate_sched_rt_runtime_str;
using ds41::sched_guard::check_sched_fifo_guard;

inline void ring_cpu_pause() noexcept {
#if defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// Wait of the ring proxy inside an operation that is in flight (for the GPU, a
// peer flag or a send completion). `idle_polls` counts the polls without
// progress since the last progress; the caller sets it to 0 on progress and
// does not call this on a poll that reaped a send completion. With
// `inflight_ticks` 0 (the default) this is exactly ring_cpu_pause(). Otherwise,
// after kInflightSpinPolls empty polls, each further one asks for a WFET wait
// of at most `inflight_ticks` (a requested cap: WFET is a hint), and never
// beyond the operation's budget: `start_ticks` is the CNTVCT_EL0 value taken
// when the operation started and `timeout_ticks` its timeout, both from the
// same single snapshot as the steady-clock deadline. The budget is looked at
// before every nap; kTimeout means it is used up and the caller reports the
// timeout. Timing only: every condition is polled again after the wait.
inline ds41::arm64_wfet::InflightStep ring_inflight_pause(
    uint32_t& idle_polls, uint64_t inflight_ticks, uint64_t start_ticks, uint64_t timeout_ticks
) noexcept {
    using ds41::arm64_wfet::InflightStep;
    if (inflight_ticks == 0ull) {
        ring_cpu_pause();
        return InflightStep::kSpin;
    }
    const uint64_t now = ds41::arm64_wfet::read_cntvct();
    const ds41::arm64_wfet::InflightPlan plan =
        ds41::arm64_wfet::plan_inflight_poll(idle_polls, inflight_ticks, now - start_ticks, timeout_ticks);
    if (plan.step == InflightStep::kNap) {
        ds41::arm64_wfet::nap_until_ticks(now + plan.nap_ticks);
    } else if (plan.step == InflightStep::kSpin) {
        ring_cpu_pause();
    }
    return plan.step;
}

// ============================================================================
// GpuDirectRingSlot & GpuDirectRingControl (128B cache-line aligned POD)
// ============================================================================
struct alignas(kGpuDirectRingCacheLine) RingPeerRxFlag {
    uint64_t seq;
};
static_assert(sizeof(RingPeerRxFlag) == kGpuDirectRingCacheLine,
              "RingPeerRxFlag must occupy its own 128-byte cache line");

struct alignas(kGpuDirectRingCacheLine) GpuDirectRingSlot {
    // Cache line 0: GPU -> CPU proxy doorbell (isolated to prevent false sharing)
    alignas(kGpuDirectRingCacheLine) uint64_t gpu_ready_seq;
    // GPU -> CPU proxy as well: the last seq whose payload (rx_buf, aux_buf, own operand in tx_buf)
    // will not be read again. Required if ring_uses_rx_credit(world_size), unused otherwise.
    // Publish with release semantics after the last read: ring_host_release_slot on the host. On the GPU
    // the wait for op `seq + 1` publishes `seq` (ds41_ring_release_prev_slot).
    uint64_t rx_consumed_seq;

    // Cache line 1: CPU proxy -> GPU completion doorbell & status (legacy / fallback)
    alignas(kGpuDirectRingCacheLine) uint64_t cpu_done_seq;
    uint32_t status;
    uint32_t last_wire_rounds;

    // Cache line 2: Operation descriptor written before releasing gpu_ready_seq
    alignas(kGpuDirectRingCacheLine) GpuDirectRingOp op;
    uint32_t flags;
    uint64_t elem_count;
    uint32_t dtype_bytes;
    uint32_t reserved0;

    // Host-virtual payload pointers (CPU proxy + RDMA MR registration)
    uint8_t* tx_buf;
    uint8_t* rx_buf[kGpuDirectRingPeers];
    uint8_t* aux_buf; // Own reduced BF16 quarter Q_rank for RS_F32_AG_BF16_2ROUND

    // Device-visible payload pointers (same as host_ptr on GB10 cuMemCreate HOST_NUMA,
    // or cudaHostGetDevicePointer on cudaHostAllocMapped fallback)
    uint8_t* dev_tx_buf;
    uint8_t* dev_rx_buf[kGpuDirectRingPeers];
    uint8_t* dev_aux_buf;

    // Per-buffer byte capacities
    size_t tx_capacity_bytes;
    size_t rx_capacity_bytes;
    size_t aux_capacity_bytes;

    // Isolated cache line: CPU proxy -> GPU slot send-credit release (Direct-MR).
    // Updated after all outbound RDMA_WRITEs from `tx_buf` for `seq` complete on local NIC!
    alignas(kGpuDirectRingCacheLine) uint64_t send_done_seq;

    // Isolated cache line: CPU proxy -> local GPU completion flag for `aux_buf` packing
    // inside Direct-MR `RS_F32_AG_BF16_2ROUND` (prevents GPU from consuming stale local
    // `dev_aux_buf` if all 3 remote Round-2 peer flags arrive before local BF16 packing!).
    alignas(kGpuDirectRingCacheLine) uint64_t local_aux_ready_seq;

    // Isolated per-(peer, rail) cache lines written directly by remote peer NICs via
    // inline IBV_WR_RDMA_WRITE of 8-byte `seq`:
    //   - peer_rx_flag[k][r]:    1-hop AR/AG, Round-2 BF16-AG, PREFILL_RS_F32_TO_BF16, ALLGATHER_BYTES_1HOP
    //   - peer_rx_flag_r1[k][r]: Round-1 FP32-RS inside RS_F32_AG_BF16_2ROUND
    //   - phase_ready_flag[k]:   receive credit from peer k (see ring_uses_rx_credit), and with four ranks
    //                            P1-1 Global 4-Rank Phase Isolation 8-byte inline phase_ack
    //                            written by phase-k peer `rank ^ (k + 1)` once its prior-phase RX
    //                            (and pre-Phase-0 drain) completes -> 0% CRS812 2-to-1 switch incast!
    alignas(kGpuDirectRingCacheLine) RingPeerRxFlag peer_rx_flag[kGpuDirectRingPeers][2];
    alignas(kGpuDirectRingCacheLine) RingPeerRxFlag peer_rx_flag_r1[kGpuDirectRingPeers][2];
    alignas(kGpuDirectRingCacheLine) RingPeerRxFlag phase_ready_flag[kGpuDirectRingPeers];

    // Wormhole 4-Wave Cut-Through RoCE isolated cache lines (zero false sharing across waves):
    //   - gpu_wave_ready_seq[w]:       GPU -> CPU proxy per-wave completion doorbell (waves 0..3)
    //   - local_wave_aux_ready_seq[w]: CPU proxy -> local GPU per-wave BF16 aux readiness (High-M)
    //   - peer_wave_rx_flag[k][w][r]:    Low-M 1-Hop AR & High-M Round-2 BF16 AG NIC flags
    //   - peer_wave_rx_flag_r1[k][w][r]: High-M Round-1 FP32 ReduceScatter NIC flags
    alignas(kGpuDirectRingCacheLine) RingPeerRxFlag gpu_wave_ready_seq[kRingWormholeNumWaves];
    alignas(kGpuDirectRingCacheLine) RingPeerRxFlag local_wave_aux_ready_seq[kRingWormholeNumWaves];
    alignas(kGpuDirectRingCacheLine) RingPeerRxFlag peer_wave_rx_flag[kGpuDirectRingPeers][kRingWormholeNumWaves][2];
    alignas(kGpuDirectRingCacheLine) RingPeerRxFlag peer_wave_rx_flag_r1[kGpuDirectRingPeers][kRingWormholeNumWaves][2];
};

static_assert(alignof(GpuDirectRingSlot) == kGpuDirectRingCacheLine,
              "GpuDirectRingSlot must be 128-byte cache-line aligned");
static_assert(offsetof(GpuDirectRingSlot, cpu_done_seq) >= kGpuDirectRingCacheLine,
              "cpu_done_seq must not share cache line with gpu_ready_seq");
static_assert(offsetof(GpuDirectRingSlot, rx_consumed_seq) < kGpuDirectRingCacheLine,
              "rx_consumed_seq must not move the fields that peers address");
static_assert(offsetof(GpuDirectRingSlot, op) >= 2u * kGpuDirectRingCacheLine,
              "op descriptor must not share cache line with cpu_done_seq");
static_assert(std::is_standard_layout<GpuDirectRingSlot>::value,
              "GpuDirectRingSlot must be standard-layout for CUDA device sharing");

struct alignas(kGpuDirectRingCacheLine) GpuDirectRingControl {
    alignas(kGpuDirectRingCacheLine) uint64_t gpu_seq_counter; // Graph-replay-safe monotonic counter
    uint64_t initial_seq;
    uint32_t self_rank;
    uint32_t world_size;
    uint32_t num_slots;
    uint32_t fault;
    uint32_t direct_mr_enabled;
    uint32_t rsbal_enabled;
    uint64_t rsbal_min_bytes;
    uint64_t slab_bytes;
    uint64_t layout_checksum;
    GpuDirectRingSlot slots[kGpuDirectRingSlots];
};

// Shared Host+Device predicate: true iff `slot` completes via Direct-MR NIC-written `peer_rx_flag`.
DS41_RING_HD inline bool ring_slot_uses_direct_peer_flags(
    const GpuDirectRingControl* ctrl,
    const GpuDirectRingSlot* slot
) noexcept {
    if (!ctrl || !slot || ctrl->direct_mr_enabled == 0u) return false;
    switch (slot->op) {
        case GpuDirectRingOp::ALLREDUCE_F32_1HOP:
        case GpuDirectRingOp::ALLREDUCE_BF16_1HOP:
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP:
        case GpuDirectRingOp::PREFILL_RS_F32_TO_BF16:
        case GpuDirectRingOp::ALLGATHER_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:
        case GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP:
        case GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR:
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT1_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT2_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT3_BYTES_1HOP:
            return true;
        case GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16: {
            const size_t M = static_cast<size_t>(slot->reserved0);
            if (M == 0u) return false;
            const size_t r1_base = (slot->rx_capacity_bytes / 2u) & ~static_cast<size_t>(127u);
            const size_t subq_f32_bytes  = M * static_cast<size_t>(kRingWormholeSubQuarterCols) * sizeof(float);
            const size_t subq_bf16_bytes = M * static_cast<size_t>(kRingWormholeSubQuarterCols) * sizeof(uint16_t);
            return (static_cast<size_t>(kRingWormholeNumWaves) * subq_f32_bytes <= (slot->rx_capacity_bytes - r1_base)) &&
                   (static_cast<size_t>(kRingWormholeNumWaves) * subq_bf16_bytes <= r1_base);
        }
        case GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16: {
            const size_t M = static_cast<size_t>(ring_wormhole_2wave_unpack_M(slot->reserved0));
            const uint32_t w0_cols = ring_wormhole_2wave_unpack_w0_cols(slot->reserved0);
            if (M == 0u || !ring_wormhole_2wave_valid_w0_cols(w0_cols)) return false;
            return ring_wormhole_2wave_rx_fits(slot->rx_capacity_bytes, M, w0_cols);
        }
        case GpuDirectRingOp::RS_F32_AG_BF16_2ROUND: {
            const RingQuarterPartition qp = ring_make_quarter_partition(static_cast<size_t>(slot->elem_count));
            const size_t r1_half = slot->rx_capacity_bytes / 2u;
            return (qp.q_len[3] * sizeof(float) <= r1_half);
        }
        default:
            return false;
    }
}

// World-3 counterpart of ring_slot_uses_direct_peer_flags: true if the op completes through
// peer_rx_flag, false if through cpu_done_seq. The wormhole ops and ALLTOALL_VAR_BYTES encode
// H / 4 column geometry and do not exist at world 3.
DS41_RING_HD inline bool ring3_op_uses_direct_peer_flags(
    GpuDirectRingOp op, size_t elem_count, size_t rx_capacity_bytes
) noexcept {
    switch (op) {
        case GpuDirectRingOp::ALLREDUCE_F32_1HOP:
        case GpuDirectRingOp::ALLREDUCE_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP:
        case GpuDirectRingOp::PREFILL_RS_F32_TO_BF16:
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT1_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT2_BYTES_1HOP:
        case GpuDirectRingOp::QTAIL_ROOT2_BF16:
        case GpuDirectRingOp::MESH3_2WAVE_F32_1HOP:
            return true;
        case GpuDirectRingOp::RS_F32_AG_BF16_2ROUND:
            return ring3_rsag_fits(elem_count, rx_capacity_bytes);
        default:
            return false;
    }
}

DS41_RING_HD inline bool ring3_uses_direct_peer_flags(
    const GpuDirectRingControl* ctrl, const GpuDirectRingSlot* slot
) noexcept {
    return ctrl && slot && ctrl->direct_mr_enabled != 0u &&
           ring3_op_uses_direct_peer_flags(
               slot->op, static_cast<size_t>(slot->elem_count), static_cast<size_t>(slot->rx_capacity_bytes));
}

// World-2 counterpart of ring_slot_uses_direct_peer_flags: 1-peer direct-MR ops only.
DS41_RING_HD inline bool ring2_op_uses_direct_peer_flags(
    GpuDirectRingOp op, size_t elem_count, size_t rx_capacity_bytes
) noexcept {
    switch (op) {
        case GpuDirectRingOp::ALLREDUCE_F32_1HOP:
        case GpuDirectRingOp::ALLREDUCE_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP:
        case GpuDirectRingOp::PREFILL_RS_F32_TO_BF16:
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT1_BYTES_1HOP:
            return true;
        case GpuDirectRingOp::RS_F32_AG_BF16_2ROUND:
            return ring2_rsag_fits(elem_count, rx_capacity_bytes);
        default:
            return false;
    }
}

DS41_RING_HD inline bool ring2_uses_direct_peer_flags(
    const GpuDirectRingControl* ctrl, const GpuDirectRingSlot* slot
) noexcept {
    return ctrl && slot && ctrl->direct_mr_enabled != 0u &&
           ring2_op_uses_direct_peer_flags(
               slot->op, static_cast<size_t>(slot->elem_count), static_cast<size_t>(slot->rx_capacity_bytes));
}

// Compile-time world for the CUDA kernels.
template <int W>
DS41_RING_HD inline bool ring_slot_uses_direct_peer_flags_w(
    const GpuDirectRingControl* ctrl, const GpuDirectRingSlot* slot
) noexcept {
    static_assert(W == 4 || W == 3 || W == 2);
    if constexpr (W == 4) return ring_slot_uses_direct_peer_flags(ctrl, slot);
    else if constexpr (W == 3) return ring3_uses_direct_peer_flags(ctrl, slot);
    else return ring2_uses_direct_peer_flags(ctrl, slot);
}

static_assert(alignof(GpuDirectRingControl) == kGpuDirectRingCacheLine,
              "GpuDirectRingControl must be 128-byte aligned");
static_assert(std::is_standard_layout<GpuDirectRingControl>::value,
              "GpuDirectRingControl must be standard-layout for CUDA device sharing");

// Total contiguous ring slab size in bytes matching GpuDirectRingAllocator::allocate_ring_slab.
// At W == 2 only 1 peer rx_buf[0] is allocated per slot (~153 MiB vs ~189 MiB at W == 3, ~225 MiB at W == 4).
DS41_RING_HD inline constexpr size_t ring_slab_bytes(
    int world,
    size_t slot_tx_bytes  = kRingSlotTxBytes,
    size_t slot_rx_bytes  = kRingSlotRxBytes,
    size_t slot_aux_bytes = kRingSlotAuxBytes
) noexcept {
    if (!ring_world_supported(world)) return 0u;
    const auto align_page = [](size_t v) constexpr noexcept -> size_t {
        return (v + (kGpuDirectRingPageAlign - 1u)) & ~(kGpuDirectRingPageAlign - 1u);
    };
    const size_t ctrl_bytes = align_page(sizeof(GpuDirectRingControl));
    const size_t tx_stride  = align_page(slot_tx_bytes);
    const size_t rx_stride  = align_page(slot_rx_bytes);
    const size_t aux_stride = (slot_aux_bytes > 0u) ? align_page(slot_aux_bytes) : 0u;
    const size_t num_peers  = static_cast<size_t>(world - 1);
    return ctrl_bytes + static_cast<size_t>(kGpuDirectRingSlots) * (tx_stride + num_peers * rx_stride + aux_stride);
}

// GPU-HBM (cudaMalloc) mirror of hot ring control metadata & slot pointers.
// Keeps ALL multi-CTA stage/reduce/unpack kernels 100% on GPU-L2-cached HBM so ONLY
// single-thread (`<<<1, 1>>>` / `threadIdx.x == 0`) kernels touch `HOST_NUMA` `ctrl`
// over NVLink-C2C!
// Producer-to-NIC Direct-MR W2 Slot-5 TX descriptor in GPU HBM.
// Populated by `ds41_ring_reserve_tx_slot_kernel` on `comm_stream_` and read-only
// in `rt_prefill_moe_w2_p16b_kernel` on `stream_` (zero HOST_NUMA reads in W2!).
#define DS41_RING_HAS_W2_DIRECT_MR_TX 1
#define DS41_RING_HAS_W2_DECOUPLED_TX 1
inline constexpr uint32_t kGpuDirectRingDecoupledBandSlots = 8u;

struct alignas(64) GpuRingDirectTxSlot {
    float*   tx_base;     // Registered Direct-MR TX slab pointer for reserved slot
    uint32_t self_rank;   // 0..3
    uint32_t slot_idx;    // 0..2
    uint32_t ok;          // 1 if slot reserved & healthy, 0 if fault
    uint32_t reserved0;
    uint64_t target_seq;  // Expected seq that signal_ready will publish
};
static_assert(alignof(GpuRingDirectTxSlot) == 64u,
              "GpuRingDirectTxSlot must be 64-byte aligned");
static_assert(std::is_standard_layout<GpuRingDirectTxSlot>::value,
              "GpuRingDirectTxSlot must be standard-layout for CUDA device sharing");

// A slot alone repeats every three signals. Check the full (wrapping)
// sequence as well as the slot selected by the signal path.
DS41_RING_HD inline bool ring_tx_reservation_matches(
    const GpuRingDirectTxSlot& tx, uint64_t seq, uint32_t slot_idx
) noexcept {
    return tx.ok == 1u && tx.tx_base != nullptr &&
           tx.target_seq == seq && tx.slot_idx == slot_idx;
}

struct alignas(64) GpuRingDevState {
    uint64_t gpu_seq_counter;
    uint64_t initial_seq;
    uint32_t self_rank;
    uint32_t fault_cached;
    uint8_t* tx_buf[kGpuDirectRingSlots];
    uint8_t* rx_buf[kGpuDirectRingSlots][kGpuDirectRingPeers];
    uint8_t* aux_buf[kGpuDirectRingSlots];
    // Cached config & per-slot descriptor mirror in GPU HBM (eliminates HOST_NUMA config reads).
    uint64_t rsbal_min_bytes;
    uint64_t rx_capacity_bytes;
    uint32_t direct_mr_enabled; // 0xFFFFFFFFu => lazy-populated from ctrl on first GPU use
    uint32_t rsbal_enabled;
    uint32_t slot_op[kGpuDirectRingSlots];
    uint32_t slot_flags[kGpuDirectRingSlots];
    // Wormhole active op mirror in GPU-HBM (zero HOST_NUMA reads in multi-CTA W2/wo_b/unpack!).
    uint64_t active_seq;
    uint32_t active_slot_idx;
    uint32_t active_op;
    uint32_t active_M;
    uint32_t slot_M[kGpuDirectRingSlots];
    // HBM-cached multi-CTA send-credit verification + 2-wave split metadata!
    uint64_t direct_mr_credit_seq;
    uint64_t direct_mr_credit_claim;
    uint32_t active_w0_cols;
    uint32_t slot_w0_cols[kGpuDirectRingSlots];
    // Direct-MR W2 Slot-5 TX reserved slot descriptors (indexed by desc_idx % 3).
    GpuRingDirectTxSlot direct_tx_slot[kGpuDirectRingSlots];

    // Device-local diagnostics and scheduling. No mapped slab changes.
    uint32_t profile_decode_wait;
    uint32_t p41a_compact_wait; // device-local, occupies padding before the timestamps
    uint64_t wait_begin_ns;
    uint64_t wait_end_ns;
    uint64_t wait_seq;
    // FlashOverlap Decoupled W2 TX per-band handoff (stream_ -> comm_stream_, zero
    // concurrent read/write of gpu_seq_counter or fault_cached across streams).
    uint64_t w2_decoupled_seq[kGpuDirectRingDecoupledBandSlots];
    uint32_t w2_decoupled_tx_ok[kGpuDirectRingDecoupledBandSlots];
    uint32_t w2_decoupled_rx_ok[kGpuDirectRingDecoupledBandSlots];
};

static_assert(alignof(GpuRingDevState) == 64u,
              "GpuRingDevState must be 64-byte aligned");
static_assert(std::is_standard_layout<GpuRingDevState>::value,
              "GpuRingDevState must be standard-layout for CUDA device sharing");

// Only the two single-wave AR waits. In particular a one-hop QKV gather
// with the same byte count must keep its own prefetch scheduling.
DS41_RING_HD inline bool ring_p41a_compact(const GpuRingDevState* ds, uint64_t lag,
                                          uint64_t elements, GpuDirectRingOp op) noexcept {
    if (!ds || lag || !ring_p41a_shape(elements) || !ds->p41a_compact_wait ||
        !ring_p41a_ar(op) || ds->direct_mr_enabled != 1u) return false;
    const auto slot = ring_slot_index(ds->gpu_seq_counter, ds->initial_seq);
    return ds->slot_op[slot] == static_cast<uint32_t>(op);
}

// ============================================================================
// GpuDirectRingAllocator: RDMA-registrable coherent ring slab allocator
//   1. Linux + CUDA 12.2+/13 GB10: cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA)
//      with read/write access granted to both HOST_NUMA (CPU/NIC ibv_reg_mr)
//      and DEVICE (Blackwell GPU at full 236 GB/s)!
//   2. Fallback 1 (CUDA runtime): cudaHostAlloc(..., cudaHostAllocMapped)
//   3. Fallback 2 (host-only / macOS / CI): 4096B-aligned posix_memalign
// ============================================================================
enum class RingAllocBackend : uint32_t {
    NONE             = 0u,
    CU_MEM_HOST_NUMA = 1u,
    CUDA_HOST_MAPPED = 2u,
    POSIX_MEMALIGN   = 3u,
};

struct GpuDirectRingSlabConfig {
    int      rank                   = 0;
    int      world_size             = static_cast<int>(kGpuDirectRingWorldSize);
    size_t   slot_tx_bytes          = kRingSlotTxBytes;  // 36 MiB default TX buffer per slot
    size_t   slot_rx_bytes          = kRingSlotRxBytes;  // 12 MiB default RX buffer per peer per slot
    size_t   slot_aux_bytes         = kRingSlotAuxBytes; // 3 MiB default own-quarter BF16 aux buffer
    uint64_t initial_seq            = 0ull;
    int      gpu_device_id          = 0;
    int      host_numa_id           = 0;
    bool     prefer_cu_mem_host_numa = true;
    bool     allow_cuda_mapped_fallback = true;
    bool     allow_posix_fallback   = true;
};

struct GpuDirectRingAllocation {
    void*            host_ptr    = nullptr;
    void*            dev_ptr     = nullptr;
    size_t           total_bytes = 0;
    size_t           aligned_bytes = 0;
    uint64_t         vmm_handle  = 0;
    RingAllocBackend backend     = RingAllocBackend::NONE;
};

class GpuDirectRingAllocator {
public:
    GpuDirectRingAllocator() = default;
    ~GpuDirectRingAllocator();

    GpuDirectRingAllocator(const GpuDirectRingAllocator&) = delete;
    GpuDirectRingAllocator& operator=(const GpuDirectRingAllocator&) = delete;

    // Allocates a single coherent, RDMA-registrable slab containing
    // GpuDirectRingControl + 3 slots x (tx_buf, rx_buf[0..2], aux_buf).
    bool allocate_ring_slab(const GpuDirectRingSlabConfig& cfg);
    void release();
    // Fatal GPU-fault teardown: retain the mapped slab until process/CUDA-context exit
    // when asynchronous GPU kernels cannot be proved quiescent.
    void detach_without_release() noexcept {
        slab_ = GpuDirectRingAllocation{};
        ctrl_host_ = nullptr;
        ctrl_dev_ = nullptr;
        dev_state_ = nullptr;
    }

    // Generic raw coherent allocation helper (for custom MR buffers if needed).
    static bool allocate_raw(
        size_t bytes,
        int gpu_device_id,
        int host_numa_id,
        bool prefer_vmm,
        bool allow_cuda_mapped,
        bool allow_posix,
        GpuDirectRingAllocation& out
    );
    static void free_raw(GpuDirectRingAllocation& alloc) noexcept;

    static const char* backend_name(RingAllocBackend b) noexcept;

    GpuDirectRingControl* control_host() const noexcept { return ctrl_host_; }
    GpuDirectRingControl* control_dev() const noexcept { return ctrl_dev_; }
    GpuRingDevState*      dev_state() const noexcept { return dev_state_; }
    bool                  sync_dev_state() noexcept;
    void*                 slab_host_ptr() const noexcept { return slab_.host_ptr; }
    void*                 slab_dev_ptr() const noexcept { return slab_.dev_ptr; }
    size_t                slab_bytes() const noexcept { return slab_.total_bytes; }
    uint64_t              layout_checksum() const noexcept { return ctrl_host_ ? ctrl_host_->layout_checksum : 0ull; }
    RingAllocBackend      backend() const noexcept { return slab_.backend; }
    bool                  is_allocated() const noexcept { return ctrl_host_ != nullptr; }

private:
    GpuDirectRingAllocation slab_{};
    GpuDirectRingControl*   ctrl_host_ = nullptr;
    GpuDirectRingControl*   ctrl_dev_  = nullptr;
    GpuRingDevState*        dev_state_ = nullptr;
};

// ============================================================================
// IRingTransport: Plug-in 4-rank Direct Mesh Transport Interface
//   - Live GB10 RoCE: `RdmaDirect4Mesh` (wraps 3 `DualRailRoceLink` QPs)
//   - Host/Mac CI:    `InProcessDirect4Transport` (4-thread dual-rail fabric)
// ============================================================================
struct RingPeerTransfer {
    int         peer_rank   = -1;
    const void* tx_ptr      = nullptr;
    size_t      tx_bytes    = 0;
    void*       rx_ptr      = nullptr;
    size_t      rx_bytes    = 0;
    size_t      wire_bytes  = 0; // Symmetric wire length = max(tx_bytes, rx_bytes)
    uint32_t    seq         = 0;
    bool        dual_rail   = false; // True => RSBAL 50/50 dual-rail split
    bool        inline_hint = false; // True => <= 256B inline send fast-path hint
};

struct RingTransportStats {
    uint64_t rounds_completed    = 0;
    uint64_t exchanges_completed = 0;
    uint64_t total_tx_bytes      = 0;
    uint64_t rail0_tx_bytes      = 0;
    uint64_t rail1_tx_bytes      = 0;
    uint64_t inline_tx_count     = 0;
};

class IRingTransport {
public:
    virtual ~IRingTransport() = default;

    virtual int    rank() const noexcept = 0;
    virtual int    world_size() const noexcept = 0;
    virtual size_t max_msg_bytes() const noexcept = 0;

    // Posts up to 3 simultaneous full-duplex peer transfers and waits for all to finish.
    virtual bool exchange_round(const RingPeerTransfer* xfers, size_t count) = 0;

    // Optional Zero-Copy Direct-MR RDMA-Write + inline flag interface.
    virtual bool supports_direct_mr() const noexcept { return false; }
    // True for 4-node switchless rings (0-1-2-3-0) where rank^1 and rank^3 are
    // disjoint 1-hop physical neighbors and rank^2 is the 2-hop opposite rank.
    virtual bool is_ring4() const noexcept { return false; }
    // True for three ranks behind a switch: both peers arrive through one port, so bulk writes to a
    // receiver must come from one sender at a time. False for direct cables (one port per peer).
    virtual bool shared_port() const noexcept { return false; }
    virtual bool post_direct_write_with_flag(
        int peer_rank,
        uint32_t rail,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_val,
        uint64_t wr_id
    ) {
        (void)peer_rank; (void)rail; (void)local_data_off; (void)remote_data_off;
        (void)data_bytes; (void)remote_flag_off; (void)flag_val; (void)wr_id;
        return false;
    }
    virtual int poll_direct_send_cq(
        int peer_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes
    ) {
        (void)peer_rank; (void)rail; (void)wr_ids_out; (void)max_cqes;
        return 0;
    }
    virtual void record_direct_stats(
        size_t wire_bytes, size_t r0_bytes, size_t r1_bytes, bool inline_hit, bool new_round
    ) noexcept {
        (void)wire_bytes; (void)r0_bytes; (void)r1_bytes; (void)inline_hit; (void)new_round;
    }

    virtual RingTransportStats stats() const noexcept { return RingTransportStats{}; }

    // Number of active Direct-MR rails per peer (2 for standard dual-rail, 4 for optional quad-rail at W == 2).
    virtual uint32_t num_rails() const noexcept { return 2u; }
};

namespace detail {
template <typename T, typename = void>
struct HasDirectSlabApi : std::false_type {};

template <typename T>
struct HasDirectSlabApi<
    T,
    std::void_t<
        decltype(std::declval<const T&>().direct_slab_ready()),
        decltype(std::declval<T&>().post_direct_write_with_flag(0u, size_t(0), size_t(0), size_t(0), size_t(0), uint64_t(0), uint64_t(0))),
        decltype(std::declval<T&>().poll_direct_send_cq(0u, static_cast<uint64_t*>(nullptr), 0))
    >
> : std::true_type {};
} // namespace detail

// ============================================================================
// RdmaDirect4MeshT<LinkT>: Direct-4 3-Peer Dual-Rail RoCE IRingTransport Adapter
//   Reuses existing 3 peer `DualRailRoceLink` QPs (`rank^1, rank^2, rank^3`)
//   with simultaneous non-blocking post + wait and 50/50 RSBAL dual-rail split
//   across `rocep1s0f0` and `roceP2p1s0f0`.
//   Templated on `LinkT` (default `DualRailRoceLink`) so macOS host tests can
//   verify 100% of mesh logic with a mock link without linking libibverbs.
// ============================================================================
template <typename LinkT = DualRailRoceLink>
class RdmaDirect4MeshT final : public IRingTransport {
public:
    RdmaDirect4MeshT() = default;

    // `links[k]` leads to ring_peer_rank(rank, k, world), k = 0 .. world - 2.
    bool init(int rank, int world, LinkT* const* links, bool shared_port = false) noexcept {
        if (!ring_world_supported(world) || rank < 0 || rank >= world) return false;
        size_t cap = std::numeric_limits<size_t>::max();
        for (int k = 0; k < world - 1; ++k) {
            if (!links[k] || (k > 0 && links[k] == links[k - 1])) return false;
            cap = std::min<size_t>(cap, links[k]->direct_wire_capacity_bytes());
        }
        rank_ = rank;
        world_ = world;
        shared_port_ = shared_port;
        for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) links_[k] = k < world - 1 ? links[k] : nullptr;
        aux_link_ = nullptr;
        max_msg_bytes_ = cap;
        stats_ = RingTransportStats{};
        return cap > 0u;
    }
    bool init(int rank, LinkT* peer_xor1, LinkT* peer_xor2, LinkT* peer_xor3) noexcept {
        LinkT* const links[]{peer_xor1, peer_xor2, peer_xor3};
        return init(rank, static_cast<int>(kGpuDirectRingWorldSize), links);
    }

    int    rank() const noexcept override { return rank_; }
    int    world_size() const noexcept override { return world_; }
    size_t max_msg_bytes() const noexcept override { return max_msg_bytes_; }
    bool   shared_port() const noexcept override { return shared_port_; }

    void set_direct_mr_enabled(bool enabled) noexcept { direct_mr_enabled_ = enabled; }
    // Optional second dual-rail link (rails 2 & 3) for W == 2 quad-rail 400G mode.
    void set_aux_peer_link(LinkT* aux) noexcept { aux_link_ = (world_ == 2) ? aux : nullptr; }

    uint32_t num_rails() const noexcept override {
        if constexpr (detail::HasDirectSlabApi<LinkT>::value) {
            return (world_ == 2 && direct_mr_enabled_ && aux_link_ != nullptr && aux_link_->direct_slab_ready()) ? 4u : 2u;
        } else {
            return 2u;
        }
    }

    bool supports_direct_mr() const noexcept override {
        if constexpr (detail::HasDirectSlabApi<LinkT>::value) {
            for (int k = 0; k < world_ - 1; ++k) {
                if (!links_[k] || !links_[k]->direct_slab_ready()) return false;
            }
            return direct_mr_enabled_;
        } else {
            return false;
        }
    }

    bool post_direct_write_with_flag(
        int peer_rank,
        uint32_t rail,
        size_t local_data_off,
        size_t remote_data_off,
        size_t data_bytes,
        size_t remote_flag_off,
        uint64_t flag_val,
        uint64_t wr_id
    ) override {
        if constexpr (detail::HasDirectSlabApi<LinkT>::value) {
            if (peer_rank < 0 || peer_rank >= world_ || peer_rank == rank_) {
                return false;
            }
            if (world_ == 2 && rail >= 2u && rail < 4u) {
                if (!aux_link_) return false;
                return aux_link_->post_direct_write_with_flag(
                    rail - 2u, local_data_off, remote_data_off, data_bytes, remote_flag_off, flag_val, wr_id);
            }
            LinkT* link = links_[static_cast<size_t>(ring_peer_index(rank_, peer_rank, world_))];
            if (!link) return false;
            return link->post_direct_write_with_flag(
                rail, local_data_off, remote_data_off, data_bytes, remote_flag_off, flag_val, wr_id);
        } else {
            (void)peer_rank; (void)rail; (void)local_data_off; (void)remote_data_off;
            (void)data_bytes; (void)remote_flag_off; (void)flag_val; (void)wr_id;
            return false;
        }
    }

    int poll_direct_send_cq(
        int peer_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes
    ) override {
        if constexpr (detail::HasDirectSlabApi<LinkT>::value) {
            if (peer_rank < 0 || peer_rank >= world_ || peer_rank == rank_) {
                return -1;
            }
            if (world_ == 2 && rail >= 2u && rail < 4u) {
                if (!aux_link_) return -1;
                return aux_link_->poll_direct_send_cq(rail - 2u, wr_ids_out, max_cqes);
            }
            LinkT* link = links_[static_cast<size_t>(ring_peer_index(rank_, peer_rank, world_))];
            if (!link) return -1;
            return link->poll_direct_send_cq(rail, wr_ids_out, max_cqes);
        } else {
            (void)peer_rank; (void)rail; (void)wr_ids_out; (void)max_cqes;
            return 0;
        }
    }

    void record_direct_stats(
        size_t wire_bytes, size_t r0_bytes, size_t r1_bytes, bool inline_hit, bool new_round
    ) noexcept override {
        stats_.exchanges_completed += 1u;
        stats_.total_tx_bytes      += wire_bytes;
        stats_.rail0_tx_bytes      += r0_bytes;
        stats_.rail1_tx_bytes      += r1_bytes;
        if (inline_hit) stats_.inline_tx_count += 1u;
        if (new_round)  stats_.rounds_completed += 1u;
    }

    bool exchange_round(const RingPeerTransfer* xfers, size_t count) override {
        if (count == 0u) return true;
        if (!xfers || count > kGpuDirectRingPeers) return false;

        LinkT* posted_links[kGpuDirectRingPeers]{};
        size_t posted_idx[kGpuDirectRingPeers]{};
        size_t posted_count = 0u;

        // Phase 1: Stage (if not zero-copy direct-wire) and post all peer QPs back-to-back!
        for (size_t i = 0u; i < count; ++i) {
            const RingPeerTransfer& x = xfers[i];
            if (x.wire_bytes == 0u) continue;
            if (x.peer_rank < 0 || x.peer_rank >= world_ || x.peer_rank == rank_) {
                return false;
            }
            const int pidx = ring_peer_index(rank_, x.peer_rank, world_);
            LinkT* link = links_[static_cast<size_t>(pidx)];
            if (!link || x.wire_bytes > link->direct_wire_capacity_bytes() ||
                x.tx_bytes > x.wire_bytes || x.rx_bytes > x.wire_bytes) {
                return false;
            }
            uint8_t* wire_tx = link->direct_wire_send_ptr();
            if (!wire_tx) return false;
            if (x.tx_bytes > 0u && x.tx_ptr != static_cast<const void*>(wire_tx)) {
                if (!x.tx_ptr) return false;
                std::memcpy(wire_tx, x.tx_ptr, x.tx_bytes);
            }
            if (x.wire_bytes > x.tx_bytes) {
                std::memset(wire_tx + x.tx_bytes, 0, x.wire_bytes - x.tx_bytes);
            }
            if (!link->post_exchange_full_duplex(x.wire_bytes, x.seq, x.dual_rail)) {
                return false;
            }
            posted_links[posted_count] = link;
            posted_idx[posted_count] = i;
            ++posted_count;
        }

        // Phase 2: Wait for all posted peers to complete and copy out RX payloads.
        for (size_t k = 0u; k < posted_count; ++k) {
            LinkT* link = posted_links[k];
            const RingPeerTransfer& x = xfers[posted_idx[k]];
            if (!link->wait_exchange_full_duplex()) {
                return false;
            }
            const uint8_t* wire_rx = link->direct_wire_recv_ptr();
            if (x.rx_bytes > 0u && x.rx_ptr != static_cast<const void*>(wire_rx)) {
                if (!x.rx_ptr || !wire_rx) return false;
                std::memcpy(x.rx_ptr, wire_rx, x.rx_bytes);
            }

            size_t r0 = 0u, r1 = 0u;
            (void)dual_rail_split_bytes(
                x.wire_bytes, link->stripe_threshold_bytes(), x.dual_rail, r0, r1);
            stats_.exchanges_completed += 1u;
            stats_.total_tx_bytes += x.wire_bytes;
            stats_.rail0_tx_bytes += r0;
            stats_.rail1_tx_bytes += r1;
            if (x.inline_hint && x.wire_bytes <= kGpuDirectRingInlineMaxBytes) {
                stats_.inline_tx_count += 1u;
            }
        }
        if (posted_count > 0u) {
            stats_.rounds_completed += 1u;
        }
        return true;
    }

    RingTransportStats stats() const noexcept override { return stats_; }

private:
    int rank_ = 0;
    int world_ = static_cast<int>(kGpuDirectRingWorldSize);
    LinkT* links_[kGpuDirectRingPeers]{nullptr, nullptr, nullptr};
    LinkT* aux_link_ = nullptr;
    size_t max_msg_bytes_ = 0;
    bool direct_mr_enabled_ = true;
    bool shared_port_ = false;
    RingTransportStats stats_{};
};

using RdmaDirect4Mesh = RdmaDirect4MeshT<DualRailRoceLink>;

// ============================================================================
// InProcessDirect4Fabric & InProcessDirect4Transport (Host / Mac CI Testing)
//   Thread-safe 4-rank full-duplex dual-rail transport verifying wire symmetry,
//   RSBAL 50/50 rail split accounting, inline hint accounting, and cancellation.
// ============================================================================
class InProcessDirect4Fabric {
public:
    explicit InProcessDirect4Fabric(
        size_t max_msg_bytes = 16u * 1024u * 1024u,
        size_t stripe_threshold = kSingleRailThresholdBytes
    );
    ~InProcessDirect4Fabric();

    InProcessDirect4Fabric(const InProcessDirect4Fabric&) = delete;
    InProcessDirect4Fabric& operator=(const InProcessDirect4Fabric&) = delete;

    size_t max_msg_bytes() const noexcept { return max_msg_bytes_; }
    size_t stripe_threshold() const noexcept { return stripe_threshold_; }

    // Cancels any blocked waits cleanly (e.g. during error injection or teardown).
    void abort_all() noexcept;
    void reset() noexcept;

    // Non-blocking post + wait pairwise full-duplex exchange between `src_rank` and `xfer.peer_rank`.
    bool post_pair(int src_rank, const RingPeerTransfer& xfer);
    bool wait_pair(int src_rank, const RingPeerTransfer& xfer);
    bool exchange_pair(int src_rank, const RingPeerTransfer& xfer);

private:
    struct DirMailbox {
        uint64_t             written    = 0;
        uint64_t             read       = 0;
        std::vector<uint8_t> buf;
        size_t               wire_bytes = 0;
        uint32_t             seq        = 0;
    };

    struct PairChannel {
        std::mutex              mtx;
        std::condition_variable cv;
        DirMailbox              dir[2]; // dir[0]: lo->hi, dir[1]: hi->lo
    };

    static int pair_index(int a, int b) noexcept;

    size_t                max_msg_bytes_ = 0;
    size_t                stripe_threshold_ = kSingleRailThresholdBytes;
    std::atomic<bool>     aborted_{false};
    PairChannel           channels_[6]; // 6 undirected edges of K4
};

class InProcessDirect4Transport final : public IRingTransport {
public:
    InProcessDirect4Transport(InProcessDirect4Fabric& fabric, int rank,
                              int world = static_cast<int>(kGpuDirectRingWorldSize)) noexcept;

    int    rank() const noexcept override { return rank_; }
    int    world_size() const noexcept override { return world_; }
    size_t max_msg_bytes() const noexcept override { return fabric_.max_msg_bytes(); }

    bool exchange_round(const RingPeerTransfer* xfers, size_t count) override;
    RingTransportStats stats() const noexcept override;

private:
    InProcessDirect4Fabric& fabric_;
    int                     rank_ = 0;
    int                     world_ = static_cast<int>(kGpuDirectRingWorldSize);
    mutable std::mutex      stats_mtx_;
    RingTransportStats      stats_{};
};

// ============================================================================
// GpuDirectRingProxy: Single Pinned CPU RDMA Proxy Thread
//   - Pins to `cfg.pin_cpu` or `DS41_RING_PIN_CPU` / `DS41_PIN_CPU` via
//     `sched_setaffinity` on Linux (GB10 Cortex-X925 P-cores are 5..9, 15..19;
//     cores 0..4 and 10..14 are Cortex-A725)
//   - Active-spins on `slot.gpu_ready_seq` FIRST for sub-us GPU->NIC wakeup;
//     sleeps cleanly after `cfg.idle_spin_ns` (default 50 ms in engine, 2 ms in unit tests) for 0% idle CPU
//   - Dispatches all collective ops over `IRingTransport` with 50/50 RSBAL
//   - Supports clean RAII shutdown and full uint64_t sequence wraparound
// ============================================================================
// Default per-operation peer/slot/send-drain timeout (ms): 5 s baseline, raised to 30 s
// under DS41_LINK_GUARD=1 so long NVMe expert stalls on TP2/TP1 never trip false ring timeouts.
inline constexpr uint32_t kGpuDirectRingDefaultOpTimeoutMs   = 5000u;
inline constexpr uint32_t kGpuDirectRingLinkGuardOpTimeoutMs = 30000u;
inline constexpr uint32_t kGpuDirectRingDefaultSendCreditSpins = 30000000u;

constexpr uint32_t ring_op_timeout_ms(bool link_guard) noexcept {
    return link_guard ? kGpuDirectRingLinkGuardOpTimeoutMs : kGpuDirectRingDefaultOpTimeoutMs;
}

#if defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
constexpr uint32_t send_credit_backoff_ns(uint32_t spins) noexcept {
    return (spins < 4096u) ? 16u : ((spins < 16384u) ? 256u : 1024u);
}

struct GpuDirectRingProxyConfig {
    int      rank               = 0;
    int      world_size         = static_cast<int>(kGpuDirectRingWorldSize);
    int      pin_cpu            = -1; // < 0 => check DS41_RING_PIN_CPU / DS41_PIN_CPU (GB10 X925: 5..9, 15..19)
    int      sched_fifo_prio    = 50; // Comm proxy prio on Linux (ignores EPERM)
    uint64_t idle_spin_ns       = kGpuDirectRingEngineIdleSpinNs;
    uint64_t rsag_helper_spin_ns = kGpuDirectRingRsagHelperSpinNs;
    uint32_t idle_sleep_us      = kGpuDirectRingIdleSleepUs;
    uint32_t op_timeout_ms      = kGpuDirectRingDefaultOpTimeoutMs;
    bool     rsbal_enabled      = true;
    size_t   rsbal_min_bytes    = kGpuDirectRingRsbalMinBytes;
    size_t   inline_max_bytes   = kGpuDirectRingInlineMaxBytes;
    size_t   pairwise_min_bytes = kGpuDirectRingPairwiseMinBytes;
    // Switchless four-rank ring only: BF16 all-gathers from this size on go without the CPU relay (see
    // ds41_ring4_opt.hpp). 0: off.
    size_t   ring4_bf16_ag_min_bytes = 0u;
    // Switchless four-rank ring only (opt-in, default 0): decode AllReduce gathers from this size on go
    // without the opposite-rank CPU relay (3S per rank, 0-ULP bit-identical).
    size_t   ring4_decode_ar_min_bytes = 0u;
    // Switchless four-rank ring only: relay-free Paired-RS minimum total FP32 TX bytes for decode Wormhole / RSAG Round 1
    // (0 = off, 1 = all sizes, default 675,840 B = M >= 33 rows at H=5120 FP32).
    size_t   ring4_wormhole_paired_rs_min_bytes = 0u;
    bool     enable_direct_mr   = true;
    uint64_t initial_seq        = 0ull;
    size_t   ring4_ag_min_bytes  = 0u; // Ring4AgConfig; both are ignored unless the transport is a ring4
    size_t   ring4_ag_wave_bytes = 0u;
};

struct GpuDirectRingProxyStats {
    uint64_t ops_completed       = 0;
    uint64_t idle_sleep_count    = 0;
    uint64_t fault_count         = 0;
    uint64_t last_completed_seq  = 0;
    uint64_t direct_sends_posted      = 0;
    uint64_t direct_cqes_reaped       = 0;
    uint64_t direct_phase_acks_posted = 0;
    uint64_t wormhole_waves_dispatched = 0;
    uint64_t wormhole_low_m_ops        = 0;
    uint64_t wormhole_high_m_ops       = 0;
    uint64_t wormhole_ooo_waves        = 0;
    uint64_t inflight_naps             = 0; // DS41_HOST_WFET_INFLIGHT_NS: WFET waits requested inside Wormhole ops
    uint64_t inflight_reap_resets      = 0; // ... and polls where a reaped send completion reset the idle count
    bool     direct_mr_active         = false;
    bool     pinned_cpu_ok       = false;
    int      pinned_cpu_id       = -1;
    uint32_t rsag_threads        = 1; // Effective count including the proxy, after startup fallback
    uint64_t rsag_parallel_jobs  = 0; // Counts individual quarters / wave slices
    uint64_t rsag_helper_spin_ns = kGpuDirectRingRsagHelperSpinNs;
    uint64_t rsag_helper_parks   = 0; // Number of helper condvar parks after idle spin expiry
};

// Lock-free fast-path wake latch for an idle/napping RDMA proxy thread.
// Uses a seq_cst store-load Dekker pair so a caller waking an active/spinning
// proxy never acquires a mutex or issues a syscall, while a sleeping proxy is
// guaranteed never to miss a wake signal.
class ProxyWakeLatch {
public:
    void reset() noexcept {
        sleeping_.store(false, std::memory_order_release);
        wake_seq_.store(0u, std::memory_order_release);
        last_observed_wake_seq_ = 0u;
        early_wakes_.store(0u, std::memory_order_relaxed);
    }

    // Called from any producer thread before issuing imminent GPU/RDMA work.
    // Zero mutex/syscall when the proxy is already awake and spinning.
    void wake_if_sleeping() noexcept {
        wake_seq_.fetch_add(1u, std::memory_order_seq_cst);
        if (!sleeping_.load(std::memory_order_seq_cst)) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
        }
        cv_.notify_one();
    }

    // Called by stop() after setting `stop_requested = true`.
    void notify_stop() noexcept {
        {
            std::lock_guard<std::mutex> lk(mtx_);
        }
        cv_.notify_all();
    }

    // Called exclusively by the proxy thread on real work activity.
    void note_activity() noexcept {
        last_observed_wake_seq_ = wake_seq_.load(std::memory_order_acquire);
    }

    // Called exclusively by the proxy thread to nap up to `sleep_us` microseconds.
    // Returns true iff woken early by wake_if_sleeping() (not timeout or stop).
    template <class StopPred>
    bool wait_for_us(uint32_t sleep_us, StopPred&& stop_requested) noexcept {
        const uint64_t cur_wake = wake_seq_.load(std::memory_order_acquire);
        if (cur_wake != last_observed_wake_seq_) {
            last_observed_wake_seq_ = cur_wake;
            early_wakes_.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        bool woken = false;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            sleeping_.store(true, std::memory_order_seq_cst);
            cv_.wait_for(lk, std::chrono::microseconds(sleep_us), [&]() {
                if (stop_requested()) return true;
                const uint64_t w = wake_seq_.load(std::memory_order_seq_cst);
                if (w != last_observed_wake_seq_) {
                    woken = true;
                    return true;
                }
                return false;
            });
            sleeping_.store(false, std::memory_order_release);
        }
        if (woken) {
            last_observed_wake_seq_ = wake_seq_.load(std::memory_order_acquire);
            early_wakes_.fetch_add(1u, std::memory_order_relaxed);
        }
        return woken;
    }

    bool is_sleeping() const noexcept { return sleeping_.load(std::memory_order_acquire); }
    uint64_t early_wake_count() const noexcept { return early_wakes_.load(std::memory_order_acquire); }

private:
    std::atomic<bool>       sleeping_{false};
    std::atomic<uint64_t>   wake_seq_{0};
    uint64_t                last_observed_wake_seq_ = 0u;
    std::atomic<uint64_t>   early_wakes_{0};
    std::mutex              mtx_;
    std::condition_variable cv_;
};

class GpuDirectRingProxy {
public:
    GpuDirectRingProxy();
    ~GpuDirectRingProxy();

    GpuDirectRingProxy(const GpuDirectRingProxy&) = delete;
    GpuDirectRingProxy& operator=(const GpuDirectRingProxy&) = delete;

    bool start(
        GpuDirectRingControl* ctrl,
        IRingTransport* transport,
        const GpuDirectRingProxyConfig& cfg
    );
    void stop();
    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    bool direct_mr_active() const noexcept { return direct_mr_used_atomic_.load(std::memory_order_acquire); }
    bool quad_rail_active() const noexcept { return quad_rail_active_atomic_.load(std::memory_order_acquire); }
    size_t pairwise_min_bytes() const noexcept { return cfg_.pairwise_min_bytes; }
    void set_op_timeout_ms(uint32_t ms) noexcept {
        op_timeout_ms_.store(ms > 0u ? ms : kGpuDirectRingDefaultOpTimeoutMs, std::memory_order_release);
    }
    uint32_t op_timeout_ms() const noexcept {
        return op_timeout_ms_.load(std::memory_order_acquire);
    }
    bool wait_direct_sends_drained(uint32_t timeout_ms = 0u) const noexcept;
    // Lock-free fast-path wake for an idle/napping proxy before imminent GPU work.
    // Zero mutex/syscall when proxy is already awake and spinning.
    void wake_if_sleeping() noexcept;
    bool is_sleeping() const noexcept { return wake_latch_.is_sleeping(); }
    uint64_t early_wake_count() const noexcept { return wake_latch_.early_wake_count(); }

    GpuDirectRingProxyStats stats() const noexcept;

    // Parses DS41_RING_PIN_CPU / DS41_PIN_CPU (GB10 Cortex-X925 cores: 5..9, 15..19),
    // DS41_RING_RSBAL_MIN_BYTES, and DS41_ROCE_PAIRWISE_MIN_BYTES env vars.
    static int      parse_pin_cpu_env(int world_size) noexcept;
    static size_t   parse_rsbal_min_bytes_env() noexcept;
    static size_t   parse_rsbal_min_bytes_env(int world) noexcept;
    static size_t   parse_pairwise_min_bytes_env() noexcept;
    static uint64_t parse_rsag_helper_spin_ns_env(uint64_t fallback = kGpuDirectRingRsagHelperSpinNs) noexcept {
        return ds41::comm::parse_rsag_helper_spin_ns_env(fallback);
    }

private:
    // Owned by the proxy until join. No atomics or logging on the posting path.
    struct DecodeProfile {
        uint64_t count{}, post_ns{}, recv_ns{}, reduce_ns{}, gather_ns{};
    };
    bool profile_decode_ = false;
    static constexpr int kProfileMaxM = 16;
    DecodeProfile rsag_profile_[kProfileMaxM + 1]{};
    DecodeProfile hop_profile_[kProfileMaxM + 1]{};
    DecodeProfile qkv_profile_[kProfileMaxM + 1]{};
    class RsagPool;
    std::unique_ptr<RsagPool> rsag_pool_;
    size_t rsag_min_elems_ = 16384u;
    void reduce_rsag(const float* const src[4], uint16_t* dst, size_t count) noexcept;
    void reduce_pair_add_f32(const float* a, const float* b, float* dst, size_t count) noexcept;
    void reduce_pair_cross_bf16(
        const float* own_lo, const float* own_hi, const float* cross_sum,
        bool own_is_01, uint16_t* dst, size_t count) noexcept;

    void thread_main();
    uint32_t dispatch_slot(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out);
    uint32_t run_peer_exchange(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out);
    uint32_t run_rs_f32_ag_bf16_2round(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out);
    uint32_t run_alltoall_var_bytes_1hop(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out);
    uint32_t run_wormhole_low_m_waves(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out);
    uint32_t run_wormhole_high_m_waves(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out);
    uint32_t run_wormhole_2wave_rsag(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out);
    uint32_t run_mesh3_2wave(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out);

    // Building blocks shared by every op and both world sizes.
    struct PeerPlan; // what goes to and comes from each peer
    bool     stopped() const noexcept;
    uint32_t wait_slot_consumed(const GpuDirectRingSlot& slot, uint64_t seq) noexcept;
    bool     begin_posting(uint32_t slot_idx, uint64_t seq) noexcept;
    bool     finish_posting(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, bool posted) noexcept;
    uint32_t post_peers(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, const PeerPlan& p, bool round1) noexcept;
    bool     exchange_peers(const GpuDirectRingSlot& slot, const PeerPlan& p, size_t max_bytes, uint32_t& wire_seq);

    bool     direct_slab_offset(const void* ptr, size_t& off_out) const noexcept;
    bool     reap_single_rail_cq(int pidx, uint32_t rail, uint64_t& reaped_out) noexcept;
    bool     reap_direct_send_cqes() noexcept;
    bool     reap_peer_send_cqes(int pidx, bool dual) noexcept;
    bool     wait_slot_sends_free(uint32_t slot_idx, uint32_t timeout_ms = 0u) noexcept;
    bool     post_direct_peer_split(
        uint32_t slot_idx, int peer_rank, size_t local_off, size_t remote_off,
        size_t nbytes, size_t flag0_off, size_t flag1_off,
        uint64_t seq, bool dual, bool inl, bool count_round,
        size_t waves_left = 0u // more waves for the same flags follow, see ring4_ag_wave_flag
    ) noexcept;
    bool     post_direct_peer_quad(
        uint32_t slot_idx, int peer_rank, size_t local_off, size_t remote_off,
        size_t nbytes, size_t flag0_off, size_t flag1_off, size_t flag2_off, size_t flag3_off,
        uint64_t seq, bool inl, bool count_round
    ) noexcept;
    bool     post_direct_phase_ack(
        uint32_t slot_idx, int peer_rank, size_t remote_flag_off, uint64_t seq
    ) noexcept;
    uint32_t run_direct_pairwise_3phase_var(
        GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq,
        const size_t tx_offs[kGpuDirectRingPeers],
        const size_t nbytes_per_peer[kGpuDirectRingPeers],
        bool dual
    ) noexcept;
    uint32_t run_direct_pairwise_3phase(
        GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq,
        size_t tx_off_p0, size_t tx_off_p1, size_t tx_off_p2,
        size_t nbytes, bool dual, bool inl
    ) noexcept;
    uint32_t run_direct_ring4_allgather(
        GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq,
        size_t tx_off, size_t chunk_bytes
    ) noexcept;
    uint32_t run_ring4_allgather_waves(
        GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq,
        size_t tx_off, const Ring4AgWaves& cw, const Ring4AgWaves& ccw
    ) noexcept;
    uint32_t finish_ring4_allgather(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq) noexcept;
    uint32_t run_ring4_paired_rs(GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, size_t nbytes) noexcept;
    uint32_t run_direct_ring4_bcast(
        GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, size_t chunk_bytes
    ) noexcept;
    // Switchless ring transfers that forward from rx_buf in place of the CPU relay (ds41_ring4_opt.hpp).
    struct Ring4Steps; // what the running op still has to forward or publish
    enum class Ring4Gather : uint8_t { BF16_OP, TWO_WAVE, FOUR_WAVE };
    bool ring4_native_ag(size_t nbytes) const noexcept;
    bool ring4_native_decode_ar(size_t nbytes) const noexcept;
    bool ring4_paired_rs_active(size_t total_tx_bytes) const noexcept;
    void ring4_add_gather(
        GpuDirectRingSlot& slot, Ring4Steps& steps, Ring4Gather kind, int wave,
        size_t rx_byte_off, size_t nbytes, bool dual
    ) const noexcept;
    bool     ring4_run_steps(uint32_t slot_idx, uint64_t seq, Ring4Steps& steps, bool& progress) noexcept;
    uint32_t ring4_finish_steps(uint32_t slot_idx, uint64_t seq, Ring4Steps& steps) noexcept;
    uint32_t run_ring4_swa_boundary(
        GpuDirectRingSlot& slot, uint32_t slot_idx, uint64_t seq, size_t nbytes
    ) noexcept;
    bool post_direct_part(
        uint32_t slot_idx, int peer_rank, uint32_t rail, const void* src, const void* dst,
        size_t nbytes, const RingPeerRxFlag* flag, uint64_t seq
    ) noexcept;
    bool receive_and_reduce_rsag(
        GpuDirectRingSlot& slot, uint64_t seq, const RingQuarterPartition& part,
        size_t r1_rx_off, uint64_t posted_ns, uint64_t& recv_ns
    ) noexcept;

    bool use_dual_rail(size_t wire_bytes, uint32_t flags) const noexcept;
    bool use_quad_rail(size_t wire_bytes, uint32_t flags) const noexcept;
    bool use_inline_hint(size_t wire_bytes, uint32_t flags) const noexcept;

    GpuDirectRingControl*    ctrl_      = nullptr;
    IRingTransport*          transport_ = nullptr;
    GpuDirectRingProxyConfig cfg_{};
    bool                     direct_mr_active_   = false;
    bool                     quad_rail_active_   = false;
    bool                     is_ring4_           = false;
    size_t                   ring4_ag_min_       = 0u; // effective ring4_bf16_ag_min_bytes, 0: off
    size_t                   ring4_decode_ar_min_ = 0u; // effective ring4_decode_ar_min_bytes, 0: off
    size_t                   ring4_wh_paired_rs_min_ = 0u; // effective DS41_RING4_WORMHOLE_PAIRED_RS min total FP32 TX bytes, 0: off
    const uint8_t*           slab_base_ = nullptr;
    size_t                   slab_bytes_ = 0;

    // Direct-MR send CQE credit tracking (owned exclusively by proxy worker thread)
    uint32_t                 slot_pending_sends_[kGpuDirectRingSlots]{0u, 0u, 0u};
    uint64_t                 slot_pending_seq_[kGpuDirectRingSlots]{0ull, 0ull, 0ull};
    bool                     slot_posting_complete_[kGpuDirectRingSlots]{true, true, true};
    uint32_t                 peer_rail_pending_[kGpuDirectRingPeers][2]{{0u, 0u}, {0u, 0u}, {0u, 0u}};
    uint32_t                 total_pending_sends_ = 0u;
    // P1-1: Inter-op pairwise Phase 2 RX tracking (owned exclusively by proxy worker thread)
    bool                     has_prev_pairwise_      = false;
    uint32_t                 prev_pairwise_slot_idx_ = 0u;
    uint64_t                 prev_pairwise_seq_      = 0ull;
    bool                     prev_pairwise_dual_     = false;

    std::atomic<bool>        running_{false};
    std::atomic<bool>        stop_requested_{false};
    ProxyWakeLatch           wake_latch_;
    std::thread              worker_;

    bool nap_wait_us(uint32_t sleep_us) noexcept;

    // Scratch buffers owned exclusively by the proxy thread for RS_F32_AG_BF16_2ROUND
    std::vector<float>       rs_rx_scratch_[kGpuDirectRingPeers];

    // Telemetry atomics (updated by proxy thread, read from any thread)
    std::atomic<uint64_t>    ops_completed_{0};
    std::atomic<uint64_t>    idle_sleep_count_{0};
    std::atomic<uint64_t>    fault_count_{0};
    std::atomic<uint64_t>    last_completed_seq_{0};
    std::atomic<uint64_t>    direct_sends_posted_{0};
    std::atomic<uint64_t>    direct_cqes_reaped_{0};
    std::atomic<uint64_t>    direct_phase_acks_posted_{0};
    std::atomic<uint64_t>    wormhole_waves_dispatched_{0};
    std::atomic<uint64_t>    wormhole_low_m_ops_{0};
    std::atomic<uint64_t>    wormhole_high_m_ops_{0};
    std::atomic<uint64_t>    wormhole_ooo_waves_{0};
    std::atomic<uint64_t>    inflight_naps_{0};
    std::atomic<uint64_t>    inflight_reap_resets_{0};
    std::atomic<uint32_t>    pending_sends_atomic_{0};
    std::atomic<bool>        direct_mr_used_atomic_{false};
    std::atomic<bool>        quad_rail_active_atomic_{false};
    std::atomic<bool>        pinned_cpu_ok_{false};
    std::atomic<int>         pinned_cpu_id_{-1};
    std::atomic<uint32_t>    rsag_threads_{1};
    std::atomic<uint64_t>    rsag_parallel_jobs_{0};
    std::atomic<uint64_t>    rsag_helper_spin_ns_{kGpuDirectRingRsagHelperSpinNs};
    std::atomic<uint64_t>    rsag_helper_parks_{0};
    std::atomic<uint32_t>    op_timeout_ms_{kGpuDirectRingDefaultOpTimeoutMs};
};

// ============================================================================
// Host-Side Exact Reference / Producer-Consumer Helpers
//   Mirror the CUDA kernels bit-for-bit so host tests exercise the full ring!
// ============================================================================
// Canonical FP32 sum over `world` ranks (r[3] unused for three), rounded once to BF16: dst[off, off + n).
void ds41_ring_add_ranks_f32_to_bf16_rn(
    const float* const r[4], int world, size_t off, uint16_t* dst, size_t n) noexcept;

inline bool ring_host_try_submit_slot(
    GpuDirectRingControl* ctrl,
    GpuDirectRingOp op,
    uint64_t elem_count,
    uint32_t dtype_bytes,
    uint32_t flags,
    uint64_t* seq_out
) noexcept {
    if (!ctrl || ring_host_load_acquire_u32(&ctrl->fault) != 0u) {
        return false;
    }
    const uint64_t seq = ctrl->gpu_seq_counter + 1ull;
    ctrl->gpu_seq_counter = seq;
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    slot.op = op;
    slot.flags = flags;
    slot.elem_count = elem_count;
    slot.dtype_bytes = dtype_bytes;
    ring_host_store_release(&slot.gpu_ready_seq, seq);
    if (seq_out) *seq_out = seq;
    return true;
}

// Spins until `done()`. False on a fault, or after `timeout_ms`, which raises kRingStatusTimeout.
template <typename Pred>
inline bool ring_host_spin_until(GpuDirectRingControl* ctrl, uint32_t timeout_ms, Pred&& done) noexcept {
    std::chrono::steady_clock::time_point deadline{};
    for (uint32_t spins = 0u;; ++spins) {
        if (ring_host_load_acquire_u32(&ctrl->fault) != 0u) return false;
        if (done()) return ring_host_load_acquire_u32(&ctrl->fault) == 0u;
        if (spins == 0u) {
            deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        } else if ((spins & 4095u) == 0u && std::chrono::steady_clock::now() > deadline) {
            ring_host_latch_fault_release_u32(&ctrl->fault, kRingStatusTimeout);
            return false;
        }
        ring_cpu_pause();
    }
}

// Waits until the slot of `next_seq` may be staged again: its previous payload has left the NIC and,
// with receive credits, has been released by the local consumer.
inline bool ring_host_wait_send_credit(
    GpuDirectRingControl* ctrl,
    uint64_t next_seq,
    uint32_t timeout_ms = 5000u
) noexcept {
    if (!ctrl) return false;
    if (ring_host_load_acquire_u32(&ctrl->fault) != 0u) return false;
    const bool rx_credit = ring_uses_rx_credit(static_cast<int>(ctrl->world_size));
    if (ctrl->direct_mr_enabled == 0u && !rx_credit) return true;
    const uint64_t elapsed = next_seq - ctrl->initial_seq;
    if (elapsed <= static_cast<uint64_t>(kGpuDirectRingSlots)) return true;
    const uint64_t prev_seq = next_seq - static_cast<uint64_t>(kGpuDirectRingSlots);
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
    return ring_host_spin_until(ctrl, timeout_ms, [&] {
        return ring_seq_reached(ring_host_load_acquire(&slot.send_done_seq), prev_seq) &&
               (!rx_credit || ring_seq_reached(ring_host_load_acquire(&slot.rx_consumed_seq), prev_seq));
    });
}

// The consumer of `seq` calls this after its last read of the slot. Until then the local producer does not
// reuse the slot, and neither does a peer whose op waits for a credit (ring_uses_rx_credit_for_op). A small op
// of two ranks does not wait: whoever keeps a slot must not submit more than one op after it.
// Every rank releases every op, also the root of a broadcast.
inline void ring_host_release_slot(GpuDirectRingControl* ctrl, uint64_t seq) noexcept {
    ring_host_store_release(&ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)].rx_consumed_seq, seq);
}

inline bool ring_host_try_stage_and_submit_f32(
    GpuDirectRingControl* ctrl,
    const float* src_f32,
    GpuDirectRingOp op,
    uint64_t elem_count,
    uint32_t flags,
    uint64_t* seq_out
) noexcept {
    if (!ctrl || !src_f32 || ring_host_load_acquire_u32(&ctrl->fault) != 0u) {
        return false;
    }
    const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
    if (!ring_host_wait_send_credit(ctrl, next_seq)) {
        return false;
    }
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
    const size_t nbytes = static_cast<size_t>(elem_count) * sizeof(float);
    if (!slot.tx_buf || nbytes > slot.tx_capacity_bytes) {
        ring_host_latch_fault_release_u32(&ctrl->fault, kRingStatusInvalidBounds);
        return false;
    }
    std::memcpy(slot.tx_buf, src_f32, nbytes);
    return ring_host_try_submit_slot(ctrl, op, elem_count, static_cast<uint32_t>(sizeof(float)), flags, seq_out);
}

inline bool ring_host_try_stage_and_submit_bf16(
    GpuDirectRingControl* ctrl,
    const uint16_t* src_bf16,
    GpuDirectRingOp op,
    uint64_t elem_count,
    uint32_t flags,
    uint64_t* seq_out
) noexcept {
    if (!ctrl || !src_bf16 || ring_host_load_acquire_u32(&ctrl->fault) != 0u) {
        return false;
    }
    const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
    if (!ring_host_wait_send_credit(ctrl, next_seq)) {
        return false;
    }
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
    const size_t nbytes = static_cast<size_t>(elem_count) * sizeof(uint16_t);
    if (!slot.tx_buf || nbytes > slot.tx_capacity_bytes) {
        ring_host_latch_fault_release_u32(&ctrl->fault, kRingStatusInvalidBounds);
        return false;
    }
    std::memcpy(slot.tx_buf, src_bf16, nbytes);
    return ring_host_try_submit_slot(ctrl, op, elem_count, static_cast<uint32_t>(sizeof(uint16_t)), flags, seq_out);
}

inline bool ring_host_try_stage_and_submit_bytes(
    GpuDirectRingControl* ctrl,
    const uint8_t* src_bytes,
    GpuDirectRingOp op,
    uint64_t byte_count,
    uint32_t flags,
    uint64_t* seq_out
) noexcept {
    if (!ctrl || !src_bytes || ring_host_load_acquire_u32(&ctrl->fault) != 0u) {
        return false;
    }
    const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
    if (!ring_host_wait_send_credit(ctrl, next_seq)) {
        return false;
    }
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
    const size_t nbytes = static_cast<size_t>(byte_count);
    if (!slot.tx_buf || nbytes > slot.tx_capacity_bytes) {
        ring_host_latch_fault_release_u32(&ctrl->fault, kRingStatusInvalidBounds);
        return false;
    }
    if (nbytes > 0u) {
        std::memcpy(slot.tx_buf, src_bytes, nbytes);
    }
    return ring_host_try_submit_slot(ctrl, op, byte_count, 1u, flags, seq_out);
}

inline bool ring_host_try_stage_and_submit_alltoall_bytes(
    GpuDirectRingControl* ctrl,
    const uint8_t* src_4q_bytes,
    uint64_t elem_count,
    uint32_t dtype_bytes,
    uint32_t flags,
    uint64_t* seq_out,
    size_t in_rank_stride = 0u,
    size_t chunk_off = 0u
) noexcept {
    if (!ctrl || !src_4q_bytes || elem_count == 0ull || dtype_bytes == 0u ||
        ring_host_load_acquire_u32(&ctrl->fault) != 0u) {
        return false;
    }
    const size_t world = ctrl->world_size;
    const size_t ec = static_cast<size_t>(elem_count);
    const size_t db = static_cast<size_t>(dtype_bytes);
    if (ec > (std::numeric_limits<size_t>::max() / db)) {
        ring_host_latch_fault_release_u32(&ctrl->fault, kRingStatusInvalidBounds);
        return false;
    }
    const size_t slice_bytes = ec * db;
    if (slice_bytes > (std::numeric_limits<size_t>::max() / world)) {
        ring_host_latch_fault_release_u32(&ctrl->fault, kRingStatusInvalidBounds);
        return false;
    }
    const size_t total_tx_bytes = slice_bytes * world;
    const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
    if (!ring_host_wait_send_credit(ctrl, next_seq)) {
        return false;
    }
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
    if (!slot.tx_buf || total_tx_bytes > slot.tx_capacity_bytes || slice_bytes > slot.rx_capacity_bytes) {
        ring_host_latch_fault_release_u32(&ctrl->fault, kRingStatusInvalidBounds);
        return false;
    }
    const size_t r_stride = (in_rank_stride > 0u) ? in_rank_stride : slice_bytes;
    for (size_t dst = 0u; dst < world; ++dst) {
        std::memcpy(slot.tx_buf + dst * slice_bytes,
                    src_4q_bytes + dst * r_stride + chunk_off,
                    slice_bytes);
    }
    return ring_host_try_submit_slot(ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP, elem_count, dtype_bytes, flags, seq_out);
}

inline uint64_t ring_host_submit_slot(
    GpuDirectRingControl* ctrl,
    GpuDirectRingOp op,
    uint64_t elem_count,
    uint32_t dtype_bytes,
    uint32_t flags
) noexcept {
    uint64_t seq = ctrl ? ctrl->gpu_seq_counter : 0ull;
    (void)ring_host_try_submit_slot(ctrl, op, elem_count, dtype_bytes, flags, &seq);
    return seq;
}

// The wormhole ops and ALLTOALL_VAR encode H / 4 columns in their GPU producers, so only a
// four-rank slab has them.
inline bool ring_op_needs_four_ranks(GpuDirectRingOp op) noexcept {
    return op == GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP || op == GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR ||
           op == GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16 || op == GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16;
}

// QTAIL_ROOT2_BF16 follows the 24, 24 and 16 heads of three ranks. MESH3_2WAVE needs every peer one hop away.
inline bool ring_op_needs_three_ranks(GpuDirectRingOp op) noexcept {
    return op == GpuDirectRingOp::QTAIL_ROOT2_BF16 || op == GpuDirectRingOp::MESH3_2WAVE_F32_1HOP;
}

// The host asks the same predicates as the GPU waits, so both sides pick the same completion flag.
inline bool ring_host_uses_direct_peer_flags(const GpuDirectRingControl* ctrl, const GpuDirectRingSlot* slot) noexcept {
    if (!ctrl) return false;
    if (ctrl->world_size == 2u) return ring2_uses_direct_peer_flags(ctrl, slot);
    if (ctrl->world_size == 3u) return ring3_uses_direct_peer_flags(ctrl, slot);
    return ring_slot_uses_direct_peer_flags(ctrl, slot);
}

// Bytes `from_rank` delivers to each peer in the op's final round. The receiver needs them to know
// whether the sender used one rail or two.
inline size_t ring_host_payload_bytes(const GpuDirectRingSlot& slot, int from_rank, int world) noexcept {
    const size_t n = static_cast<size_t>(slot.elem_count);
    switch (slot.op) {
        case GpuDirectRingOp::ALLREDUCE_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BF16_1HOP:
        case GpuDirectRingOp::QTAIL_ROOT2_BF16:
            return n * sizeof(uint16_t);
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:
        case GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT1_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT2_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT3_BYTES_1HOP:
            return n;
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP: {
            const size_t db = slot.dtype_bytes;
            return db > 0u && n <= std::numeric_limits<size_t>::max() / db ? n * db : 0u;
        }
        case GpuDirectRingOp::RS_F32_AG_BF16_2ROUND:
            return ring_make_partition(n, world).q_len[from_rank] * sizeof(uint16_t);
        default:
            return n * sizeof(float);
    }
}

inline bool ring_host_wait_slot(GpuDirectRingControl* ctrl, uint64_t seq, uint32_t timeout_ms = 5000u) noexcept {
    if (!ctrl || !ring_world_supported(static_cast<int>(ctrl->world_size))) return false;
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    const auto seen = [seq](const uint64_t& flag) { return ring_seq_reached(ring_host_load_acquire(&flag), seq); };
    if (!ring_host_uses_direct_peer_flags(ctrl, &slot)) {
        if (!ring_host_spin_until(ctrl, timeout_ms, [&] { return seen(slot.cpu_done_seq); })) return false;
        if (slot.status == kRingStatusOk) return true;
        ring_host_latch_fault_release_u32(&ctrl->fault, slot.status);
        return false;
    }
    const int  self  = static_cast<int>(ctrl->self_rank);
    const int  world = static_cast<int>(ctrl->world_size);
    const int  root  = ring_op_root(slot.op);
    if (root == self) return ring_host_spin_until(ctrl, timeout_ms, [&] { return seen(slot.send_done_seq); });

    int rails[kGpuDirectRingPeers]{}; // flags to wait for from each peer
    bool wait_quad_aux = false;
    for (int k = 0; k < world - 1; ++k) {
        const int peer = ring_peer_rank(self, k, world);
        if (root >= 0 && peer != root) continue;
        const size_t payload_bytes = ring_host_payload_bytes(slot, peer, world);
        const size_t rsbal_min = static_cast<size_t>(ctrl->rsbal_min_bytes);
        rails[k] = ring_use_dual_rail(payload_bytes, slot.flags, ctrl->rsbal_enabled != 0u, rsbal_min) ? 2 : 1;
        if (world == 2 && k == 0 && ring_use_quad_rail(payload_bytes, slot.flags, ctrl->rsbal_enabled, rsbal_min)) {
            rails[0] = 2;
            wait_quad_aux = true;
        }
    }
    return ring_host_spin_until(ctrl, timeout_ms, [&] {
        for (int k = 0; k < world - 1; ++k) {
            for (int r = 0; r < rails[k]; ++r) {
                if (!seen(slot.peer_rx_flag[k][r].seq)) return false;
            }
        }
        if (wait_quad_aux && (!seen(slot.peer_rx_flag[1][0].seq) || !seen(slot.peer_rx_flag[1][1].seq))) {
            return false;
        }
        return slot.op != GpuDirectRingOp::RS_F32_AG_BF16_2ROUND || seen(slot.local_aux_ready_seq);
    });
}

// ----------------------------------------------------------------------------
// Host consumers: the reference the CUDA kernels have to match bit for bit.
// ----------------------------------------------------------------------------

// The allocator allocates (world - 1) rx buffers: rx_buf[2] null at W == 3, rx_buf[1..2] null at W == 2.
inline int ring_slot_world(const GpuDirectRingSlot& slot) noexcept {
    return slot.rx_buf[2] ? 4 : (slot.rx_buf[1] ? 3 : 2);
}

// Payload pointers in rank order (unused entries stay null). `own` is this rank's part.
template <typename T>
struct RingRankPtrs {
    const T* r[4]{};
    int      world;
    RingRankPtrs(const GpuDirectRingSlot& slot, int self, const void* own) noexcept : world(ring_slot_world(slot)) {
        r[self] = static_cast<const T*>(own);
        for (int k = 0; k < world - 1; ++k) r[ring_peer_rank(self, k, world)] = reinterpret_cast<const T*>(slot.rx_buf[k]);
    }
    // Canonical FP32 sum: (r0 + r1) for W == 2, (r0 + r1) + r2 for W == 3, (r0 + r1) + (r2 + r3) for W == 4.
    // A missing operand is never replaced by +0.0f: (-0) + (+0) is +0.
    template <typename Load>
    float sum(size_t i, Load&& load) const noexcept {
        const float s01 = load(r[0][i]) + load(r[1][i]);
        if (world == 2) return s01;
        return world == 3 ? s01 + load(r[2][i]) : s01 + (load(r[2][i]) + load(r[3][i]));
    }
};

inline void ring_host_reduce4_f32(
    const GpuDirectRingSlot& slot, int self_rank, float* out_f32, uint16_t* out_bf16, size_t elem_count
) noexcept {
    const RingRankPtrs<float> p(slot, self_rank, slot.tx_buf);
    for (size_t i = 0; i < elem_count; ++i) {
        const float sum = p.sum(i, [](float x) { return x; });
        if (out_f32) out_f32[i] = sum;
        if (out_bf16) out_bf16[i] = float_to_bf16_rn(sum);
    }
}

inline void ring_host_reduce4_bf16(
    const GpuDirectRingSlot& slot, int self_rank, uint16_t* out_bf16, float* out_f32, size_t elem_count
) noexcept {
    const RingRankPtrs<uint16_t> p(slot, self_rank, slot.tx_buf);
    for (size_t i = 0; i < elem_count; ++i) {
        const float sum = p.sum(i, bf16_to_float);
        if (out_f32) out_f32[i] = sum;
        if (out_bf16) out_bf16[i] = float_to_bf16_rn(sum);
    }
}

inline void ring_host_reduce_rs_f32_to_bf16(
    const GpuDirectRingSlot& slot, int self_rank, const float* local_own_q_f32, uint16_t* out_bf16, size_t elem_count
) noexcept {
    const RingRankPtrs<float> p(slot, self_rank, local_own_q_f32);
    for (size_t i = 0; i < elem_count; ++i) out_bf16[i] = float_to_bf16_rn(p.sum(i, [](float x) { return x; }));
}

inline void ring_host_unpack_bf16ag(
    const GpuDirectRingSlot& slot, int self_rank, float* out_f32, uint16_t* out_bf16, size_t elem_count
) noexcept {
    const RingRankPtrs<uint16_t> p(slot, self_rank, slot.aux_buf);
    const RingQuarterPartition part = ring_make_partition(elem_count, p.world);
    for (int q = 0; q < p.world; ++q) {
        if (part.q_len[q] == 0u) continue;
        if (out_bf16) std::memcpy(out_bf16 + part.q_off[q], p.r[q], part.q_len[q] * sizeof(uint16_t));
        if (out_f32) bf16_to_f32_vec_impl(p.r[q], out_f32 + part.q_off[q], part.q_len[q]);
    }
}

inline void ring_host_unpack_allgather_bf16(
    const GpuDirectRingSlot& slot, int self_rank, uint16_t* out_bf16, size_t elem_count, size_t rows = 1u,
    size_t cols_per_rank = 0u
) noexcept {
    if (!out_bf16 || elem_count == 0u) return;
    const RingRankPtrs<uint16_t> p(slot, self_rank, slot.tx_buf);
    const size_t world = static_cast<size_t>(p.world);
    if (rows == 0u) rows = 1u;
    const size_t cpr = rows == 1u ? elem_count : (cols_per_rank > 0u ? cols_per_rank : elem_count / rows);
    for (size_t m = 0u; m < rows; ++m) {
        for (size_t r = 0u; r < world; ++r) {
            std::memcpy(out_bf16 + (m * world + r) * cpr, p.r[r] + m * cpr, cpr * sizeof(uint16_t));
        }
    }
}

// `own` + rx payloads to `out[rank * stride + chunk_off]`.
inline void ring_host_scatter_ranks(
    const GpuDirectRingSlot& slot, int self_rank, const uint8_t* own, uint8_t* out, size_t bytes, size_t rank_stride,
    size_t chunk_off, bool skip_self
) noexcept {
    if (!out || bytes == 0u) return;
    const RingRankPtrs<uint8_t> p(slot, self_rank, own);
    const size_t stride = rank_stride > 0u ? rank_stride : bytes;
    for (int r = 0; r < p.world; ++r) {
        if (skip_self && r == self_rank) continue;
        std::memcpy(out + static_cast<size_t>(r) * stride + chunk_off, p.r[r], bytes);
    }
}

inline void ring_host_unpack_allgather_bytes(
    const GpuDirectRingSlot& slot, int self_rank, uint8_t* out_full, size_t chunk_bytes, size_t rank_stride,
    size_t chunk_off = 0u, bool skip_self = false
) noexcept {
    ring_host_scatter_ranks(slot, self_rank, slot.tx_buf, out_full, chunk_bytes, rank_stride, chunk_off, skip_self);
}

inline void ring_host_unpack_alltoall_bytes(
    const GpuDirectRingSlot& slot, int self_rank, uint8_t* out_4q, size_t slice_bytes, size_t rank_stride = 0u,
    size_t chunk_off = 0u, bool skip_self = false
) noexcept {
    ring_host_scatter_ranks(slot, self_rank, slot.tx_buf + static_cast<size_t>(self_rank) * slice_bytes, out_4q,
                            slice_bytes, rank_stride, chunk_off, skip_self);
}

// ============================================================================
// Host-Side Wormhole 4-Wave Producer/Consumer Helpers on GpuDirectRing
// ============================================================================
inline bool ring_host_wormhole_begin_op(
    GpuDirectRingControl* ctrl,
    GpuDirectRingOp op,
    uint32_t M,
    uint32_t flags,
    uint64_t* seq_out,
    uint32_t timeout_ms = 5000u
) noexcept {
    if (!ctrl || M == 0u || ring_host_load_acquire_u32(&ctrl->fault) != 0u) return false;
    if (op != GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR &&
        op != GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16) {
        return false;
    }
    const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
    if (!ring_host_wait_send_credit(ctrl, next_seq, timeout_ms)) return false;
    ctrl->gpu_seq_counter = next_seq;
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
    slot.op          = op;
    slot.flags       = flags;
    slot.elem_count  = static_cast<uint64_t>(M) * static_cast<uint64_t>(kRingWormholeHiddenSize);
    slot.dtype_bytes = static_cast<uint32_t>(sizeof(float));
    slot.reserved0   = M;
    ring_host_store_release(&slot.gpu_ready_seq, next_seq);
    if (seq_out) *seq_out = next_seq;
    return true;
}

inline void ring_host_wormhole_signal_wave(
    GpuDirectRingControl* ctrl,
    uint64_t seq,
    int wave
) noexcept {
    if (!ctrl || wave < 0 || wave >= static_cast<int>(kRingWormholeNumWaves)) return;
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    std::atomic_thread_fence(std::memory_order_release);
    ring_host_store_release(&slot.gpu_wave_ready_seq[wave].seq, seq);
}

inline bool ring_host_wormhole_wait_waves(
    GpuDirectRingControl* ctrl,
    uint64_t seq,
    uint32_t timeout_ms = 5000u
) noexcept {
    if (!ctrl) return false;
    GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    if (!ring_slot_uses_direct_peer_flags(ctrl, &slot)) {
        uint32_t spins = 0u;
        while (!ring_seq_reached(ring_host_load_acquire(&slot.cpu_done_seq), seq)) {
            if (ring_host_load_acquire_u32(&ctrl->fault) != 0u) return false;
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) return false;
            ring_cpu_pause();
        }
        return slot.status == kRingStatusOk;
    }
    const bool is_high_m = (slot.op == GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16);
    const size_t M = static_cast<size_t>(slot.reserved0);
    const size_t wire_bytes = is_high_m
        ? (M * static_cast<size_t>(kRingWormholeSubQuarterCols) * sizeof(uint16_t))
        : (M * static_cast<size_t>(kRingWormholeWaveCols) * sizeof(float));
    const bool dual = ring_use_dual_rail(
        wire_bytes, slot.flags, ctrl->rsbal_enabled != 0u, static_cast<size_t>(ctrl->rsbal_min_bytes));
    const int check_order[4] = {3, 2, 1, 0};
    for (int idx = 0; idx < 4; ++idx) {
        const int w = check_order[idx];
        uint32_t spins = 0u;
        for (;;) {
            if (ring_host_load_acquire_u32(&ctrl->fault) != 0u) return false;
            bool ok = true;
            if (is_high_m) {
                ok = ring_seq_reached(ring_host_load_acquire(&slot.local_wave_aux_ready_seq[w].seq), seq);
            }
            if (ok) {
                for (int k = 0; k < static_cast<int>(kGpuDirectRingPeers); ++k) {
                    if (!ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag[k][w][0].seq), seq) ||
                        (dual && !ring_seq_reached(ring_host_load_acquire(&slot.peer_wave_rx_flag[k][w][1].seq), seq))) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) break;
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) return false;
            ring_cpu_pause();
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return ring_host_load_acquire_u32(&ctrl->fault) == 0u;
}

// ============================================================================
// Fused Zero-Copy Direct-MR 1-Hop Strided Indexer All-to-All Sizing
//   Host-visible single source of truth shared by CUDA launchers, engine
//   pipeline gating, and host unit tests.
// ============================================================================
inline constexpr size_t kRingIdxQRowU4       = 144u; // 136 uint4 (2176 B PackedIndexQuery) + 8 uint4 (128 B iw[32])
inline constexpr size_t kRingIdxQIqU4        = 136u;
inline constexpr size_t kRingIdxQRowBytes    = kRingIdxQRowU4 * 16u; // 2304 B
inline constexpr size_t kRingIdxTopkRowU4    = 129u; // 128 uint4 (2048 B topk[512]) + 1 uint4 (topk_n + pad)
inline constexpr size_t kRingIdxTopkRowBytes = kRingIdxTopkRowU4 * 16u; // 2064 B

inline constexpr size_t ring_row_chunk_rows_cap(
    size_t row_bytes,
    size_t max_chunk_bytes = 0u
) noexcept {
    if (row_bytes == 0u) return 0u;
    const size_t default_cap = ((kRingSlotTxBytes / kGpuDirectRingWorldSize) < kRingSlotRxBytes)
        ? (kRingSlotTxBytes / kGpuDirectRingWorldSize) : kRingSlotRxBytes;
    const size_t chunk_cap_bytes = (max_chunk_bytes > 0u) ? max_chunk_bytes : default_cap;
    return chunk_cap_bytes / row_bytes;
}

// Exact first-chunk wire payload (in bytes) produced by row-chunked Direct-MR
// all-to-all launchers (`launch_gpu_direct_ring_alltoall_idx_q` / `_idx_topk`).
// Always rounds `max_chunk_bytes` down to whole `row_bytes` rows so 2-stage
// lag-1 pipelining agrees identically with `GpuDirectRingProxy`'s pairwise gate.
inline constexpr size_t ring_row_chunk_first_wire_bytes(
    size_t q_rows,
    size_t row_bytes,
    size_t max_chunk_bytes = 0u
) noexcept {
    const size_t rows_cap = ring_row_chunk_rows_cap(row_bytes, max_chunk_bytes);
    if (q_rows == 0u || rows_cap == 0u) return 0u;
    const size_t first_rows = (q_rows < rows_cap) ? q_rows : rows_cap;
    return first_rows * row_bytes;
}

inline constexpr bool ring_row_chunk_pipeline_2stage_allowed(
    size_t q_rows,
    size_t row_bytes,
    size_t max_chunk_bytes,
    bool direct_mr_active,
    size_t pairwise_min_bytes
) noexcept {
    const size_t rows_cap = ring_row_chunk_rows_cap(row_bytes, max_chunk_bytes);
    if (rows_cap == 0u || q_rows <= rows_cap) return false;
    return !direct_mr_active || (rows_cap * row_bytes) > pairwise_min_bytes;
}

// ============================================================================
// Inline CUDA Device & Kernel Helpers (100% CUDA-Graph-Capturable!)
// ============================================================================
#ifdef __CUDACC__

static_assert(sizeof(uint64_t) == sizeof(unsigned long long),
              "CUDA 64-bit system atomics require sizeof(uint64_t) == sizeof(unsigned long long)");

// Pure read-only system-acquire loads (zero RMW cache-line bouncing over NVLink-C2C!)
__device__ __forceinline__ uint64_t ds41_ld_acq_sys_u64(const uint64_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#else
    return static_cast<uint64_t>(
        atomicAdd_system(const_cast<unsigned long long*>(reinterpret_cast<const unsigned long long*>(p)), 0ull)
    );
#endif
}

__device__ __forceinline__ uint32_t ds41_ld_acq_sys_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    return static_cast<uint32_t>(
        atomicAdd_system(const_cast<unsigned int*>(p), 0u)
    );
#endif
}

__device__ __forceinline__ void ds41_st_rel_sys_u64(uint64_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence_system();
    atomicExch_system(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(v));
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint32_t ds41_ring_load_fault_device(
    GpuDirectRingControl* __restrict__ ctrl
) {
    return ds41_ld_acq_sys_u32(&ctrl->fault);
}

__device__ __forceinline__ uint32_t ds41_ring_latch_fault_sys_u32(
    uint32_t* __restrict__ ptr,
    uint32_t code
) {
    if (code == 0u) return ds41_ld_acq_sys_u32(ptr);
    return atomicCAS_system(reinterpret_cast<unsigned int*>(ptr), 0u, static_cast<unsigned int>(code));
}

// Direct-MR slot send-credit wait: ensures local NIC has completed reading `slot->tx_buf`
// from `next_seq - kGpuDirectRingSlots` before GPU overwrites `slot->dev_tx_buf`.
// Fast-path hits in 1 coherent load (~0.1 us) during steady-state 3-slot rotation!
__device__ __forceinline__ bool ds41_ring_wait_send_credit_device(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuDirectRingSlot* __restrict__ slot,
    uint64_t next_seq,
    uint32_t max_spin_iters = kGpuDirectRingDefaultSendCreditSpins
) {
    if (ds41_ring_load_fault_device(ctrl) != 0u) return false;
    if (ctrl->direct_mr_enabled == 0u) return true;
    const uint64_t elapsed = next_seq - ctrl->initial_seq;
    if (elapsed <= static_cast<uint64_t>(kGpuDirectRingSlots)) return true;
    const uint64_t prev_seq = next_seq - static_cast<uint64_t>(kGpuDirectRingSlots);
    if (ring_seq_reached(ds41_ld_acq_sys_u64(&slot->send_done_seq), prev_seq)) {
        return ds41_ring_load_fault_device(ctrl) == 0u;
    }
    uint32_t spins = 0u;
    for (;;) {
        if (ds41_ring_load_fault_device(ctrl) != 0u) return false;
        if (ring_seq_reached(ds41_ld_acq_sys_u64(&slot->send_done_seq), prev_seq)) {
            return ds41_ring_load_fault_device(ctrl) == 0u;
        }
        if (++spins >= max_spin_iters) {
            ds41_ring_latch_fault_sys_u32(&ctrl->fault, static_cast<unsigned int>(kRingStatusTimeout));
            __threadfence_system();
            return false;
        }
        __nanosleep(send_credit_backoff_ns(spins));
    }
}

__device__ __forceinline__ void ds41_ring_ensure_ds_cfg(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuRingDevState* __restrict__ ds
) {
    if (ds) {
        uint32_t dmr = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(dmr) : "l"(&ds->direct_mr_enabled) : "memory");
#else
        dmr = *reinterpret_cast<const volatile uint32_t*>(&ds->direct_mr_enabled);
#endif
        if (dmr == 0xFFFFFFFFu) {
            ds->rsbal_enabled   = ctrl->rsbal_enabled;
            ds->rsbal_min_bytes = ctrl->rsbal_min_bytes;
            const uint32_t v    = ctrl->direct_mr_enabled;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&ds->direct_mr_enabled), "r"(v) : "memory");
#else
            __threadfence();
            *reinterpret_cast<volatile uint32_t*>(&ds->direct_mr_enabled) = v;
#endif
        }
    }
}

__device__ __forceinline__ uint64_t ds41_ld_acq_gpu_u64(const uint64_t* p) {
    uint64_t v = 0ull;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
    v = *reinterpret_cast<const volatile uint64_t*>(p);
#endif
    return v;
}

__device__ __forceinline__ void ds41_st_rel_gpu_u64(uint64_t* p, uint64_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile uint64_t*>(p) = v;
#endif
}

__device__ __forceinline__ uint32_t ds41_ld_acq_gpu_u32(const uint32_t* p) {
    uint32_t v = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
    v = *reinterpret_cast<const volatile uint32_t*>(p);
#endif
    return v;
}

__device__ __forceinline__ void ds41_st_rel_gpu_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

template <int W = 4>
__device__ __forceinline__ bool ds41_ring_slot_uses_direct_peer_flags_hbm(
    const GpuRingDevState* __restrict__ ds,
    uint32_t sidx,
    uint64_t elem_count
) noexcept {
    static_assert(W == 4 || W == 3 || W == 2);
    if (!ds || ds->direct_mr_enabled == 0u) return false;
    const GpuDirectRingOp op = static_cast<GpuDirectRingOp>(ds->slot_op[sidx]);
    if constexpr (W == 2) {
        return ring2_op_uses_direct_peer_flags(
            op, static_cast<size_t>(elem_count), static_cast<size_t>(ds->rx_capacity_bytes));
    }
    if constexpr (W == 3) {
        return ring3_op_uses_direct_peer_flags(
            op, static_cast<size_t>(elem_count), static_cast<size_t>(ds->rx_capacity_bytes));
    }
    switch (op) {
        case GpuDirectRingOp::ALLREDUCE_F32_1HOP:
        case GpuDirectRingOp::ALLREDUCE_BF16_1HOP:
        case GpuDirectRingOp::ALLTOALL_FP8_1HOP:
        case GpuDirectRingOp::PREFILL_RS_F32_TO_BF16:
        case GpuDirectRingOp::ALLGATHER_BF16_1HOP:
        case GpuDirectRingOp::ALLGATHER_BYTES_1HOP:
        case GpuDirectRingOp::ALLTOALL_VAR_BYTES_1HOP:
        case GpuDirectRingOp::WORMHOLE_LOW_M_1HOP_AR:
        case GpuDirectRingOp::BCAST_ROOT0_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT1_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT2_BYTES_1HOP:
        case GpuDirectRingOp::BCAST_ROOT3_BYTES_1HOP:
            return true;
        case GpuDirectRingOp::WORMHOLE_HIGH_M_RS_F32_AG_BF16: {
            const size_t M = static_cast<size_t>(ds->slot_M[sidx]);
            if (M == 0u) return false;
            const size_t rx_cap = static_cast<size_t>(ds->rx_capacity_bytes);
            const size_t r1_base = (rx_cap / 2u) & ~static_cast<size_t>(127u);
            const size_t subq_f32_bytes  = M * static_cast<size_t>(kRingWormholeSubQuarterCols) * sizeof(float);
            const size_t subq_bf16_bytes = M * static_cast<size_t>(kRingWormholeSubQuarterCols) * sizeof(uint16_t);
            return (static_cast<size_t>(kRingWormholeNumWaves) * subq_f32_bytes <= (rx_cap - r1_base)) &&
                   (static_cast<size_t>(kRingWormholeNumWaves) * subq_bf16_bytes <= r1_base);
        }
        case GpuDirectRingOp::WORMHOLE_2WAVE_RS_F32_AG_BF16: {
            const size_t M = static_cast<size_t>(ds->slot_M[sidx]);
            const uint32_t w0_cols = ds->slot_w0_cols[sidx];
            if (M == 0u || !ring_wormhole_2wave_valid_w0_cols(w0_cols)) return false;
            return ring_wormhole_2wave_rx_fits(static_cast<size_t>(ds->rx_capacity_bytes), M, w0_cols);
        }
        case GpuDirectRingOp::RS_F32_AG_BF16_2ROUND: {
            const RingQuarterPartition qp = ring_make_quarter_partition(static_cast<size_t>(elem_count));
            const size_t r1_half = static_cast<size_t>(ds->rx_capacity_bytes) / 2u;
            return (qp.q_len[3] * sizeof(float) <= r1_half);
        }
        default:
            return false;
    }
}

#ifdef DS41_RING_TEST_POLL_HOOK
static __device__ uint64_t* ds41_ring_test_poll_entered_ptr = nullptr;
#endif

// Warp-0 parallel Direct-MR send-credit wait (lanes 0 & 1 issue `send_done_seq` and `fault`
// `ld.acquire.sys` in parallel in ONE NVLink-C2C RTT!). Must be called by all 32 lanes of warp 0.
__device__ __forceinline__ bool ds41_ring_wait_send_credit_warp_device(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuDirectRingSlot* __restrict__ slot,
    GpuRingDevState* __restrict__ ds,
    uint64_t next_seq,
    uint32_t max_spin_iters = kGpuDirectRingDefaultSendCreditSpins
) {
    const unsigned lane = threadIdx.x & 31u;
    if (lane == 0u) {
        ds41_ring_ensure_ds_cfg(ctrl, ds);
    }
    __syncwarp(0xFFFFFFFFu);

    const uint32_t dmr = ds ? ds->direct_mr_enabled : ctrl->direct_mr_enabled;
    const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
    const bool need_credit = (dmr != 0u) && ((next_seq - init_seq) > static_cast<uint64_t>(kGpuDirectRingSlots));
    if (!need_credit) {
        int ok = 1;
        if (lane == 0u) {
            ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        const bool ok_res = __shfl_sync(0xFFFFFFFFu, ok, 0) != 0;
        __syncwarp(0xFFFFFFFFu);
        return ok_res;
    }

    const uint64_t prev_seq = next_seq - static_cast<uint64_t>(kGpuDirectRingSlots);
    uint32_t spins = 0u;
    for (;;) {
        int my_ready = 1;
        int my_fault = 0;
        if (lane == 0u) {
            my_ready = ring_seq_reached(ds41_ld_acq_sys_u64(&slot->send_done_seq), prev_seq) ? 1 : 0;
        } else if (lane == 1u) {
            if ((spins & 15u) == 0u) {
                my_fault = (ds41_ring_load_fault_device(ctrl) != 0u) ? 1 : 0;
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, my_fault != 0) != 0u) {
            return false;
        }
        if (__ballot_sync(0xFFFFFFFFu, my_ready != 0) == 0xFFFFFFFFu) {
            // Final system-visible fault recheck AFTER acquiring send_done_seq credit
            // and BEFORE publishing any TX reservation (handles spins%16 != 0 and
            // concurrent proxy fault publication fail-closed!).
            int faulted = 0;
            if (lane == 0u) {
                faulted = (ds41_ring_load_fault_device(ctrl) != 0u) ? 1 : 0;
            }
            const bool ok_res = __shfl_sync(0xFFFFFFFFu, faulted, 0) == 0;
            __syncwarp(0xFFFFFFFFu);
            return ok_res;
        }
#ifdef DS41_RING_TEST_POLL_HOOK
        if (lane == 0u && spins == 0u && ds41_ring_test_poll_entered_ptr != nullptr) {
            ds41_st_rel_sys_u64(ds41_ring_test_poll_entered_ptr, next_seq);
        }
#endif
        if (++spins >= max_spin_iters) {
            if (lane == 0u) {
                ds41_ring_latch_fault_sys_u32(&ctrl->fault, static_cast<unsigned int>(kRingStatusTimeout));
                __threadfence_system();
            }
            __syncwarp(0xFFFFFFFFu);
            return false;
        }
        __nanosleep(send_credit_backoff_ns(spins));
    }
}

// Single-elected-CTA HBM-cached Direct-MR send-credit check (called by warp 0 of ANY CTA!).
// Fast-path hits GPU-L2 `ds->direct_mr_credit_seq >= next_seq` in ~15 cycles (ZERO C2C traffic!).
// On a miss, `atomicMax(&ds->direct_mr_credit_claim, next_seq)` elects EXACTLY ONE CTA to poll
// `slot->send_done_seq` over NVLink-C2C while all other CTAs wait strictly on L2-resident
// `ds->direct_mr_credit_seq` (eliminating 56-320x concurrent C2C traffic!). 100% CUDA-Graph safe!
__device__ __forceinline__ bool ds41_ring_wait_send_credit_multi_cta_warp_device(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuRingDevState* __restrict__ ds,
    uint64_t next_seq,
    uint32_t max_spin_iters = kGpuDirectRingDefaultSendCreditSpins
) {
    const unsigned lane = threadIdx.x & 31u;
    int fast_state = 0; // 0 = need check, 1 = fast ok, -1 = fault, 2 = elected winner, 3 = follower
    if (lane == 0u) {
        if (!ctrl || !ds || ds41_ld_acq_gpu_u32(&ds->fault_cached) != 0u) {
            fast_state = -1;
        } else if (ring_seq_reached(ds41_ld_acq_gpu_u64(&ds->direct_mr_credit_seq), next_seq)) {
            // Re-check fault_cached AFTER acquiring direct_mr_credit_seq so a racing CTA
            // cannot mistake a failed credit publication (fault_cached=1 before st.release)
            // for a valid credit grant.
            fast_state = (ds41_ld_acq_gpu_u32(&ds->fault_cached) == 0u) ? 1 : -1;
        } else {
            // Wraparound-safe CAS election across UINT64_MAX -> 0 rollover.
            bool won_election = false;
            unsigned long long* claim_ptr =
                reinterpret_cast<unsigned long long*>(&ds->direct_mr_credit_claim);
            uint64_t cur_claim = ds41_ld_acq_gpu_u64(&ds->direct_mr_credit_claim);
            while (ring_seq_gt(next_seq, cur_claim)) {
                const uint64_t observed = static_cast<uint64_t>(atomicCAS(
                    claim_ptr,
                    static_cast<unsigned long long>(cur_claim),
                    static_cast<unsigned long long>(next_seq)));
                if (observed == cur_claim) {
                    won_election = true;
                    break;
                }
                cur_claim = observed;
            }
            fast_state = won_election ? 2 : 3;
        }
    }
    fast_state = __shfl_sync(0xFFFFFFFFu, fast_state, 0);
    if (fast_state == 1) { __syncwarp(0xFFFFFFFFu); return true; }
    if (fast_state < 0)  return false;

    if (fast_state == 2) {
        const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
        GpuDirectRingSlot* slot = &ctrl->slots[sidx];
        const bool ok = ds41_ring_wait_send_credit_warp_device(ctrl, slot, ds, next_seq, max_spin_iters);
        if (lane == 0u) {
            if (ok) {
                ds41_st_rel_gpu_u64(&ds->direct_mr_credit_seq, next_seq);
            } else {
                // Publish ONLY the sticky fault flag on failure; never advance
                // `direct_mr_credit_seq` so fast-path CTAs cannot observe a failed
                // credit as valid. Followers already poll `fault_cached != 0u`.
                ds41_st_rel_gpu_u32(&ds->fault_cached, 1u);
            }
        }
        __syncwarp(0xFFFFFFFFu);
        return ok;
    }

    // Follower CTA: bounded spin strictly in GPU-L2 on `ds->direct_mr_credit_seq` (ZERO C2C loads!)
    int ok_i = 0;
    if (lane == 0u) {
        uint32_t backoff = 16u;
        uint32_t spins = 0u;
        bool timed_out = false;
        while (!ring_seq_reached(ds41_ld_acq_gpu_u64(&ds->direct_mr_credit_seq), next_seq)) {
            if (ds41_ld_acq_gpu_u32(&ds->fault_cached) != 0u) break;
            if (++spins >= max_spin_iters) {
                ds41_ring_latch_fault_sys_u32(&ctrl->fault,
                                static_cast<unsigned int>(kRingStatusTimeout));
                __threadfence_system();
                ds41_st_rel_gpu_u32(&ds->fault_cached, 1u);
                timed_out = true;
                break;
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(backoff);
            if (backoff < 256u) backoff <<= 1;
#endif
        }
        ok_i = (!timed_out && ds41_ld_acq_gpu_u32(&ds->fault_cached) == 0u) ? 1 : 0;
    }
    const bool ok_res = __shfl_sync(0xFFFFFFFFu, ok_i, 0) != 0;
    __syncwarp(0xFFFFFFFFu);
    return ok_res;
}

// Dedicated 1-warp (or 1-thread) Direct-MR send-credit wait (`<<<1, 32>>>` or `<<<1, 1>>>`).
// Reads `next_seq = ds->gpu_seq_counter + 1`, polls `slot->send_done_seq` + `ctrl->fault` in parallel
// across warp 0, and caches fault status into GPU-HBM `ds->fault_cached` so subsequent multi-CTA
// staging kernels never touch `HOST_NUMA` `ctrl`!
static __global__ void ds41_ring_wait_send_credit_1thread_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuRingDevState* __restrict__ ds,
    uint32_t max_spin_iters = kGpuDirectRingDefaultSendCreditSpins
) {
    if (blockIdx.x != 0) return;
    if (blockDim.x >= 32) {
        if (threadIdx.x >= 32) return;
        if (ds && ds->fault_cached != 0u) return;
        const uint64_t next_seq = (ds ? ds->gpu_seq_counter
                                      : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) + 1ull;
        const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, init_seq)];
        const bool ok = ds41_ring_wait_send_credit_warp_device(ctrl, slot, ds, next_seq, max_spin_iters);
        if (threadIdx.x == 0 && ds) {
            ds->fault_cached = ok ? 0u : 1u;
        }
        return;
    }
    if (threadIdx.x != 0) return;
    if (ds) {
        if (ds->fault_cached != 0u) return;
        ds41_ring_ensure_ds_cfg(ctrl, ds);
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ds->initial_seq)];
        const bool ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq, max_spin_iters);
        ds->fault_cached = ok ? 0u : 1u;
    } else {
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        (void)ds41_ring_wait_send_credit_device(ctrl, slot, next_seq, max_spin_iters);
    }
}

// Dedicated 1-warp Direct-MR TX slot reservation (`<<<1, 32>>>`).
// Waits for send-credit on `next_seq = ds->gpu_seq_counter + 1` (WITHOUT advancing
// `gpu_seq_counter`!), publishes `tx_base / self_rank / slot_idx / ok` into GPU-HBM
// `ds->direct_tx_slot[desc_idx % 3]`, and when `pad_zero_count > 0` (`M % 4 != 0`)
// zeroes the last rank's tail padding rows (1..3 with four ranks, 1..5 with three) directly in-place so
// ALL rank parts match `P13E + ring_stage_prefill_rs` 0-ULP bit-for-bit!
template <int W = 4>
static __global__ void ds41_ring_reserve_tx_slot_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuRingDevState* __restrict__ ds,
    uint32_t desc_idx,
    uint64_t q_elems = 0ull,
    uint64_t pad_zero_start_elem = 0ull,
    uint64_t pad_zero_count = 0ull,
    float* __restrict__ d_local_q_f32 = nullptr,
    uint32_t max_spin_iters = kGpuDirectRingDefaultSendCreditSpins,
    uint32_t pad_rank_mask = (1u << (W - 1)),
    uint64_t seq_offset = 1ull
) {
    if (blockIdx.x != 0 || threadIdx.x >= 32) return;
    if (!ds) return;
    const uint32_t di = desc_idx % kGpuDirectRingSlots;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);

    if (ds->fault_cached != 0u) {
        if (lane == 0u) {
            ds->direct_tx_slot[di].tx_base    = nullptr;
            ds->direct_tx_slot[di].self_rank  = ds->self_rank;
            ds->direct_tx_slot[di].slot_idx   = 0u;
            ds->direct_tx_slot[di].ok         = 0u;
            ds->direct_tx_slot[di].reserved0  = 0u;
            ds->direct_tx_slot[di].target_seq = 0ull;
        }
        return;
    }

    if (lane == 0u) ds41_ring_ensure_ds_cfg(ctrl, ds);
    __syncwarp(0xFFFFFFFFu);

    const uint64_t eff_off  = (seq_offset >= 1ull) ? seq_offset : 1ull;
    const uint64_t next_seq = ds->gpu_seq_counter + eff_off;
    const uint32_t sidx     = ring_slot_index(next_seq, ds->initial_seq);
    GpuDirectRingSlot* slot = &ctrl->slots[sidx];
    const bool ok = ds41_ring_wait_send_credit_warp_device(ctrl, slot, ds, next_seq, max_spin_iters);
    float* const tx_base = ok ? reinterpret_cast<float*>(ds->tx_buf[sidx]) : nullptr;
    const uint32_t sr    = ds->self_rank;

    if (lane == 0u) {
        ds->fault_cached                  = ok ? 0u : 1u;
        ds->direct_tx_slot[di].tx_base    = tx_base;
        ds->direct_tx_slot[di].self_rank  = sr;
        ds->direct_tx_slot[di].slot_idx   = sidx;
        ds->direct_tx_slot[di].ok         = ok ? 1u : 0u;
        ds->direct_tx_slot[di].reserved0  = 0u;
        ds->direct_tx_slot[di].target_seq = next_seq;
    }

    if (ok && pad_zero_count > 0ull && pad_rank_mask != 0u) {
        for (uint32_t r = 0u; r < static_cast<uint32_t>(W); ++r) {
            if (((pad_rank_mask >> r) & 1u) == 0u) continue;
            float* pad_dst = nullptr;
            if (sr == r) {
                if (d_local_q_f32 != nullptr) {
                    pad_dst = d_local_q_f32 + pad_zero_start_elem;
                }
            } else if (tx_base != nullptr) {
                const int peer_kr = ring_peer_index(static_cast<int>(sr), static_cast<int>(r), W);
                pad_dst = tx_base + static_cast<uint64_t>(peer_kr) * q_elems + pad_zero_start_elem;
            }
            if (pad_dst != nullptr) {
                const bool a16 = ((reinterpret_cast<uintptr_t>(pad_dst) & 15u) == 0u) &&
                                 ((pad_zero_count & 3ull) == 0ull);
                if (a16) {
                    float4* p4 = reinterpret_cast<float4*>(pad_dst);
                    const uint64_t v4 = pad_zero_count >> 2;
                    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (uint64_t i = lane; i < v4; i += 32ull) {
                        __stcg(p4 + i, z4);
                    }
                } else {
                    for (uint64_t i = lane; i < pad_zero_count; i += 32ull) {
                        __stcg(pad_dst + i, 0.0f);
                    }
                }
            }
        }
    }
}

// Fused epilogue helper: advances device-resident monotonic seq counter,
// populates descriptor, fences system memory, and rings CPU proxy doorbell!
// Call from a single elected thread AFTER all producer writes to slot.dev_tx_buf
// are globally visible (`__threadfence()` / kernel boundary).
// Sticky fault suppression (P0-4): if `ctrl->fault != 0` (or `ds->fault_cached != 0`),
// suppresses signaling immediately without advancing `gpu_seq_counter` or touching any live slot!
__device__ __forceinline__ uint64_t ds41_ring_signal_ready_device(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuDirectRingOp op,
    uint64_t elem_count,
    uint32_t dtype_bytes,
    uint32_t flags,
    GpuRingDevState* __restrict__ ds = nullptr,
    bool skip_ctrl_fault_check = false,
    int reserved_desc = -1
) {
    if (ds) {
        if (ds->fault_cached != 0u) {
            return ds->gpu_seq_counter;
        }
        if (!skip_ctrl_fault_check && ds41_ring_load_fault_device(ctrl) != 0u) {
            ds->fault_cached = 1u;
            return ds->gpu_seq_counter;
        }
        const uint64_t seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        if (reserved_desc >= 0) {
            const auto& tx = ds->direct_tx_slot[static_cast<uint32_t>(reserved_desc) % kGpuDirectRingSlots];
            if (!ring_tx_reservation_matches(tx, seq, sidx)) {
                // Fail before advancing either counter or publishing a doorbell.
                ds->fault_cached = 1u;
                ds41_ring_latch_fault_sys_u32(&ctrl->fault, kRingStatusInvalidBounds);
                return ds->gpu_seq_counter;
            }
        }
        ds->gpu_seq_counter  = seq;
        ds->slot_op[sidx]    = static_cast<uint32_t>(op);
        ds->slot_flags[sidx] = flags;
        ctrl->gpu_seq_counter = seq;
        GpuDirectRingSlot* slot = &ctrl->slots[sidx];
        slot->op = op;
        slot->flags = flags & ~kRingLocalPdlConsumer;
        slot->elem_count = elem_count;
        slot->dtype_bytes = dtype_bytes;
        __threadfence_system();
        ds41_st_rel_sys_u64(&slot->gpu_ready_seq, seq);
        return seq;
    }
    if (reserved_desc >= 0) {
        ds41_ring_latch_fault_sys_u32(&ctrl->fault, kRingStatusInvalidBounds);
        return *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter);
    }
    if (!skip_ctrl_fault_check && ds41_ring_load_fault_device(ctrl) != 0u) {
        return *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter);
    }
    const uint64_t seq = ctrl->gpu_seq_counter + 1ull;
    ctrl->gpu_seq_counter = seq;
    GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    slot->op = op;
    slot->flags = flags;
    slot->elem_count = elem_count;
    slot->dtype_bytes = dtype_bytes;
    __threadfence_system();
    ds41_st_rel_sys_u64(&slot->gpu_ready_seq, seq);
    return seq;
}

// Standalone 1-thread CUDA-Graph-capturable signal kernel.
static __global__ void ds41_ring_signal_ready_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuDirectRingOp op,
    uint64_t elem_count,
    uint32_t dtype_bytes,
    uint32_t flags,
    GpuRingDevState* __restrict__ ds = nullptr,
    int reserved_desc = -1
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // Reserved Direct-MR signals (`reserved_desc >= 0`) MUST recheck system-visible
        // `ctrl->fault` even when `ds != nullptr` so an asynchronous transport fault raised
        // between TX slot reservation and coupled signal suppresses doorbell publication.
        (void)ds41_ring_signal_ready_device(
            ctrl, op, elem_count, dtype_bytes, flags, ds,
            /*skip_ctrl_fault_check=*/(ds != nullptr && reserved_desc < 0), reserved_desc);
    }
}

// FlashOverlap Decoupled W2 TX signal kernel (runs on compute `stream_` directly
// after W2 band completion, eliminating comm_stream_ HoL delay and cross-stream
// ping-pong!). Publishes immutable per-band `(seq, tx_ok)` into `ds` before
// `sp_w2_ev_[band_slot]` so `comm_stream_` never reads `ds->gpu_seq_counter` or
// `ds->fault_cached` concurrently with `stream_`.
static __global__ void ds41_ring_signal_ready_decoupled_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuDirectRingOp op,
    uint64_t elem_count,
    uint32_t dtype_bytes,
    uint32_t flags,
    GpuRingDevState* __restrict__ ds,
    int reserved_desc,
    uint32_t band_slot
) {
    if (blockIdx.x != 0 || threadIdx.x != 0 || !ds) return;
    if (band_slot >= kGpuDirectRingDecoupledBandSlots) {
        ds->fault_cached = 1u;
        ds41_ring_latch_fault_sys_u32(&ctrl->fault, kRingStatusInvalidBounds);
        return;
    }
    if (ds->fault_cached != 0u) {
        ds->w2_decoupled_seq[band_slot]   = 0ull;
        ds->w2_decoupled_tx_ok[band_slot] = 0u;
        return;
    }
    // Always recheck system-visible sticky ctrl->fault before advancing
    // gpu_seq_counter or publishing a doorbell (immediate fail-closed on async RX fault!).
    const uint64_t seq = ds41_ring_signal_ready_device(
        ctrl, op, elem_count, dtype_bytes, flags, ds,
        /*skip_ctrl_fault_check=*/false, reserved_desc);
    const bool ok = (ds->fault_cached == 0u);
    ds->w2_decoupled_seq[band_slot]   = ok ? seq : 0ull;
    ds->w2_decoupled_tx_ok[band_slot] = ok ? 1u : 0u;
}

// Graph-capturable multi-CTA FP32 TX staging kernel:
//   Copies `src_f32[0..elem_count)` into the NEXT rotating ring slot's `dev_tx_buf`
//   using cache-global (`__stcg`) 128-bit `float4` stores.
//   When `ds != nullptr`, reads ONLY GPU-L2-cached `ds` (ZERO `HOST_NUMA`
//   `ctrl` reads, ZERO `ld.acquire.sys`, ZERO `volatile` — caller launches
//   `ds41_ring_wait_send_credit_1thread_kernel<<<1, 1>>>` immediately before!).
static __global__ void ds41_ring_stage_tx_f32_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const float* __restrict__ src_f32,
    uint64_t elem_count,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    float* __restrict__ dst = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
        dst = reinterpret_cast<float*>(ds->tx_buf[sidx]);
    } else {
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok) return;
        dst = reinterpret_cast<float*>(slot->dev_tx_buf);
    }

    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(src_f32) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const uint64_t vec_n = elem_count >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src_f32);
        float4* __restrict__ d4       = reinterpret_cast<float4*>(dst);
        for (uint64_t i = tid; i < vec_n; i += stride) {
            __stcg(d4 + i, s4[i]);
        }
        for (uint64_t i = (vec_n << 2) + tid; i < elem_count; i += stride) {
            __stcg(dst + i, src_f32[i]);
        }
    } else {
        for (uint64_t i = tid; i < elem_count; i += stride) {
            __stcg(dst + i, src_f32[i]);
        }
    }
}

// Graph-capturable 1-CTA fused FP32 stage + system-fence + signal kernel for small decode.
// Warp zero checks credit and broadcasts s_dst & s_ok via shared memory.
// All threads copy float4 with __stcg,
// then `threadIdx.x == 0` signals `ds` + `ctrl`!
static __global__ void ds41_ring_stage_and_signal_f32_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const float* __restrict__ src_f32,
    GpuDirectRingOp op,
    uint64_t elem_count,
    uint32_t flags,
    GpuRingDevState* __restrict__ ds = nullptr
) {
    __shared__ int s_ok;
    __shared__ float* s_dst;
    if (threadIdx.x < 32) {
        if (ds) {
            if (ds->fault_cached != 0u) {
                if (threadIdx.x == 0) { s_ok = 0; s_dst = nullptr; }
            } else {
                const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
                const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
                GpuDirectRingSlot* slot = &ctrl->slots[sidx];
                const bool ok = (blockDim.x >= 32)
                    ? ds41_ring_wait_send_credit_warp_device(ctrl, slot, ds, next_seq)
                    : ((threadIdx.x == 0) ? ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) : true);
                if (threadIdx.x == 0) {
                    ds->fault_cached = ok ? 0u : 1u;
                    s_ok = ok ? 1 : 0;
                    s_dst = reinterpret_cast<float*>(ds->tx_buf[sidx]);
                }
            }
        } else if (threadIdx.x == 0) {
            const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
            GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
            s_ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
            s_dst = reinterpret_cast<float*>(slot->dev_tx_buf);
        }
    }
    __syncthreads();
    if (!s_ok) return;

    float* __restrict__ dst = s_dst;

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(src_f32) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const uint64_t vec_n = elem_count >> 2;
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src_f32);
        float4* __restrict__ d4       = reinterpret_cast<float4*>(dst);
        for (uint64_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
            __stcg(d4 + i, s4[i]);
        }
        for (uint64_t i = (vec_n << 2) + threadIdx.x; i < elem_count; i += blockDim.x) {
            __stcg(dst + i, src_f32[i]);
        }
    } else {
        for (uint64_t i = threadIdx.x; i < elem_count; i += blockDim.x) {
            __stcg(dst + i, src_f32[i]);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        (void)ds41_ring_signal_ready_device(ctrl, op, elem_count, static_cast<uint32_t>(sizeof(float)), flags, ds, /*skip_ctrl_fault_check=*/true);
    }
}

// Staged fused decode only. Direct producers have already published at
// WoB/MoeAr and never enter here. Use the existing credited single CTA in
// place of credit -> stage -> signal, then rejoin the engine's normal
// Direct-MR finish (one-shot mHC, L2 hints, wait, epilogue, pending stream).
template<class Hooks>
inline bool ring_p41a_staged_epilogue(
    const Hooks& hooks, bool binv, const float* src, const __nv_bfloat16* h4,
    const float* post, const float* comb, const float* mix, const __nv_bfloat16* norm,
    __nv_bfloat16* out, float* rsqrt, __nv_bfloat16* x, uint8_t* fp8, uint8_t* sc,
    void* scratch, int rows, int hidden, float eps, RingArSite site, cudaStream_t stream, uint32_t seq, bool* ran
) {
    static const bool enabled = ring_p41a_enabled(std::getenv("DS41_P41A_FUSED_TX"));
    uint32_t flags = 0;
    const auto kind = enabled && src && ran ? ring_p41a_stage_op(hooks, binv, rows, hidden, site, flags)
                                           : GpuDirectRingOp::NONE;
    if (kind == GpuDirectRingOp::NONE) {
        return hooks.allreduce_f32_fused_mhc_epilogue(src, h4, post, comb, mix, norm,
            out, rsqrt, x, fp8, sc, scratch, rows, hidden, eps, site, stream, seq, ran);
    }
    // A launch or finish failure after this point must never resubmit TX.
    *ran = true;
    const size_t n = static_cast<size_t>(rows) * hidden;
    static const bool preload = ring_p41a_enabled(std::getenv("DS41_P38A_WAIT_PDL"));
    if (preload) flags |= kRingLocalPdlConsumer;
    ds41_ring_stage_and_signal_f32_kernel<<<1, 1024, 0, stream>>>(
        static_cast<GpuDirectRingControl*>(hooks.direct_mr_ring_ctrl_dev), src, kind,
        n, flags, static_cast<GpuRingDevState*>(hooks.direct_mr_ring_dev_state));
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    return hooks.direct_mr_finish_fused_mhc_epilogue(h4, post, comb, mix, norm,
        out, rsqrt, x, fp8, sc, scratch, rows, hidden, eps,
        kind == GpuDirectRingOp::RS_F32_AG_BF16_2ROUND, site, stream);
}

// Prefill ReduceScatter TX staging kernel:
//   Copies ONLY the 3 remote peers' quarters `Q_{self_rank ^ (k+1)}[chunk_off .. chunk_off + chunk_cnt)`
//   into `slot->dev_tx_buf + k * chunk_cnt * sizeof(float)` (skipping own quarter `Q_self`!).
//   Zero `HOST_NUMA` `ctrl` reads when `ds != nullptr`!
//   With three ranks (`W == 3`) there are two peers, in the order of ring_peer_rank(self, k, 3).
template <int W = 4>
static __global__ void ds41_ring_stage_prefill_rs_f32_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const float* __restrict__ d_in,
    uint64_t q_elems,
    uint64_t chunk_off,
    uint64_t chunk_cnt,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    float* __restrict__ tx_base = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_base = reinterpret_cast<float*>(ds->tx_buf[sidx]);
    } else {
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok) return;
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_base = reinterpret_cast<float*>(slot->dev_tx_buf);
    }

    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    constexpr uint64_t kPeers = static_cast<uint64_t>(W - 1);
    const uint64_t total_copy = kPeers * chunk_cnt;

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(d_in) | reinterpret_cast<uintptr_t>(tx_base)) & 15u) == 0u) &&
        ((q_elems & 3ull) == 0ull) && ((chunk_off & 3ull) == 0ull) && ((chunk_cnt & 3ull) == 0ull);
    if (aligned16) {
        const uint64_t chunk_v4 = chunk_cnt >> 2;
        const uint64_t total_v4 = kPeers * chunk_v4;
        float4* __restrict__ d4 = reinterpret_cast<float4*>(tx_base);
        const float4* __restrict__ s0 = reinterpret_cast<const float4*>(d_in + static_cast<uint64_t>(ring_peer_rank(self_rank, 0, W)) * q_elems + chunk_off);
        const float4* __restrict__ s1 = nullptr;
        const float4* __restrict__ s2 = nullptr;
        if constexpr (W >= 3) s1 = reinterpret_cast<const float4*>(d_in + static_cast<uint64_t>(ring_peer_rank(self_rank, 1, W)) * q_elems + chunk_off);
        if constexpr (W == 4) s2 = reinterpret_cast<const float4*>(d_in + static_cast<uint64_t>(ring_peer_rank(self_rank, 2)) * q_elems + chunk_off);
        for (uint64_t idx = tid; idx < total_v4; idx += stride) {
            const uint64_t k = idx / chunk_v4;
            const uint64_t j = idx - k * chunk_v4;
            const float4* src = (W == 2 || k == 0ull) ? s0 : ((W == 3 || k == 1ull) ? s1 : s2);
            __stcg(d4 + idx, src[j]);
        }
    } else {
        const float* __restrict__ s0 = d_in + static_cast<uint64_t>(ring_peer_rank(self_rank, 0, W)) * q_elems + chunk_off;
        const float* __restrict__ s1 = nullptr;
        const float* __restrict__ s2 = nullptr;
        if constexpr (W >= 3) s1 = d_in + static_cast<uint64_t>(ring_peer_rank(self_rank, 1, W)) * q_elems + chunk_off;
        if constexpr (W == 4) s2 = d_in + static_cast<uint64_t>(ring_peer_rank(self_rank, 2)) * q_elems + chunk_off;
        for (uint64_t idx = tid; idx < total_copy; idx += stride) {
            const uint64_t k = idx / chunk_cnt;
            const uint64_t j = idx - k * chunk_cnt;
            const float* src = (W == 2 || k == 0ull) ? s0 : ((W == 3 || k == 1ull) ? s1 : s2);
            __stcg(tx_base + idx, src[j]);
        }
    }
}

// Three ranks: tells the proxy that nobody will read the slot of `target_seq - 1` again, so peers may
// write its next payload. Every consumer starts with a wait on its op, and ops are read in stream
// order, so the readers of the previous op have finished by now. An op that is read on a second stream
// has to be joined before the wait for the op after it. Relaxed is enough: those readers were earlier
// kernels. Call from one thread. No code at W == 4, where the proxy does not use the field.
//
// Only the slot right before is released, so every op has to be read on the GPU. A rank that reads op s
// on the GPU and op s + 1 on the host must first sync the stream and release s itself. Otherwise nobody
// does, and op s + 3 times out. No engine path mixes the two: host collectives use the peer links.
template <int W>
__device__ __forceinline__ void ds41_ring_release_prev_slot(
    GpuDirectRingControl* __restrict__ ctrl, const GpuDirectRingSlot* __restrict__ slot, uint64_t target_seq
) {
    if constexpr (ring_uses_rx_credit(W)) {
        const uint32_t sidx = static_cast<uint32_t>(slot - ctrl->slots);
        uint64_t* const p = &ctrl->slots[sidx == 0u ? kGpuDirectRingSlots - 1u : sidx - 1u].rx_consumed_seq;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(p), "l"(target_seq - 1ull) : "memory");
#else
        *reinterpret_cast<volatile uint64_t*>(p) = target_seq - 1ull;
#endif
    }
}

// Device helper: polls `slot->cpu_done_seq >= target_seq` (legacy / fallback path).
template <int W = 4>
__device__ __forceinline__ bool ds41_ring_wait_done_device(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuDirectRingSlot* __restrict__ slot,
    uint64_t target_seq,
    uint32_t max_spin_iters
) {
    ds41_ring_release_prev_slot<W>(ctrl, slot, target_seq);
    if (ds41_ring_load_fault_device(ctrl) != 0u) {
        return false;
    }
    uint32_t spins = 0u;
    for (;;) {
        if (ds41_ring_load_fault_device(ctrl) != 0u) {
            return false;
        }
        const uint64_t done = ds41_ld_acq_sys_u64(&slot->cpu_done_seq);
        if (ring_seq_reached(done, target_seq)) {
            __threadfence_system();
            const uint32_t st = *reinterpret_cast<volatile uint32_t*>(&slot->status);
            if (st != kRingStatusOk) {
                ds41_ring_latch_fault_sys_u32(&ctrl->fault, static_cast<unsigned int>(st));
                __threadfence_system();
                return false;
            }
            return ds41_ring_load_fault_device(ctrl) == 0u;
        }
        if (++spins >= max_spin_iters) {
            ds41_ring_latch_fault_sys_u32(&ctrl->fault, static_cast<unsigned int>(kRingStatusTimeout));
            __threadfence_system();
            return false;
        }
        __nanosleep(64u);
    }
}

// Direct-MR GPU peer-flag wait: polls NIC-written `slot->peer_rx_flag[0..2]` directly!
// Zero CPU RX wait, zero RMW atomic bouncing!
// Tuned spin cadence for 1-thread wait: 16 ns (spins < 4096 -> sub-0.5us wakeup from 1 thread),
// then 256 ns (spins < 16384), then 1024 ns.
// `W == 3` has two peers: `dual_p2` is ignored and peer 2's flag, which nobody writes, is not read.
template <int W = 4>
__device__ __forceinline__ bool ds41_ring_wait_peer_flags_device(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuDirectRingSlot* __restrict__ slot,
    uint64_t target_seq,
    bool dual_p0,
    bool dual_p1,
    bool dual_p2,
    uint32_t max_spin_iters,
    uint32_t min_sleep_ns = 16u,
    bool require_local_aux = false
) {
    ds41_ring_release_prev_slot<W>(ctrl, slot, target_seq);
    if (ds41_ring_load_fault_device(ctrl) != 0u) {
        return false;
    }
    uint32_t spins = 0u;
    for (;;) {
        const bool ok0 = ring_seq_reached(ds41_ld_acq_sys_u64(&slot->peer_rx_flag[0][0].seq), target_seq) &&
                         (!dual_p0 || ring_seq_reached(ds41_ld_acq_sys_u64(&slot->peer_rx_flag[0][1].seq), target_seq));
        const bool ok1 = (W == 2 && !dual_p1) ||
                         (ring_seq_reached(ds41_ld_acq_sys_u64(&slot->peer_rx_flag[1][0].seq), target_seq) &&
                          (!dual_p1 || ring_seq_reached(ds41_ld_acq_sys_u64(&slot->peer_rx_flag[1][1].seq), target_seq)));
        const bool ok2 = W != 4 ||
                         (ring_seq_reached(ds41_ld_acq_sys_u64(&slot->peer_rx_flag[2][0].seq), target_seq) &&
                          (!dual_p2 || ring_seq_reached(ds41_ld_acq_sys_u64(&slot->peer_rx_flag[2][1].seq), target_seq)));
        const bool ok_aux = (!require_local_aux) ||
                            ring_seq_reached(ds41_ld_acq_sys_u64(&slot->local_aux_ready_seq), target_seq);
        if (ok0 && ok1 && ok2 && ok_aux) {
            return true;
        }
        if ((spins & 63u) == 0u && ds41_ring_load_fault_device(ctrl) != 0u) {
            return false;
        }
        if (++spins >= max_spin_iters) {
            ds41_ring_latch_fault_sys_u32(&ctrl->fault, static_cast<unsigned int>(kRingStatusTimeout));
            __threadfence_system();
            return false;
        }
        const uint32_t ns = (spins < 4096u) ? min_sleep_ns : ((spins < 16384u) ? 256u : 1024u);
        if (ns > 0u) {
            __nanosleep(ns);
        }
    }
}

// ============================================================================
// Kimi-Fast `KIMI_L2_PF_WIDE` Wait-Warp L2 Prefetch Primitives
//   Pure hardware L2 cache hints (`prefetch.global.L2::evict_normal`) — 0-ULP!
//   While warp 0 polls NIC-written `peer_rx_flag` during ~35-40 us RoCE RTT,
//   idle warps 1..W-1 (or lanes 8..31 in 1-warp waits) stream up to 8 MiB/span
//   (<= 16 MiB across 2 spans) of next-sublayer dense weights into GB10's
//   24 MiB L2, exiting immediately when `peer_rx_flag` completes (acquire check
//   every 64 cache lines per warp = 8 KiB).
// ============================================================================
__device__ __forceinline__ void ds41_ring_prefetch_l2_128b(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("prefetch.global.L2::evict_normal [%0];" :: "l"(p));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
    (void)p;
#endif
}

__device__ __forceinline__ void ds41_ring_cta_flag_store(uint32_t* smem_flag, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_flag));
    asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" :: "r"(saddr), "r"(val) : "memory");
#else
    *reinterpret_cast<volatile uint32_t*>(smem_flag) = val;
#endif
}

__device__ __forceinline__ uint32_t ds41_ring_cta_flag_load(const uint32_t* smem_flag) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(const_cast<uint32_t*>(smem_flag)));
    uint32_t v = 0u;
    asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(v) : "r"(saddr) : "memory");
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t*>(smem_flag);
#endif
}

// Streams one span `[ptr, ptr + min(bytes, 8 MiB))` across worker warps `1..(blockDim.x/32 - 1)`
// (and across `gridDim.x` CTAs when multi-CTA). Warp-uniform loop checks `s_wait_done` every
// 64 cache lines per warp (2 iterations x 32 lanes = 8 KiB) and exits immediately on completion.
__device__ __forceinline__ bool ds41_ring_wait_l2_prefetch_span_warps(
    const void* ptr,
    size_t bytes,
    const uint32_t* s_wait_done
) {
    if (!ptr || bytes == 0u || blockDim.x < 64u || threadIdx.x < 32u) return false;
    const size_t clamped = (bytes > kGpuDirectRingWaitL2PfMaxBytes)
        ? kGpuDirectRingWaitL2PfMaxBytes : bytes;
    const uint64_t total_lines = (static_cast<uint64_t>(clamped) + 127ull) >> 7;
    if (total_lines == 0ull) return false;

    const uint64_t cta_slice = (total_lines + static_cast<uint64_t>(gridDim.x) - 1ull) /
                               static_cast<uint64_t>(gridDim.x);
    const uint64_t cta_begin = cta_slice * static_cast<uint64_t>(blockIdx.x);
    if (cta_begin >= total_lines) return false;
    const uint64_t cta_end = (cta_begin + cta_slice < total_lines)
        ? (cta_begin + cta_slice) : total_lines;

    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t worker_w   = (threadIdx.x >> 5) - 1u;
    const uint32_t num_wwarps = (blockDim.x >> 5) - 1u;
    if (worker_w >= num_wwarps) return false;

    const uint8_t* base = static_cast<const uint8_t*>(ptr);
    const uint64_t warp_stride = static_cast<uint64_t>(num_wwarps) * 32ull;
    uint64_t warp_base = cta_begin + static_cast<uint64_t>(worker_w) * 32ull;
    uint32_t iter = 0u;
    while (warp_base < cta_end) {
        if ((iter & 1u) == 0u) {
            const uint32_t stop = (lane == 0u) ? ds41_ring_cta_flag_load(s_wait_done) : 0u;
            if (__shfl_sync(0xFFFFFFFFu, stop, 0) != 0u) {
                return true;
            }
        }
        const uint64_t line = warp_base + static_cast<uint64_t>(lane);
        if (line < cta_end) {
            const uint64_t off = line << 7;
            if (off < static_cast<uint64_t>(clamped)) {
                ds41_ring_prefetch_l2_128b(base + off);
            }
        }
        warp_base += warp_stride;
        ++iter;
    }
    return false;
}

__device__ __forceinline__ bool ds41_ring_wait_l2_prefetch_warps(
    const void* pf_ptr0,
    size_t pf_bytes0,
    const void* pf_ptr1,
    size_t pf_bytes1,
    const uint32_t* s_wait_done
) {
    return ds41_ring_wait_l2_prefetch_span_warps(pf_ptr0, pf_bytes0, s_wait_done) ||
           ds41_ring_wait_l2_prefetch_span_warps(pf_ptr1, pf_bytes1, s_wait_done);
}

// The same loop over the first `head` bytes of each row, one CTA only (the one-wave waits).
// At most 8 MiB of lines. A span that is one row is contiguous.
__device__ __forceinline__ void ds41_ring_wait_l2_prefetch_rows_warps(
    const ds41::early_work::PfSpan& s,
    const uint32_t* s_wait_done
) {
    if (s.ptr == nullptr || s.head == 0u || blockDim.x < 64u || threadIdx.x < 32u) return;
    const uint32_t per_row   = (s.head + 127u) >> 7;
    const uint64_t all_lines = static_cast<uint64_t>(s.rows) * per_row;
    const uint64_t max_lines = kGpuDirectRingWaitL2PfMaxBytes >> 7;
    const uint32_t lines     = static_cast<uint32_t>(all_lines < max_lines ? all_lines : max_lines);
    const uint32_t lane      = threadIdx.x & 31u;
    uint32_t iter = 0u;
    for (uint32_t base = threadIdx.x - 32u - lane; base < lines; base += blockDim.x - 32u, ++iter) {
        if ((iter & 1u) == 0u) {
            const uint32_t stop = (lane == 0u) ? ds41_ring_cta_flag_load(s_wait_done) : 0u;
            if (__shfl_sync(0xFFFFFFFFu, stop, 0) != 0u) return;
        }
        const uint32_t line = base + lane;
        if (line < lines) {
            const uint32_t row = line / per_row;
            ds41_ring_prefetch_l2_128b(s.ptr + static_cast<size_t>(row) * s.stride +
                                       static_cast<size_t>(line - row * per_row) * 128u);
        }
    }
}

// Holds a worker warp until round 1 is done (returns true) or the whole wait is over (false). Warp 0 sets both flags,
// and it always sets `s_wait_done` in the end, so this cannot wait longer than warp 0 does.
__device__ __forceinline__ bool ds41_ring_wait_l2_prefetch_hold(const uint32_t* s_r1_done, const uint32_t* s_wait_done) {
    const uint32_t lane = threadIdx.x & 31u;
    for (;;) {
        uint32_t state = 0u;
        if (lane == 0u) state = ds41_ring_cta_flag_load(s_wait_done) != 0u ? 2u : ds41_ring_cta_flag_load(s_r1_done);
        state = __shfl_sync(0xFFFFFFFFu, state, 0);
        if (state != 0u) return state == 1u;
        __nanosleep(64u);
    }
}

// Warp-0 parallel Direct-MR peer-flag wait!
// Lanes 0..6 each poll their OWN dedicated 128B cache-line flag via `ld.acquire.sys`
// simultaneously in ONE NVLink-C2C RTT while lane 7 polls `ctrl->fault` (zero serialized
// C2C stalls, zero cross-SM snoop contention!). When `pf_ptr0`/`pf_ptr1` are provided
// (1-warp launch), idle lanes 8..31 cooperatively issue paced 48-line L2 prefetch bursts
// between poll checks, exiting immediately on completion! Must be called by all 32 lanes of warp 0.
// `W == 3` has two peers: lanes 4 and 5 stay idle and `dual_p2` is ignored.
// `MarkAux` sets the CTA flag `s_aux_ready` as soon as `local_aux_ready_seq` arrives (needs `require_local_aux`).
template<bool LatchReady = false, int W = 4, bool MarkAux = false>
__device__ __forceinline__ bool ds41_ring_wait_peer_flags_warp_device(
    GpuDirectRingControl* __restrict__ ctrl,
    GpuDirectRingSlot* __restrict__ slot,
    uint64_t target_seq,
    bool dual_p0,
    bool dual_p1,
    bool dual_p2,
    uint32_t max_spin_iters,
    uint32_t min_sleep_ns = 16u,
    bool require_local_aux = false,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u,
    uint32_t* s_aux_ready = nullptr
) {
    const unsigned lane = threadIdx.x & 31u;
    if (ring_uses_rx_credit(W) && lane == 0u) ds41_ring_release_prev_slot<W>(ctrl, slot, target_seq);
    const uint64_t* flag_ptr = nullptr;
    if (lane == 0u)                              flag_ptr = &slot->peer_rx_flag[0][0].seq;
    else if (lane == 1u)                         flag_ptr = dual_p0 ? &slot->peer_rx_flag[0][1].seq : nullptr;
    else if ((W >= 3 || dual_p1) && lane == 2u)  flag_ptr = &slot->peer_rx_flag[1][0].seq;
    else if ((W >= 3 || dual_p1) && lane == 3u)  flag_ptr = dual_p1 ? &slot->peer_rx_flag[1][1].seq : nullptr;
    else if (W == 4 && lane == 4u)               flag_ptr = &slot->peer_rx_flag[2][0].seq;
    else if (W == 4 && lane == 5u)               flag_ptr = dual_p2 ? &slot->peer_rx_flag[2][1].seq : nullptr;
    else if (lane == 6u)                         flag_ptr = require_local_aux ? &slot->local_aux_ready_seq : nullptr;

    const size_t pf_c0 = (pf_ptr0 && pf_bytes0 > 0u)
        ? ((pf_bytes0 > kGpuDirectRingWaitL2PfMaxBytes) ? kGpuDirectRingWaitL2PfMaxBytes : pf_bytes0)
        : 0u;
    const size_t pf_c1 = (pf_ptr1 && pf_bytes1 > 0u)
        ? ((pf_bytes1 > kGpuDirectRingWaitL2PfMaxBytes) ? kGpuDirectRingWaitL2PfMaxBytes : pf_bytes1)
        : 0u;
    const uint64_t pf_lines0 = (static_cast<uint64_t>(pf_c0) + 127ull) >> 7;
    const uint64_t pf_lines1 = (static_cast<uint64_t>(pf_c1) + 127ull) >> 7;
    const uint64_t pf_total_lines = pf_lines0 + pf_lines1;
    uint64_t pf_cursor = 0ull;

    // A flag is monotone for this operation. Keep its system acquire in
    // the issuing lane and stop rereading it while slower rails catch up.
    // The full warp still votes on every iteration, including the fault lane.
    int my_ready = flag_ptr == nullptr;
    uint32_t spins = 0u;
    for (;;) {
        if constexpr (!LatchReady) my_ready = flag_ptr == nullptr;
        int my_fault = 0;
        if (!my_ready) {
            my_ready = ring_seq_reached(ds41_ld_acq_sys_u64(flag_ptr), target_seq);
            if constexpr (MarkAux) {
                if (lane == 6u && my_ready) ds41_ring_cta_flag_store(s_aux_ready, 1u);
            }
        } else if (lane == 7u && (spins & 15u) == 0u) {
            my_fault = ds41_ring_load_fault_device(ctrl) != 0u;
        }
        // Only lane 7 checks fault, and it never owns a readiness flag.
        // One vote therefore represents both tests, with fault taking priority.
        const unsigned pending = __ballot_sync(0xFFFFFFFFu, !my_ready || my_fault);
        if (pending & (1u << 7)) return false;
        if (!pending) return true;
        if (pf_cursor < pf_total_lines) {
            if (lane >= 8u) {
                const uint64_t pl = static_cast<uint64_t>(lane - 8u);
                for (uint64_t burst = 0ull; burst < 2ull; ++burst) {
                    const uint64_t idx = pf_cursor + burst * 24ull + pl;
                    if (idx < pf_lines0) {
                        const uint64_t off = idx << 7;
                        if (off < static_cast<uint64_t>(pf_c0)) {
                            ds41_ring_prefetch_l2_128b(static_cast<const uint8_t*>(pf_ptr0) + off);
                        }
                    } else if (idx < pf_total_lines) {
                        const uint64_t off = (idx - pf_lines0) << 7;
                        if (off < static_cast<uint64_t>(pf_c1)) {
                            ds41_ring_prefetch_l2_128b(static_cast<const uint8_t*>(pf_ptr1) + off);
                        }
                    }
                }
            }
            pf_cursor += 48ull;
        }
        if (++spins >= max_spin_iters) {
            if (lane == 0u) {
                ds41_ring_latch_fault_sys_u32(&ctrl->fault, static_cast<unsigned int>(kRingStatusTimeout));
                __threadfence_system();
            }
            __syncwarp(0xFFFFFFFFu);
            return false;
        }
        const uint32_t ns = (spins < 4096u) ? min_sleep_ns : ((spins < 16384u) ? 256u : 1024u);
        if (ns > 0u) {
            __nanosleep(ns);
        }
    }
}

// Credit-paced ranks (W == 2 or W == 3), one thread: waits until peers' parts of a `PREFILL_RS_F32_TO_BF16`
// op are in rx_buf. With Direct-MR the NIC writes one flag per peer and rail, and the proxy never writes
// `cpu_done_seq`. Both waits below also release the RX slot of the op before (ds41_ring_release_prev_slot).
template <int W = 3>
__device__ __forceinline__ bool ds41_ring_wait_prefill_rs3_device(
    GpuDirectRingControl* __restrict__ ctrl, const GpuRingDevState* __restrict__ ds,
    GpuDirectRingSlot* __restrict__ slot, uint32_t sidx, uint64_t elem_count, uint64_t seq, uint32_t max_spin_iters
) {
    if ((ds ? ds->direct_mr_enabled : ctrl->direct_mr_enabled) == 0u) {
        return ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters);
    }
    const size_t wire_bytes = static_cast<size_t>(elem_count) * sizeof(float);
    const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
    const uint32_t rsbal_mode = ds ? ds->rsbal_enabled : ctrl->rsbal_enabled;
    const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
    const bool dual = ring_use_dual_rail(wire_bytes, sflags, rsbal_mode != 0u, rsbal_min);
    const bool quad = (W == 2) && ring_use_quad_rail(wire_bytes, sflags, rsbal_mode, rsbal_min);
    return ds41_ring_wait_peer_flags_device<W>(ctrl, slot, seq, dual || quad, W == 2 ? quad : dual, false, max_spin_iters);
}

// 1-warp (or 1-thread) wait kernel for overlapped prefill `PREFILL_RS_F32_TO_BF16`:
//   Uses ONLY 1 warp on 1 SM so 47/48 SMs stay 100% free for concurrent W2 Tensor Core GEMMs!
//   `seq_lag` supports 2-stage 3-slot software pipelining (`seq = gpu_seq_counter - seq_lag`).
//   caches fault status into GPU-HBM `ds->fault_cached` + parallel warp-0 polling!
template <int W = 4>
static __global__ void ds41_ring_wait_ready_1thread_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint64_t elem_count,
    uint32_t max_spin_iters = 40000000u,
    uint64_t seq_lag = 0ull,
    GpuRingDevState* __restrict__ ds = nullptr
) {
    if (blockIdx.x != 0) return;
    if constexpr (ring_uses_rx_credit(W)) {
        if (threadIdx.x != 0 || (ds && ds->fault_cached != 0u)) return;
        ds41_ring_ensure_ds_cfg(ctrl, ds);
        const uint64_t seq = (ds ? ds->gpu_seq_counter : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds ? ds->initial_seq : ctrl->initial_seq);
        const bool ok = ds41_ring_wait_prefill_rs3_device<W>(ctrl, ds, &ctrl->slots[sidx], sidx, elem_count, seq, max_spin_iters);
        if (ds) ds->fault_cached = ok ? 0u : 1u;
        return;
    }
    if (blockDim.x >= 32) {
        if (threadIdx.x >= 32) return;
        if (ds && ds->fault_cached != 0u) return;
        if (threadIdx.x == 0) ds41_ring_ensure_ds_cfg(ctrl, ds);
        __syncwarp(0xFFFFFFFFu);
        const uint64_t seq = (ds ? ds->gpu_seq_counter : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
        const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
        const uint32_t sidx = ring_slot_index(seq, init_seq);
        GpuDirectRingSlot* slot = &ctrl->slots[sidx];
        const bool direct_ok = ds ? ds41_ring_slot_uses_direct_peer_flags_hbm(ds, sidx, elem_count)
                                  : ring_slot_uses_direct_peer_flags(ctrl, slot);
        bool ok = false;
        if (direct_ok) {
            const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
            const bool rsbal_on = (ds ? ds->rsbal_enabled : ctrl->rsbal_enabled) != 0u;
            const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
            const bool dual = ring_use_dual_rail(
                static_cast<size_t>(elem_count) * sizeof(float), sflags, rsbal_on, rsbal_min);
            ok = ds41_ring_wait_peer_flags_warp_device(ctrl, slot, seq, dual, dual, dual, max_spin_iters, 16u, false);
        } else {
            int done_ok = 0;
            if (threadIdx.x == 0) done_ok = ds41_ring_wait_done_device(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
            ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
        }
        if (threadIdx.x == 0 && ds) ds->fault_cached = ok ? 0u : 1u;
        return;
    }
    if (threadIdx.x != 0) return;
    if (ds && ds->fault_cached != 0u) return;
    ds41_ring_ensure_ds_cfg(ctrl, ds);
    const uint64_t seq = (ds ? ds->gpu_seq_counter : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
    const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
    const uint32_t sidx = ring_slot_index(seq, init_seq);
    GpuDirectRingSlot* slot = &ctrl->slots[sidx];
    bool ok = false;
    if (ds ? ds41_ring_slot_uses_direct_peer_flags_hbm(ds, sidx, elem_count)
           : ring_slot_uses_direct_peer_flags(ctrl, slot)) {
        const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
        const bool rsbal_on = (ds ? ds->rsbal_enabled : ctrl->rsbal_enabled) != 0u;
        const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
        const bool dual = ring_use_dual_rail(
            static_cast<size_t>(elem_count) * sizeof(float), sflags, rsbal_on, rsbal_min);
        ok = ds41_ring_wait_peer_flags_device(ctrl, slot, seq, dual, dual, dual, max_spin_iters, 16u);
    } else {
        ok = ds41_ring_wait_done_device(ctrl, slot, seq, max_spin_iters);
    }
    if (ds) ds->fault_cached = ok ? 0u : 1u;
}

// FlashOverlap Decoupled W2 TX per-band wait kernel (runs on `comm_stream_`
// concurrently with `stream_` executing reserve/W2/signal for later bands!).
// Reads immutable `(w2_decoupled_tx_ok[band_slot], w2_decoupled_seq[band_slot])`
// published before `sp_w2_ev_[band_slot]` and writes stream-private
// `w2_decoupled_rx_ok[band_slot]`, NEVER racing on `gpu_seq_counter` or `fault_cached`.
template <int W = 4>
static __global__ void ds41_ring_wait_ready_band_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint64_t elem_count,
    uint32_t band_slot,
    uint32_t max_spin_iters = 40000000u,
    GpuRingDevState* __restrict__ ds = nullptr
) {
    if (blockIdx.x != 0 || threadIdx.x >= 32 || !ds) return;
    if (band_slot >= kGpuDirectRingDecoupledBandSlots) return;
    // Warp-uniform entry gate: lane 0 observes tx_ok and system-visible ctrl->fault
    // once and broadcasts to all 32 lanes so the warp never diverges before voting.
    int go = 0;
    if (threadIdx.x == 0) {
        const bool tx_ok   = (ds->w2_decoupled_tx_ok[band_slot] != 0u);
        const bool faulted = (ds41_ring_load_fault_device(ctrl) != 0u);
        go = (tx_ok && !faulted) ? 1 : 0;
        if (!go) {
            ds->w2_decoupled_rx_ok[band_slot] = 0u;
        }
    }
    if (__shfl_sync(0xFFFFFFFFu, go, 0) == 0) return;
    const uint64_t seq = ds->w2_decoupled_seq[band_slot];
    const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
    GpuDirectRingSlot* slot = &ctrl->slots[sidx];
    if constexpr (ring_uses_rx_credit(W)) {
        if (threadIdx.x != 0) return;
        ds->w2_decoupled_rx_ok[band_slot] =
            ds41_ring_wait_prefill_rs3_device<W>(ctrl, ds, slot, sidx, elem_count, seq, max_spin_iters) ? 1u : 0u;
        return;
    }
    const bool direct_ok = ds41_ring_slot_uses_direct_peer_flags_hbm(ds, sidx, elem_count);
    bool ok = false;
    if (direct_ok) {
        const uint32_t sflags = ds->slot_flags[sidx];
        const bool rsbal_on = (ds->rsbal_enabled != 0u);
        const size_t rsbal_min = static_cast<size_t>(ds->rsbal_min_bytes);
        const bool dual = ring_use_dual_rail(
            static_cast<size_t>(elem_count) * sizeof(float), sflags, rsbal_on, rsbal_min);
        ok = ds41_ring_wait_peer_flags_warp_device(ctrl, slot, seq, dual, dual, dual, max_spin_iters, 16u, false);
    } else {
        int done_ok = 0;
        if (threadIdx.x == 0) done_ok = ds41_ring_wait_done_device(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
        ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
    }
    if (threadIdx.x == 0) {
        // Preserve original fault code (wait helpers already set kRingStatusTimeout
        // on genuine spin timeout and leave transport/bounds fault codes intact).
        ds->w2_decoupled_rx_ok[band_slot] = ok ? 1u : 0u;
    }
}

__device__ __forceinline__ uint64_t ring_timer_ns() {
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns) :: "memory");
    return ns;
}

// One CTA. Only audited consumers can opt in: they load immutable
// weights or positions first, then execute griddepcontrol.wait before
// reading any ring state, completion status, scratch or activation.
__device__ __forceinline__ void ring_start_pdl_consumer(uint32_t flags) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x == 0 && (flags & kRingLocalPdlConsumer))
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
    (void)flags;
#endif
}

// Dedicated 1-warp (or multi-warp w/ wait-warp L2 prefetch) wait kernel
// (1 SM — ZERO C2C/PCIe snoop contention across the other 47 SMs!).
// Works for `ALLREDUCE_F32_1HOP`, `ALLREDUCE_BF16_1HOP`, `ALLTOALL_FP8_1HOP`,
// `ALLGATHER_BF16_1HOP`, `ALLGATHER_BYTES_1HOP`, `PREFILL_RS_F32_TO_BF16`, AND handles
// legacy fallback `cpu_done_seq`! Supports `seq_lag`, `GpuRingDevState`, and optional
// Kimi-Fast wait-warp L2 prefetch `(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1)` (0-ULP!).
// `pf2` is prefetched after both spans, by warps 1..7 only: it needs span 0 or 1 and more than one
// warp, and the compact wait (`DS41_P41A_COMPACT_WAIT=1`) ignores it.
template <int W = 4>
static __global__ void ds41_ring_wait_peer_flags_1thread_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint64_t wire_bytes_per_peer,
    uint32_t max_spin_iters = 40000000u,
    uint64_t seq_lag = 0ull,
    GpuRingDevState* __restrict__ ds = nullptr,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u,
    const ds41::early_work::PfSpan pf2 = {}
) {
    if (blockIdx.x != 0) return;
    const bool has_pf = (pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u);
    if (blockDim.x >= 32) {
        // The narrow path uses the polling warp's idle lanes for both
        // hints. No shared stop flag, worker drain or entry/exit barriers.
        const bool multi_warp_pf = has_pf && (blockDim.x >= 64) &&
            !((wire_bytes_per_peer % sizeof(float)) == 0 &&
              ring_p41a_compact(ds, seq_lag, wire_bytes_per_peer / sizeof(float),
                                GpuDirectRingOp::ALLREDUCE_F32_1HOP));
        __shared__ uint32_t s_wait_done;
        if (multi_warp_pf) {
            if (threadIdx.x == 0) s_wait_done = 0u;
            __syncthreads();
        } else if (threadIdx.x >= 32) {
            return;
        }
        if (threadIdx.x < 32) {
            if (!ds || ds->fault_cached == 0u) {
                if (threadIdx.x == 0) ds41_ring_ensure_ds_cfg(ctrl, ds);
                __syncwarp(0xFFFFFFFFu);
                const uint64_t seq = (ds ? ds->gpu_seq_counter : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
                const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
                const uint32_t sidx = ring_slot_index(seq, init_seq);
                GpuDirectRingSlot* slot = &ctrl->slots[sidx];
                const bool direct_ok = ds ? ds41_ring_slot_uses_direct_peer_flags_hbm<W>(ds, sidx, wire_bytes_per_peer)
                                          : ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot);
                bool ok = false;
                const bool trace = threadIdx.x == 0 && ds && ds->profile_decode_wait && !seq_lag;
                if (trace) ds->wait_begin_ns = ring_timer_ns();
                if (direct_ok) {
                    const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
                    if (ds && !seq_lag) ring_start_pdl_consumer(sflags);
                    const uint32_t rsbal_mode = ds ? ds->rsbal_enabled : ctrl->rsbal_enabled;
                    const bool rsbal_on = (rsbal_mode != 0u);
                    const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
                    const bool dual = ring_use_dual_rail(
                        static_cast<size_t>(wire_bytes_per_peer), sflags, rsbal_on, rsbal_min);
                    const bool quad = (W == 2) && ring_use_quad_rail(
                        static_cast<size_t>(wire_bytes_per_peer), sflags, rsbal_mode, rsbal_min);
                    ok = ds41_ring_wait_peer_flags_warp_device<true, W>(
                        ctrl, slot, seq, dual || quad, W == 2 ? quad : dual, dual, max_spin_iters, 16u, /*require_local_aux=*/false,
                        multi_warp_pf ? nullptr : pf_ptr0, multi_warp_pf ? 0u : pf_bytes0,
                        multi_warp_pf ? nullptr : pf_ptr1, multi_warp_pf ? 0u : pf_bytes1);
                } else {
                    int done_ok = 0;
                    if (threadIdx.x == 0) done_ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
                    ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
                }
                if (trace && ok) {
                    ds->wait_end_ns = ring_timer_ns();
                    ds->wait_seq = seq;
                }
                if (!ok && threadIdx.x == 0 && ds) ds->fault_cached = 1u;
            }
            if (multi_warp_pf && threadIdx.x == 0) {
                ds41_ring_cta_flag_store(&s_wait_done, 1u);
            }
        } else {
            if (!ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done))
                ds41_ring_wait_l2_prefetch_rows_warps(pf2, &s_wait_done);
        }
        if (multi_warp_pf) {
            __syncthreads();
        }
        return;
    }
    if (threadIdx.x != 0) return;
    if (ds && ds->fault_cached != 0u) return;
    ds41_ring_ensure_ds_cfg(ctrl, ds);
    const uint64_t seq = (ds ? ds->gpu_seq_counter : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
    const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
    const uint32_t sidx = ring_slot_index(seq, init_seq);
    GpuDirectRingSlot* slot = &ctrl->slots[sidx];
    bool ok = false;
    if (ds ? ds41_ring_slot_uses_direct_peer_flags_hbm<W>(ds, sidx, wire_bytes_per_peer)
           : ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot)) {
        const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
        const uint32_t rsbal_mode = ds ? ds->rsbal_enabled : ctrl->rsbal_enabled;
        const bool rsbal_on = (rsbal_mode != 0u);
        const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
        const bool dual = ring_use_dual_rail(
            static_cast<size_t>(wire_bytes_per_peer), sflags, rsbal_on, rsbal_min);
        const bool quad = (W == 2) && ring_use_quad_rail(
            static_cast<size_t>(wire_bytes_per_peer), sflags, rsbal_mode, rsbal_min);
        ok = ds41_ring_wait_peer_flags_device<W>(
            ctrl, slot, seq, dual || quad, W == 2 ? quad : dual, dual, max_spin_iters, 16u, /*require_local_aux=*/false);
    } else {
        ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters);
    }
    if (ds) ds->fault_cached = ok ? 0u : 1u;
}

// Dedicated 1-warp (or multi-warp w/ wait-warp L2 prefetch) wait kernel
// for 2-round `RS_F32_AG_BF16_2ROUND`! Handles per-peer dual-rail quarter thresholds +
// `require_local_aux=true` + legacy fallback + optional Kimi-Fast wait-warp L2 prefetch.
// `L2pfAfterR1` keeps the prefetch warps idle until the first round is received and reduced. Before that the proxy
// reads three operands per element from the same DRAM, afterwards only the wire is busy.
template <int W = 4, bool L2pfAfterR1 = false>
static __global__ void ds41_ring_wait_bf16ag_1thread_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint64_t elem_count,
    uint32_t max_spin_iters = 40000000u,
    uint64_t seq_lag = 0ull,
    GpuRingDevState* __restrict__ ds = nullptr,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u,
    const ds41::early_work::PfSpan pf2 = {}
) {
    if (blockIdx.x != 0) return;
    const bool has_pf = (pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u);
    if (blockDim.x >= 32) {
        const bool multi_warp_pf = has_pf && (blockDim.x >= 64) &&
            !ring_p41a_compact(ds, seq_lag, elem_count, GpuDirectRingOp::RS_F32_AG_BF16_2ROUND);
        __shared__ uint32_t s_wait_done;
        __shared__ uint32_t s_r1_done;
        if (multi_warp_pf) {
            if (threadIdx.x == 0) s_wait_done = 0u;
            if constexpr (L2pfAfterR1) {
                if (threadIdx.x == 0) s_r1_done = 0u;
            }
            __syncthreads();
        } else if (threadIdx.x >= 32) {
            return;
        }
        if (threadIdx.x < 32) {
            if (!ds || ds->fault_cached == 0u) {
                if (threadIdx.x == 0) ds41_ring_ensure_ds_cfg(ctrl, ds);
                __syncwarp(0xFFFFFFFFu);
                const uint64_t seq = (ds ? ds->gpu_seq_counter : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
                const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
                const uint32_t sidx = ring_slot_index(seq, init_seq);
                GpuDirectRingSlot* slot = &ctrl->slots[sidx];
                const bool direct_ok = ds ? ds41_ring_slot_uses_direct_peer_flags_hbm<W>(ds, sidx, elem_count)
                                          : ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot);
                bool ok = false;
                const bool trace = threadIdx.x == 0 && ds && ds->profile_decode_wait && !seq_lag;
                if (trace) ds->wait_begin_ns = ring_timer_ns();
                if (direct_ok) {
                    const RingRankPartition<W> qp(static_cast<size_t>(elem_count));
                    const int self_rank = static_cast<int>(ds ? ds->self_rank : ctrl->self_rank);
                    const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
                    if (ds && !seq_lag) ring_start_pdl_consumer(sflags);
                    const uint32_t rsbal_mode = ds ? ds->rsbal_enabled : ctrl->rsbal_enabled;
                    const bool rsbal_on = (rsbal_mode != 0u);
                    const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
                    const size_t p0_bytes = qp.len(ring_peer_rank(self_rank, 0, W)) * sizeof(uint16_t);
                    bool d1 = false;
                    if constexpr (W == 2) d1 = ring_use_quad_rail(p0_bytes, sflags, rsbal_mode, rsbal_min);
                    else d1 = ring_use_dual_rail(qp.len(ring_peer_rank(self_rank, 1, W)) * sizeof(uint16_t), sflags, rsbal_on, rsbal_min);
                    const bool d0 = ring_use_dual_rail(p0_bytes, sflags, rsbal_on, rsbal_min) || (W == 2 && d1);
                    const bool d2 = (W == 4) && ring_use_dual_rail(qp.len(ring_peer_rank(self_rank, 2)) * sizeof(uint16_t), sflags, rsbal_on, rsbal_min);
                    ok = ds41_ring_wait_peer_flags_warp_device<true, W, L2pfAfterR1>(
                        ctrl, slot, seq, d0, d1, d2, max_spin_iters, 16u, /*require_local_aux=*/true,
                        multi_warp_pf ? nullptr : pf_ptr0, multi_warp_pf ? 0u : pf_bytes0,
                        multi_warp_pf ? nullptr : pf_ptr1, multi_warp_pf ? 0u : pf_bytes1, &s_r1_done);
                } else {
                    if constexpr (L2pfAfterR1) { // this path does not report the rounds
                        if (threadIdx.x == 0) ds41_ring_cta_flag_store(&s_r1_done, 1u);
                    }
                    int done_ok = 0;
                    if (threadIdx.x == 0) done_ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
                    ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
                }
                if (trace && ok) {
                    ds->wait_end_ns = ring_timer_ns();
                    ds->wait_seq = seq;
                }
                if (!ok && threadIdx.x == 0 && ds) ds->fault_cached = 1u;
            }
            if (multi_warp_pf && threadIdx.x == 0) {
                ds41_ring_cta_flag_store(&s_wait_done, 1u);
            }
        } else {
            if constexpr (L2pfAfterR1) {
                if (ds41_ring_wait_l2_prefetch_hold(&s_r1_done, &s_wait_done) &&
                    !ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done)) {
                    ds41_ring_wait_l2_prefetch_rows_warps(pf2, &s_wait_done);
                }
            } else {
                if (!ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done))
                    ds41_ring_wait_l2_prefetch_rows_warps(pf2, &s_wait_done);
            }
        }
        if (multi_warp_pf) {
            __syncthreads();
        }
        return;
    }
    if (threadIdx.x != 0) return;
    if (ds && ds->fault_cached != 0u) return;
    ds41_ring_ensure_ds_cfg(ctrl, ds);
    const uint64_t seq = (ds ? ds->gpu_seq_counter : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
    const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
    const uint32_t sidx = ring_slot_index(seq, init_seq);
    GpuDirectRingSlot* slot = &ctrl->slots[sidx];
    bool ok = false;
    if (ds ? ds41_ring_slot_uses_direct_peer_flags_hbm<W>(ds, sidx, elem_count)
           : ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot)) {
        const RingRankPartition<W> qp(static_cast<size_t>(elem_count));
        const int self_rank = static_cast<int>(ds ? ds->self_rank : ctrl->self_rank);
        const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
        const uint32_t rsbal_mode = ds ? ds->rsbal_enabled : ctrl->rsbal_enabled;
        const bool rsbal_on = (rsbal_mode != 0u);
        const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
        const size_t p0_bytes = qp.len(ring_peer_rank(self_rank, 0, W)) * sizeof(uint16_t);
        bool d1 = false;
        if constexpr (W == 2) d1 = ring_use_quad_rail(p0_bytes, sflags, rsbal_mode, rsbal_min);
        else d1 = ring_use_dual_rail(qp.len(ring_peer_rank(self_rank, 1, W)) * sizeof(uint16_t), sflags, rsbal_on, rsbal_min);
        const bool d0 = ring_use_dual_rail(p0_bytes, sflags, rsbal_on, rsbal_min) || (W == 2 && d1);
        const bool d2 = (W == 4) && ring_use_dual_rail(qp.len(ring_peer_rank(self_rank, 2)) * sizeof(uint16_t), sflags, rsbal_on, rsbal_min);
        ok = ds41_ring_wait_peer_flags_device<W>(
            ctrl, slot, seq, d0, d1, d2, max_spin_iters, 16u, /*require_local_aux=*/true);
    } else {
        ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters);
    }
    if (ds) ds->fault_cached = ok ? 0u : 1u;
}

// Rank 2's operand, element `i` behind `base`. At W == 2 there is no rank 2 and `base` is null: no
// address is formed, nothing is loaded and the value is unused.
template <int W, typename T>
__device__ __forceinline__ T ds41_ring_ldcv_rank2(const T* base, uint64_t i) {
    if constexpr (W >= 3) return __ldcv(base + i);
    else return T{};
}

// The same for four FP32 values that start at element `i`.
template <int W>
__device__ __forceinline__ float4 ds41_ring_ldcv_rank2_f32x4(const float* base, uint64_t i) {
    if constexpr (W >= 3) return __ldcv(reinterpret_cast<const float4*>(base + i));
    else return float4{};
}

// Rank 3's operand, element `i` behind `base`. At W < 4 there is no such rank and `base` is null: no
// address is formed, nothing is loaded and the value is unused.
template <int W, typename T>
__device__ __forceinline__ T ds41_ring_ldcv_rank3(const T* base, uint64_t i) {
    if constexpr (W == 4) return __ldcv(base + i);
    else return T{};
}

// The same for four FP32 values that start at element `i`.
template <int W>
__device__ __forceinline__ float4 ds41_ring_ldcv_rank3_f32x4(const float* base, uint64_t i) {
    if constexpr (W == 4) return __ldcv(reinterpret_cast<const float4*>(base + i));
    else return float4{};
}

// The one FP32 summation order: (r0 + r1) + (r2 + r3) for W == 4, (r0 + r1) + r2 for W == 3,
// or (r0 + r1) for W == 2. A missing operand is left out instead of being added as +0.0f, which
// would turn -0 into +0.
template <int W>
__device__ __forceinline__ float ds41_ring_canonical_sum(float r0, float r1, float r2, float r3) {
    if constexpr (W == 4) return __fadd_rn(__fadd_rn(r0, r1), __fadd_rn(r2, r3));
    else if constexpr (W == 3) return __fadd_rn(__fadd_rn(r0, r1), r2);
    else return __fadd_rn(r0, r1);
}

// Overlapped Prefill RS Reduce + RNE BF16 Pack kernel (launched right after 1-thread wait!):
//   Reads own quarter straight from HBM (`d_in + self_rank * q_elems + chunk_off`) and
//   3 peer quarters via `__ldcv` from coherent `HOST_NUMA` `rx_buf[0..2]`,
//   computes exact canonical `((r0+r1)+(r2+r3))` via `__fadd_rn`, and writes `__float2bfloat16_rn`!
//   Zero `HOST_NUMA` `ctrl` reads when `ds != nullptr`!
template <int W = 4>
static __global__ void ds41_ring_reduce_rs_f32_to_bf16_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const float* __restrict__ d_in,
    __nv_bfloat16* __restrict__ d_out_bf16,
    uint64_t q_elems,
    uint64_t chunk_off,
    uint64_t chunk_cnt,
    uint64_t seq_lag = 0ull,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    const float* r[4];
    if constexpr (W <= 3) r[3] = nullptr;
    if constexpr (W == 2) r[2] = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        r[self_rank] = d_in + static_cast<uint64_t>(self_rank) * q_elems + chunk_off;
        r[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const float*>(ds->rx_buf[sidx][0]);
        if constexpr (W >= 3) r[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const float*>(ds->rx_buf[sidx][1]);
        if constexpr (W == 4) r[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const float*>(ds->rx_buf[sidx][2]);
    } else {
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok) return;

        const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
        self_rank = static_cast<int>(ctrl->self_rank);

        r[self_rank] = d_in + static_cast<uint64_t>(self_rank) * q_elems + chunk_off;
        r[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const float*>(slot->dev_rx_buf[0]);
        if constexpr (W >= 3) r[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const float*>(slot->dev_rx_buf[1]);
        if constexpr (W == 4) r[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const float*>(slot->dev_rx_buf[2]);
    }

    __nv_bfloat16* __restrict__ dst = d_out_bf16 + chunk_off;
    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(r[0]) | reinterpret_cast<uintptr_t>(r[1]) |
           reinterpret_cast<uintptr_t>(r[2]) | reinterpret_cast<uintptr_t>(r[3]) |
           reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) &&
        ((chunk_cnt & 3ull) == 0ull);
    if (aligned16) {
        const uint64_t vec_n = chunk_cnt >> 2;
        const float4* __restrict__ r0v = reinterpret_cast<const float4*>(r[0]);
        const float4* __restrict__ r1v = reinterpret_cast<const float4*>(r[1]);
        const float4* __restrict__ r2v = reinterpret_cast<const float4*>(r[2]);
        const float4* __restrict__ r3v = reinterpret_cast<const float4*>(r[3]);
        uint2* __restrict__ d2 = reinterpret_cast<uint2*>(dst);
        for (uint64_t i = tid; i < vec_n; i += stride) {
            const float4 v0 = __ldcv(r0v + i);
            const float4 v1 = __ldcv(r1v + i);
            const float4 v2 = ds41_ring_ldcv_rank2<W>(r2v, i);
            const float4 v3 = ds41_ring_ldcv_rank3<W>(r3v, i);
            const float s0 = ds41_ring_canonical_sum<W>(v0.x, v1.x, v2.x, v3.x);
            const float s1 = ds41_ring_canonical_sum<W>(v0.y, v1.y, v2.y, v3.y);
            const float s2 = ds41_ring_canonical_sum<W>(v0.z, v1.z, v2.z, v3.z);
            const float s3 = ds41_ring_canonical_sum<W>(v0.w, v1.w, v2.w, v3.w);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
            uint2 pack{};
            pack.x = *reinterpret_cast<const unsigned int*>(&b01);
            pack.y = *reinterpret_cast<const unsigned int*>(&b23);
            d2[i] = pack;
        }
    } else {
        for (uint64_t i = tid; i < chunk_cnt; i += stride) {
            const float v0 = __ldcv(r[0] + i);
            const float v1 = __ldcv(r[1] + i);
            const float v2 = ds41_ring_ldcv_rank2<W>(r[2], i);
            const float v3 = ds41_ring_ldcv_rank3<W>(r[3], i);
            const float sum = ds41_ring_canonical_sum<W>(v0, v1, v2, v3);
            dst[i] = __float2bfloat16_rn(sum);
        }
    }
}

// Where the direct reduce stores row `row` of a strided output. The first type is the default and keeps the machine code of
// its kernels: it is empty and comes last.
struct RingRowsInOrder {
    __device__ __forceinline__ static int cols(int band_cols) { return band_cols; }
    template <class T>
    __device__ __forceinline__ T* at(T* out, uint64_t row, uint64_t stride) const { return out + row * stride; }
};
// DS41_PREFILL_W2_GROUP. Its bands have one width: a division by a constant pays for the table.
struct RingRowsFromTable {
    static constexpr int kBandCols = 512;
    const int32_t* to;
    __device__ __forceinline__ static int cols(int) { return kBandCols; }
    template <class T>
    __device__ __forceinline__ T* at(T* out, uint64_t row, uint64_t stride) const {
        return out + static_cast<uint64_t>(__ldg(to + row)) * stride;
    }
};
// The same on four ranks. There the rows of a rank belong to four parts, each with an output of its own.
struct RingRowsToParts {
    static constexpr int kBandCols = 512;
    const int32_t* to;
    __nv_bfloat16* out[4];
    int            first[4]; // row of the rank that a part begins with
    __device__ __forceinline__ static int cols(int) { return kBandCols; }
    template <class T>
    __device__ __forceinline__ T* at(T*, uint64_t i, uint64_t stride) const {
        const int row = __ldg(to + i);
        const bool b = row >= first[1], c = row >= first[2], d = row >= first[3];
        __nv_bfloat16* const base = d ? out[3] : c ? out[2] : b ? out[1] : out[0];
        const int            from = d ? first[3] : c ? first[2] : b ? first[1] : 0;
        return reinterpret_cast<T*>(base) + static_cast<uint64_t>(row - from) * stride;
    }
};

// Direct-MR Prefill RS Reduce + Stitch-Free RNE BF16 Pack kernel!
//   - Reads own quarter directly from compact `d_local_q_f32[0..q_elems)` (1/4 size!)
//     and 3 remote quarters from `ds->rx_buf[sidx][0..2]` via `__ldcv`.
//   - Exact 0-ULP canonical FP32 `((r0 + r1) + (r2 + r3))` -> `__floats2bfloat162_rn`.
//   - Supports BOTH contiguous output (`dst_row_stride == 0`) AND direct stitch-free
//     strided output (`dst_row_stride > 0`, with optional Split-AB `d_out_bf16_b` at
//     `row >= split_ma_sp`), completely eliminating `rt_sp_stitch_nbands_bf16_kernel`!
template <int W = 4, class Rows = RingRowsInOrder>
__device__ __forceinline__ void ds41_ring_reduce_rs_f32_to_bf16_direct_body(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    __nv_bfloat16* __restrict__ d_out_bf16,
    __nv_bfloat16* __restrict__ d_out_bf16_b,
    uint64_t q_elems,
    int dst_row_stride,
    int band_cols,
    int band_col_base,
    int split_ma_sp,
    Rows to_row
) {
    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    const bool strided = (dst_row_stride > 0 && band_cols > 0);
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(r0) | reinterpret_cast<uintptr_t>(r1) |
           reinterpret_cast<uintptr_t>(r2) | reinterpret_cast<uintptr_t>(r3)) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(d_out_bf16) & 7u) == 0u) &&
        ((d_out_bf16_b == nullptr) || ((reinterpret_cast<uintptr_t>(d_out_bf16_b) & 7u) == 0u)) &&
        ((q_elems & 3ull) == 0ull) &&
        (!strided || (((band_cols & 3) == 0) && ((band_col_base & 3) == 0) && ((dst_row_stride & 3) == 0)));

    if (aligned16) {
        const uint64_t vec_n = q_elems >> 2;
        const float4* __restrict__ r0v = reinterpret_cast<const float4*>(r0);
        const float4* __restrict__ r1v = reinterpret_cast<const float4*>(r1);
        const float4* __restrict__ r2v = reinterpret_cast<const float4*>(r2);
        const float4* __restrict__ r3v = reinterpret_cast<const float4*>(r3);
        if (!strided) {
            uint2* __restrict__ d2 = reinterpret_cast<uint2*>(d_out_bf16);
            for (uint64_t i = tid; i < vec_n; i += stride) {
                const float4 v0 = __ldcv(r0v + i);
                const float4 v1 = __ldcv(r1v + i);
                const float4 v2 = ds41_ring_ldcv_rank2<W>(r2v, i);
                const float4 v3 = ds41_ring_ldcv_rank3<W>(r3v, i);
                const float s0 = ds41_ring_canonical_sum<W>(v0.x, v1.x, v2.x, v3.x);
                const float s1 = ds41_ring_canonical_sum<W>(v0.y, v1.y, v2.y, v3.y);
                const float s2 = ds41_ring_canonical_sum<W>(v0.z, v1.z, v2.z, v3.z);
                const float s3 = ds41_ring_canonical_sum<W>(v0.w, v1.w, v2.w, v3.w);
                const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
                const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
                uint2 pack{};
                pack.x = *reinterpret_cast<const unsigned int*>(&b01);
                pack.y = *reinterpret_cast<const unsigned int*>(&b23);
                d2[i] = pack;
            }
        } else {
            const uint64_t band_v4 = static_cast<uint64_t>(Rows::cols(band_cols) >> 2);
            const uint64_t row_v4  = static_cast<uint64_t>(dst_row_stride >> 2);
            const uint64_t base_v4 = static_cast<uint64_t>(band_col_base >> 2);
            uint2* __restrict__ d2_a = reinterpret_cast<uint2*>(d_out_bf16);
            uint2* __restrict__ d2_b = reinterpret_cast<uint2*>(d_out_bf16_b);
            for (uint64_t i = tid; i < vec_n; i += stride) {
                const float4 v0 = __ldcv(r0v + i);
                const float4 v1 = __ldcv(r1v + i);
                const float4 v2 = ds41_ring_ldcv_rank2<W>(r2v, i);
                const float4 v3 = ds41_ring_ldcv_rank3<W>(r3v, i);
                const float s0 = ds41_ring_canonical_sum<W>(v0.x, v1.x, v2.x, v3.x);
                const float s1 = ds41_ring_canonical_sum<W>(v0.y, v1.y, v2.y, v3.y);
                const float s2 = ds41_ring_canonical_sum<W>(v0.z, v1.z, v2.z, v3.z);
                const float s3 = ds41_ring_canonical_sum<W>(v0.w, v1.w, v2.w, v3.w);
                const __nv_bfloat162 b01 = __floats2bfloat162_rn(s0, s1);
                const __nv_bfloat162 b23 = __floats2bfloat162_rn(s2, s3);
                uint2 pack{};
                pack.x = *reinterpret_cast<const unsigned int*>(&b01);
                pack.y = *reinterpret_cast<const unsigned int*>(&b23);
                const uint64_t row = i / band_v4;
                const uint64_t col = i - row * band_v4;
                if (d2_b != nullptr && static_cast<int>(row) >= split_ma_sp) {
                    const uint64_t rb = row - static_cast<uint64_t>(split_ma_sp);
                    d2_b[rb * row_v4 + base_v4 + col] = pack;
                } else {
                    to_row.at(d2_a, row, row_v4)[base_v4 + col] = pack;
                }
            }
        }
    } else {
        for (uint64_t i = tid; i < q_elems; i += stride) {
            const float v0 = __ldcv(r0 + i);
            const float v1 = __ldcv(r1 + i);
            const float v2 = ds41_ring_ldcv_rank2<W>(r2, i);
            const float v3 = ds41_ring_ldcv_rank3<W>(r3, i);
            const float sum = ds41_ring_canonical_sum<W>(v0, v1, v2, v3);
            const __nv_bfloat16 bv = __float2bfloat16_rn(sum);
            if (!strided) {
                d_out_bf16[i] = bv;
            } else {
                const uint64_t row = i / static_cast<uint64_t>(band_cols);
                const uint64_t col = i - row * static_cast<uint64_t>(band_cols);
                if (d_out_bf16_b != nullptr && static_cast<int>(row) >= split_ma_sp) {
                    const uint64_t rb = row - static_cast<uint64_t>(split_ma_sp);
                    d_out_bf16_b[rb * static_cast<uint64_t>(dst_row_stride) + static_cast<uint64_t>(band_col_base) + col] = bv;
                } else {
                    to_row.at(d_out_bf16, row, static_cast<uint64_t>(dst_row_stride))[static_cast<uint64_t>(band_col_base) + col] = bv;
                }
            }
        }
    }
}

template <int W = 4, class Rows = RingRowsInOrder>
static __global__ void ds41_ring_reduce_rs_f32_to_bf16_direct_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const float* __restrict__ d_local_q_f32,
    __nv_bfloat16* __restrict__ d_out_bf16,
    __nv_bfloat16* __restrict__ d_out_bf16_b,
    uint64_t q_elems,
    int dst_row_stride,
    int band_cols,
    int band_col_base,
    int split_ma_sp,
    uint64_t seq_lag = 0ull,
    const GpuRingDevState* __restrict__ ds = nullptr,
    Rows to_row = Rows{}
) {
    int self_rank = 0;
    const float* r[4];
    if constexpr (W <= 3) r[3] = nullptr;
    if constexpr (W == 2) r[2] = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        r[self_rank] = d_local_q_f32;
        r[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const float*>(ds->rx_buf[sidx][0]);
        if constexpr (W >= 3) r[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const float*>(ds->rx_buf[sidx][1]);
        if constexpr (W == 4) r[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const float*>(ds->rx_buf[sidx][2]);
    } else {
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok) return;

        const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
        self_rank = static_cast<int>(ctrl->self_rank);
        r[self_rank] = d_local_q_f32;
        r[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const float*>(slot->dev_rx_buf[0]);
        if constexpr (W >= 3) r[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const float*>(slot->dev_rx_buf[1]);
        if constexpr (W == 4) r[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const float*>(slot->dev_rx_buf[2]);
    }

    ds41_ring_reduce_rs_f32_to_bf16_direct_body<W>(
        r[0], r[1], r[2], r[3],
        d_out_bf16, d_out_bf16_b, q_elems, dst_row_stride, band_cols, band_col_base, split_ma_sp, to_row);
}

// FlashOverlap Decoupled W2 TX per-band reduce kernel: isolated from the legacy
// coupled kernel above (zero OFF-path branch/parameter impact) while sharing the
// exact same 0-ULP canonical reduction body!
template <int W = 4, class Rows = RingRowsInOrder>
static __global__ void ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel(
    const float* __restrict__ d_local_q_f32,
    __nv_bfloat16* __restrict__ d_out_bf16,
    __nv_bfloat16* __restrict__ d_out_bf16_b,
    uint64_t q_elems,
    int dst_row_stride,
    int band_cols,
    int band_col_base,
    int split_ma_sp,
    const GpuRingDevState* __restrict__ ds,
    uint32_t band_slot,
    Rows to_row = Rows{}
) {
    if (!ds || band_slot >= kGpuDirectRingDecoupledBandSlots) return;
    if (ds->w2_decoupled_rx_ok[band_slot] == 0u) return;
    const uint64_t seq = ds->w2_decoupled_seq[band_slot];
    const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
    const int self_rank = static_cast<int>(ds->self_rank);
    const float* r[4];
    if constexpr (W <= 3) r[3] = nullptr;
    if constexpr (W == 2) r[2] = nullptr;
    r[self_rank] = d_local_q_f32;
    r[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const float*>(ds->rx_buf[sidx][0]);
    if constexpr (W >= 3) r[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const float*>(ds->rx_buf[sidx][1]);
    if constexpr (W == 4) r[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const float*>(ds->rx_buf[sidx][2]);
    ds41_ring_reduce_rs_f32_to_bf16_direct_body<W>(
        r[0], r[1], r[2], r[3],
        d_out_bf16, d_out_bf16_b, q_elems, dst_row_stride, band_cols, band_col_base, split_ma_sp, to_row);
}

// Vectorized 128-bit `float4` `__ldcv` 4-way canonical FP32 AllReduce body (rank-ordered inputs):
//   Strictly 0-ULP canonical `((r0 + r1) + (r2 + r3))` via `__fadd_rn` + scalar tail.
template <int W = 4>
__device__ __forceinline__ void ds41_ring_reduce4_f32_ordered_body(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count
) {
    if (elem_count == 0ull || (!out_f32 && !out_bf16)) return;

    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    const bool src_aligned16 =
        (((reinterpret_cast<uintptr_t>(r0) | reinterpret_cast<uintptr_t>(r1) |
           reinterpret_cast<uintptr_t>(r2) | reinterpret_cast<uintptr_t>(r3)) & 15u) == 0u);
    const bool f32_aligned16 = (!out_f32) || ((reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0u);
    const bool bf16_aligned8 = (!out_bf16) || ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0u);

    if (src_aligned16 && f32_aligned16 && bf16_aligned8) {
        const uint64_t vec_n = elem_count >> 2;
        const float4* __restrict__ r0v = reinterpret_cast<const float4*>(r0);
        const float4* __restrict__ r1v = reinterpret_cast<const float4*>(r1);
        const float4* __restrict__ r2v = reinterpret_cast<const float4*>(r2);
        const float4* __restrict__ r3v = reinterpret_cast<const float4*>(r3);
        float4* __restrict__ df4 = reinterpret_cast<float4*>(out_f32);
        uint2* __restrict__ db2  = reinterpret_cast<uint2*>(out_bf16);
        for (uint64_t i = tid; i < vec_n; i += stride) {
            const float4 v0 = __ldcv(r0v + i);
            const float4 v1 = __ldcv(r1v + i);
            const float4 v2 = ds41_ring_ldcv_rank2<W>(r2v, i);
            const float4 v3 = ds41_ring_ldcv_rank3<W>(r3v, i);
            float4 s;
            s.x = ds41_ring_canonical_sum<W>(v0.x, v1.x, v2.x, v3.x);
            s.y = ds41_ring_canonical_sum<W>(v0.y, v1.y, v2.y, v3.y);
            s.z = ds41_ring_canonical_sum<W>(v0.z, v1.z, v2.z, v3.z);
            s.w = ds41_ring_canonical_sum<W>(v0.w, v1.w, v2.w, v3.w);
            if (df4) df4[i] = s;
            if (db2) {
                const __nv_bfloat162 b01 = __floats2bfloat162_rn(s.x, s.y);
                const __nv_bfloat162 b23 = __floats2bfloat162_rn(s.z, s.w);
                uint2 pack{};
                pack.x = *reinterpret_cast<const unsigned int*>(&b01);
                pack.y = *reinterpret_cast<const unsigned int*>(&b23);
                db2[i] = pack;
            }
        }
        for (uint64_t i = (vec_n << 2) + tid; i < elem_count; i += stride) {
            const float v0 = __ldcv(r0 + i);
            const float v1 = __ldcv(r1 + i);
            const float v2 = ds41_ring_ldcv_rank2<W>(r2, i);
            const float v3 = ds41_ring_ldcv_rank3<W>(r3, i);
            const float sum = ds41_ring_canonical_sum<W>(v0, v1, v2, v3);
            if (out_f32)  out_f32[i]  = sum;
            if (out_bf16) out_bf16[i] = __float2bfloat16_rn(sum);
        }
    } else {
        for (uint64_t i = tid; i < elem_count; i += stride) {
            const float v0 = __ldcv(r0 + i);
            const float v1 = __ldcv(r1 + i);
            const float v2 = ds41_ring_ldcv_rank2<W>(r2, i);
            const float v3 = ds41_ring_ldcv_rank3<W>(r3, i);
            const float sum = ds41_ring_canonical_sum<W>(v0, v1, v2, v3);
            if (out_f32)  out_f32[i]  = sum;
            if (out_bf16) out_bf16[i] = __float2bfloat16_rn(sum);
        }
    }
}

template <int W = 4>
__device__ __forceinline__ void ds41_ring_reduce4_f32_ptrs_body(
    const uint8_t* tx_buf,
    const uint8_t* rx0_buf,
    const uint8_t* rx1_buf,
    const uint8_t* rx2_buf,
    int self_rank,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count
) {
    const float* r[4];
    r[self_rank] = reinterpret_cast<const float*>(tx_buf);
    r[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const float*>(rx0_buf);
    if constexpr (W >= 3) r[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const float*>(rx1_buf);
    if constexpr (W == 4) r[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const float*>(rx2_buf);
    ds41_ring_reduce4_f32_ordered_body<W>(
        r[0], r[1], W >= 3 ? r[2] : nullptr, W == 4 ? r[3] : nullptr, out_f32, out_bf16, elem_count);
}

template <int W = 4>
__device__ __forceinline__ void ds41_ring_reduce4_f32_body(
    const GpuDirectRingSlot* __restrict__ slot,
    int self_rank,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count
) {
    ds41_ring_reduce4_f32_ptrs_body<W>(
        slot->dev_tx_buf, slot->dev_rx_buf[0], slot->dev_rx_buf[1], slot->dev_rx_buf[2],
        self_rank, out_f32, out_bf16, elem_count);
}

// Striped AllReduce (3840 + 1280 columns): rank-ordered FP32 copies of the one-hop tail, each
// indexed by `ring_wormhole_2wave_tx_index(...) - M * w0_cols`. Valid after the two-wave wait.
__device__ __forceinline__ bool ds41_ring_stripe_tail_ptrs(
    const GpuDirectRingControl* __restrict__ ctrl,
    const GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    int M,
    const float*& t0,
    const float*& t1,
    const float*& t2,
    const float*& t3
) {
    int self_rank = 0;
    size_t rx_cap = 0u;
    const uint8_t *tx = nullptr, *rx0 = nullptr, *rx1 = nullptr, *rx2 = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u) return false;
        const uint32_t sidx = ring_slot_index(ds->gpu_seq_counter - seq_lag, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        rx_cap = static_cast<size_t>(ds->rx_capacity_bytes);
        tx  = ds->tx_buf[sidx];
        rx0 = ds->rx_buf[sidx][0];
        rx1 = ds->rx_buf[sidx][1];
        rx2 = ds->rx_buf[sidx][2];
    } else {
        if (!ctrl || *reinterpret_cast<const volatile uint32_t*>(&ctrl->fault) != 0u) return false;
        const uint64_t seq = (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
        self_rank = static_cast<int>(ctrl->self_rank);
        rx_cap = slot->rx_capacity_bytes;
        tx  = slot->dev_tx_buf;
        rx0 = slot->dev_rx_buf[0];
        rx1 = slot->dev_rx_buf[1];
        rx2 = slot->dev_rx_buf[2];
    }
    const size_t m      = static_cast<size_t>(M);
    const size_t rx_off = ring_wormhole_2wave_w1_f32_rx_offset(rx_cap, m, kRingWormhole2WaveStripeW0Cols);
    const float* own = reinterpret_cast<const float*>(tx) + m * kRingWormhole2WaveStripeW0Cols;
    const float* p0  = reinterpret_cast<const float*>(rx0 + rx_off);
    const float* p1  = reinterpret_cast<const float*>(rx1 + rx_off);
    const float* p2  = reinterpret_cast<const float*>(rx2 + rx_off);
    // peer_rank = self_rank ^ (peer_idx + 1)
    if (self_rank == 0)      { t0 = own; t1 = p0;  t2 = p1;  t3 = p2; }
    else if (self_rank == 1) { t0 = p0;  t1 = own; t2 = p2;  t3 = p1; }
    else if (self_rank == 2) { t0 = p1;  t1 = p2;  t2 = own; t3 = p0; }
    else                     { t0 = p2;  t1 = p1;  t2 = p0;  t3 = own; }
    return true;
}

// Canonical ((r0 + r1) + (r2 + r3)) of 8 consecutive FP32, one RNE to BF16. The same
// arithmetic as Grace's reduce_rsag for wave 0.
__device__ __forceinline__ uint4 ds41_ring_sum4_f32x8_to_bf16(
    const float* r0, const float* r1, const float* r2, const float* r3
) {
    uint32_t w[4];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float4 a = __ldcv(reinterpret_cast<const float4*>(r0) + h);
        const float4 b = __ldcv(reinterpret_cast<const float4*>(r1) + h);
        const float4 c = __ldcv(reinterpret_cast<const float4*>(r2) + h);
        const float4 d = __ldcv(reinterpret_cast<const float4*>(r3) + h);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(
            __fadd_rn(__fadd_rn(a.x, b.x), __fadd_rn(c.x, d.x)),
            __fadd_rn(__fadd_rn(a.y, b.y), __fadd_rn(c.y, d.y)));
        const __nv_bfloat162 hi = __floats2bfloat162_rn(
            __fadd_rn(__fadd_rn(a.z, b.z), __fadd_rn(c.z, d.z)),
            __fadd_rn(__fadd_rn(a.w, b.w), __fadd_rn(c.w, d.w)));
        w[2 * h]     = *reinterpret_cast<const uint32_t*>(&lo);
        w[2 * h + 1] = *reinterpret_cast<const uint32_t*>(&hi);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// Post-wait vectorized 128-bit `float4` 4-way FP32 AllReduce kernel (ZERO polling!).
// Launch right after `ds41_ring_wait_peer_flags_1thread_kernel<<<1, 1>>>` on the same stream.
// When `ds != nullptr`, reads ONLY GPU-L2-cached `ds` (ZERO `HOST_NUMA` `ctrl` reads!).
template <int W = 4>
static __global__ void ds41_ring_reduce4_f32_vec_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint64_t seq_lag = 0ull,
    const GpuRingDevState* __restrict__ ds = nullptr,
    const float* __restrict__ self_f32 = nullptr
) {
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        const uint8_t* tx_p = self_f32 ? reinterpret_cast<const uint8_t*>(self_f32) : ds->tx_buf[sidx];
        ds41_ring_reduce4_f32_ptrs_body<W>(
            tx_p, ds->rx_buf[sidx][0], ds->rx_buf[sidx][1], ds->rx_buf[sidx][2],
            static_cast<int>(ds->self_rank), out_f32, out_bf16, elem_count);
        return;
    }
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
    }
    __syncthreads();
    if (!s_ok) return;

    const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
    const GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    const uint8_t* tx_p = self_f32 ? reinterpret_cast<const uint8_t*>(self_f32) : slot->dev_tx_buf;
    ds41_ring_reduce4_f32_ptrs_body<W>(
        tx_p, slot->dev_rx_buf[0], slot->dev_rx_buf[1], slot->dev_rx_buf[2],
        static_cast<int>(ctrl->self_rank), out_f32, out_bf16, elem_count);
}

// Ultra-low-latency 1-CTA fused wait + vectorized float4 4-way FP32 AllReduce kernel
// for small decode (`M <= 6`, `elem_count <= 30720`): launch as `<<<1, 512>>>`!
// ONLY warp 0 polls `peer_rx_flag` (parallel across 8 lanes = 1 RTT, ZERO C2C contention!),
// while warps 1..15 optionally stream `prefetch.global.L2` across `(pf_ptr0, pf_ptr1)` (0-ULP!),
// broadcasts canonical rank-ordered pointers `s_r[0..3]` + `s_ok` via `__shared__`, then
// all 512 threads execute coalesced 128-bit `float4` `__ldcv` canonical `((r0+r1)+(r2+r3))`!
template <int W = 4>
static __global__ void ds41_ring_wait_and_reduce4_f32_1cta_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint32_t max_spin_iters = 40000000u,
    uint64_t seq_lag = 0ull,
    GpuRingDevState* __restrict__ ds = nullptr,
    const float* __restrict__ self_f32 = nullptr,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u
) {
    __shared__ int s_ok;
    __shared__ const float* s_r[4];
    __shared__ uint32_t s_wait_done;
    const bool has_pf = (pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u);
    const bool multi_warp_pf = has_pf && (blockDim.x >= 64);
    if (multi_warp_pf) {
        if (threadIdx.x == 0) s_wait_done = 0u;
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        bool ok = false;
        if (!ds || ds->fault_cached == 0u) {
            if (threadIdx.x == 0) ds41_ring_ensure_ds_cfg(ctrl, ds);
            __syncwarp(0xFFFFFFFFu);
            const uint64_t seq = (ds ? ds->gpu_seq_counter
                                     : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
            const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
            const uint32_t sidx = ring_slot_index(seq, init_seq);
            GpuDirectRingSlot* slot = &ctrl->slots[sidx];
            const bool direct_ok = ds ? ds41_ring_slot_uses_direct_peer_flags_hbm<W>(ds, sidx, elem_count)
                                      : ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot);
            if (direct_ok) {
                const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
                const uint32_t rsbal_mode = ds ? ds->rsbal_enabled : ctrl->rsbal_enabled;
                const bool rsbal_on = (rsbal_mode != 0u);
                const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
                const size_t wire_b = static_cast<size_t>(elem_count) * sizeof(float);
                const bool dual = ring_use_dual_rail(wire_b, sflags, rsbal_on, rsbal_min);
                const bool quad = (W == 2) && ring_use_quad_rail(wire_b, sflags, rsbal_mode, rsbal_min);
                ok = ds41_ring_wait_peer_flags_warp_device<false, W>(
                    ctrl, slot, seq, dual || quad, W == 2 ? quad : dual, dual, max_spin_iters, 16u, /*require_local_aux=*/false,
                    multi_warp_pf ? nullptr : pf_ptr0, multi_warp_pf ? 0u : pf_bytes0,
                    multi_warp_pf ? nullptr : pf_ptr1, multi_warp_pf ? 0u : pf_bytes1);
            } else {
                int done_ok = 0;
                if (threadIdx.x == 0) done_ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
                ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
            }
            if (threadIdx.x == 0 && ok) {
                const int self_rank = static_cast<int>(ds ? ds->self_rank : ctrl->self_rank);
                const uint8_t* tx_p  = self_f32 ? reinterpret_cast<const uint8_t*>(self_f32)
                                                : (ds ? ds->tx_buf[sidx] : slot->dev_tx_buf);
                const uint8_t* rx0_p = ds ? ds->rx_buf[sidx][0] : slot->dev_rx_buf[0];
                const uint8_t* rx1_p = ds ? ds->rx_buf[sidx][1] : slot->dev_rx_buf[1];
                const uint8_t* rx2_p = ds ? ds->rx_buf[sidx][2] : slot->dev_rx_buf[2];
                s_r[self_rank]                    = reinterpret_cast<const float*>(tx_p);
                s_r[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const float*>(rx0_p);
                if constexpr (W >= 3) s_r[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const float*>(rx1_p);
                if constexpr (W == 4) s_r[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const float*>(rx2_p);
            }
            if (threadIdx.x == 0 && ds && !ok) ds->fault_cached = 1u; // behind the __syncwarp above: every lane has read it
        }
        if (threadIdx.x == 0) {
            s_ok = ok ? 1 : 0;
            if (multi_warp_pf) ds41_ring_cta_flag_store(&s_wait_done, 1u);
        }
    } else if (multi_warp_pf) {
        ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done);
    }
    __syncthreads();
    if (!s_ok) return;

    ds41_ring_reduce4_f32_ordered_body<W>(
        s_r[0], s_r[1], W >= 3 ? s_r[2] : nullptr, W == 4 ? s_r[3] : nullptr, out_f32, out_bf16, elem_count);
}

// Graph-capturable fused wait + exact canonical 4-way FP32 AllReduce kernel:
//   - Direct-MR path: polls `slot->peer_rx_flag[0..2]` directly (zero CPU RX wait!)
//   - Fallback path:  polls `slot->cpu_done_seq >= seq`
//   - Uses L1-bypassing `__ldcv` 128-bit `float4` loads so 3-slot wraparound never reads stale L1!
//   - Computes exact canonical `((r0 + r1) + (r2 + r3))` via `__fadd_rn`
//   - Optional Kimi-Fast wait-warp L2 prefetch `(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1)` (0-ULP!)
template <int W = 4>
static __global__ void ds41_ring_wait_and_reduce4_f32_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint32_t max_spin_iters = 20000000u,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u
) {
    const uint64_t seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter);
    GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];

    __shared__ int s_ok;
    __shared__ uint32_t s_wait_done;
    const bool multi_warp_pf =
        ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u)) &&
        (blockDim.x >= 64);
    if (multi_warp_pf) {
        if (threadIdx.x == 0) s_wait_done = 0u;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot)) {
            const size_t wire_b = static_cast<size_t>(elem_count) * sizeof(float);
            const size_t rsbal_min = static_cast<size_t>(ctrl->rsbal_min_bytes);
            const bool dual = ring_use_dual_rail(wire_b, slot->flags, ctrl->rsbal_enabled != 0u, rsbal_min);
            const bool quad = (W == 2) && ring_use_quad_rail(wire_b, slot->flags, ctrl->rsbal_enabled, rsbal_min);
            s_ok = ds41_ring_wait_peer_flags_device<W>(
                ctrl, slot, seq, dual || quad, W == 2 ? quad : dual, dual, max_spin_iters, 64u) ? 1 : 0;
        } else {
            s_ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
        }
        if (multi_warp_pf) ds41_ring_cta_flag_store(&s_wait_done, 1u);
    } else if (multi_warp_pf && threadIdx.x >= 32) {
        ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done);
    }
    __syncthreads();
    if (!s_ok) return;

    ds41_ring_reduce4_f32_body<W>(slot, static_cast<int>(ctrl->self_rank), out_f32, out_bf16, elem_count);
}

// Graph-capturable fused wait + exact canonical 4-way BF16 AllReduce kernel:
//   Upcasts all 4 BF16 inputs to FP32, computes canonical ((r0+r1)+(r2+r3)),
//   and emits exact `__float2bfloat16_rn` (and optional FP32).
template <int W = 4>
static __global__ void ds41_ring_wait_and_reduce4_bf16_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_f32,
    uint64_t elem_count,
    uint32_t max_spin_iters = 20000000u,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u
) {
    const uint64_t seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter);
    GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];

    __shared__ int s_ok;
    __shared__ uint32_t s_wait_done;
    const bool multi_warp_pf =
        ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u)) &&
        (blockDim.x >= 64);
    if (multi_warp_pf) {
        if (threadIdx.x == 0) s_wait_done = 0u;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot)) {
            const size_t wire_b = static_cast<size_t>(elem_count) * sizeof(uint16_t);
            const size_t rsbal_min = static_cast<size_t>(ctrl->rsbal_min_bytes);
            const bool dual = ring_use_dual_rail(wire_b, slot->flags, ctrl->rsbal_enabled != 0u, rsbal_min);
            const bool quad = (W == 2) && ring_use_quad_rail(wire_b, slot->flags, ctrl->rsbal_enabled, rsbal_min);
            s_ok = ds41_ring_wait_peer_flags_device<W>(
                ctrl, slot, seq, dual || quad, W == 2 ? quad : dual, dual, max_spin_iters, 32u) ? 1 : 0;
        } else {
            s_ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
        }
        if (multi_warp_pf) ds41_ring_cta_flag_store(&s_wait_done, 1u);
    } else if (multi_warp_pf && threadIdx.x >= 32) {
        ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done);
    }
    __syncthreads();
    if (!s_ok) return;

    const int self_rank = static_cast<int>(ctrl->self_rank);
    const unsigned short* r[4];
    if constexpr (W <= 3) r[3] = nullptr;
    if constexpr (W == 2) r[2] = nullptr;
    r[self_rank] = reinterpret_cast<const unsigned short*>(slot->dev_tx_buf);
    r[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const unsigned short*>(slot->dev_rx_buf[0]);
    if constexpr (W >= 3) r[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const unsigned short*>(slot->dev_rx_buf[1]);
    if constexpr (W == 4) r[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const unsigned short*>(slot->dev_rx_buf[2]);

    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * static_cast<uint64_t>(blockDim.x);
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elem_count;
         i += stride) {
        const unsigned short b0 = __ldcv(r[0] + i);
        const unsigned short b1 = __ldcv(r[1] + i);
        const unsigned short b2 = ds41_ring_ldcv_rank2<W>(r[2], i);
        const unsigned short b3 = ds41_ring_ldcv_rank3<W>(r[3], i);
        const float v0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b0));
        const float v1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b1));
        const float v2 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b2));
        const float v3 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b3));
        const float sum = ds41_ring_canonical_sum<W>(v0, v1, v2, v3);
        if (out_f32)  out_f32[i]  = sum;
        if (out_bf16) out_bf16[i] = __float2bfloat16_rn(sum);
    }
}

__device__ __forceinline__ void ring_expand_bf16x8(uint4 v, float4* dst) {
    dst[0] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000u),
                         __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xFFFF0000u));
    dst[1] = make_float4(__uint_as_float(v.z << 16), __uint_as_float(v.z & 0xFFFF0000u),
                         __uint_as_float(v.w << 16), __uint_as_float(v.w & 0xFFFF0000u));
}

// Vectorized 128-bit `uint4` `__ldcv` 4-quarter BF16-AG unpack body:
//   Processes each quarter `q = 0..3` with coalesced 128-bit `uint4` (8 BF16 -> 2 x `float4`)
//   loads when 16B aligned, plus exact scalar tail!
template <int W = 4>
__device__ __forceinline__ void ds41_ring_unpack_bf16ag_ptrs_body(
    const uint8_t* aux_buf,
    const uint8_t* rx0_buf,
    const uint8_t* rx1_buf,
    const uint8_t* rx2_buf,
    int self_rank,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count
) {
    if (elem_count == 0ull || (!out_f32 && !out_bf16)) return;
    const RingRankPartition<W> qp(static_cast<size_t>(elem_count));
    const unsigned short* q_src[4];
    q_src[self_rank] = reinterpret_cast<const unsigned short*>(aux_buf);
    q_src[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const unsigned short*>(rx0_buf);
    if constexpr (W >= 3) q_src[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const unsigned short*>(rx1_buf);
    if constexpr (W == 4) q_src[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const unsigned short*>(rx2_buf);

    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    for (int q = 0; q < W; ++q) {
        const uint64_t qlen = static_cast<uint64_t>(qp.len(q));
        if (qlen == 0ull) continue;
        const uint64_t qoff = static_cast<uint64_t>(qp.off(q));
        const unsigned short* __restrict__ src_q = q_src[q];
        unsigned short* __restrict__ dst_b16_q = out_bf16
            ? (reinterpret_cast<unsigned short*>(out_bf16) + qoff) : nullptr;
        float* __restrict__ dst_f32_q = out_f32 ? (out_f32 + qoff) : nullptr;

        const bool q_aligned16 =
            ((reinterpret_cast<uintptr_t>(src_q) & 15u) == 0u) &&
            (!dst_b16_q || ((reinterpret_cast<uintptr_t>(dst_b16_q) & 15u) == 0u)) &&
            (!dst_f32_q || ((reinterpret_cast<uintptr_t>(dst_f32_q) & 15u) == 0u));
        if (q_aligned16) {
            const uint64_t vec_n = qlen >> 3;
            const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src_q);
            uint4* __restrict__ db4      = reinterpret_cast<uint4*>(dst_b16_q);
            float4* __restrict__ df4     = reinterpret_cast<float4*>(dst_f32_q);
            for (uint64_t i = tid; i < vec_n; i += stride) {
                const uint4 v = __ldcv(s4 + i);
                if (db4) db4[i] = v;
                if (df4) {
                    ring_expand_bf16x8(v, df4 + 2 * i);
                }
            }
            for (uint64_t i = (vec_n << 3) + tid; i < qlen; i += stride) {
                const unsigned short raw_b16 = __ldcv(src_q + i);
                if (dst_b16_q) dst_b16_q[i] = raw_b16;
                if (dst_f32_q) dst_f32_q[i] = __uint_as_float(static_cast<uint32_t>(raw_b16) << 16);
            }
        } else {
            for (uint64_t i = tid; i < qlen; i += stride) {
                const unsigned short raw_b16 = __ldcv(src_q + i);
                if (dst_b16_q) dst_b16_q[i] = raw_b16;
                if (dst_f32_q) dst_f32_q[i] = __uint_as_float(static_cast<uint32_t>(raw_b16) << 16);
            }
        }
    }
}

template <int W = 4>
__device__ __forceinline__ void ds41_ring_unpack_bf16ag_body(
    const GpuDirectRingSlot* __restrict__ slot,
    int self_rank,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count
) {
    ds41_ring_unpack_bf16ag_ptrs_body<W>(
        slot->dev_aux_buf, slot->dev_rx_buf[0], slot->dev_rx_buf[1], slot->dev_rx_buf[2],
        self_rank, out_f32, out_bf16, elem_count);
}

// Post-wait vectorized 128-bit `uint4` 4-quarter BF16-AG unpack kernel (ZERO polling!).
// Launch right after `ds41_ring_wait_bf16ag_1thread_kernel<<<1, 1>>>` on the same stream.
// Zero `HOST_NUMA` `ctrl` reads when `ds != nullptr`!
template <int W = 4>
static __global__ void ds41_ring_unpack_bf16ag_vec_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint64_t seq_lag = 0ull,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        // Boundary layers use a standalone unpack. At M=6 the launch has
        // 3840 threads for 3840 vectors. Distribute them over all four
        // quarters instead of making the first 960 threads do four trips.
        // The owner of a vector is found by XOR, so this needs four ranks.
        if (W == 4 && out_f32 && !out_bf16 && ring_p41a_shape(elem_count) &&
            (reinterpret_cast<uintptr_t>(out_f32) & 15u) == 0 &&
            uint64_t(gridDim.x) * blockDim.x >= elem_count / 8) {
            const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= elem_count / 8) return;
            const unsigned qvec = static_cast<unsigned>(elem_count / 32);
            const unsigned q = ring_p41a_quarter(i, qvec);
            const unsigned peer = q ^ ds->self_rank;
            const auto* src = peer ? ds->rx_buf[sidx][peer - 1] : ds->aux_buf[sidx];
            if ((reinterpret_cast<uintptr_t>(src) & 15u) == 0) {
                const uint4 v = __ldcv(reinterpret_cast<const uint4*>(src) + (i - q * qvec));
                ring_expand_bf16x8(v, reinterpret_cast<float4*>(out_f32) + 2 * i);
                return;
            }
            // Per-vector fallback must use the same ownership as aligned
            // peers, even if only one quarter is misaligned.
            const auto* u = reinterpret_cast<const unsigned short*>(src) + 8 * (i - q * qvec);
            for (int j = 0; j < 8; ++j)
                out_f32[8 * i + j] = __uint_as_float(static_cast<unsigned>(__ldcv(u + j)) << 16);
            return;
        }
        ds41_ring_unpack_bf16ag_ptrs_body<W>(
            ds->aux_buf[sidx], ds->rx_buf[sidx][0], ds->rx_buf[sidx][1], ds->rx_buf[sidx][2],
            static_cast<int>(ds->self_rank), out_f32, out_bf16, elem_count);
        return;
    }
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
    }
    __syncthreads();
    if (!s_ok) return;

    const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
    const GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    ds41_ring_unpack_bf16ag_body<W>(slot, static_cast<int>(ctrl->self_rank), out_f32, out_bf16, elem_count);
}

// Graph-capturable fused wait + 4-quarter BF16-AG unpack kernel for
// `RS_F32_AG_BF16_2ROUND` (exact 0-ULP 1.125*S medium/wide decode AllReduce),
// with optional Kimi-Fast wait-warp L2 prefetch `(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1)`.
template <int W = 4>
static __global__ void ds41_ring_wait_and_unpack_bf16ag_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint32_t max_spin_iters = 20000000u,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u
) {
    const uint64_t seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter);
    GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    const RingRankPartition<W> qp(static_cast<size_t>(elem_count));
    const int self_rank = static_cast<int>(ctrl->self_rank);

    __shared__ int s_ok;
    __shared__ uint32_t s_wait_done;
    const bool multi_warp_pf =
        ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u)) &&
        (blockDim.x >= 64);
    if (multi_warp_pf) {
        if (threadIdx.x == 0) s_wait_done = 0u;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot)) {
            const uint32_t rsbal_mode = ctrl->rsbal_enabled;
            const bool rsbal_on = (rsbal_mode != 0u);
            const size_t rsbal_min = static_cast<size_t>(ctrl->rsbal_min_bytes);
            const size_t p0_bytes = qp.len(ring_peer_rank(self_rank, 0, W)) * sizeof(uint16_t);
            bool d1 = false;
            if constexpr (W == 2) d1 = ring_use_quad_rail(p0_bytes, slot->flags, rsbal_mode, rsbal_min);
            else d1 = ring_use_dual_rail(qp.len(ring_peer_rank(self_rank, 1, W)) * sizeof(uint16_t), slot->flags, rsbal_on, rsbal_min);
            const bool d0 = ring_use_dual_rail(p0_bytes, slot->flags, rsbal_on, rsbal_min) || (W == 2 && d1);
            const bool d2 = (W == 4) && ring_use_dual_rail(qp.len(ring_peer_rank(self_rank, 2)) * sizeof(uint16_t), slot->flags, rsbal_on, rsbal_min);
            s_ok = ds41_ring_wait_peer_flags_device<W>(
                ctrl, slot, seq, d0, d1, d2, max_spin_iters, 64u, /*require_local_aux=*/true) ? 1 : 0;
        } else {
            s_ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
        }
        if (multi_warp_pf) ds41_ring_cta_flag_store(&s_wait_done, 1u);
    } else if (multi_warp_pf && threadIdx.x >= 32) {
        ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done);
    }
    __syncthreads();
    if (!s_ok) return;

    ds41_ring_unpack_bf16ag_body<W>(slot, self_rank, out_f32, out_bf16, elem_count);
}

// Graph-capturable multi-CTA BF16 TX staging kernel (`ALLGATHER_BF16_1HOP`):
//   Copies `src_bf16[0..elem_count)` into the NEXT rotating ring slot's `dev_tx_buf`
//   using cache-global (`__stcg`) 128-bit `uint4` stores.
//   Zero `HOST_NUMA` `ctrl` reads when `ds != nullptr`!
static __global__ void ds41_ring_stage_tx_bf16_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint64_t elem_count,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    unsigned short* __restrict__ dst = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
        dst = reinterpret_cast<unsigned short*>(ds->tx_buf[sidx]);
    } else {
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok) return;
        dst = reinterpret_cast<unsigned short*>(slot->dev_tx_buf);
    }

    const unsigned short* __restrict__ src = reinterpret_cast<const unsigned short*>(src_bf16);

    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const uint64_t vec_n = elem_count >> 3;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4       = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = tid; i < vec_n; i += stride) {
            __stcg(d4 + i, s4[i]);
        }
        for (uint64_t i = (vec_n << 3) + tid; i < elem_count; i += stride) {
            __stcg(dst + i, src[i]);
        }
    } else {
        for (uint64_t i = tid; i < elem_count; i += stride) {
            __stcg(dst + i, src[i]);
        }
    }
}

// Graph-capturable 1-CTA fused BF16 stage + system-fence + signal kernel
// for small payloads (`elem_count <= 20480`, <= 40 KiB: covers wq_a+wkv M<=45, main_proj M<=16,
// engram.wkv M<=3 in ONE kernel launch!).
// ONLY `threadIdx.x == 0` checks credit/reads `next_seq` & broadcasts `s_dst` & `s_ok`!
static __global__ void ds41_ring_stage_and_signal_bf16_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const __nv_bfloat16* __restrict__ src_bf16,
    GpuDirectRingOp op,
    uint64_t elem_count,
    uint32_t flags,
    GpuRingDevState* __restrict__ ds = nullptr
) {
    __shared__ int s_ok;
    __shared__ unsigned short* s_dst;
    if (threadIdx.x < 32) {
        if (ds) {
            if (ds->fault_cached != 0u) {
                if (threadIdx.x == 0) { s_ok = 0; s_dst = nullptr; }
            } else {
                const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
                const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
                GpuDirectRingSlot* slot = &ctrl->slots[sidx];
                const bool ok = (blockDim.x >= 32)
                    ? ds41_ring_wait_send_credit_warp_device(ctrl, slot, ds, next_seq)
                    : ((threadIdx.x == 0) ? ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) : true);
                if (threadIdx.x == 0) {
                    ds->fault_cached = ok ? 0u : 1u;
                    s_ok = ok ? 1 : 0;
                    s_dst = reinterpret_cast<unsigned short*>(ds->tx_buf[sidx]);
                }
            }
        } else if (threadIdx.x == 0) {
            const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
            GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
            s_ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
            s_dst = reinterpret_cast<unsigned short*>(slot->dev_tx_buf);
        }
    }
    __syncthreads();
    if (!s_ok) return;

    unsigned short* __restrict__ dst = s_dst;
    const unsigned short* __restrict__ src = reinterpret_cast<const unsigned short*>(src_bf16);

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const uint64_t vec_n = elem_count >> 3;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4       = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
            __stcg(d4 + i, s4[i]);
        }
        for (uint64_t i = (vec_n << 3) + threadIdx.x; i < elem_count; i += blockDim.x) {
            __stcg(dst + i, src[i]);
        }
    } else {
        for (uint64_t i = threadIdx.x; i < elem_count; i += blockDim.x) {
            __stcg(dst + i, src[i]);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        (void)ds41_ring_signal_ready_device(ctrl, op, elem_count, static_cast<uint32_t>(sizeof(uint16_t)), flags, ds, /*skip_ctrl_fault_check=*/true);
    }
}

// Vectorized 128-bit `uint4` `__ldcv` 1-hop BF16 AllGather unpack body (rank-ordered inputs).
template <int W = 4>
__device__ __forceinline__ void ds41_ring_unpack_allgather_bf16_ordered_body(
    const unsigned short* r0,
    const unsigned short* r1,
    const unsigned short* r2,
    const unsigned short* r3,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint64_t rank_stride,
    uint64_t rows,
    uint64_t cols_per_rank
) {
    if (elem_count == 0ull || !out_bf16) return;
    const unsigned short* r_src[4]{r0, r1, r2, r3};

    unsigned short* __restrict__ dst = reinterpret_cast<unsigned short*>(out_bf16);
    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    if (rows <= 1ull) {
        const uint64_t r_stride = (rank_stride > 0ull) ? rank_stride : elem_count;
        const bool aligned16 =
            (((reinterpret_cast<uintptr_t>(r_src[0]) | reinterpret_cast<uintptr_t>(r_src[1]) |
               reinterpret_cast<uintptr_t>(r_src[2]) | reinterpret_cast<uintptr_t>(r_src[3]) |
               reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) &&
            ((elem_count & 7ull) == 0ull) && ((r_stride & 7ull) == 0ull);
        if (aligned16) {
            const uint64_t vec_per_rank = elem_count >> 3;
            if (vec_per_rank > 0ull) {
                const uint64_t dst_r_stride = r_stride >> 3;
                const uint64_t total_vec = W * vec_per_rank;
                uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
                for (uint64_t idx = tid; idx < total_vec; idx += stride) {
                    const uint64_t r = idx / vec_per_rank;
                    const uint64_t v = idx - r * vec_per_rank;
                    const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(r_src[r]);
                    d4[r * dst_r_stride + v] = __ldcv(s4 + v);
                }
            }
        } else {
            const uint64_t total_elems = W * elem_count;
            for (uint64_t idx = tid; idx < total_elems; idx += stride) {
                const uint64_t r = idx / elem_count;
                const uint64_t i = idx - r * elem_count;
                dst[r * r_stride + i] = __ldcv(r_src[r] + i);
            }
        }
    } else {
        const uint64_t cpr = (cols_per_rank > 0ull) ? cols_per_rank : (elem_count / rows);
        if (cpr == 0ull) return;
        const bool aligned16 =
            (((reinterpret_cast<uintptr_t>(r_src[0]) | reinterpret_cast<uintptr_t>(r_src[1]) |
               reinterpret_cast<uintptr_t>(r_src[2]) | reinterpret_cast<uintptr_t>(r_src[3]) |
               reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) &&
            ((cpr & 7ull) == 0ull);
        if (aligned16) {
            const uint64_t cpr_v = cpr >> 3;
            const uint64_t row_v = W * cpr_v;
            const uint64_t total_vec = rows * row_v;
            uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
            for (uint64_t idx = tid; idx < total_vec; idx += stride) {
                const uint64_t m = idx / row_v;
                const uint64_t rem = idx - m * row_v;
                const uint64_t r = rem / cpr_v;
                const uint64_t v = rem - r * cpr_v;
                const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(r_src[r]);
                d4[idx] = __ldcv(s4 + m * cpr_v + v);
            }
        } else {
            const uint64_t row_full = W * cpr;
            const uint64_t total_elems = rows * row_full;
            for (uint64_t idx = tid; idx < total_elems; idx += stride) {
                const uint64_t m = idx / row_full;
                const uint64_t rem = idx - m * row_full;
                const uint64_t r = rem / cpr;
                const uint64_t c = rem - r * cpr;
                dst[idx] = __ldcv(r_src[r] + m * cpr + c);
            }
        }
    }
}

template <int W = 4>
__device__ __forceinline__ void ds41_ring_unpack_allgather_bf16_ptrs_body(
    const uint8_t* tx_buf,
    const uint8_t* rx0_buf,
    const uint8_t* rx1_buf,
    const uint8_t* rx2_buf,
    int self_rank,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint64_t rank_stride,
    uint64_t rows,
    uint64_t cols_per_rank
) {
    const unsigned short* r_src[4];
    r_src[self_rank] = reinterpret_cast<const unsigned short*>(tx_buf);
    r_src[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const unsigned short*>(rx0_buf);
    if constexpr (W >= 3) r_src[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const unsigned short*>(rx1_buf);
    if constexpr (W == 4) r_src[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const unsigned short*>(rx2_buf);
    ds41_ring_unpack_allgather_bf16_ordered_body<W>(
        r_src[0], r_src[1], W >= 3 ? r_src[2] : nullptr, W == 4 ? r_src[3] : nullptr,
        out_bf16, elem_count, rank_stride, rows, cols_per_rank);
}

template <int W = 4>
__device__ __forceinline__ void ds41_ring_unpack_allgather_bf16_body(
    const GpuDirectRingSlot* __restrict__ slot,
    int self_rank,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint64_t rank_stride,
    uint64_t rows,
    uint64_t cols_per_rank
) {
    ds41_ring_unpack_allgather_bf16_ptrs_body<W>(
        slot->dev_tx_buf, slot->dev_rx_buf[0], slot->dev_rx_buf[1], slot->dev_rx_buf[2],
        self_rank, out_bf16, elem_count, rank_stride, rows, cols_per_rank);
}

// Post-wait vectorized 128-bit `uint4` 1-hop BF16 AllGather unpack kernel (ZERO polling!).
// Launch right after `ds41_ring_wait_peer_flags_1thread_kernel<<<1, 1>>>` on the same stream.
// Zero `HOST_NUMA` `ctrl` reads when `ds != nullptr`!
template <int W = 4>
static __global__ void ds41_ring_unpack_allgather_bf16_vec_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint64_t rank_stride = 0ull,
    uint64_t rows = 1ull,
    uint64_t cols_per_rank = 0ull,
    uint64_t seq_lag = 0ull,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    if (ds) {
        if (ds->fault_cached != 0u) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        ds41_ring_unpack_allgather_bf16_ptrs_body<W>(
            ds->tx_buf[sidx], ds->rx_buf[sidx][0], ds->rx_buf[sidx][1], ds->rx_buf[sidx][2],
            static_cast<int>(ds->self_rank), out_bf16, elem_count, rank_stride, rows, cols_per_rank);
        return;
    }
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
    }
    __syncthreads();
    if (!s_ok) return;

    const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
    const GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
    ds41_ring_unpack_allgather_bf16_body<W>(
        slot, static_cast<int>(ctrl->self_rank), out_bf16, elem_count, rank_stride, rows, cols_per_rank);
}

// Ultra-low-latency 1-CTA fused wait + vectorized uint4 1-hop BF16 AllGather unpack kernel
// for small payloads (`elem_count <= 20480`): launch as `<<<1, 512>>>`!
// Warp 0 polls `peer_rx_flag` in parallel while warps 1..15 optionally stream `prefetch.global.L2`
// across `(pf_ptr0, pf_ptr1)` (0-ULP!), broadcasts canonical rank-ordered pointers `s_r[0..3]` + `s_ok`
// via `__shared__`, then all 512 threads execute coalesced 128-bit `uint4` `__ldcv` unpack!
template <int W = 4>
static __global__ void ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint64_t rank_stride = 0ull,
    uint64_t rows = 1ull,
    uint64_t cols_per_rank = 0ull,
    uint32_t max_spin_iters = 40000000u,
    uint64_t seq_lag = 0ull,
    GpuRingDevState* __restrict__ ds = nullptr,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u
) {
    __shared__ int s_ok;
    __shared__ const unsigned short* s_r[4];
    __shared__ uint32_t s_wait_done;
    const bool has_pf = (pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u);
    const bool multi_warp_pf = has_pf && (blockDim.x >= 64);
    if (multi_warp_pf) {
        if (threadIdx.x == 0) s_wait_done = 0u;
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        bool ok = false;
        if (!ds || ds->fault_cached == 0u) {
            if (threadIdx.x == 0) ds41_ring_ensure_ds_cfg(ctrl, ds);
            __syncwarp(0xFFFFFFFFu);
            const uint64_t seq = (ds ? ds->gpu_seq_counter
                                     : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
            const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
            const uint32_t sidx = ring_slot_index(seq, init_seq);
            GpuDirectRingSlot* slot = &ctrl->slots[sidx];
            const bool direct_ok = ds ? ds41_ring_slot_uses_direct_peer_flags_hbm<W>(ds, sidx, elem_count)
                                      : ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot);
            if (direct_ok) {
                const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
                const uint32_t rsbal_mode = ds ? ds->rsbal_enabled : ctrl->rsbal_enabled;
                const bool rsbal_on = (rsbal_mode != 0u);
                const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
                const size_t wire_b = static_cast<size_t>(elem_count) * sizeof(uint16_t);
                const bool dual = ring_use_dual_rail(wire_b, sflags, rsbal_on, rsbal_min);
                const bool quad = (W == 2) && ring_use_quad_rail(wire_b, sflags, rsbal_mode, rsbal_min);
                ok = ds41_ring_wait_peer_flags_warp_device<false, W>(
                    ctrl, slot, seq, dual || quad, W == 2 ? quad : dual, dual, max_spin_iters, 16u, /*require_local_aux=*/false,
                    multi_warp_pf ? nullptr : pf_ptr0, multi_warp_pf ? 0u : pf_bytes0,
                    multi_warp_pf ? nullptr : pf_ptr1, multi_warp_pf ? 0u : pf_bytes1);
            } else {
                int done_ok = 0;
                if (threadIdx.x == 0) done_ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
                ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
            }
            if (threadIdx.x == 0 && ok) {
                const int self_rank = static_cast<int>(ds ? ds->self_rank : ctrl->self_rank);
                const uint8_t* tx_p  = ds ? ds->tx_buf[sidx]    : slot->dev_tx_buf;
                const uint8_t* rx0_p = ds ? ds->rx_buf[sidx][0] : slot->dev_rx_buf[0];
                const uint8_t* rx1_p = ds ? ds->rx_buf[sidx][1] : slot->dev_rx_buf[1];
                const uint8_t* rx2_p = ds ? ds->rx_buf[sidx][2] : slot->dev_rx_buf[2];
                s_r[self_rank]                    = reinterpret_cast<const unsigned short*>(tx_p);
                s_r[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const unsigned short*>(rx0_p);
                if constexpr (W >= 3) s_r[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const unsigned short*>(rx1_p);
                if constexpr (W == 4) s_r[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const unsigned short*>(rx2_p);
            }
            if (threadIdx.x == 0 && ds && !ok) ds->fault_cached = 1u; // behind the __syncwarp above: every lane has read it
        }
        if (threadIdx.x == 0) {
            s_ok = ok ? 1 : 0;
            if (multi_warp_pf) ds41_ring_cta_flag_store(&s_wait_done, 1u);
        }
    } else if (multi_warp_pf) {
        ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done);
    }
    __syncthreads();
    if (!s_ok) return;

    ds41_ring_unpack_allgather_bf16_ordered_body<W>(
        s_r[0], s_r[1], W >= 3 ? s_r[2] : nullptr, W == 4 ? s_r[3] : nullptr,
        out_bf16, elem_count, rank_stride, rows, cols_per_rank);
}

// Graph-capturable fused wait + 1-hop BF16 AllGather unpack kernel (`ALLGATHER_BF16_1HOP`):
//   - Direct-MR path: polls NIC-written `slot->peer_rx_flag[0..2]` directly (zero CPU RX wait!)
//   - Fallback path:  polls `slot->cpu_done_seq >= seq`
//   - Uses L1-bypassing `__ldcv` 128-bit `uint4` loads so 3-slot wraparound never reads stale L1!
//   - When `rows <= 1`: writes rank-major `[4, elem_count]` with per-rank stride `rank_stride`
//     (defaults to `elem_count` when `rank_stride == 0`), supporting seamless multi-chunking.
//   - When `rows > 1`: writes row-sharded `[rows, 4 * cols_per_rank]` directly (`cols_per_rank = elem_count / rows`)!
//   - Optional Kimi-Fast wait-warp L2 prefetch `(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1)` (0-ULP!)
template <int W = 4>
static __global__ void ds41_ring_wait_and_unpack_allgather_bf16_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t elem_count,
    uint64_t rank_stride = 0ull,
    uint64_t rows = 1ull,
    uint64_t cols_per_rank = 0ull,
    uint32_t max_spin_iters = 20000000u,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u
) {
    const uint64_t seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter);
    GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];

    __shared__ int s_ok;
    __shared__ uint32_t s_wait_done;
    const bool multi_warp_pf =
        ((pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u)) &&
        (blockDim.x >= 64);
    if (multi_warp_pf) {
        if (threadIdx.x == 0) s_wait_done = 0u;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot)) {
            const size_t wire_b = static_cast<size_t>(elem_count) * sizeof(uint16_t);
            const size_t rsbal_min = static_cast<size_t>(ctrl->rsbal_min_bytes);
            const bool dual = ring_use_dual_rail(wire_b, slot->flags, ctrl->rsbal_enabled != 0u, rsbal_min);
            const bool quad = (W == 2) && ring_use_quad_rail(wire_b, slot->flags, ctrl->rsbal_enabled, rsbal_min);
            s_ok = ds41_ring_wait_peer_flags_device<W>(
                ctrl, slot, seq, dual || quad, W == 2 ? quad : dual, dual, max_spin_iters, 64u) ? 1 : 0;
        } else {
            s_ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
        }
        if (multi_warp_pf) ds41_ring_cta_flag_store(&s_wait_done, 1u);
    } else if (multi_warp_pf && threadIdx.x >= 32) {
        ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done);
    }
    __syncthreads();
    if (!s_ok) return;

    ds41_ring_unpack_allgather_bf16_body<W>(
        slot, static_cast<int>(ctrl->self_rank), out_bf16, elem_count, rank_stride, rows, cols_per_rank);
}

// Wide byte copies for the bulk ALLGATHER_BYTES_1HOP path (DS41_RING_WIDE_COPY, default on).
// The narrow kernels below keep one 16-byte load in flight per thread, so 8 comm-stream CTAs
// top out near 8 * 256 * 16 B / 1.3 us = 25 GB/s. These issue WIDE loads per thread before the
// first store. Same bytes, same addresses, same loads (__ldcv from RX slots); only the order in
// which independent 16-byte words move is different.
inline constexpr int kRingWideCopyLoads = 8;

// 0: narrow kernels. 1: wide copies. 2 (default): wide copies, and each peer's rows are unpacked
// as soon as that peer's RX flags land, while the remaining pairwise phases are on the wire.
inline int ring_wide_copy_mode() noexcept {
    static const int mode = [] {
        const char* v = std::getenv("DS41_RING_WIDE_COPY");
        return (!v || v[0] == '\0') ? 2 : std::max(0, std::min(2, std::atoi(v)));
    }();
    return mode;
}

// Both pointers 16-byte aligned. Blocks take WIDE * blockDim vectors at a time.
template <bool VOLATILE_SRC, int WIDE = kRingWideCopyLoads>
__device__ __forceinline__ void ds41_ring_copy_vec16_wide(
    uint4* __restrict__ dst, const uint4* __restrict__ src, uint64_t vec_n
) {
    const uint64_t unit = static_cast<uint64_t>(blockDim.x) * WIDE;
    for (uint64_t base = blockIdx.x * unit; base < vec_n; base += gridDim.x * unit) {
        uint4 v[WIDE];
        #pragma unroll
        for (int j = 0; j < WIDE; ++j) {
            const uint64_t i = base + static_cast<uint64_t>(j) * blockDim.x + threadIdx.x;
            if (i < vec_n) v[j] = VOLATILE_SRC ? __ldcv(src + i) : __ldcg(src + i);
        }
        #pragma unroll
        for (int j = 0; j < WIDE; ++j) {
            const uint64_t i = base + static_cast<uint64_t>(j) * blockDim.x + threadIdx.x;
            if (i < vec_n) __stcg(dst + i, v[j]);
        }
    }
}

// 16-byte aligned source, slot and size only (the launcher checks), HBM ring state only.
static __global__ void ds41_ring_stage_tx_bytes_wide_kernel(
    const uint8_t* __restrict__ src_bytes,
    uint64_t byte_count,
    const GpuRingDevState* __restrict__ ds
) {
    if (ds->fault_cached != 0u) return;
    const uint32_t sidx = ring_slot_index(ds->gpu_seq_counter + 1ull, ds->initial_seq);
    ds41_ring_copy_vec16_wide<false>(
        reinterpret_cast<uint4*>(ds->tx_buf[sidx]),
        reinterpret_cast<const uint4*>(src_bytes), byte_count >> 4);
}

// Peers [first, last) in ring_peer_index order; index W - 1 is this rank's own TX slot.
template <int W = 4>
static __global__ void ds41_ring_unpack_allgather_bytes_wide_kernel(
    uint8_t* __restrict__ out_full,
    uint64_t chunk_bytes,
    uint64_t rank_stride,
    uint64_t chunk_off,
    uint64_t seq_lag,
    int first,
    int last,
    const GpuRingDevState* __restrict__ ds
) {
    if (ds->fault_cached != 0u) return;
    const uint32_t sidx = ring_slot_index(ds->gpu_seq_counter - seq_lag, ds->initial_seq);
    const int self = static_cast<int>(ds->self_rank);
    #pragma unroll 1
    for (int k = first; k < last; ++k) {
        const int r = (k < W - 1) ? ring_peer_rank(self, k, W) : self;
        const uint8_t* src = (k < W - 1) ? ds->rx_buf[sidx][k] : ds->tx_buf[sidx];
        ds41_ring_copy_vec16_wide<true>(
            reinterpret_cast<uint4*>(out_full + static_cast<uint64_t>(r) * rank_stride + chunk_off),
            reinterpret_cast<const uint4*>(src), chunk_bytes >> 4);
    }
}

// Waits for one peer's RX flags (both rails when the payload is split). One warp. A fault or a
// timeout latches exactly as in ds41_ring_wait_peer_flags_1thread_kernel, so later stages skip.
template <int W = 4>
static __global__ void ds41_ring_wait_one_peer_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint64_t wire_bytes_per_peer,
    int peer_idx,
    uint32_t max_spin_iters,
    uint64_t seq_lag,
    GpuRingDevState* __restrict__ ds
) {
    const unsigned lane = threadIdx.x;
    if (blockIdx.x != 0 || lane >= 32u || ds->fault_cached != 0u) return;
    if (lane == 0u) ds41_ring_ensure_ds_cfg(ctrl, ds);
    __syncwarp(0xFFFFFFFFu);
    const uint64_t seq = ds->gpu_seq_counter - seq_lag;
    const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
    GpuDirectRingSlot* slot = &ctrl->slots[sidx];
    bool ok = true;
    if (ring_uses_rx_credit(W) && lane == 0u) ds41_ring_release_prev_slot<W>(ctrl, slot, seq);
    if (ds41_ring_slot_uses_direct_peer_flags_hbm<W>(ds, sidx, wire_bytes_per_peer)) {
        const size_t rsbal_min = static_cast<size_t>(ds->rsbal_min_bytes);
        const bool dual = ring_use_dual_rail(
            static_cast<size_t>(wire_bytes_per_peer), ds->slot_flags[sidx],
            ds->rsbal_enabled != 0u, rsbal_min);
        const bool quad = (W == 2 && peer_idx == 0) && ring_use_quad_rail(
            static_cast<size_t>(wire_bytes_per_peer), ds->slot_flags[sidx], ds->rsbal_enabled, rsbal_min);
        const uint64_t* flag = nullptr;
        if (lane == 0u || (lane == 1u && (dual || quad))) flag = &slot->peer_rx_flag[peer_idx][lane].seq;
        else if (quad && (lane == 2u || lane == 3u)) flag = &slot->peer_rx_flag[1][lane - 2u].seq;
        int ready = flag == nullptr;
        for (uint32_t spins = 0u;; ++spins) {
            if (!ready) ready = ring_seq_reached(ds41_ld_acq_sys_u64(flag), seq);
            const int fault = (lane == 7u && (spins & 15u) == 0u) ? ds41_ring_load_fault_device(ctrl) != 0u : 0;
            const unsigned pending = __ballot_sync(0xFFFFFFFFu, !ready || fault);
            if (pending & (1u << 7)) { ok = false; break; }
            if (!pending) break;
            if (spins + 1u >= max_spin_iters) {
                if (lane == 0u) {
                    ds41_ring_latch_fault_sys_u32(&ctrl->fault, static_cast<unsigned int>(kRingStatusTimeout));
                    __threadfence_system();
                }
                __syncwarp(0xFFFFFFFFu);
                ok = false;
                break;
            }
            __nanosleep(spins < 4096u ? 16u : spins < 16384u ? 256u : 1024u);
        }
    } else {
        int done = 0;
        if (lane == 0u) done = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
        ok = __shfl_sync(0xFFFFFFFFu, done, 0) != 0;
    }
    if (!ok && lane == 0u) ds->fault_cached = 1u;
}

// Releases the slot of the op `back` before the last signal (ds41_ring_release_prev_slot) without a wait. One thread.
// All readers of that op are behind us in the stream.
//   - Root of a broadcast with three ranks: it receives nothing and waits for nothing, so nothing else releases the op
//     before and op `seq + 2` would time out. Launch it after the signal of each broadcast.
//   - An all-gather that sends ahead (ring_allgather_bytes): its waits come long after the slots are free.
template <int W>
static __global__ void ds41_ring_root_release_kernel(
    GpuDirectRingControl* __restrict__ ctrl, const GpuRingDevState* __restrict__ ds, uint64_t back = 1ull
) {
    static_assert(ring_uses_rx_credit(W), "only a ring with receive credits has slots to release");
    if (blockIdx.x != 0 || threadIdx.x != 0 || ds->fault_cached != 0u) return;
    const uint64_t seq = ds->gpu_seq_counter + 1ull - back;
    ds41_ring_release_prev_slot<W>(ctrl, &ctrl->slots[ring_slot_index(seq, ds->initial_seq)], seq);
}

// Graph-capturable multi-CTA raw byte TX staging kernel (`ALLGATHER_BYTES_1HOP`):
//   Copies `src_bytes[0..byte_count)` into the NEXT rotating ring slot's `dev_tx_buf`
//   using 128-bit `uint4` `__stcg` stores + byte tail.
//   Zero `HOST_NUMA` `ctrl` reads when `ds != nullptr`!
static __global__ void ds41_ring_stage_tx_bytes_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const uint8_t* __restrict__ src_bytes,
    uint64_t byte_count,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    unsigned char* __restrict__ dst = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u || byte_count == 0ull) return;
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
        dst = reinterpret_cast<unsigned char*>(ds->tx_buf[sidx]);
    } else {
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || byte_count == 0ull) return;
        dst = reinterpret_cast<unsigned char*>(slot->dev_tx_buf);
    }

    const unsigned char* __restrict__ src = reinterpret_cast<const unsigned char*>(src_bytes);

    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const uint64_t vec_n = byte_count >> 4;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4       = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = tid; i < vec_n; i += stride) {
            __stcg(d4 + i, s4[i]);
        }
        for (uint64_t i = (vec_n << 4) + tid; i < byte_count; i += stride) {
            __stcg(dst + i, src[i]);
        }
    } else {
        for (uint64_t i = tid; i < byte_count; i += stride) {
            __stcg(dst + i, src[i]);
        }
    }
}

// Post-wait vectorized 128-bit `uint4` `__ldcv` raw byte AllGather unpack kernel
// (`ALLGATHER_BYTES_1HOP`, ZERO polling!):
//   Copies all 4 ranks' (or 3 peer ranks' when `skip_self != 0`, saving -25% DRAM traffic!)
//   `[0..chunk_bytes)` into `out_full + r * r_stride + chunk_off`
//   (where `r_stride = rank_stride > 0 ? rank_stride : chunk_bytes`).
//   Launch right after `ds41_ring_wait_peer_flags_1thread_kernel<<<1, 1>>>` on the same stream.
//   Supports `seq_lag` for 2-stage 3-slot pipelining and zero-`HOST_NUMA` `GpuRingDevState`.
template <int W = 4>
static __global__ void ds41_ring_unpack_allgather_bytes_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint8_t* __restrict__ out_full,
    uint64_t chunk_bytes,
    uint64_t rank_stride,
    uint64_t chunk_off,
    uint64_t seq_lag = 0ull,
    uint32_t skip_self = 0u,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    const uint8_t* tx_ptr = nullptr;
    const uint8_t* rx0_ptr = nullptr;
    const uint8_t* rx1_ptr = nullptr;
    const uint8_t* rx2_ptr = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u || !out_full || chunk_bytes == 0ull) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_ptr  = ds->tx_buf[sidx];
        rx0_ptr = ds->rx_buf[sidx][0];
        rx1_ptr = ds->rx_buf[sidx][1];
        rx2_ptr = ds->rx_buf[sidx][2];
    } else {
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || !out_full || chunk_bytes == 0ull) return;

        const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_ptr  = slot->dev_tx_buf;
        rx0_ptr = slot->dev_rx_buf[0];
        rx1_ptr = slot->dev_rx_buf[1];
        rx2_ptr = slot->dev_rx_buf[2];
    }

    const uint64_t num_copy = (skip_self != 0u) ? W - 1 : W;
    const unsigned char* r_src[4];
    int dst_r[4];
    if constexpr (W <= 3) r_src[3] = nullptr; // no such rank, but the alignment test below reads it
    if constexpr (W == 2) r_src[2] = nullptr;
    if (skip_self != 0u) {
        dst_r[0] = ring_peer_rank(self_rank, 0, W);
        if constexpr (W >= 3) dst_r[1] = ring_peer_rank(self_rank, 1, W);
        if constexpr (W == 4) dst_r[2] = ring_peer_rank(self_rank, 2);
        dst_r[W - 1] = self_rank;
        r_src[0] = reinterpret_cast<const unsigned char*>(rx0_ptr);
        if constexpr (W >= 3) r_src[1] = reinterpret_cast<const unsigned char*>(rx1_ptr);
        if constexpr (W == 4) r_src[2] = reinterpret_cast<const unsigned char*>(rx2_ptr);
        r_src[W - 1] = reinterpret_cast<const unsigned char*>(tx_ptr);
    } else {
        dst_r[0] = 0; dst_r[1] = 1; dst_r[2] = 2; dst_r[3] = 3;
        r_src[self_rank] = reinterpret_cast<const unsigned char*>(tx_ptr);
        r_src[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const unsigned char*>(rx0_ptr);
        if constexpr (W >= 3) r_src[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const unsigned char*>(rx1_ptr);
        if constexpr (W == 4) r_src[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const unsigned char*>(rx2_ptr);
    }

    unsigned char* __restrict__ dst = reinterpret_cast<unsigned char*>(out_full);
    const uint64_t r_stride = (rank_stride > 0ull) ? rank_stride : chunk_bytes;
    const uint64_t tid      = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride   = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(r_src[0]) | reinterpret_cast<uintptr_t>(r_src[1]) |
           reinterpret_cast<uintptr_t>(r_src[2]) | reinterpret_cast<uintptr_t>(r_src[3]) |
           reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) &&
        ((r_stride & 15ull) == 0ull) && ((chunk_off & 15ull) == 0ull);

    if (aligned16) {
        const uint64_t vec_per_rank = chunk_bytes >> 4;
        if (vec_per_rank > 0ull) {
            const uint64_t total_vec = num_copy * vec_per_rank;
            for (uint64_t idx = tid; idx < total_vec; idx += stride) {
                const uint64_t ci = idx / vec_per_rank;
                const uint64_t v  = idx - ci * vec_per_rank;
                const uint64_t r  = static_cast<uint64_t>(dst_r[ci]);
                const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(r_src[ci]);
                uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst + r * r_stride + chunk_off);
                d4[v] = __ldcv(s4 + v);
            }
        }
        const uint64_t tail_off = vec_per_rank << 4;
        const uint64_t tail_len = chunk_bytes - tail_off;
        if (tail_len > 0ull) {
            const uint64_t total_tail = num_copy * tail_len;
            for (uint64_t idx = tid; idx < total_tail; idx += stride) {
                const uint64_t ci = idx / tail_len;
                const uint64_t j  = idx - ci * tail_len;
                const uint64_t r  = static_cast<uint64_t>(dst_r[ci]);
                dst[r * r_stride + chunk_off + tail_off + j] = __ldcv(r_src[ci] + tail_off + j);
            }
        }
    } else {
        const uint64_t total_bytes = num_copy * chunk_bytes;
        for (uint64_t idx = tid; idx < total_bytes; idx += stride) {
            const uint64_t ci = idx / chunk_bytes;
            const uint64_t j  = idx - ci * chunk_bytes;
            const uint64_t r  = static_cast<uint64_t>(dst_r[ci]);
            dst[r * r_stride + chunk_off + j] = __ldcv(r_src[ci] + j);
        }
    }
}

// WH-10: Post-wait vectorized 128-bit `uint4` `__ldcv` raw byte Root-0 Broadcast unpack kernel
// (`BCAST_ROOT0_BYTES_1HOP`, ZERO polling!):
//   Copies worker rank's received `rx_buf[self_rank - 1][0..chunk_bytes)` into `out_dst + chunk_off`.
//   Handles arbitrary odd byte lengths and unaligned offsets bit-exact.
template <int W = 4>
static __global__ void ds41_ring_unpack_bcast_root0_bytes_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint8_t* __restrict__ out_dst,
    uint64_t chunk_bytes,
    uint64_t chunk_off,
    uint64_t seq_lag = 0ull,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    const unsigned char* __restrict__ src = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u || !out_dst || chunk_bytes == 0ull) return;
        self_rank = static_cast<int>(ds->self_rank);
        if (self_rank <= 0 || self_rank >= W) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        src = reinterpret_cast<const unsigned char*>(ds->rx_buf[sidx][ring_peer_index(self_rank, 0, W)]);
    } else {
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || !out_dst || chunk_bytes == 0ull) return;
        self_rank = static_cast<int>(ctrl->self_rank);
        if (self_rank <= 0 || self_rank >= W) return;
        const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
        src = reinterpret_cast<const unsigned char*>(slot->dev_rx_buf[ring_peer_index(self_rank, 0, W)]);
    }

    unsigned char* __restrict__ dst = reinterpret_cast<unsigned char*>(out_dst + chunk_off);
    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const uint64_t vec_n = chunk_bytes >> 4;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4       = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = tid; i < vec_n; i += stride) {
            d4[i] = __ldcv(s4 + i);
        }
        for (uint64_t i = (vec_n << 4) + tid; i < chunk_bytes; i += stride) {
            dst[i] = __ldcv(src + i);
        }
    } else {
        for (uint64_t i = tid; i < chunk_bytes; i += stride) {
            dst[i] = __ldcv(src + i);
        }
    }
}

// Post-wait vectorized 128-bit `uint4` `__ldcv` raw byte unpack kernel for arbitrary-root
// 1-to-all broadcast (`BCAST_ROOT{0..3}_BYTES_1HOP`, ZERO polling!).
template <int W = 4>
static __global__ void ds41_ring_unpack_bcast_root_bytes_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint8_t* __restrict__ out_dst,
    int root,
    uint64_t chunk_bytes,
    uint64_t chunk_off,
    uint64_t seq_lag = 0ull,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    const unsigned char* __restrict__ src = nullptr;
    if (root < 0 || root >= W) return;
    if (ds) {
        if (ds->fault_cached != 0u || !out_dst || chunk_bytes == 0ull) return;
        self_rank = static_cast<int>(ds->self_rank);
        if (self_rank < 0 || self_rank >= W || self_rank == root) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        src = reinterpret_cast<const unsigned char*>(ds->rx_buf[sidx][ring_peer_index(self_rank, root, W)]);
    } else {
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || !out_dst || chunk_bytes == 0ull) return;
        self_rank = static_cast<int>(ctrl->self_rank);
        if (self_rank < 0 || self_rank >= W || self_rank == root) return;
        const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
        src = reinterpret_cast<const unsigned char*>(slot->dev_rx_buf[ring_peer_index(self_rank, root, W)]);
    }

    unsigned char* __restrict__ dst = reinterpret_cast<unsigned char*>(out_dst + chunk_off);
    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const uint64_t vec_n = chunk_bytes >> 4;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4       = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = tid; i < vec_n; i += stride) {
            d4[i] = __ldcv(s4 + i);
        }
        for (uint64_t i = (vec_n << 4) + tid; i < chunk_bytes; i += stride) {
            dst[i] = __ldcv(src + i);
        }
    } else {
        for (uint64_t i = tid; i < chunk_bytes; i += stride) {
            dst[i] = __ldcv(src + i);
        }
    }
}

// Ultra-low-latency 1-CTA fused raw-byte TX stage + system-fence + signal kernel
// (`ALLGATHER_BYTES_1HOP`) for decode/small payloads (`byte_count <= kGpuDirectRing1CtaBytesMax` = 32 KiB,
// covering DSpark 16B-256B, BlockVerify 6 KiB, and TP4 64K-256K Indexer 24 KiB!):
// launch as `<<<1, ring_1cta_bytes_threads(byte_count)>>>` (32 <= 512 B, 256 <= 4 KiB, 512 <= 32 KiB)!
// Uses GPU-HBM `GpuRingDevState` (ZERO multi-CTA `HOST_NUMA` reads, graph-capturable!).
static __global__ void ds41_ring_stage_and_signal_bytes_1cta_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const uint8_t* __restrict__ src_bytes,
    uint64_t byte_count,
    uint32_t flags,
    GpuRingDevState* __restrict__ ds = nullptr
) {
    __shared__ int s_ok;
    __shared__ unsigned char* s_dst;
    if (threadIdx.x < 32) {
        if (ds) {
            if (ds->fault_cached != 0u) {
                if (threadIdx.x == 0) { s_ok = 0; s_dst = nullptr; }
            } else {
                const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
                const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
                GpuDirectRingSlot* slot = &ctrl->slots[sidx];
                const bool ok = (blockDim.x >= 32)
                    ? ds41_ring_wait_send_credit_warp_device(ctrl, slot, ds, next_seq)
                    : ((threadIdx.x == 0) ? ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) : true);
                if (threadIdx.x == 0) {
                    ds->fault_cached = ok ? 0u : 1u;
                    s_ok = ok ? 1 : 0;
                    s_dst = reinterpret_cast<unsigned char*>(ds->tx_buf[sidx]);
                }
            }
        } else if (threadIdx.x == 0) {
            const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
            GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
            s_ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
            s_dst = reinterpret_cast<unsigned char*>(slot->dev_tx_buf);
        }
    }
    __syncthreads();
    if (!s_ok || byte_count == 0ull) return;

    unsigned char* __restrict__ dst = s_dst;
    const unsigned char* __restrict__ src = reinterpret_cast<const unsigned char*>(src_bytes);
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);
    if (aligned16) {
        const uint64_t vec_n = byte_count >> 4;
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4       = reinterpret_cast<uint4*>(dst);
        for (uint64_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
            __stcg(d4 + i, s4[i]);
        }
        for (uint64_t i = (vec_n << 4) + threadIdx.x; i < byte_count; i += blockDim.x) {
            __stcg(dst + i, src[i]);
        }
    } else {
        for (uint64_t i = threadIdx.x; i < byte_count; i += blockDim.x) {
            __stcg(dst + i, src[i]);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        (void)ds41_ring_signal_ready_device(
            ctrl, GpuDirectRingOp::ALLGATHER_BYTES_1HOP, byte_count, 1u, flags, ds,
            /*skip_ctrl_fault_check=*/true);
    }
}

// Ultra-low-latency 1-CTA fused peer-flag wait + vectorized raw-byte AllGather unpack kernel
// (`ALLGATHER_BYTES_1HOP`) for decode/small payloads (`chunk_bytes <= kGpuDirectRing1CtaBytesMax` = 32 KiB):
// launch as `<<<1, ring_1cta_bytes_threads(chunk_bytes)>>>` (32 <= 512 B, 256 <= 4 KiB, 512 <= 32 KiB)!
// Warp 0 polls all peer flags in parallel while warps 1..W-1 optionally stream `prefetch.global.L2`
// across `(pf_ptr0, pf_ptr1)` (0-ULP!), broadcasts slot pointers via `__shared__`, then unpacks
// all 4 (or 3 when `skip_self != 0`) ranks with L1-bypassing `__ldcv`!
template <int W = 4>
static __global__ void ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint8_t* __restrict__ out_full,
    uint64_t chunk_bytes,
    uint64_t rank_stride = 0ull,
    uint64_t chunk_off = 0ull,
    uint32_t skip_self = 0u,
    uint32_t max_spin_iters = 40000000u,
    uint64_t seq_lag = 0ull,
    GpuRingDevState* __restrict__ ds = nullptr,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u
) {
    __shared__ int s_ok;
    __shared__ const unsigned char* s_src[4];
    __shared__ int s_dst_r[4];
    __shared__ uint32_t s_wait_done;
    const bool has_pf = (pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u);
    const bool multi_warp_pf = has_pf && (blockDim.x >= 64);
    if (multi_warp_pf) {
        if (threadIdx.x == 0) s_wait_done = 0u;
        __syncthreads();
    }
    if (threadIdx.x < 32) {
        bool ok = false;
        if (!ds || ds->fault_cached == 0u) {
            if (threadIdx.x == 0) ds41_ring_ensure_ds_cfg(ctrl, ds);
            __syncwarp(0xFFFFFFFFu);
            const uint64_t seq = (ds ? ds->gpu_seq_counter
                                     : (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
            const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
            const uint32_t sidx = ring_slot_index(seq, init_seq);
            GpuDirectRingSlot* slot = &ctrl->slots[sidx];
            const bool direct_ok = ds ? ds41_ring_slot_uses_direct_peer_flags_hbm<W>(ds, sidx, chunk_bytes)
                                      : ring_slot_uses_direct_peer_flags_w<W>(ctrl, slot);
            if (direct_ok) {
                const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
                const uint32_t rsbal_mode = ds ? ds->rsbal_enabled : ctrl->rsbal_enabled;
                const bool rsbal_on = (rsbal_mode != 0u);
                const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
                const bool dual = ring_use_dual_rail(
                    static_cast<size_t>(chunk_bytes), sflags, rsbal_on, rsbal_min);
                const bool quad = (W == 2) && ring_use_quad_rail(
                    static_cast<size_t>(chunk_bytes), sflags, rsbal_mode, rsbal_min);
                ok = ds41_ring_wait_peer_flags_warp_device<false, W>(
                    ctrl, slot, seq, dual || quad, W == 2 ? quad : dual, dual, max_spin_iters, 16u, /*require_local_aux=*/false,
                    multi_warp_pf ? nullptr : pf_ptr0, multi_warp_pf ? 0u : pf_bytes0,
                    multi_warp_pf ? nullptr : pf_ptr1, multi_warp_pf ? 0u : pf_bytes1);
            } else {
                int done_ok = 0;
                if (threadIdx.x == 0) done_ok = ds41_ring_wait_done_device<W>(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
                ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
            }
            if (threadIdx.x == 0 && ok) {
                const int self_rank = static_cast<int>(ds ? ds->self_rank : ctrl->self_rank);
                const uint8_t* tx_p  = ds ? ds->tx_buf[sidx]    : slot->dev_tx_buf;
                const uint8_t* rx0_p = ds ? ds->rx_buf[sidx][0] : slot->dev_rx_buf[0];
                const uint8_t* rx1_p = ds ? ds->rx_buf[sidx][1] : slot->dev_rx_buf[1];
                const uint8_t* rx2_p = ds ? ds->rx_buf[sidx][2] : slot->dev_rx_buf[2];
                if constexpr (W <= 3) s_src[3] = nullptr; // no such rank, but the alignment test below reads it
                if constexpr (W == 2) s_src[2] = nullptr;
                if (skip_self != 0u) {
                    s_dst_r[0] = ring_peer_rank(self_rank, 0, W);
                    if constexpr (W >= 3) s_dst_r[1] = ring_peer_rank(self_rank, 1, W);
                    if constexpr (W == 4) s_dst_r[2] = ring_peer_rank(self_rank, 2);
                    s_dst_r[W - 1] = self_rank;
                    s_src[0] = reinterpret_cast<const unsigned char*>(rx0_p);
                    if constexpr (W >= 3) s_src[1] = reinterpret_cast<const unsigned char*>(rx1_p);
                    if constexpr (W == 4) s_src[2] = reinterpret_cast<const unsigned char*>(rx2_p);
                    s_src[W - 1] = reinterpret_cast<const unsigned char*>(tx_p);
                } else {
                    s_dst_r[0] = 0; s_dst_r[1] = 1; s_dst_r[2] = 2; s_dst_r[3] = 3;
                    s_src[self_rank]                    = reinterpret_cast<const unsigned char*>(tx_p);
                    s_src[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const unsigned char*>(rx0_p);
                    if constexpr (W >= 3) s_src[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const unsigned char*>(rx1_p);
                    if constexpr (W == 4) s_src[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const unsigned char*>(rx2_p);
                }
            }
            if (threadIdx.x == 0 && ds && !ok) ds->fault_cached = 1u; // behind the __syncwarp above: every lane has read it
        }
        if (threadIdx.x == 0) {
            s_ok = ok ? 1 : 0;
            if (multi_warp_pf) ds41_ring_cta_flag_store(&s_wait_done, 1u);
        }
    } else if (multi_warp_pf) {
        ds41_ring_wait_l2_prefetch_warps(pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1, &s_wait_done);
    }
    __syncthreads();
    if (!s_ok || !out_full || chunk_bytes == 0ull) return;

    const uint64_t num_copy = (skip_self != 0u) ? W - 1 : W;
    unsigned char* __restrict__ dst = reinterpret_cast<unsigned char*>(out_full);
    const uint64_t r_stride = (rank_stride > 0ull) ? rank_stride : chunk_bytes;
    const uint64_t tid      = static_cast<uint64_t>(threadIdx.x);
    const uint64_t stride   = static_cast<uint64_t>(blockDim.x);

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(s_src[0]) | reinterpret_cast<uintptr_t>(s_src[1]) |
           reinterpret_cast<uintptr_t>(s_src[2]) | reinterpret_cast<uintptr_t>(s_src[3]) |
           reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) &&
        ((r_stride & 15ull) == 0ull) && ((chunk_off & 15ull) == 0ull);

    if (aligned16) {
        const uint64_t vec_per_rank = chunk_bytes >> 4;
        if (vec_per_rank > 0ull) {
            const uint64_t total_vec = num_copy * vec_per_rank;
            for (uint64_t idx = tid; idx < total_vec; idx += stride) {
                const uint64_t ci = idx / vec_per_rank;
                const uint64_t v  = idx - ci * vec_per_rank;
                const uint64_t r  = static_cast<uint64_t>(s_dst_r[ci]);
                const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(s_src[ci]);
                uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst + r * r_stride + chunk_off);
                d4[v] = __ldcv(s4 + v);
            }
        }
        const uint64_t tail_off = vec_per_rank << 4;
        const uint64_t tail_len = chunk_bytes - tail_off;
        if (tail_len > 0ull) {
            const uint64_t total_tail = num_copy * tail_len;
            for (uint64_t idx = tid; idx < total_tail; idx += stride) {
                const uint64_t ci = idx / tail_len;
                const uint64_t j  = idx - ci * tail_len;
                const uint64_t r  = static_cast<uint64_t>(s_dst_r[ci]);
                dst[r * r_stride + chunk_off + tail_off + j] = __ldcv(s_src[ci] + tail_off + j);
            }
        }
    } else {
        const uint64_t total_bytes = num_copy * chunk_bytes;
        for (uint64_t idx = tid; idx < total_bytes; idx += stride) {
            const uint64_t ci = idx / chunk_bytes;
            const uint64_t j  = idx - ci * chunk_bytes;
            const uint64_t r  = static_cast<uint64_t>(s_dst_r[ci]);
            dst[r * r_stride + chunk_off + j] = __ldcv(s_src[ci] + j);
        }
    }
}

// 1-CTA Byte AllGather Launch Helper (up to `kGpuDirectRing1CtaBytesMax` = 32 KiB:
// covers DSpark <= 256 B, BlockVerify 6 KiB, and TP4 64K-256K Indexer 24 KiB!).
inline cudaError_t launch_gpu_direct_ring_allgather_bytes_1cta(
    GpuDirectRingControl* d_ctrl,
    GpuRingDevState* d_ds,
    const void* d_in_quarter,
    void* d_out_full,
    size_t quarter_bytes,
    cudaStream_t stream,
    uint32_t flags = kRingFlagDefault,
    uint32_t skip_self = 0u,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u
) {
    if (quarter_bytes == 0u) return cudaSuccess;
    if (!d_ctrl || !d_in_quarter || !d_out_full || !ring_use_1cta_bytes_fastpath(quarter_bytes)) {
        return cudaErrorInvalidValue;
    }
    const unsigned int thr = ring_1cta_bytes_threads(quarter_bytes);
    const auto* d_in_u8 = static_cast<const uint8_t*>(d_in_quarter);
    auto* d_out_u8      = static_cast<uint8_t*>(d_out_full);
    ds41_ring_stage_and_signal_bytes_1cta_kernel<<<1, thr, 0, stream>>>(
        d_ctrl, d_in_u8, static_cast<uint64_t>(quarter_bytes), flags, d_ds);
    ds41_ring_wait_and_unpack_allgather_bytes_1cta_kernel<<<1, thr, 0, stream>>>(
        d_ctrl, d_out_u8,
        static_cast<uint64_t>(quarter_bytes),
        static_cast<uint64_t>(quarter_bytes),
        0ull, skip_self, 40000000u, 0ull, d_ds,
        pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1);
    return cudaGetLastError();
}

// ============================================================================
// Direct-MR 1-Factorization Pairwise All-to-All (`ALLTOALL_FP8_1HOP`)
//   CUDA Stage, Unpack & Chunked Launch Helpers (0-ULP, CUDA-Graph-Capturable!)
//
//   For `wo_a -> wo_b` at M=8192: each rank stages 3 peer quarters of
//   2048 * 2112 B = 4.125 MiB (12.375 MiB/rank wire vs 120 MiB FP32 RS = 9.7x less!).
//   Uses `GpuRingDevState` HBM mirror (zero multi-CTA HOST_NUMA `ctrl` reads!).
// ============================================================================
template <int W = 4>
static __global__ void ds41_ring_stage_tx_alltoall_bytes_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const uint8_t* __restrict__ src_4q,
    uint64_t chunk_bytes,
    uint64_t in_rank_stride,
    uint64_t chunk_off,
    uint32_t skip_self_stage = 0u,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    static_assert(W == 4 || W == 3 || W == 2);
    int self_rank = 0;
    unsigned char* __restrict__ tx_base = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u || !src_4q || chunk_bytes == 0ull) return;
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_base   = reinterpret_cast<unsigned char*>(ds->tx_buf[sidx]);
    } else {
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || !src_4q || chunk_bytes == 0ull) return;
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_base   = reinterpret_cast<unsigned char*>(slot->dev_tx_buf);
    }

    const uint64_t num_copy = (skip_self_stage != 0u) ? static_cast<uint64_t>(W - 1) : static_cast<uint64_t>(W);
    int dst_q[4];
    if (skip_self_stage != 0u) {
        dst_q[0] = ring_peer_rank(self_rank, 0, W);
        if constexpr (W >= 3) dst_q[1] = ring_peer_rank(self_rank, 1, W);
        if constexpr (W == 4) dst_q[2] = ring_peer_rank(self_rank, 2);
        dst_q[W - 1] = self_rank;
    } else {
        dst_q[0] = 0; dst_q[1] = 1; dst_q[2] = 2; dst_q[3] = 3;
    }

    const unsigned char* __restrict__ src = reinterpret_cast<const unsigned char*>(src_4q);
    const uint64_t r_stride = (in_rank_stride > 0ull) ? in_rank_stride : chunk_bytes;
    const uint64_t tid      = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride   = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(tx_base)) & 15u) == 0u) &&
        ((r_stride & 15ull) == 0ull) && ((chunk_off & 15ull) == 0ull) && ((chunk_bytes & 15ull) == 0ull);
    if (aligned16) {
        const uint64_t vec_per_q = chunk_bytes >> 4;
        const uint64_t total_vec = num_copy * vec_per_q;
        for (uint64_t idx = tid; idx < total_vec; idx += stride) {
            const uint64_t ci = idx / vec_per_q;
            const uint64_t v  = idx - ci * vec_per_q;
            const uint64_t q  = static_cast<uint64_t>(dst_q[ci]);
            const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src + q * r_stride + chunk_off);
            uint4* __restrict__ d4       = reinterpret_cast<uint4*>(tx_base + q * chunk_bytes);
            __stcg(d4 + v, s4[v]);
        }
    } else {
        const uint64_t total_bytes = num_copy * chunk_bytes;
        for (uint64_t idx = tid; idx < total_bytes; idx += stride) {
            const uint64_t ci = idx / chunk_bytes;
            const uint64_t j  = idx - ci * chunk_bytes;
            const uint64_t q  = static_cast<uint64_t>(dst_q[ci]);
            __stcg(tx_base + q * chunk_bytes + j, src[q * r_stride + chunk_off + j]);
        }
    }
}

template <int W = 4>
static __global__ void ds41_ring_unpack_alltoall_bytes_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint8_t* __restrict__ out_4q,
    uint64_t chunk_bytes,
    uint64_t out_rank_stride,
    uint64_t chunk_off,
    uint64_t seq_lag = 0ull,
    uint32_t skip_self = 0u,
    const GpuRingDevState* __restrict__ ds = nullptr,
    const uint8_t* __restrict__ self_src_4q = nullptr,
    uint64_t in_rank_stride = 0ull
) {
    static_assert(W == 4 || W == 3 || W == 2);
    int self_rank = 0;
    const uint8_t* tx_ptr  = nullptr;
    const uint8_t* rx0_ptr = nullptr;
    const uint8_t* rx1_ptr = nullptr;
    const uint8_t* rx2_ptr = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u || !out_4q || chunk_bytes == 0ull) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_ptr  = ds->tx_buf[sidx];
        rx0_ptr = ds->rx_buf[sidx][0];
        rx1_ptr = ds->rx_buf[sidx][1];
        rx2_ptr = ds->rx_buf[sidx][2];
    } else {
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || !out_4q || chunk_bytes == 0ull) return;

        const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_ptr  = slot->dev_tx_buf;
        rx0_ptr = slot->dev_rx_buf[0];
        rx1_ptr = slot->dev_rx_buf[1];
        rx2_ptr = slot->dev_rx_buf[2];
    }

    const uint64_t out_r_stride = (out_rank_stride > 0ull) ? out_rank_stride : chunk_bytes;
    const uint64_t in_r_stride  = (in_rank_stride > 0ull) ? in_rank_stride : chunk_bytes;
    const uint8_t* self_ptr = self_src_4q
        ? (self_src_4q + static_cast<uint64_t>(self_rank) * in_r_stride + chunk_off)
        : (tx_ptr + static_cast<uint64_t>(self_rank) * chunk_bytes);

    const uint64_t num_copy = (skip_self != 0u) ? static_cast<uint64_t>(W - 1) : static_cast<uint64_t>(W);
    const unsigned char* r_src[4];
    int dst_r[4];
    if constexpr (W <= 3) r_src[3] = nullptr;
    if constexpr (W == 2) r_src[2] = nullptr;
    if (skip_self != 0u) {
        dst_r[0] = ring_peer_rank(self_rank, 0, W);
        if constexpr (W >= 3) dst_r[1] = ring_peer_rank(self_rank, 1, W);
        if constexpr (W == 4) dst_r[2] = ring_peer_rank(self_rank, 2);
        dst_r[W - 1] = self_rank;
        r_src[0] = reinterpret_cast<const unsigned char*>(rx0_ptr);
        if constexpr (W >= 3) r_src[1] = reinterpret_cast<const unsigned char*>(rx1_ptr);
        if constexpr (W == 4) r_src[2] = reinterpret_cast<const unsigned char*>(rx2_ptr);
        r_src[W - 1] = reinterpret_cast<const unsigned char*>(self_ptr);
    } else {
        dst_r[0] = 0; dst_r[1] = 1; dst_r[2] = 2; dst_r[3] = 3;
        r_src[self_rank]                    = reinterpret_cast<const unsigned char*>(self_ptr);
        r_src[ring_peer_rank(self_rank, 0, W)] = reinterpret_cast<const unsigned char*>(rx0_ptr);
        if constexpr (W >= 3) r_src[ring_peer_rank(self_rank, 1, W)] = reinterpret_cast<const unsigned char*>(rx1_ptr);
        if constexpr (W == 4) r_src[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const unsigned char*>(rx2_ptr);
    }

    unsigned char* __restrict__ dst = reinterpret_cast<unsigned char*>(out_4q);
    const uint64_t tid      = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride   = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(r_src[0]) | reinterpret_cast<uintptr_t>(r_src[1]) |
           reinterpret_cast<uintptr_t>(r_src[2]) | reinterpret_cast<uintptr_t>(r_src[3]) |
           reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) &&
        ((out_r_stride & 15ull) == 0ull) && ((chunk_off & 15ull) == 0ull);

    if (aligned16) {
        const uint64_t vec_per_rank = chunk_bytes >> 4;
        if (vec_per_rank > 0ull) {
            const uint64_t total_vec = num_copy * vec_per_rank;
            for (uint64_t idx = tid; idx < total_vec; idx += stride) {
                const uint64_t ci = idx / vec_per_rank;
                const uint64_t v  = idx - ci * vec_per_rank;
                const uint64_t r  = static_cast<uint64_t>(dst_r[ci]);
                const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(r_src[ci]);
                uint4* __restrict__ d4       = reinterpret_cast<uint4*>(dst + r * out_r_stride + chunk_off);
                d4[v] = __ldcv(s4 + v);
            }
        }
        const uint64_t tail_off = vec_per_rank << 4;
        const uint64_t tail_len = chunk_bytes - tail_off;
        if (tail_len > 0ull) {
            const uint64_t total_tail = num_copy * tail_len;
            for (uint64_t idx = tid; idx < total_tail; idx += stride) {
                const uint64_t ci = idx / tail_len;
                const uint64_t j  = idx - ci * tail_len;
                const uint64_t r  = static_cast<uint64_t>(dst_r[ci]);
                dst[r * out_r_stride + chunk_off + tail_off + j] = __ldcv(r_src[ci] + tail_off + j);
            }
        }
    } else {
        const uint64_t total_bytes = num_copy * chunk_bytes;
        for (uint64_t idx = tid; idx < total_bytes; idx += stride) {
            const uint64_t ci = idx / chunk_bytes;
            const uint64_t j  = idx - ci * chunk_bytes;
            const uint64_t r  = static_cast<uint64_t>(dst_r[ci]);
            dst[r * out_r_stride + chunk_off + j] = __ldcv(r_src[ci] + j);
        }
    }
}

// CUDA-side Launch Helper for 1-Factorization Pairwise Direct-MR All-to-All (`ALLTOALL_FP8_1HOP`).
//   - Input `d_in_4q`:  W contiguous destination parts `[dst=0..W-1]` of `quarter_bytes` each (stride `in_rank_stride`).
//   - Output `d_out_4q`: W contiguous source parts `[src=0..W-1]` of `quarter_bytes` each (stride `out_rank_stride`).
//   - Automatically chunks cleanly over `max_chunk_bytes` (default `min(kRingSlotRxBytes, kRingSlotTxBytes / W)`).
//   - Zero self-copy when `d_in_4q == d_out_4q && in_stride == out_stride`; direct GPU HBM self-copy when buffers are disjoint!
//   - Uses `GpuRingDevState` HBM mirror + optional 2-stage 3-slot pipelining + optional wait-warp L2 prefetch!
inline cudaError_t launch_gpu_direct_ring_alltoall_bytes(
    GpuDirectRingControl* d_ctrl,
    GpuRingDevState* d_ds,
    const void* d_in_4q,
    void* d_out_4q,
    size_t quarter_bytes,
    cudaStream_t stream,
    size_t max_chunk_bytes = 0u,
    uint32_t flags = kRingFlagDefault,
    size_t in_rank_stride = 0u,
    size_t out_rank_stride = 0u,
    int comm_blocks = 0,
    bool enable_pipeline_2stage = false,
    const void* pf_ptr0 = nullptr,
    size_t pf_bytes0 = 0u,
    const void* pf_ptr1 = nullptr,
    size_t pf_bytes1 = 0u,
    int world = static_cast<int>(kGpuDirectRingWorldSize)
) {
    if (quarter_bytes == 0u) return cudaSuccess;
    if (!d_ctrl || !d_in_4q || !d_out_4q || !ring_world_supported(world)) return cudaErrorInvalidValue;

    const size_t w_sz = static_cast<size_t>(world);
    const size_t default_cap = ((kRingSlotTxBytes / w_sz) < kRingSlotRxBytes)
        ? (kRingSlotTxBytes / w_sz) : kRingSlotRxBytes;
    // A larger chunk would write behind the slot. The engine never asks for one.
    const size_t chunk_cap = (max_chunk_bytes > 0u && max_chunk_bytes < default_cap) ? max_chunk_bytes : default_cap;
    if (chunk_cap == 0u) return cudaErrorInvalidValue;

    const size_t in_stride  = (in_rank_stride > 0u) ? in_rank_stride : quarter_bytes;
    const size_t out_stride = (out_rank_stride > 0u) ? out_rank_stride : quarter_bytes;
    if (in_stride < quarter_bytes || out_stride < quarter_bytes) return cudaErrorInvalidValue;

    const auto* d_in_u8 = static_cast<const uint8_t*>(d_in_4q);
    auto* d_out_u8      = static_cast<uint8_t*>(d_out_4q);

    const bool exact_inplace = (d_in_u8 == d_out_u8) && (in_stride == out_stride);
    const uintptr_t in_begin  = reinterpret_cast<uintptr_t>(d_in_u8);
    const uintptr_t out_begin = reinterpret_cast<uintptr_t>(d_out_u8);
    const uintptr_t in_span   = static_cast<uintptr_t>(w_sz * in_stride);
    const uintptr_t out_span  = static_cast<uintptr_t>(w_sz * out_stride);
    const bool disjoint_bufs  = !exact_inplace &&
                                ((in_begin + in_span <= out_begin) || (out_begin + out_span <= in_begin));

    const uint32_t skip_self       = exact_inplace ? 1u : 0u;
    const uint32_t skip_self_stage = (exact_inplace || disjoint_bufs) ? 1u : 0u;
    const uint8_t* self_src_for_unpack = disjoint_bufs ? d_in_u8 : nullptr;

    const size_t block_cap = static_cast<size_t>((comm_blocks > 0) ? comm_blocks : 48);
    const size_t num_chunks = (quarter_bytes + chunk_cap - 1u) / chunk_cap;
    const bool pipeline_2stage = enable_pipeline_2stage && (num_chunks >= 2u);
    const bool has_pf = (pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u);

    auto launch_stage_signal = [&](size_t ci) -> cudaError_t {
        const size_t off = ci * chunk_cap;
        const size_t cnt = ((quarter_bytes - off) < chunk_cap) ? (quarter_bytes - off) : chunk_cap;
        const size_t stage_q = (skip_self_stage != 0u) ? (w_sz - 1u) : w_sz;
        const size_t stage_work = ((cnt & 15u) == 0u && (in_stride & 15u) == 0u)
            ? ((stage_q * cnt) >> 4) : (stage_q * cnt);
        size_t sb = (stage_work + 255u) / 256u;
        if (sb < 1u) sb = 1u;
        if (sb > block_cap) sb = block_cap;
        if (d_ds) {
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(d_ctrl, d_ds);
            const cudaError_t cerr = cudaGetLastError();
            if (cerr != cudaSuccess) return cerr;
        }
        ring_dispatch_world(world, [&](auto w) {
            ds41_ring_stage_tx_alltoall_bytes_kernel<decltype(w)::value><<<static_cast<unsigned int>(sb), 256, 0, stream>>>(
                d_ctrl, d_in_u8, static_cast<uint64_t>(cnt),
                static_cast<uint64_t>(in_stride), static_cast<uint64_t>(off),
                skip_self_stage, d_ds);
        });
        {
            const cudaError_t serr = cudaGetLastError();
            if (serr != cudaSuccess) return serr;
        }
        ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP,
            static_cast<uint64_t>(cnt), 1u, flags, d_ds);
        return cudaGetLastError();
    };

    auto launch_wait_unpack = [&](size_t ci, uint64_t seq_lag, bool attach_pf) -> cudaError_t {
        const size_t off = ci * chunk_cap;
        const size_t cnt = ((quarter_bytes - off) < chunk_cap) ? (quarter_bytes - off) : chunk_cap;
        const unsigned int wait_thr = (attach_pf && has_pf) ? 256u : 32u;
        ring_dispatch_world(world, [&](auto w) {
            ds41_ring_wait_peer_flags_1thread_kernel<decltype(w)::value><<<1, wait_thr, 0, stream>>>(
                d_ctrl, static_cast<uint64_t>(cnt), 40000000u, seq_lag, d_ds,
                attach_pf ? pf_ptr0 : nullptr, attach_pf ? pf_bytes0 : 0u,
                attach_pf ? pf_ptr1 : nullptr, attach_pf ? pf_bytes1 : 0u);
        });
        {
            const cudaError_t werr = cudaGetLastError();
            if (werr != cudaSuccess) return werr;
        }
        const size_t unpack_q = (skip_self != 0u) ? (w_sz - 1u) : w_sz;
        const size_t unpack_work = ((cnt & 15u) == 0u && (out_stride & 15u) == 0u)
            ? ((unpack_q * cnt) >> 4) : (unpack_q * cnt);
        size_t ub = (unpack_work + 255u) / 256u;
        if (ub < 1u) ub = 1u;
        if (ub > block_cap) ub = block_cap;
        ring_dispatch_world(world, [&](auto w) {
            ds41_ring_unpack_alltoall_bytes_kernel<decltype(w)::value><<<static_cast<unsigned int>(ub), 256, 0, stream>>>(
                d_ctrl, d_out_u8, static_cast<uint64_t>(cnt),
                static_cast<uint64_t>(out_stride), static_cast<uint64_t>(off),
                seq_lag, skip_self, d_ds, self_src_for_unpack, static_cast<uint64_t>(in_stride));
        });
        return cudaGetLastError();
    };

    if (pipeline_2stage) {
        cudaError_t err = launch_stage_signal(0u);
        if (err != cudaSuccess) return err;
        for (size_t ci = 0u; ci + 1u < num_chunks; ++ci) {
            err = launch_stage_signal(ci + 1u);
            if (err != cudaSuccess) return err;
            err = launch_wait_unpack(ci, 1ull, false);
            if (err != cudaSuccess) return err;
        }
        return launch_wait_unpack(num_chunks - 1u, 0ull, true);
    } else {
        for (size_t ci = 0u; ci < num_chunks; ++ci) {
            cudaError_t err = launch_stage_signal(ci);
            if (err != cudaSuccess) return err;
            err = launch_wait_unpack(ci, 0ull, (ci + 1u == num_chunks));
            if (err != cudaSuccess) return err;
        }
    }

    return cudaSuccess;
}

// ============================================================================
// Fused Zero-Copy Direct-MR 1-Hop Strided Indexer All-to-All
//   Eliminates intermediate HBM `q_tx`/`q_rx` and `tk_tx`/`tk_rx` pack/unpack
//   buffers (-2x HBM traffic, -4 kernel launches per layer!) by staging
//   directly from `(iq_packed, iw)` / `(topk, topk_n)` into Direct-MR `tx_buf`
//   and unpacking directly from Direct-MR `rx_buf` into target buffers!
// ============================================================================

static __global__ void ds41_ring_stage_tx_idx_q_a2a_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const uint4* __restrict__ iq_u4_in,
    const uint4* __restrict__ iw_u4_in,
    uint64_t row_start,
    uint64_t chunk_rows,
    uint32_t skip_self_stage,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    unsigned char* __restrict__ tx_base = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u || !iq_u4_in || !iw_u4_in || chunk_rows == 0ull) return;
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_base   = reinterpret_cast<unsigned char*>(ds->tx_buf[sidx]);
    } else {
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || !iq_u4_in || !iw_u4_in || chunk_rows == 0ull) return;
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_base   = reinterpret_cast<unsigned char*>(slot->dev_tx_buf);
    }

    const uint64_t num_copy = (skip_self_stage != 0u) ? 3ull : 4ull;
    int dst_q[4];
    if (skip_self_stage != 0u) {
        dst_q[0] = ring_peer_rank(self_rank, 0);
        dst_q[1] = ring_peer_rank(self_rank, 1);
        dst_q[2] = ring_peer_rank(self_rank, 2);
        dst_q[3] = self_rank;
    } else {
        dst_q[0] = 0; dst_q[1] = 1; dst_q[2] = 2; dst_q[3] = 3;
    }

    uint4* __restrict__ tx_u4 = reinterpret_cast<uint4*>(tx_base);
    const uint64_t vec_per_q = chunk_rows * kRingIdxQRowU4;
    const uint64_t total_vec = num_copy * vec_per_q;
    const uint64_t tid       = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride    = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total_vec; idx += stride) {
        const uint64_t ci   = idx / vec_per_q;
        const uint64_t rem  = idx - ci * vec_per_q;
        const uint64_t k    = rem / kRingIdxQRowU4;
        const uint64_t col  = rem - k * kRingIdxQRowU4;
        const uint64_t dst  = static_cast<uint64_t>(dst_q[ci]);
        const uint64_t j    = ((row_start + k) << 2) + dst;
        const uint4 v = (col < kRingIdxQIqU4)
            ? iq_u4_in[j * kRingIdxQIqU4 + col]
            : iw_u4_in[j * 8ull + (col - kRingIdxQIqU4)];
        __stcg(tx_u4 + dst * vec_per_q + rem, v);
    }
}

static __global__ void ds41_ring_unpack_idx_q_a2a_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint4* __restrict__ iq_u4_out,
    uint4* __restrict__ iw_u4_out,
    uint64_t q_rows,
    uint64_t row_start,
    uint64_t chunk_rows,
    uint64_t seq_lag,
    const GpuRingDevState* __restrict__ ds = nullptr,
    const uint4* __restrict__ self_iq_u4_in = nullptr,
    const uint4* __restrict__ self_iw_u4_in = nullptr
) {
    int self_rank = 0;
    const uint8_t* tx_ptr  = nullptr;
    const uint8_t* rx0_ptr = nullptr;
    const uint8_t* rx1_ptr = nullptr;
    const uint8_t* rx2_ptr = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u || !iq_u4_out || !iw_u4_out || chunk_rows == 0ull) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_ptr  = ds->tx_buf[sidx];
        rx0_ptr = ds->rx_buf[sidx][0];
        rx1_ptr = ds->rx_buf[sidx][1];
        rx2_ptr = ds->rx_buf[sidx][2];
    } else {
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || !iq_u4_out || !iw_u4_out || chunk_rows == 0ull) return;
        const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_ptr  = slot->dev_tx_buf;
        rx0_ptr = slot->dev_rx_buf[0];
        rx1_ptr = slot->dev_rx_buf[1];
        rx2_ptr = slot->dev_rx_buf[2];
    }

    const uint64_t chunk_bytes = chunk_rows * kRingIdxQRowBytes;
    const uint4* r_src[4];
    r_src[self_rank]                    = reinterpret_cast<const uint4*>(tx_ptr + static_cast<uint64_t>(self_rank) * chunk_bytes);
    r_src[ring_peer_rank(self_rank, 0)] = reinterpret_cast<const uint4*>(rx0_ptr);
    r_src[ring_peer_rank(self_rank, 1)] = reinterpret_cast<const uint4*>(rx1_ptr);
    r_src[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const uint4*>(rx2_ptr);

    const uint64_t vec_per_rank = chunk_rows * kRingIdxQRowU4;
    const uint64_t total_vec    = 4ull * vec_per_rank;
    const uint64_t tid          = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride       = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total_vec; idx += stride) {
        const uint64_t src  = idx / vec_per_rank;
        const uint64_t rem  = idx - src * vec_per_rank;
        const uint64_t k    = rem / kRingIdxQRowU4;
        const uint64_t col  = rem - k * kRingIdxQRowU4;
        uint4 v;
        if (static_cast<int>(src) == self_rank && self_iq_u4_in && self_iw_u4_in) {
            const uint64_t j = ((row_start + k) << 2) + static_cast<uint64_t>(self_rank);
            v = (col < kRingIdxQIqU4)
                ? self_iq_u4_in[j * kRingIdxQIqU4 + col]
                : self_iw_u4_in[j * 8ull + (col - kRingIdxQIqU4)];
        } else {
            v = __ldcv(r_src[src] + rem);
        }
        const uint64_t li = src * q_rows + (row_start + k);
        if (col < kRingIdxQIqU4) {
            iq_u4_out[li * kRingIdxQIqU4 + col] = v;
        } else {
            iw_u4_out[li * 8ull + (col - kRingIdxQIqU4)] = v;
        }
    }
}

static __global__ void ds41_ring_stage_tx_idx_topk_a2a_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    const uint4* __restrict__ topk_u4_in,
    const int32_t* __restrict__ topk_n_in,
    uint64_t q_rows,
    uint64_t row_start,
    uint64_t chunk_rows,
    uint32_t skip_self_stage,
    const GpuRingDevState* __restrict__ ds = nullptr
) {
    int self_rank = 0;
    unsigned char* __restrict__ tx_base = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u || !topk_u4_in || !topk_n_in || chunk_rows == 0ull) return;
        const uint64_t next_seq = ds->gpu_seq_counter + 1ull;
        const uint32_t sidx = ring_slot_index(next_seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_base   = reinterpret_cast<unsigned char*>(ds->tx_buf[sidx]);
    } else {
        const uint64_t next_seq = *reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter) + 1ull;
        GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = ds41_ring_wait_send_credit_device(ctrl, slot, next_seq) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || !topk_u4_in || !topk_n_in || chunk_rows == 0ull) return;
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_base   = reinterpret_cast<unsigned char*>(slot->dev_tx_buf);
    }

    const uint64_t num_copy = (skip_self_stage != 0u) ? 3ull : 4ull;
    int dst_q[4];
    if (skip_self_stage != 0u) {
        dst_q[0] = ring_peer_rank(self_rank, 0);
        dst_q[1] = ring_peer_rank(self_rank, 1);
        dst_q[2] = ring_peer_rank(self_rank, 2);
        dst_q[3] = self_rank;
    } else {
        dst_q[0] = 0; dst_q[1] = 1; dst_q[2] = 2; dst_q[3] = 3;
    }

    uint4* __restrict__ tx_u4 = reinterpret_cast<uint4*>(tx_base);
    const uint64_t vec_per_q = chunk_rows * kRingIdxTopkRowU4;
    const uint64_t total_vec = num_copy * vec_per_q;
    const uint64_t tid       = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride    = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total_vec; idx += stride) {
        const uint64_t ci   = idx / vec_per_q;
        const uint64_t rem  = idx - ci * vec_per_q;
        const uint64_t k    = rem / kRingIdxTopkRowU4;
        const uint64_t col  = rem - k * kRingIdxTopkRowU4;
        const uint64_t dst  = static_cast<uint64_t>(dst_q[ci]);
        const uint64_t li   = dst * q_rows + (row_start + k);
        const uint4 v = (col < 128ull)
            ? topk_u4_in[li * 128ull + col]
            : make_uint4(static_cast<uint32_t>(topk_n_in[li]), 0u, 0u, 0u);
        __stcg(tx_u4 + dst * vec_per_q + rem, v);
    }
}

static __global__ void ds41_ring_unpack_idx_topk_a2a_kernel(
    GpuDirectRingControl* __restrict__ ctrl,
    uint4* __restrict__ topk_u4_out,
    int32_t* __restrict__ topk_n_out,
    uint64_t q_rows,
    uint64_t row_start,
    uint64_t chunk_rows,
    uint64_t seq_lag,
    const GpuRingDevState* __restrict__ ds = nullptr,
    const uint4* __restrict__ self_topk_u4_in = nullptr,
    const int32_t* __restrict__ self_topk_n_in = nullptr
) {
    int self_rank = 0;
    const uint8_t* tx_ptr  = nullptr;
    const uint8_t* rx0_ptr = nullptr;
    const uint8_t* rx1_ptr = nullptr;
    const uint8_t* rx2_ptr = nullptr;
    if (ds) {
        if (ds->fault_cached != 0u || !topk_u4_out || !topk_n_out || chunk_rows == 0ull) return;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_ptr  = ds->tx_buf[sidx];
        rx0_ptr = ds->rx_buf[sidx][0];
        rx1_ptr = ds->rx_buf[sidx][1];
        rx2_ptr = ds->rx_buf[sidx][2];
    } else {
        __shared__ int s_ok;
        if (threadIdx.x == 0) {
            s_ok = (ds41_ring_load_fault_device(ctrl) == 0u) ? 1 : 0;
        }
        __syncthreads();
        if (!s_ok || !topk_u4_out || !topk_n_out || chunk_rows == 0ull) return;
        const uint64_t seq = (*reinterpret_cast<volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const GpuDirectRingSlot* slot = &ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_ptr  = slot->dev_tx_buf;
        rx0_ptr = slot->dev_rx_buf[0];
        rx1_ptr = slot->dev_rx_buf[1];
        rx2_ptr = slot->dev_rx_buf[2];
    }

    const uint64_t chunk_bytes = chunk_rows * kRingIdxTopkRowBytes;
    const uint4* r_src[4];
    r_src[self_rank]                    = reinterpret_cast<const uint4*>(tx_ptr + static_cast<uint64_t>(self_rank) * chunk_bytes);
    r_src[ring_peer_rank(self_rank, 0)] = reinterpret_cast<const uint4*>(rx0_ptr);
    r_src[ring_peer_rank(self_rank, 1)] = reinterpret_cast<const uint4*>(rx1_ptr);
    r_src[ring_peer_rank(self_rank, 2)] = reinterpret_cast<const uint4*>(rx2_ptr);

    const uint64_t vec_per_rank = chunk_rows * kRingIdxTopkRowU4;
    const uint64_t total_vec    = 4ull * vec_per_rank;
    const uint64_t tid          = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride       = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t idx = tid; idx < total_vec; idx += stride) {
        const uint64_t src  = idx / vec_per_rank;
        const uint64_t rem  = idx - src * vec_per_rank;
        const uint64_t k    = rem / kRingIdxTopkRowU4;
        const uint64_t col  = rem - k * kRingIdxTopkRowU4;
        uint4 v;
        if (static_cast<int>(src) == self_rank && self_topk_u4_in && self_topk_n_in) {
            const uint64_t li = static_cast<uint64_t>(self_rank) * q_rows + (row_start + k);
            v = (col < 128ull)
                ? self_topk_u4_in[li * 128ull + col]
                : make_uint4(static_cast<uint32_t>(self_topk_n_in[li]), 0u, 0u, 0u);
        } else {
            v = __ldcv(r_src[src] + rem);
        }
        const uint64_t j = ((row_start + k) << 2) + src;
        if (col < 128ull) {
            topk_u4_out[j * 128ull + col] = v;
        } else {
            topk_n_out[j] = static_cast<int32_t>(v.x);
        }
    }
}

inline cudaError_t launch_gpu_direct_ring_alltoall_idx_q(
    GpuDirectRingControl* d_ctrl,
    GpuRingDevState* d_ds,
    const void* d_iq_in,
    const float* d_iw_in,
    void* d_iq_out,
    float* d_iw_out,
    int m_sp,
    cudaStream_t stream,
    size_t max_chunk_bytes = 0u,
    uint32_t flags = kRingFlagDefault,
    int comm_blocks = 48,
    bool enable_pipeline_2stage = false
) {
    if (m_sp == 0) return cudaSuccess;
    if (!d_ctrl || !d_iq_in || !d_iw_in || !d_iq_out || !d_iw_out || m_sp < 0 || (m_sp & 3) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t q_rows = static_cast<size_t>(m_sp >> 2);
    const size_t rows_cap = ring_row_chunk_rows_cap(kRingIdxQRowBytes, max_chunk_bytes);
    if (rows_cap == 0u) return cudaErrorInvalidValue;

    const size_t num_chunks = (q_rows + rows_cap - 1u) / rows_cap;
    const bool aliasing = (d_iq_in == d_iq_out) || (d_iw_in == d_iw_out);
    // In-place multi-chunk would overwrite unread source rows; fail-closed so caller uses disjoint scratch.
    if (aliasing && num_chunks > 1u) return cudaErrorNotSupported;

    const uint32_t skip_self_stage = aliasing ? 0u : 1u;
    const uint4* self_iq = aliasing ? nullptr : reinterpret_cast<const uint4*>(d_iq_in);
    const uint4* self_iw = aliasing ? nullptr : reinterpret_cast<const uint4*>(d_iw_in);
    const size_t block_cap = static_cast<size_t>((comm_blocks > 0) ? comm_blocks : 48);
    const bool pipeline_2stage = enable_pipeline_2stage && (num_chunks >= 2u);

    auto launch_stage = [&](size_t ci) -> cudaError_t {
        const size_t r0 = ci * rows_cap;
        const size_t cr = ((q_rows - r0) < rows_cap) ? (q_rows - r0) : rows_cap;
        const size_t nbytes = cr * kRingIdxQRowBytes;
        const size_t stage_q = (skip_self_stage != 0u) ? 3u : 4u;
        size_t sb = (stage_q * cr * kRingIdxQRowU4 + 255u) / 256u;
        if (sb < 1u) sb = 1u;
        if (sb > block_cap) sb = block_cap;
        if (d_ds) {
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(d_ctrl, d_ds);
            const cudaError_t cerr = cudaGetLastError();
            if (cerr != cudaSuccess) return cerr;
        }
        ds41_ring_stage_tx_idx_q_a2a_kernel<<<static_cast<unsigned int>(sb), 256, 0, stream>>>(
            d_ctrl, reinterpret_cast<const uint4*>(d_iq_in), reinterpret_cast<const uint4*>(d_iw_in),
            static_cast<uint64_t>(r0), static_cast<uint64_t>(cr), skip_self_stage, d_ds);
        {
            const cudaError_t serr = cudaGetLastError();
            if (serr != cudaSuccess) return serr;
        }
        ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP,
            static_cast<uint64_t>(nbytes), 1u, flags, d_ds);
        return cudaGetLastError();
    };
    auto launch_unpack = [&](size_t ci, uint64_t seq_lag) -> cudaError_t {
        const size_t r0 = ci * rows_cap;
        const size_t cr = ((q_rows - r0) < rows_cap) ? (q_rows - r0) : rows_cap;
        const size_t nbytes = cr * kRingIdxQRowBytes;
        ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, stream>>>(
            d_ctrl, static_cast<uint64_t>(nbytes), 40000000u, seq_lag, d_ds);
        {
            const cudaError_t werr = cudaGetLastError();
            if (werr != cudaSuccess) return werr;
        }
        size_t ub = (4u * cr * kRingIdxQRowU4 + 255u) / 256u;
        if (ub < 1u) ub = 1u;
        if (ub > block_cap) ub = block_cap;
        ds41_ring_unpack_idx_q_a2a_kernel<<<static_cast<unsigned int>(ub), 256, 0, stream>>>(
            d_ctrl, reinterpret_cast<uint4*>(d_iq_out), reinterpret_cast<uint4*>(d_iw_out),
            static_cast<uint64_t>(q_rows), static_cast<uint64_t>(r0), static_cast<uint64_t>(cr),
            seq_lag, d_ds, self_iq, self_iw);
        return cudaGetLastError();
    };

    if (pipeline_2stage) {
        cudaError_t err = launch_stage(0u);
        if (err != cudaSuccess) return err;
        for (size_t ci = 0u; ci + 1u < num_chunks; ++ci) {
            err = launch_stage(ci + 1u);
            if (err != cudaSuccess) return err;
            err = launch_unpack(ci, 1ull);
            if (err != cudaSuccess) return err;
        }
        return launch_unpack(num_chunks - 1u, 0ull);
    } else {
        for (size_t ci = 0u; ci < num_chunks; ++ci) {
            cudaError_t err = launch_stage(ci);
            if (err != cudaSuccess) return err;
            err = launch_unpack(ci, 0ull);
            if (err != cudaSuccess) return err;
        }
    }
    return cudaSuccess;
}

inline cudaError_t launch_gpu_direct_ring_alltoall_idx_topk(
    GpuDirectRingControl* d_ctrl,
    GpuRingDevState* d_ds,
    const int32_t* d_topk_in,
    const int32_t* d_topk_n_in,
    int32_t* d_topk_out,
    int32_t* d_topk_n_out,
    int m_sp,
    cudaStream_t stream,
    size_t max_chunk_bytes = 0u,
    uint32_t flags = kRingFlagDefault,
    int comm_blocks = 48,
    bool enable_pipeline_2stage = false
) {
    if (m_sp == 0) return cudaSuccess;
    if (!d_ctrl || !d_topk_in || !d_topk_n_in || !d_topk_out || !d_topk_n_out || m_sp < 0 || (m_sp & 3) != 0) {
        return cudaErrorInvalidValue;
    }
    const size_t q_rows = static_cast<size_t>(m_sp >> 2);
    const size_t rows_cap = ring_row_chunk_rows_cap(kRingIdxTopkRowBytes, max_chunk_bytes);
    if (rows_cap == 0u) return cudaErrorInvalidValue;

    const size_t num_chunks = (q_rows + rows_cap - 1u) / rows_cap;
    const bool aliasing = (d_topk_in == d_topk_out) || (d_topk_n_in == d_topk_n_out);
    if (aliasing && num_chunks > 1u) return cudaErrorNotSupported;

    const uint32_t skip_self_stage = aliasing ? 0u : 1u;
    const uint4* self_tk = aliasing ? nullptr : reinterpret_cast<const uint4*>(d_topk_in);
    const int32_t* self_tkn = aliasing ? nullptr : d_topk_n_in;
    const size_t block_cap = static_cast<size_t>((comm_blocks > 0) ? comm_blocks : 48);
    const bool pipeline_2stage = enable_pipeline_2stage && (num_chunks >= 2u);

    auto launch_stage = [&](size_t ci) -> cudaError_t {
        const size_t r0 = ci * rows_cap;
        const size_t cr = ((q_rows - r0) < rows_cap) ? (q_rows - r0) : rows_cap;
        const size_t nbytes = cr * kRingIdxTopkRowBytes;
        const size_t stage_q = (skip_self_stage != 0u) ? 3u : 4u;
        size_t sb = (stage_q * cr * kRingIdxTopkRowU4 + 255u) / 256u;
        if (sb < 1u) sb = 1u;
        if (sb > block_cap) sb = block_cap;
        if (d_ds) {
            ds41_ring_wait_send_credit_1thread_kernel<<<1, 32, 0, stream>>>(d_ctrl, d_ds);
            const cudaError_t cerr = cudaGetLastError();
            if (cerr != cudaSuccess) return cerr;
        }
        ds41_ring_stage_tx_idx_topk_a2a_kernel<<<static_cast<unsigned int>(sb), 256, 0, stream>>>(
            d_ctrl, reinterpret_cast<const uint4*>(d_topk_in), d_topk_n_in,
            static_cast<uint64_t>(q_rows), static_cast<uint64_t>(r0), static_cast<uint64_t>(cr),
            skip_self_stage, d_ds);
        {
            const cudaError_t serr = cudaGetLastError();
            if (serr != cudaSuccess) return serr;
        }
        ds41_ring_signal_ready_kernel<<<1, 1, 0, stream>>>(
            d_ctrl, GpuDirectRingOp::ALLTOALL_FP8_1HOP,
            static_cast<uint64_t>(nbytes), 1u, flags, d_ds);
        return cudaGetLastError();
    };
    auto launch_unpack = [&](size_t ci, uint64_t seq_lag) -> cudaError_t {
        const size_t r0 = ci * rows_cap;
        const size_t cr = ((q_rows - r0) < rows_cap) ? (q_rows - r0) : rows_cap;
        const size_t nbytes = cr * kRingIdxTopkRowBytes;
        ds41_ring_wait_peer_flags_1thread_kernel<<<1, 32, 0, stream>>>(
            d_ctrl, static_cast<uint64_t>(nbytes), 40000000u, seq_lag, d_ds);
        {
            const cudaError_t werr = cudaGetLastError();
            if (werr != cudaSuccess) return werr;
        }
        size_t ub = (4u * cr * kRingIdxTopkRowU4 + 255u) / 256u;
        if (ub < 1u) ub = 1u;
        if (ub > block_cap) ub = block_cap;
        ds41_ring_unpack_idx_topk_a2a_kernel<<<static_cast<unsigned int>(ub), 256, 0, stream>>>(
            d_ctrl, reinterpret_cast<uint4*>(d_topk_out), d_topk_n_out,
            static_cast<uint64_t>(q_rows), static_cast<uint64_t>(r0), static_cast<uint64_t>(cr),
            seq_lag, d_ds, self_tk, self_tkn);
        return cudaGetLastError();
    };

    if (pipeline_2stage) {
        cudaError_t err = launch_stage(0u);
        if (err != cudaSuccess) return err;
        for (size_t ci = 0u; ci + 1u < num_chunks; ++ci) {
            err = launch_stage(ci + 1u);
            if (err != cudaSuccess) return err;
            err = launch_unpack(ci, 1ull);
            if (err != cudaSuccess) return err;
        }
        return launch_unpack(num_chunks - 1u, 0ull);
    } else {
        for (size_t ci = 0u; ci < num_chunks; ++ci) {
            cudaError_t err = launch_stage(ci);
            if (err != cudaSuccess) return err;
            err = launch_unpack(ci, 0ull);
            if (err != cudaSuccess) return err;
        }
    }
    return cudaSuccess;
}

// Puts the four-rank kernels into every object that includes this header, launched there or not, as when
// they were plain functions. nvcc's code for a kernel can depend on which others the object holds: without
// this table ds41_ring_wormhole_wait_waves_1warp_kernel changes in ds41_tp4_runtime.o.
[[maybe_unused]] static const void* const kRingKernelsW4[] = {
    reinterpret_cast<const void*>(ds41_ring_wait_bf16ag_1thread_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_reduce4_f32_vec_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_wait_and_reduce4_f32_1cta_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_wait_and_reduce4_f32_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_wait_and_reduce4_bf16_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_unpack_bf16ag_vec_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_wait_and_unpack_bf16ag_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_unpack_allgather_bf16_vec_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_wait_and_unpack_allgather_bf16_1cta_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_wait_and_unpack_allgather_bf16_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_unpack_allgather_bytes_wide_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_wait_one_peer_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_unpack_allgather_bytes_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_reserve_tx_slot_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_stage_prefill_rs_f32_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_wait_ready_1thread_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_wait_ready_band_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_reduce_rs_f32_to_bf16_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_reduce_rs_f32_to_bf16_direct_kernel<4>),
    reinterpret_cast<const void*>(ds41_ring_reduce_rs_f32_to_bf16_direct_band_kernel<4>),
};

#endif // __CUDACC__

} // namespace ds41::comm
