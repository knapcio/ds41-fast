#pragma once

// ============================================================================
// include/ds41_wormhole_roce.hpp — Pass 15O Symmetric 4-Wave Cut-Through /
//   Wormhole RoCE AllReduce Protocol, 320-Col Sub-Quarter Layout & Proxy
//
// Self-contained header (zero edits required to `ds41_gpu_direct_ring.hpp`
// or `gpu_direct_ring.cpp` until final engine wiring):
//   - Partition H = 5120 into 4 Wormhole waves of 1280 columns each
//     (exact multiple of W2 N_CTA=64 [20 tiles/wave] and wo_b=16 [80 CTAs/wave]).
//   - Dual-regime flit transport (100% 0-ULP canonical ((r0+r1)+(r2+r3))):
//       * Low-M Mode  (M <= 8, e.g. C1):
//         Each 1280-col wave is 5..41 KiB (< 64 KiB crossover) -> 1-Hop
//         `ALLREDUCE_F32_1HOP` per wave. Hides Waves 0..2 completely inside W2,
//         exposing only Wave 3's single 1-hop RTT (~9.5-11.5 us)!
//       * High-M Mode (M = 9..96+, e.g. C4..C16):
//         Subdivides each 1280-col wave into 4 symmetric rank-owned 320-col
//         sub-quarters ([0..319]->R0, [320..639]->R1, [640..959]->R2,
//         [960..1279]->R3; zero 3-to-1 CRS812 RX incast!). Event-driven proxy
//         runs per-wave Round-1 FP32 RS -> 0-ULP NEON canonical sum + RNE BF16
//         pack -> Round-2 BF16 AG independently across all 4 waves, hiding 75%
//         of all bytes inside W2!
//   - Zero-copy direct-to-`dev_tx_buf` atomic wave doorbell (`gpu_wave_ready_seq[4]`)
//     + wave-ordered `shared_w2` completion flag (`shared_wave_ready[4]`) keeping
//     `W1W3 -> W2` hardware PDL unbroken!
//   - Env gate: `DS41_WORMHOLE_ROCE=1`.
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_rdma.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__aarch64__) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif

#if defined(__linux__)
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#if defined(__has_include)
#if __has_include(<cuda.h>)
#include <cuda.h>
#define DS41_WH_HAS_CUDA_H 1
#endif
#endif
#endif

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

#define DS41_HAS_WORMHOLE_ROCE 1

namespace ds41::wormhole {

// ============================================================================
// Compile-Time Wormhole Geometry & Policy Constants
// ============================================================================
inline constexpr uint32_t kWormholeWorldSize      = ds41::comm::kGpuDirectRingWorldSize; // 4
inline constexpr uint32_t kWormholePeers          = ds41::comm::kGpuDirectRingPeers;     // 3
inline constexpr uint32_t kWormholeSlots          = ds41::comm::kGpuDirectRingSlots;     // 3
inline constexpr size_t   kWormholeCacheLine      = ds41::comm::kGpuDirectRingCacheLine; // 128
inline constexpr size_t   kWormholePageAlign      = ds41::comm::kGpuDirectRingPageAlign; // 4096

inline constexpr int      kWormholeHiddenSize     = ds41::kHiddenSize;                   // 5120
inline constexpr int      kWormholeNumWaves       = 4;
inline constexpr int      kWormholeWaveCols       = kWormholeHiddenSize / kWormholeNumWaves; // 1280
inline constexpr int      kWormholeSubQuarterCols = kWormholeWaveCols / 4;               // 320
inline constexpr int      kWormholeW2NTilesPerWave = kWormholeWaveCols / 64;             // 20
inline constexpr int      kWormholeW2NTilesPerSubQ = kWormholeSubQuarterCols / 64;       // 5
inline constexpr int      kWormholeWobCtasPerWave  = kWormholeWaveCols / 16;             // 80
inline constexpr int      kWormholeWobCtasPerSubQ  = kWormholeSubQuarterCols / 16;       // 20

inline constexpr int      kWormholeLowMMaxM       = 8;                                   // M <= 8 -> 1-Hop AR per wave (<= 40 KiB/wave)
inline constexpr int      kWormholeHighMMaxM      = static_cast<int>(ds41::comm::kRingWormholeHighMMaxM); // Largest decode batch (192)

static_assert(kWormholeHiddenSize == kWormholeNumWaves * kWormholeWaveCols,
              "Hidden size must divide evenly into 4 waves");
static_assert(kWormholeWaveCols == 4 * kWormholeSubQuarterCols,
              "Wave columns must divide evenly into 4 symmetric rank sub-quarters");
static_assert((kWormholeSubQuarterCols % 64) == 0,
              "320-col sub-quarter must be an exact multiple of W2 N_CTA=64");
static_assert((kWormholeSubQuarterCols % 16) == 0,
              "320-col sub-quarter must be an exact multiple of wo_b 16-col CTA");
static_assert((kWormholeSubQuarterCols % 8) == 0,
              "320-col sub-quarter must be an exact multiple of 8 for 128-bit BF16 vector loads");

// High-M bytes per slot at the largest batch: all of TX, then the FP32 ReduceScatter and BF16
// AllGather halves of each peer RX buffer, and the BF16 quarter this rank keeps in AUX.
static_assert(kWormholeHighMMaxM == ds41::kMaxVerifyRows,
              "Wormhole must cover every verify batch");
static_assert(static_cast<size_t>(kWormholeHighMMaxM) * kWormholeHiddenSize * sizeof(float) <= ds41::comm::kRingSlotTxBytes,
              "High-M TX exceeds the ring slot");
static_assert(static_cast<size_t>(kWormholeHighMMaxM) * kWormholeWaveCols * sizeof(float) <= ds41::comm::kRingSlotRxBytes / 2u,
              "High-M ReduceScatter rows exceed their half of the peer RX buffer");
static_assert(static_cast<size_t>(kWormholeHighMMaxM) * kWormholeWaveCols * sizeof(uint16_t) <= ds41::comm::kRingSlotRxBytes / 2u,
              "High-M AllGather rows exceed their half of the peer RX buffer");
static_assert(static_cast<size_t>(kWormholeHighMMaxM) * kWormholeWaveCols * sizeof(uint16_t) <= ds41::comm::kRingSlotAuxBytes,
              "High-M BF16 quarter exceeds the AUX buffer");

// ============================================================================
// Env Gate (`DS41_WORMHOLE_ROCE=1`) & Dual-Regime Mode Selection
// ============================================================================
inline bool wormhole_roce_enabled_from_str(const char* v) noexcept {
    if (!v || !*v) return false;
    return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
}

// Engine default-ON parser: unset/empty => enabled, explicit 0/false/no => clean opt-out!
inline bool wormhole_roce_default_on_from_str(const char* v) noexcept {
    if (!v || !*v) return true;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
    return true;
}

// Keep the runtime and StartupAgreement on the same opt-in parser.
inline bool lpt_wormhole_asym_from_str(const char* v) noexcept {
    return wormhole_roce_enabled_from_str(v) ||
           (v && (v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N'));
}

inline bool lpt_wormhole_asym_env() noexcept {
    static const bool enabled = lpt_wormhole_asym_from_str(std::getenv("DS41_LPT_WORMHOLE_ASYM"));
    return enabled;
}

// DS41_C1_RDMA_STRIPE (default 0): the routed-MoE AllReduce at 4..8 rows sends columns 0..3839
// (FP32 ReduceScatter + BF16 AllGather) while W2 still computes the last 1280, which follow in one
// FP32 hop. Attention wo_b stays one wave: its wait already prefetches the router weights, and
// all of its tiles finish together. Needs DS41_C1_MOE_PDL_REDASYNC. Same value on every rank.
inline constexpr int kC1StripeMinM = 4; // below, one FP32 hop already carries the whole row
inline constexpr int kC1StripeMaxM = 8;
inline constexpr bool c1_rdma_stripe_from_str(const char* v) noexcept {
    return ds41::parse_bool_with_default(v, false);
}
inline bool c1_rdma_stripe_env() noexcept {
    static const bool enabled = c1_rdma_stripe_from_str(std::getenv("DS41_C1_RDMA_STRIPE"));
    return enabled;
}
inline constexpr bool c1_rdma_stripe_rows(int M, bool enabled) noexcept {
    return enabled && M >= kC1StripeMinM && M <= kC1StripeMaxM;
}
inline constexpr uint64_t c1_rdma_stripe_startup_tag(bool enabled) noexcept {
    return enabled ? 0x5354524950453031ULL : 0ULL; // "STRIPE01"
}

inline bool wormhole_roce_enabled() noexcept {
    static const bool enabled = wormhole_roce_enabled_from_str(std::getenv("DS41_WORMHOLE_ROCE"));
    return enabled;
}

enum class WormholeMode : uint32_t {
    DISABLED              = 0u,
    LOW_M_1HOP_AR         = 1u, // M <= 8: 4 waves x 1280 cols, 1-hop FP32 AR per wave
    HIGH_M_RS_F32_AG_BF16 = 2u, // M >= 9: 4 waves x 4 symmetric 320-col sub-quarters, RS_F32 + AG_BF16 per wave
};

enum class WormholeTxLayout : uint32_t {
    ROW_MAJOR       = 0u, // [M, 5120] row-major (non-wormhole fallback / reference parity)
    WAVE_MAJOR      = 1u, // [4 waves][M][1280] contiguous per wave (Low-M 1-Hop AR)
    WAVE_SUBQ_MAJOR = 2u, // [4 waves][4 owner ranks][M][320] contiguous per (wave, owner) (High-M RS+AG)
};

DS41_RING_HD inline constexpr WormholeMode select_wormhole_mode(
    int M,
    int H,
    bool bf16_ag_exact = true,
    bool enabled = true
) noexcept {
    if (!enabled || M <= 0 || H != kWormholeHiddenSize) {
        return WormholeMode::DISABLED;
    }
    if (M <= kWormholeLowMMaxM || !bf16_ag_exact) {
        return WormholeMode::LOW_M_1HOP_AR;
    }
    return WormholeMode::HIGH_M_RS_F32_AG_BF16;
}

DS41_RING_HD inline constexpr WormholeTxLayout wormhole_layout_for_mode(WormholeMode mode) noexcept {
    switch (mode) {
        case WormholeMode::LOW_M_1HOP_AR:         return WormholeTxLayout::WAVE_MAJOR;
        case WormholeMode::HIGH_M_RS_F32_AG_BF16: return WormholeTxLayout::WAVE_SUBQ_MAJOR;
        case WormholeMode::DISABLED:
        default:                                  return WormholeTxLayout::ROW_MAJOR;
    }
}

// ============================================================================
// Exact Host+Device Contiguous Wave / Sub-Quarter Address Mapping
//   Bijective on [0, M * 5120) and 16B-aligned for every 4-float / 8-bf16 vector!
// ============================================================================
DS41_RING_HD inline constexpr int wormhole_col_to_wave(int col) noexcept {
    return col / kWormholeWaveCols;
}

DS41_RING_HD inline constexpr int wormhole_col_to_subq(int col) noexcept {
    return (col - (col / kWormholeWaveCols) * kWormholeWaveCols) / kWormholeSubQuarterCols;
}

DS41_RING_HD inline constexpr size_t wormhole_wave_elems_low_m(int M) noexcept {
    return static_cast<size_t>(M) * static_cast<size_t>(kWormholeWaveCols);
}

DS41_RING_HD inline constexpr size_t wormhole_wave_bytes_low_m(int M) noexcept {
    return wormhole_wave_elems_low_m(M) * sizeof(float);
}

DS41_RING_HD inline constexpr size_t wormhole_subq_elems(int M) noexcept {
    return static_cast<size_t>(M) * static_cast<size_t>(kWormholeSubQuarterCols);
}

DS41_RING_HD inline constexpr size_t wormhole_subq_f32_bytes(int M) noexcept {
    return wormhole_subq_elems(M) * sizeof(float);
}

DS41_RING_HD inline constexpr size_t wormhole_subq_bf16_bytes(int M) noexcept {
    return wormhole_subq_elems(M) * sizeof(uint16_t);
}

DS41_RING_HD inline constexpr size_t wormhole_r1_rx_base_off(size_t rx_capacity_bytes) noexcept {
    return (rx_capacity_bytes / 2u) & ~static_cast<size_t>(127u);
}

// Low-M wave-major TX/RX FP32 element offset:
//   wave w occupies [w * M * 1280, (w + 1) * M * 1280)
DS41_RING_HD inline constexpr size_t wormhole_tx_index_low_m(int M, int tok, int col) noexcept {
    const int w = col / kWormholeWaveCols;
    const int c_in_w = col - w * kWormholeWaveCols;
    return static_cast<size_t>(w) * static_cast<size_t>(M) * static_cast<size_t>(kWormholeWaveCols) +
           static_cast<size_t>(tok) * static_cast<size_t>(kWormholeWaveCols) +
           static_cast<size_t>(c_in_w);
}

// High-M wave-then-subquarter TX FP32 element offset:
//   (wave w, owner rank q) occupies [(w*4 + q) * M * 320, (w*4 + q + 1) * M * 320)
DS41_RING_HD inline constexpr size_t wormhole_tx_index_high_m(int M, int tok, int col) noexcept {
    const int w = col / kWormholeWaveCols;
    const int rem = col - w * kWormholeWaveCols;
    const int q = rem / kWormholeSubQuarterCols;
    const int c_in_q = rem - q * kWormholeSubQuarterCols;
    return static_cast<size_t>(w * 4 + q) * static_cast<size_t>(M) * static_cast<size_t>(kWormholeSubQuarterCols) +
           static_cast<size_t>(tok) * static_cast<size_t>(kWormholeSubQuarterCols) +
           static_cast<size_t>(c_in_q);
}

// High-M Round-1 RX (FP32) and Round-2 AUX/RX (BF16) element offset within rank q's buffer:
//   wave w occupies [w * M * 320, (w + 1) * M * 320)
DS41_RING_HD inline constexpr size_t wormhole_subq_buf_index(int M, int tok, int w, int c_in_q) noexcept {
    return static_cast<size_t>(w) * static_cast<size_t>(M) * static_cast<size_t>(kWormholeSubQuarterCols) +
           static_cast<size_t>(tok) * static_cast<size_t>(kWormholeSubQuarterCols) +
           static_cast<size_t>(c_in_q);
}

template <WormholeTxLayout LAYOUT>
DS41_RING_HD inline constexpr size_t wormhole_tx_index(int M, int N, int tok, int col) noexcept {
    if constexpr (LAYOUT == WormholeTxLayout::WAVE_MAJOR) {
        return wormhole_tx_index_low_m(M, tok, col);
    } else if constexpr (LAYOUT == WormholeTxLayout::WAVE_SUBQ_MAJOR) {
        return wormhole_tx_index_high_m(M, tok, col);
    } else {
        return static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(col);
    }
}

DS41_RING_HD inline constexpr uint32_t wormhole_slot_index(uint64_t seq, uint64_t initial_seq = 0ull) noexcept {
    return static_cast<uint32_t>(((seq - initial_seq) - 1ull) % static_cast<uint64_t>(kWormholeSlots));
}

// ============================================================================
// Cache-Line-Isolated 4-Wave Control, Slot, DevState & Shared-W2 Sync Structs
// ============================================================================
struct alignas(kWormholeCacheLine) WormholeFlagLine {
    uint64_t seq;
};
static_assert(sizeof(WormholeFlagLine) == kWormholeCacheLine,
              "WormholeFlagLine must occupy exactly one 128-byte cache line");
static_assert(std::is_standard_layout<WormholeFlagLine>::value,
              "WormholeFlagLine must be standard-layout");

struct alignas(kWormholeCacheLine) WormholeSlot {
    // 4 isolated GPU -> CPU proxy wave doorbells (zero false sharing across waves!)
    alignas(kWormholeCacheLine) WormholeFlagLine gpu_wave_ready_seq[kWormholeNumWaves];

    // Legacy / fallback completion doorbell & status
    alignas(kWormholeCacheLine) uint64_t cpu_done_seq;
    uint32_t status;
    uint32_t last_wire_rounds;

    // CPU proxy -> GPU slot send-credit release (Direct-MR):
    // advanced ONLY after ALL 4 waves' outbound RDMA_WRITEs retire on local NIC!
    alignas(kWormholeCacheLine) uint64_t send_done_seq;

    // CPU proxy -> local GPU per-wave BF16 aux_buf readiness (High-M mode)
    alignas(kWormholeCacheLine) WormholeFlagLine local_wave_aux_ready_seq[kWormholeNumWaves];

    // Descriptor written by `begin_op` BEFORE producer W2/wo_b writes any wave
    alignas(kWormholeCacheLine) WormholeMode mode;
    uint32_t flags;
    uint32_t M;
    uint32_t H;
    uint64_t armed_seq;

    // Host-virtual payload pointers (CPU proxy + RDMA MR registration)
    uint8_t* tx_buf;
    uint8_t* rx_buf[kWormholePeers];
    uint8_t* aux_buf;

    // Device-visible payload pointers
    uint8_t* dev_tx_buf;
    uint8_t* dev_rx_buf[kWormholePeers];
    uint8_t* dev_aux_buf;

    // Capacities
    size_t tx_capacity_bytes;
    size_t rx_capacity_bytes;
    size_t aux_capacity_bytes;

    // Isolated per-(peer, wave, rail) NIC-written inline completion flags:
    //   - peer_wave_rx_flag[pidx][w][rail]:    Low-M 1-Hop AR & High-M Round-2 BF16 AG
    //   - peer_wave_rx_flag_r1[pidx][w][rail]: High-M Round-1 FP32 ReduceScatter
    alignas(kWormholeCacheLine) WormholeFlagLine peer_wave_rx_flag[kWormholePeers][kWormholeNumWaves][2];
    alignas(kWormholeCacheLine) WormholeFlagLine peer_wave_rx_flag_r1[kWormholePeers][kWormholeNumWaves][2];
};

static_assert(alignof(WormholeSlot) == kWormholeCacheLine,
              "WormholeSlot must be 128-byte aligned");
static_assert(std::is_standard_layout<WormholeSlot>::value,
              "WormholeSlot must be standard-layout for CUDA device sharing");

struct alignas(kWormholeCacheLine) WormholeControl {
    alignas(kWormholeCacheLine) uint64_t gpu_seq_counter;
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
    WormholeSlot slots[kWormholeSlots];
};

static_assert(alignof(WormholeControl) == kWormholeCacheLine,
              "WormholeControl must be 128-byte aligned");
static_assert(std::is_standard_layout<WormholeControl>::value,
              "WormholeControl must be standard-layout for CUDA device sharing");

// GPU-HBM mirror of hot Wormhole metadata & slot pointers (zero HOST_NUMA reads
// in multi-CTA W2 / wo_b / unpack kernels!).
struct alignas(64) WormholeDevState {
    uint64_t gpu_seq_counter;
    uint64_t initial_seq;
    uint64_t active_seq;
    uint32_t self_rank;
    uint32_t fault_cached;
    uint32_t active_slot_idx;
    uint32_t active_mode;
    uint32_t active_M;
    uint32_t active_H;
    uint32_t active_flags;
    uint32_t direct_mr_enabled; // 0xFFFFFFFFu => lazy-populated from ctrl
    uint32_t rsbal_enabled;
    uint64_t rsbal_min_bytes;
    uint64_t rx_capacity_bytes;
    uint8_t* tx_buf[kWormholeSlots];
    uint8_t* rx_buf[kWormholeSlots][kWormholePeers];
    uint8_t* aux_buf[kWormholeSlots];
    uint32_t slot_mode[kWormholeSlots];
    uint32_t slot_M[kWormholeSlots];
    uint32_t slot_flags[kWormholeSlots];
};

static_assert(alignof(WormholeDevState) == 64u, "WormholeDevState must be 64B aligned");
static_assert(std::is_standard_layout<WormholeDevState>::value,
              "WormholeDevState must be standard-layout");

// GPU-HBM self-resetting / monotonic wave synchronization for `W2`, `wo_b`, and
// wave-ordered `shared_w2` (eliminates `cudaStreamWaitEvent(ev_shared_done_)`
// so `W1W3 -> W2` hardware PDL remains 100% unbroken across all 40 layers!).
// Zero-initialize ONCE at allocation; 100% CUDA-Graph replay safe!
struct alignas(64) WormholeSharedWaveSync {
    uint32_t shared_wave_ready[kWormholeNumWaves]; // Monotonic epoch incremented by shared_w2 wave finisher
    uint32_t shared_wave_ctas[kWormholeNumWaves];  // Self-resetting CTA counter inside shared_w2
    uint32_t w2_wave_done[kWormholeNumWaves];      // Self-resetting slot-5 completion counter inside W2
    uint32_t w2_shared_epoch[kWormholeNumWaves];   // Monotonic expected epoch advanced by W2 wave finisher
    uint32_t wob_wave_done[kWormholeNumWaves];     // Self-resetting CTA completion counter inside wo_b
    // Pass 17D: Self-resetting arrival counters for Direct-MR 1-Wave, 2-Wave LPT-1K Wormhole, and Direct-MR QKV AG!
    uint32_t direct_mr_cta_done;                   // Self-resetting last-CTA counter for 1-wave Direct-MR wo_b
    uint32_t qkv_direct_mr_cta_done;               // Self-resetting last-CTA counter for Direct-MR QKV AG
    uint32_t lpt_wh_wave_done[2];                  // Self-resetting finalized-tile counters for 2-wave LPT-1K Wormhole
};

static_assert(alignof(WormholeSharedWaveSync) == 64u, "WormholeSharedWaveSync must be 64B aligned");
static_assert(std::is_standard_layout<WormholeSharedWaveSync>::value,
              "WormholeSharedWaveSync must be standard-layout");

// Pass 15Q / 17D-A: Lightweight POD epilogue sink passed by value to decode `wo_b` (p12 & Z2B)
// and `shared_w2` (p12 & Z2B). Zero K-loop register overhead when null!
//   - 4-Wave Wormhole mode (`ring_ctrl != nullptr && !direct_mr_1wave`): writes `tx_layout` to
//     `ring_ds->tx_buf[active_slot_idx]` and signals per-wave `gpu_wave_ready_seq[0..3]`.
//   - 1-Wave Direct-MR mode (`direct_mr_1wave == true`): waits HBM-cached send credit, writes
//     row-major `[M, H]` FP32 directly into rotating `ring_ds->tx_buf[sidx]`, and last CTA
//     signals `ds41_ring_signal_ready_device(ring_ctrl, direct_mr_op, M*H, 4, direct_mr_flags, ring_ds, true)`.
struct WormholeEpilogueSink {
    ds41::comm::GpuDirectRingControl*  ring_ctrl       = nullptr;
    ds41::comm::GpuRingDevState*       ring_ds         = nullptr;
    WormholeSharedWaveSync*            wave_sync       = nullptr;
    WormholeTxLayout                   tx_layout       = WormholeTxLayout::ROW_MAJOR;
    ds41::comm::GpuDirectRingOp        direct_mr_op    = ds41::comm::GpuDirectRingOp::NONE;
    uint32_t                           direct_mr_flags = 0u;
    bool                               direct_mr_1wave = false;
};
static_assert(std::is_standard_layout<WormholeEpilogueSink>::value,
              "WormholeEpilogueSink must be standard-layout");

// ============================================================================
// Exact 0-ULP Canonical 4-Way FP32 Sum -> RNE BF16 Pack (ARM64 NEON + Scalar)
// Bit-identical to `ds41_ring_add4_f32_to_bf16_rn` & CUDA `__float2bfloat16_rn`!
// ============================================================================
inline void wormhole_add4_f32_to_bf16_rn(
    const float* r0,
    const float* r1,
    const float* r2,
    const float* r3,
    uint16_t* __restrict__ dst,
    size_t n
) noexcept {
    size_t i = 0u;
#if defined(__aarch64__) && !defined(__CUDACC__) && \
    (!defined(__BYTE_ORDER__) || (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
    const uint32x4_t v_inf_x2 = vdupq_n_u32(0xFF000000u);
    const uint32x4_t v_bias   = vdupq_n_u32(0x7FFFu);
    const uint32x4_t v_one    = vdupq_n_u32(1u);
    const uint16x8_t v_qnan   = vdupq_n_u16(0x7FFFu);

    for (; i + 16u <= n; i += 16u) {
        const float32x4_t s0 = vaddq_f32(
            vaddq_f32(vld1q_f32(r0 + i),       vld1q_f32(r1 + i)),
            vaddq_f32(vld1q_f32(r2 + i),       vld1q_f32(r3 + i)));
        const float32x4_t s1 = vaddq_f32(
            vaddq_f32(vld1q_f32(r0 + i + 4u),  vld1q_f32(r1 + i + 4u)),
            vaddq_f32(vld1q_f32(r2 + i + 4u),  vld1q_f32(r3 + i + 4u)));
        const float32x4_t s2 = vaddq_f32(
            vaddq_f32(vld1q_f32(r0 + i + 8u),  vld1q_f32(r1 + i + 8u)),
            vaddq_f32(vld1q_f32(r2 + i + 8u),  vld1q_f32(r3 + i + 8u)));
        const float32x4_t s3 = vaddq_f32(
            vaddq_f32(vld1q_f32(r0 + i + 12u), vld1q_f32(r1 + i + 12u)),
            vaddq_f32(vld1q_f32(r2 + i + 12u), vld1q_f32(r3 + i + 12u)));

        const uint32x4_t u0 = vreinterpretq_u32_f32(s0);
        const uint32x4_t u1 = vreinterpretq_u32_f32(s1);
        const uint32x4_t u2 = vreinterpretq_u32_f32(s2);
        const uint32x4_t u3 = vreinterpretq_u32_f32(s3);

        const uint32x4_t nan0 = vcgtq_u32(vaddq_u32(u0, u0), v_inf_x2);
        const uint32x4_t nan1 = vcgtq_u32(vaddq_u32(u1, u1), v_inf_x2);
        const uint32x4_t nan2 = vcgtq_u32(vaddq_u32(u2, u2), v_inf_x2);
        const uint32x4_t nan3 = vcgtq_u32(vaddq_u32(u3, u3), v_inf_x2);

        const uint32x4_t ru0 = vaddq_u32(vaddq_u32(u0, v_bias), vandq_u32(vshrq_n_u32(u0, 16), v_one));
        const uint32x4_t ru1 = vaddq_u32(vaddq_u32(u1, v_bias), vandq_u32(vshrq_n_u32(u1, 16), v_one));
        const uint32x4_t ru2 = vaddq_u32(vaddq_u32(u2, v_bias), vandq_u32(vshrq_n_u32(u2, 16), v_one));
        const uint32x4_t ru3 = vaddq_u32(vaddq_u32(u3, v_bias), vandq_u32(vshrq_n_u32(u3, 16), v_one));

        const uint16x8_t b01 = vuzp2q_u16(vreinterpretq_u16_u32(ru0), vreinterpretq_u16_u32(ru1));
        const uint16x8_t b23 = vuzp2q_u16(vreinterpretq_u16_u32(ru2), vreinterpretq_u16_u32(ru3));
        const uint16x8_t n01 = vuzp2q_u16(vreinterpretq_u16_u32(nan0), vreinterpretq_u16_u32(nan1));
        const uint16x8_t n23 = vuzp2q_u16(vreinterpretq_u16_u32(nan2), vreinterpretq_u16_u32(nan3));

        vst1q_u16(dst + i,      vbslq_u16(n01, v_qnan, b01));
        vst1q_u16(dst + i + 8u, vbslq_u16(n23, v_qnan, b23));
    }
#endif
    for (; i < n; ++i) {
        const float s01 = r0[i] + r1[i];
        const float s23 = r2[i] + r3[i];
        dst[i] = ds41::comm::float_to_bf16_rn(s01 + s23);
    }
}

// ============================================================================
// WormholeSlabAllocator: Single Contiguous Coherent 4K-Aligned Slab Allocator
// ============================================================================
struct WormholeSlabConfig {
    int      rank                   = 0;
    int      world_size             = static_cast<int>(kWormholeWorldSize);
    size_t   slot_tx_bytes          = 4u * 1024u * 1024u; // Covers M up to 192 FP32 (3.93 MiB)
    size_t   slot_rx_bytes          = 4u * 1024u * 1024u; // 2 MiB R1 upper + 2 MiB R2 lower
    size_t   slot_aux_bytes         = 1u * 1024u * 1024u; // Own BF16 sub-quarters across 4 waves
    uint64_t initial_seq            = 0ull;
    bool     prefer_cuda_mapped     = true;
};

namespace detail {

inline size_t wh_align_up(size_t val, size_t align) noexcept {
    if (align == 0u) return val;
    const size_t rem = val % align;
    return (rem == 0u) ? val : (val + (align - rem));
}

inline uint64_t wh_fnv1a_mix(uint64_t h, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFull;
        h *= 1099511628211ull;
    }
    return h;
}

inline uint64_t wh_encode_wr_id(uint32_t slot_idx, uint64_t seq) noexcept {
    return (static_cast<uint64_t>(slot_idx & 0x3u) << 60) | (seq & 0x0FFFFFFFFFFFFFFFull);
}

inline uint32_t wh_decode_wr_slot(uint64_t wr_id) noexcept {
    return static_cast<uint32_t>((wr_id >> 60) & 0x3ull);
}

inline uint64_t wh_decode_wr_seq(uint64_t wr_id) noexcept {
    return wr_id & 0x0FFFFFFFFFFFFFFFull;
}

} // namespace detail

class WormholeSlabAllocator {
public:
    WormholeSlabAllocator() = default;
    ~WormholeSlabAllocator() { release(); }

    WormholeSlabAllocator(const WormholeSlabAllocator&) = delete;
    WormholeSlabAllocator& operator=(const WormholeSlabAllocator&) = delete;

    bool allocate(const WormholeSlabConfig& cfg) {
        release();
        if (cfg.rank < 0 || cfg.rank >= static_cast<int>(kWormholeWorldSize) ||
            cfg.world_size != static_cast<int>(kWormholeWorldSize)) {
            return false;
        }
        if (cfg.slot_tx_bytes == 0u || cfg.slot_rx_bytes == 0u || cfg.slot_aux_bytes == 0u) {
            return false;
        }

        const size_t ctrl_bytes = detail::wh_align_up(sizeof(WormholeControl), kWormholePageAlign);
        const size_t tx_bytes   = detail::wh_align_up(cfg.slot_tx_bytes, kWormholePageAlign);
        const size_t rx_bytes   = detail::wh_align_up(cfg.slot_rx_bytes, kWormholePageAlign);
        const size_t aux_bytes  = detail::wh_align_up(cfg.slot_aux_bytes, kWormholePageAlign);
        const size_t per_slot   = tx_bytes + static_cast<size_t>(kWormholePeers) * rx_bytes + aux_bytes;
        const size_t total      = ctrl_bytes + static_cast<size_t>(kWormholeSlots) * per_slot;

#if defined(__linux__) && defined(__CUDACC__) && defined(DS41_WH_HAS_CUDA_H) && defined(CUDA_VERSION) && (CUDA_VERSION >= 12020)
        if (cfg.prefer_cuda_mapped) {
            void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (lib) {
                using FnGran = CUresult (*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
                using FnCre  = CUresult (*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
                using FnRes  = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
                using FnMap  = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
                using FnAcc  = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
                using FnUnm  = CUresult (*)(CUdeviceptr, size_t);
                using FnRel  = CUresult (*)(CUmemGenericAllocationHandle);
                using FnFre  = CUresult (*)(CUdeviceptr, size_t);
                auto f_gran = reinterpret_cast<FnGran>(::dlsym(lib, "cuMemGetAllocationGranularity"));
                auto f_cre  = reinterpret_cast<FnCre>(::dlsym(lib, "cuMemCreate"));
                auto f_res  = reinterpret_cast<FnRes>(::dlsym(lib, "cuMemAddressReserve"));
                auto f_map  = reinterpret_cast<FnMap>(::dlsym(lib, "cuMemMap"));
                auto f_acc  = reinterpret_cast<FnAcc>(::dlsym(lib, "cuMemSetAccess"));
                auto f_unm  = reinterpret_cast<FnUnm>(::dlsym(lib, "cuMemUnmap"));
                auto f_rel  = reinterpret_cast<FnRel>(::dlsym(lib, "cuMemRelease"));
                auto f_fre  = reinterpret_cast<FnFre>(::dlsym(lib, "cuMemAddressFree"));
                if (f_gran && f_cre && f_res && f_map && f_acc && f_unm && f_rel && f_fre) {
                    int numa_id = 0;
                    int q_numa = -1;
                    if (cudaDeviceGetAttribute(&q_numa, cudaDevAttrHostNumaId, 0) == cudaSuccess && q_numa >= 0) {
                        numa_id = q_numa;
                    }
                    CUmemAllocationProp prop{};
                    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
                    prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
                    prop.location.id = numa_id;
                    size_t gran = 0u;
                    if (f_gran(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && gran > 0u) {
                        const size_t aligned = detail::wh_align_up(total, gran);
                        CUmemGenericAllocationHandle handle = 0;
                        CUdeviceptr dptr = 0;
                        if (f_cre(&handle, aligned, &prop, 0ull) == CUDA_SUCCESS) {
                            if (f_res(&dptr, aligned, gran, 0, 0ull) == CUDA_SUCCESS) {
                                if (f_map(dptr, aligned, 0u, handle, 0ull) == CUDA_SUCCESS) {
                                    CUmemAccessDesc descs[2]{};
                                    descs[0].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
                                    descs[0].location.id   = numa_id;
                                    descs[0].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                                    descs[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                                    descs[1].location.id   = 0;
                                    descs[1].flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                                    CUresult sr = f_acc(dptr, aligned, descs, 2u);
                                    if (sr != CUDA_SUCCESS) {
                                        descs[0].location.type = CU_MEM_LOCATION_TYPE_HOST;
                                        descs[0].location.id   = 0;
                                        sr = f_acc(dptr, aligned, descs, 2u);
                                    }
                                    if (sr == CUDA_SUCCESS) {
                                        host_ptr_      = reinterpret_cast<void*>(static_cast<uintptr_t>(dptr));
                                        dev_ptr_       = host_ptr_;
                                        vmm_handle_    = static_cast<uint64_t>(handle);
                                        vmm_aligned_   = aligned;
                                        alloc_backend_ = ds41::comm::RingAllocBackend::CU_MEM_HOST_NUMA;
                                        cuda_mapped_   = true;
                                    } else {
                                        (void)f_unm(dptr, aligned);
                                    }
                                }
                                if (!host_ptr_) (void)f_fre(dptr, aligned);
                            }
                            if (!host_ptr_) (void)f_rel(handle);
                        }
                    }
                }
            }
        }
#endif
#ifdef __CUDACC__
        if (!host_ptr_ && cfg.prefer_cuda_mapped) {
            void* hptr = nullptr;
            if (cudaHostAlloc(&hptr, total, cudaHostAllocMapped) == cudaSuccess && hptr != nullptr) {
                void* dptr = nullptr;
                if (cudaHostGetDevicePointer(&dptr, hptr, 0) == cudaSuccess && dptr != nullptr) {
                    host_ptr_      = hptr;
                    dev_ptr_       = dptr;
                    alloc_backend_ = ds41::comm::RingAllocBackend::CUDA_HOST_MAPPED;
                    cuda_mapped_   = true;
                } else {
                    cudaFreeHost(hptr);
                }
            }
        }
#endif
        if (!host_ptr_) {
            void* p = nullptr;
            if (::posix_memalign(&p, kWormholePageAlign, total) != 0 || !p) {
                return false;
            }
            host_ptr_      = p;
            dev_ptr_       = p;
            alloc_backend_ = ds41::comm::RingAllocBackend::POSIX_MEMALIGN;
            cuda_mapped_   = false;
        }

        total_bytes_ = total;
        std::memset(host_ptr_, 0, total_bytes_);

        ctrl_host_ = reinterpret_cast<WormholeControl*>(host_ptr_);
        ctrl_dev_  = reinterpret_cast<WormholeControl*>(dev_ptr_);
        ctrl_host_->gpu_seq_counter   = cfg.initial_seq;
        ctrl_host_->initial_seq       = cfg.initial_seq;
        ctrl_host_->self_rank         = static_cast<uint32_t>(cfg.rank);
        ctrl_host_->world_size        = kWormholeWorldSize;
        ctrl_host_->num_slots         = kWormholeSlots;
        ctrl_host_->fault             = 0u;
        ctrl_host_->direct_mr_enabled = 0u;
        ctrl_host_->rsbal_enabled     = 1u;
        ctrl_host_->rsbal_min_bytes   = ds41::comm::kGpuDirectRingRsbalMinBytes;
        ctrl_host_->slab_bytes        = total_bytes_;

        uint64_t cksum = 14695981039346656037ull;
        cksum = detail::wh_fnv1a_mix(cksum, static_cast<uint64_t>(total_bytes_));
        cksum = detail::wh_fnv1a_mix(cksum, static_cast<uint64_t>(sizeof(WormholeControl)));

        auto* hbase = reinterpret_cast<uint8_t*>(host_ptr_);
        auto* dbase = reinterpret_cast<uint8_t*>(dev_ptr_);
        size_t off = ctrl_bytes;

        for (uint32_t s = 0u; s < kWormholeSlots; ++s) {
            WormholeSlot& sl = ctrl_host_->slots[s];
            for (int w = 0; w < kWormholeNumWaves; ++w) {
                sl.gpu_wave_ready_seq[w].seq       = cfg.initial_seq;
                sl.local_wave_aux_ready_seq[w].seq = cfg.initial_seq;
            }
            sl.cpu_done_seq  = cfg.initial_seq;
            sl.send_done_seq = cfg.initial_seq;
            sl.armed_seq     = cfg.initial_seq;
            sl.status        = ds41::comm::kRingStatusOk;

            sl.tx_buf            = hbase + off;
            sl.dev_tx_buf        = dbase + off;
            sl.tx_capacity_bytes = tx_bytes;
            cksum = detail::wh_fnv1a_mix(cksum, static_cast<uint64_t>(off));
            off += tx_bytes;

            for (uint32_t k = 0u; k < kWormholePeers; ++k) {
                sl.rx_buf[k]     = hbase + off;
                sl.dev_rx_buf[k] = dbase + off;
                cksum = detail::wh_fnv1a_mix(cksum, static_cast<uint64_t>(off));
                off += rx_bytes;
                for (int w = 0; w < kWormholeNumWaves; ++w) {
                    sl.peer_wave_rx_flag[k][w][0].seq    = cfg.initial_seq;
                    sl.peer_wave_rx_flag[k][w][1].seq    = cfg.initial_seq;
                    sl.peer_wave_rx_flag_r1[k][w][0].seq = cfg.initial_seq;
                    sl.peer_wave_rx_flag_r1[k][w][1].seq = cfg.initial_seq;
                }
            }
            sl.rx_capacity_bytes = rx_bytes;

            sl.aux_buf            = hbase + off;
            sl.dev_aux_buf        = dbase + off;
            sl.aux_capacity_bytes = aux_bytes;
            cksum = detail::wh_fnv1a_mix(cksum, static_cast<uint64_t>(off));
            off += aux_bytes;
        }
        ctrl_host_->layout_checksum = cksum;

#ifdef __CUDACC__
        if (cuda_mapped_) {
            if (cudaMalloc(&dev_state_, sizeof(WormholeDevState)) == cudaSuccess) {
                (void)sync_dev_state();
            }
        }
#endif
        return true;
    }

    bool sync_dev_state() noexcept {
#ifdef __CUDACC__
        if (!ctrl_host_ || !dev_state_) return false;
        WormholeDevState h{};
        h.gpu_seq_counter   = ctrl_host_->gpu_seq_counter;
        h.initial_seq       = ctrl_host_->initial_seq;
        h.active_seq        = ctrl_host_->gpu_seq_counter;
        h.self_rank         = ctrl_host_->self_rank;
        h.fault_cached      = ctrl_host_->fault;
        h.direct_mr_enabled = ctrl_host_->direct_mr_enabled;
        h.rsbal_enabled     = ctrl_host_->rsbal_enabled;
        h.rsbal_min_bytes   = ctrl_host_->rsbal_min_bytes;
        h.rx_capacity_bytes = ctrl_host_->slots[0].rx_capacity_bytes;
        for (uint32_t s = 0u; s < kWormholeSlots; ++s) {
            h.tx_buf[s]  = ctrl_host_->slots[s].dev_tx_buf;
            h.aux_buf[s] = ctrl_host_->slots[s].dev_aux_buf;
            for (uint32_t k = 0u; k < kWormholePeers; ++k) {
                h.rx_buf[s][k] = ctrl_host_->slots[s].dev_rx_buf[k];
            }
        }
        return cudaMemcpy(dev_state_, &h, sizeof(h), cudaMemcpyHostToDevice) == cudaSuccess;
#else
        return true;
#endif
    }

    void release() noexcept {
#ifdef __CUDACC__
        if (dev_state_) {
            cudaFree(dev_state_);
            dev_state_ = nullptr;
        }
#endif
        if (host_ptr_) {
#if defined(__linux__) && defined(__CUDACC__) && defined(DS41_WH_HAS_CUDA_H) && defined(CUDA_VERSION) && (CUDA_VERSION >= 12020)
            if (alloc_backend_ == ds41::comm::RingAllocBackend::CU_MEM_HOST_NUMA) {
                void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (lib) {
                    using FnUnm = CUresult (*)(CUdeviceptr, size_t);
                    using FnRel = CUresult (*)(CUmemGenericAllocationHandle);
                    using FnFre = CUresult (*)(CUdeviceptr, size_t);
                    auto f_unm = reinterpret_cast<FnUnm>(::dlsym(lib, "cuMemUnmap"));
                    auto f_rel = reinterpret_cast<FnRel>(::dlsym(lib, "cuMemRelease"));
                    auto f_fre = reinterpret_cast<FnFre>(::dlsym(lib, "cuMemAddressFree"));
                    const CUdeviceptr dptr = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(host_ptr_));
                    if (f_unm) (void)f_unm(dptr, vmm_aligned_);
                    if (f_fre) (void)f_fre(dptr, vmm_aligned_);
                    if (f_rel) (void)f_rel(static_cast<CUmemGenericAllocationHandle>(vmm_handle_));
                }
            } else
#endif
            if (alloc_backend_ == ds41::comm::RingAllocBackend::CUDA_HOST_MAPPED) {
#ifdef __CUDACC__
                cudaFreeHost(host_ptr_);
#endif
            } else {
                std::free(host_ptr_);
            }
        }
        host_ptr_      = nullptr;
        dev_ptr_       = nullptr;
        ctrl_host_     = nullptr;
        ctrl_dev_      = nullptr;
        total_bytes_   = 0u;
        vmm_handle_    = 0ull;
        vmm_aligned_   = 0u;
        alloc_backend_ = ds41::comm::RingAllocBackend::NONE;
        cuda_mapped_   = false;
    }

    WormholeControl*             control_host()  const noexcept { return ctrl_host_; }
    WormholeControl*             control_dev()   const noexcept { return ctrl_dev_; }
    WormholeDevState*            dev_state()     const noexcept { return dev_state_; }
    void*                        slab_host_ptr() const noexcept { return host_ptr_; }
    size_t                       slab_bytes()    const noexcept { return total_bytes_; }
    ds41::comm::RingAllocBackend backend()       const noexcept { return alloc_backend_; }
    bool                         is_allocated()  const noexcept { return ctrl_host_ != nullptr; }

private:
    void*                        host_ptr_      = nullptr;
    void*                        dev_ptr_       = nullptr;
    WormholeControl*             ctrl_host_     = nullptr;
    WormholeControl*             ctrl_dev_      = nullptr;
    WormholeDevState*            dev_state_     = nullptr;
    size_t                       total_bytes_   = 0u;
    uint64_t                     vmm_handle_    = 0ull;
    size_t                       vmm_aligned_   = 0u;
    ds41::comm::RingAllocBackend alloc_backend_ = ds41::comm::RingAllocBackend::NONE;
    bool                         cuda_mapped_   = false;
};

// ============================================================================
// WormholeRoceProxy: 4-Wave Event-Driven Grace CPU Sequencer
//   - Polls `slot.gpu_wave_ready_seq[0..3]` across all 4 waves (out-of-order safe!)
//   - Low-M  (M <= 8):  Dispatches 1-Hop FP32 AR per wave as soon as wave w fires
//   - High-M (M >= 9):  Non-blocking per-wave state machine:
//                       WAITING_GPU -> R1_POSTED (320-col symmetric RS_F32)
//                                   -> canonical 0-ULP NEON sum + RNE BF16 pack
//                                   -> R2_POSTED (320-col symmetric AG_BF16)
//   - Zero 3-to-1 CRS812 RX incast; works directly over `ds41::comm::IRingTransport`!
// ============================================================================
struct WormholeProxyConfig {
    int      rank            = 0;
    int      world_size      = static_cast<int>(kWormholeWorldSize);
    int      pin_cpu         = -1;
    uint64_t initial_seq     = 0ull;
    uint64_t idle_spin_ns    = ds41::comm::kGpuDirectRingIdleSpinNs;
    uint32_t idle_sleep_us   = ds41::comm::kGpuDirectRingIdleSleepUs;
    bool     rsbal_enabled   = true;
    size_t   rsbal_min_bytes = ds41::comm::kGpuDirectRingRsbalMinBytes;
    uint32_t timeout_ms      = 5000u;
};

class WormholeRoceProxy {
public:
    WormholeRoceProxy() = default;
    ~WormholeRoceProxy() { stop(); }

    WormholeRoceProxy(const WormholeRoceProxy&) = delete;
    WormholeRoceProxy& operator=(const WormholeRoceProxy&) = delete;

    bool start(
        WormholeControl* ctrl,
        ds41::comm::IRingTransport* transport,
        const WormholeProxyConfig& cfg
    ) {
        stop();
        if (!ctrl || !transport) return false;
        if (cfg.rank < 0 || cfg.rank >= static_cast<int>(kWormholeWorldSize) ||
            cfg.world_size != static_cast<int>(kWormholeWorldSize) ||
            transport->rank() != cfg.rank ||
            transport->world_size() != cfg.world_size) {
            return false;
        }
        ctrl_      = ctrl;
        transport_ = transport;
        cfg_       = cfg;

        direct_mr_active_        = transport_->supports_direct_mr() && (ctrl_->slab_bytes > 0u);
        ctrl_->direct_mr_enabled = direct_mr_active_ ? 1u : 0u;
        ctrl_->rsbal_enabled     = cfg_.rsbal_enabled ? 1u : 0u;
        ctrl_->rsbal_min_bytes   = static_cast<uint64_t>(cfg_.rsbal_min_bytes);

        total_pending_sends_ = 0u;
        for (uint32_t s = 0u; s < kWormholeSlots; ++s) {
            slot_pending_sends_[s]    = 0u;
            slot_posting_complete_[s] = true;
            slot_pending_seq_[s]      = cfg_.initial_seq;
        }
        for (uint32_t k = 0u; k < kWormholePeers; ++k) {
            peer_rail_pending_[k][0] = 0u;
            peer_rail_pending_[k][1] = 0u;
        }

        stop_requested_.store(false, std::memory_order_release);
        ops_completed_.store(0u, std::memory_order_release);
        waves_dispatched_.store(0u, std::memory_order_release);
        low_m_ops_.store(0u, std::memory_order_release);
        high_m_ops_.store(0u, std::memory_order_release);
        out_of_order_waves_.store(0u, std::memory_order_release);
        fault_count_.store(0u, std::memory_order_release);
        last_completed_seq_.store(cfg_.initial_seq, std::memory_order_release);
        running_.store(true, std::memory_order_release);

        worker_ = std::thread([this]() { thread_main(); });
        return true;
    }

    void stop() noexcept {
        stop_requested_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wake_mtx_);
            wake_cv_.notify_all();
        }
        if (worker_.joinable()) {
            worker_.join();
        }
        running_.store(false, std::memory_order_release);
    }

    bool     is_running()         const noexcept { return running_.load(std::memory_order_acquire); }
    bool     direct_mr_active()   const noexcept { return direct_mr_active_; }
    uint64_t ops_completed()      const noexcept { return ops_completed_.load(std::memory_order_acquire); }
    uint64_t waves_dispatched()   const noexcept { return waves_dispatched_.load(std::memory_order_acquire); }
    uint64_t low_m_ops()          const noexcept { return low_m_ops_.load(std::memory_order_acquire); }
    uint64_t high_m_ops()         const noexcept { return high_m_ops_.load(std::memory_order_acquire); }
    uint64_t out_of_order_waves() const noexcept { return out_of_order_waves_.load(std::memory_order_acquire); }
    uint64_t fault_count()        const noexcept { return fault_count_.load(std::memory_order_acquire); }
    uint64_t last_completed_seq() const noexcept { return last_completed_seq_.load(std::memory_order_acquire); }

private:
    bool direct_slab_offset(const void* ptr, size_t& off_out) const noexcept {
        if (!ctrl_ || !ptr || ctrl_->slab_bytes == 0u) return false;
        const auto base = reinterpret_cast<uintptr_t>(ctrl_);
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        if (addr < base) return false;
        const size_t off = static_cast<size_t>(addr - base);
        if (off >= static_cast<size_t>(ctrl_->slab_bytes)) return false;
        off_out = off;
        return true;
    }

    bool use_dual_rail(size_t wire_bytes, uint32_t flags) const noexcept {
        return ds41::comm::ring_use_dual_rail(wire_bytes, flags, cfg_.rsbal_enabled, cfg_.rsbal_min_bytes);
    }

    bool use_inline_hint(size_t wire_bytes, uint32_t flags) const noexcept {
        return ((flags & ds41::comm::kRingFlagInlineHint) != 0u) &&
               (wire_bytes <= ds41::comm::kGpuDirectRingInlineMaxBytes);
    }

    bool reap_direct_send_cqes() noexcept {
        if (!direct_mr_active_ || total_pending_sends_ == 0u) return true;
        uint64_t wr_ids[32];
        for (int k = 0; k < static_cast<int>(kWormholePeers); ++k) {
            const int peer = ds41::comm::ring_peer_rank(cfg_.rank, k);
            for (uint32_t rail = 0u; rail < 2u; ++rail) {
                if (peer_rail_pending_[k][rail] == 0u) continue;
                const int n = transport_->poll_direct_send_cq(peer, rail, wr_ids, 32);
                if (n < 0) {
                    ds41::comm::ring_host_latch_fault_release_u32(&ctrl_->fault, ds41::comm::kRingStatusTransportFailed);
                    return false;
                }
                for (int i = 0; i < n; ++i) {
                    const uint32_t sidx   = detail::wh_decode_wr_slot(wr_ids[i]);
                    const uint64_t wr_seq = detail::wh_decode_wr_seq(wr_ids[i]);
                    if (sidx >= kWormholeSlots ||
                        slot_pending_sends_[sidx] == 0u ||
                        peer_rail_pending_[k][rail] == 0u ||
                        total_pending_sends_ == 0u ||
                        wr_seq != (slot_pending_seq_[sidx] & 0x0FFFFFFFFFFFFFFFull)) {
                        ds41::comm::ring_host_latch_fault_release_u32(
                            &ctrl_->fault, ds41::comm::kRingStatusTransportFailed);
                        return false;
                    }
                    peer_rail_pending_[k][rail] -= 1u;
                    total_pending_sends_ -= 1u;
                    slot_pending_sends_[sidx] -= 1u;
                    if (slot_pending_sends_[sidx] == 0u && slot_posting_complete_[sidx]) {
                        ds41::comm::ring_host_store_release(
                            &ctrl_->slots[sidx].send_done_seq, slot_pending_seq_[sidx]);
                    }
                }
            }
        }
        return true;
    }

    bool wait_slot_sends_free(uint32_t slot_idx) noexcept {
        if (slot_pending_sends_[slot_idx] == 0u) return true;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.timeout_ms);
        uint32_t spins = 0u;
        while (slot_pending_sends_[slot_idx] > 0u) {
            if (!reap_direct_send_cqes()) return false;
            if (slot_pending_sends_[slot_idx] == 0u) return true;
            if (stop_requested_.load(std::memory_order_acquire) ||
                ds41::comm::ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                return false;
            }
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                ds41::comm::ring_host_latch_fault_release_u32(&ctrl_->fault, ds41::comm::kRingStatusTimeout);
                return false;
            }
            ds41::comm::ring_cpu_pause();
        }
        return true;
    }

    bool post_direct_peer_split(
        uint32_t slot_idx, int peer_rank, size_t local_off, size_t remote_off,
        size_t nbytes, size_t flag0_off, size_t flag1_off,
        uint64_t seq, bool dual, bool inl, bool count_round
    ) noexcept {
        const int pidx = ds41::comm::ring_peer_index(cfg_.rank, peer_rank);
        if (pidx < 0 || pidx >= static_cast<int>(kWormholePeers)) return false;
        const uint64_t wr_id = detail::wh_encode_wr_id(slot_idx, seq);

        size_t r0_bytes = nbytes;
        size_t r1_bytes = 0u;
        if (dual && nbytes >= 2u) {
            r0_bytes = nbytes / 2u;
            r1_bytes = nbytes - r0_bytes;
        } else {
            dual = false;
        }

        if (!transport_->post_direct_write_with_flag(
                peer_rank, 0u, local_off, remote_off, r0_bytes, flag0_off, seq, wr_id)) {
            return false;
        }
        if (dual) {
            if (!transport_->post_direct_write_with_flag(
                    peer_rank, 1u, local_off + r0_bytes, remote_off + r0_bytes,
                    r1_bytes, flag1_off, seq, wr_id)) {
                peer_rail_pending_[pidx][0]   += 1u;
                slot_pending_sends_[slot_idx] += 1u;
                total_pending_sends_          += 1u;
                return false;
            }
            peer_rail_pending_[pidx][0]   += 1u;
            peer_rail_pending_[pidx][1]   += 1u;
            slot_pending_sends_[slot_idx] += 2u;
            total_pending_sends_          += 2u;
        } else {
            peer_rail_pending_[pidx][0]   += 1u;
            slot_pending_sends_[slot_idx] += 1u;
            total_pending_sends_          += 1u;
        }
        transport_->record_direct_stats(nbytes, r0_bytes, r1_bytes, inl, count_round);
        return true;
    }

    uint32_t dispatch_low_m_waves(
        WormholeSlot& slot, uint32_t slot_idx, uint64_t seq, uint32_t M,
        bool& direct_peer_flag_out
    ) noexcept {
        const size_t wave_bytes = wormhole_wave_bytes_low_m(static_cast<int>(M));
        const size_t total_bytes = static_cast<size_t>(kWormholeNumWaves) * wave_bytes;
        if (total_bytes == 0u || total_bytes > slot.tx_capacity_bytes || total_bytes > slot.rx_capacity_bytes) {
            return ds41::comm::kRingStatusInvalidBounds;
        }

        if (!direct_mr_active_) {
            // Non-Direct-MR fallback: exchange waves in wave order via `exchange_round`.
            const bool dual = use_dual_rail(wave_bytes, slot.flags);
            const bool inl  = use_inline_hint(wave_bytes, slot.flags);
            const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.timeout_ms);
            for (int w = 0; w < kWormholeNumWaves; ++w) {
                uint32_t spins = 0u;
                while (!ds41::comm::ring_seq_reached(
                           ds41::comm::ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq)) {
                    if (stop_requested_.load(std::memory_order_acquire) ||
                        ds41::comm::ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                        return ds41::comm::kRingStatusShutdown;
                    }
                    if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                        return ds41::comm::kRingStatusTimeout;
                    }
                    ds41::comm::ring_cpu_pause();
                }
                const size_t off = static_cast<size_t>(w) * wave_bytes;
                ds41::comm::RingPeerTransfer xfers[kWormholePeers]{};
                for (int k = 0; k < static_cast<int>(kWormholePeers); ++k) {
                    xfers[k].peer_rank   = ds41::comm::ring_peer_rank(cfg_.rank, k);
                    xfers[k].tx_ptr      = slot.tx_buf + off;
                    xfers[k].tx_bytes    = wave_bytes;
                    xfers[k].rx_ptr      = slot.rx_buf[k] + off;
                    xfers[k].rx_bytes    = wave_bytes;
                    xfers[k].wire_bytes  = wave_bytes;
                    xfers[k].seq         = static_cast<uint32_t>(seq * 16ull + static_cast<uint64_t>(w));
                    xfers[k].dual_rail   = dual;
                    xfers[k].inline_hint = inl;
                }
                if (!transport_->exchange_round(xfers, kWormholePeers)) {
                    return ds41::comm::kRingStatusTransportFailed;
                }
                waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
            }
            slot.last_wire_rounds = 1u;
            low_m_ops_.fetch_add(1u, std::memory_order_relaxed);
            direct_peer_flag_out = false;
            return ds41::comm::kRingStatusOk;
        }

        // Direct-MR Zero-Copy 1-Hop Cut-Through Path:
        // Dispatches ANY wave w in {0..3} the instant `gpu_wave_ready_seq[w] >= seq`!
        if (!wait_slot_sends_free(slot_idx)) return ds41::comm::kRingStatusTransportFailed;
        size_t tx_base_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_base_off)) return ds41::comm::kRingStatusTransportFailed;

        slot_posting_complete_[slot_idx] = false;
        slot_pending_seq_[slot_idx]      = seq;

        const bool dual = use_dual_rail(wave_bytes, slot.flags);
        const bool inl  = use_inline_hint(wave_bytes, slot.flags);
        bool posted[kWormholeNumWaves]{false, false, false, false};
        int waves_done = 0;
        int highest_wave_seen = -1;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.timeout_ms);
        uint32_t spins = 0u;

        while (waves_done < kWormholeNumWaves) {
            bool progress = false;
            for (int w = 0; w < kWormholeNumWaves; ++w) {
                if (posted[w]) continue;
                if (!ds41::comm::ring_seq_reached(
                        ds41::comm::ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq)) {
                    continue;
                }
                if (w < highest_wave_seen) {
                    out_of_order_waves_.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    highest_wave_seen = w;
                }
                const size_t w_off = static_cast<size_t>(w) * wave_bytes;
                for (int step = 1; step < static_cast<int>(kWormholeWorldSize); ++step) {
                    const int peer = (cfg_.rank + step) % static_cast<int>(kWormholeWorldSize);
                    const int pidx = ds41::comm::ring_peer_index(cfg_.rank, peer);
                    size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
                    if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
                        !direct_slab_offset(&slot.peer_wave_rx_flag[pidx][w][0].seq, f0_off) ||
                        !direct_slab_offset(&slot.peer_wave_rx_flag[pidx][w][1].seq, f1_off)) {
                        slot_posting_complete_[slot_idx] = true;
                        return ds41::comm::kRingStatusTransportFailed;
                    }
                    if (!post_direct_peer_split(
                            slot_idx, peer, tx_base_off + w_off, rx_off + w_off,
                            wave_bytes, f0_off, f1_off, seq, dual, inl,
                            /*count_round=*/(w == 0 && step == 1))) {
                        slot_posting_complete_[slot_idx] = true;
                        return ds41::comm::kRingStatusTransportFailed;
                    }
                }
                posted[w] = true;
                ++waves_done;
                waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                progress = true;
            }
            if (!progress) {
                if (total_pending_sends_ > 0u && ((spins & 3u) == 0u)) {
                    if (!reap_direct_send_cqes()) {
                        slot_posting_complete_[slot_idx] = true;
                        return ds41::comm::kRingStatusTransportFailed;
                    }
                }
                if (stop_requested_.load(std::memory_order_acquire) ||
                    ds41::comm::ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                    slot_posting_complete_[slot_idx] = true;
                    return ds41::comm::kRingStatusShutdown;
                }
                if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                    slot_posting_complete_[slot_idx] = true;
                    return ds41::comm::kRingStatusTimeout;
                }
                ds41::comm::ring_cpu_pause();
            }
        }

        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return ds41::comm::kRingStatusTransportFailed;
        if (slot_pending_sends_[slot_idx] == 0u) {
            ds41::comm::ring_host_store_release(&slot.send_done_seq, seq);
        }
        slot.last_wire_rounds = 1u;
        low_m_ops_.fetch_add(1u, std::memory_order_relaxed);
        direct_peer_flag_out = true;
        return ds41::comm::kRingStatusOk;
    }

    uint32_t dispatch_high_m_waves(
        WormholeSlot& slot, uint32_t slot_idx, uint64_t seq, uint32_t M,
        bool& direct_peer_flag_out
    ) noexcept {
        const size_t subq_elems      = wormhole_subq_elems(static_cast<int>(M));
        const size_t subq_f32_bytes  = wormhole_subq_f32_bytes(static_cast<int>(M));
        const size_t subq_bf16_bytes = wormhole_subq_bf16_bytes(static_cast<int>(M));
        const size_t total_tx_bytes  = 16u * subq_f32_bytes; // 4 waves x 4 sub-quarters
        const size_t total_aux_bytes = 4u * subq_bf16_bytes;
        const size_t r1_rx_base      = wormhole_r1_rx_base_off(slot.rx_capacity_bytes);

        if (subq_elems == 0u ||
            total_tx_bytes > slot.tx_capacity_bytes ||
            total_aux_bytes > slot.aux_capacity_bytes ||
            4u * subq_f32_bytes > (slot.rx_capacity_bytes - r1_rx_base) ||
            4u * subq_bf16_bytes > r1_rx_base) {
            return ds41::comm::kRingStatusInvalidBounds;
        }

        if (!direct_mr_active_) {
            // Fallback exchange_round path per wave
            const bool r1_dual = use_dual_rail(subq_f32_bytes, slot.flags);
            const bool r1_inl  = use_inline_hint(subq_f32_bytes, slot.flags);
            const bool r2_dual = use_dual_rail(subq_bf16_bytes, slot.flags);
            const bool r2_inl  = use_inline_hint(subq_bf16_bytes, slot.flags);
            const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.timeout_ms);

            for (int w = 0; w < kWormholeNumWaves; ++w) {
                uint32_t spins = 0u;
                while (!ds41::comm::ring_seq_reached(
                           ds41::comm::ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq)) {
                    if (stop_requested_.load(std::memory_order_acquire) ||
                        ds41::comm::ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                        return ds41::comm::kRingStatusShutdown;
                    }
                    if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                        return ds41::comm::kRingStatusTimeout;
                    }
                    ds41::comm::ring_cpu_pause();
                }

                // Round 1: Symmetric 320-col FP32 ReduceScatter
                ds41::comm::RingPeerTransfer r1_xfers[kWormholePeers]{};
                for (int k = 0; k < static_cast<int>(kWormholePeers); ++k) {
                    const int peer = ds41::comm::ring_peer_rank(cfg_.rank, k);
                    r1_xfers[k].peer_rank   = peer;
                    r1_xfers[k].tx_ptr      = slot.tx_buf + static_cast<size_t>(w * 4 + peer) * subq_f32_bytes;
                    r1_xfers[k].tx_bytes    = subq_f32_bytes;
                    r1_xfers[k].rx_ptr      = slot.rx_buf[k] + r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes;
                    r1_xfers[k].rx_bytes    = subq_f32_bytes;
                    r1_xfers[k].wire_bytes  = subq_f32_bytes;
                    r1_xfers[k].seq         = static_cast<uint32_t>(seq * 32ull + static_cast<uint64_t>(w * 2));
                    r1_xfers[k].dual_rail   = r1_dual;
                    r1_xfers[k].inline_hint = r1_inl;
                }
                if (!transport_->exchange_round(r1_xfers, kWormholePeers)) {
                    return ds41::comm::kRingStatusTransportFailed;
                }

                // Local 0-ULP canonical 4-way FP32 sum -> RNE BF16 pack
                const float* r_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
                r_ptrs[cfg_.rank] = reinterpret_cast<const float*>(
                    slot.tx_buf + static_cast<size_t>(w * 4 + cfg_.rank) * subq_f32_bytes);
                for (int k = 0; k < static_cast<int>(kWormholePeers); ++k) {
                    r_ptrs[ds41::comm::ring_peer_rank(cfg_.rank, k)] = reinterpret_cast<const float*>(
                        slot.rx_buf[k] + r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes);
                }
                auto* aux_dst = reinterpret_cast<uint16_t*>(slot.aux_buf + static_cast<size_t>(w) * subq_bf16_bytes);
                wormhole_add4_f32_to_bf16_rn(r_ptrs[0], r_ptrs[1], r_ptrs[2], r_ptrs[3], aux_dst, subq_elems);
                ds41::comm::ring_host_to_gpu_dma_fence();
                ds41::comm::ring_host_store_release(&slot.local_wave_aux_ready_seq[w].seq, seq);

                // Round 2: Symmetric 320-col BF16 AllGather
                ds41::comm::RingPeerTransfer r2_xfers[kWormholePeers]{};
                for (int k = 0; k < static_cast<int>(kWormholePeers); ++k) {
                    const int peer = ds41::comm::ring_peer_rank(cfg_.rank, k);
                    r2_xfers[k].peer_rank   = peer;
                    r2_xfers[k].tx_ptr      = slot.aux_buf + static_cast<size_t>(w) * subq_bf16_bytes;
                    r2_xfers[k].tx_bytes    = subq_bf16_bytes;
                    r2_xfers[k].rx_ptr      = slot.rx_buf[k] + static_cast<size_t>(w) * subq_bf16_bytes;
                    r2_xfers[k].rx_bytes    = subq_bf16_bytes;
                    r2_xfers[k].wire_bytes  = subq_bf16_bytes;
                    r2_xfers[k].seq         = static_cast<uint32_t>(seq * 32ull + static_cast<uint64_t>(w * 2 + 1));
                    r2_xfers[k].dual_rail   = r2_dual;
                    r2_xfers[k].inline_hint = r2_inl;
                }
                if (!transport_->exchange_round(r2_xfers, kWormholePeers)) {
                    return ds41::comm::kRingStatusTransportFailed;
                }
                waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
            }
            slot.last_wire_rounds = 2u;
            high_m_ops_.fetch_add(1u, std::memory_order_relaxed);
            direct_peer_flag_out = false;
            return ds41::comm::kRingStatusOk;
        }

        // Direct-MR Non-Blocking Event-Driven 4-Wave State Machine:
        //   Every wave w advances independently WAITING_GPU -> R1_POSTED -> R2_POSTED
        //   with ZERO head-of-line blocking even under arbitrary out-of-order arrival!
        if (!wait_slot_sends_free(slot_idx)) return ds41::comm::kRingStatusTransportFailed;
        size_t tx_base_off = 0u, aux_base_off = 0u;
        if (!direct_slab_offset(slot.tx_buf, tx_base_off) ||
            !direct_slab_offset(slot.aux_buf, aux_base_off)) {
            return ds41::comm::kRingStatusTransportFailed;
        }

        slot_posting_complete_[slot_idx] = false;
        slot_pending_seq_[slot_idx]      = seq;

        const bool r1_dual = use_dual_rail(subq_f32_bytes, slot.flags);
        const bool r1_inl  = use_inline_hint(subq_f32_bytes, slot.flags);
        const bool r2_dual = use_dual_rail(subq_bf16_bytes, slot.flags);
        const bool r2_inl  = use_inline_hint(subq_bf16_bytes, slot.flags);

        enum WaveState : uint8_t { WAITING_GPU = 0u, R1_POSTED = 1u, R2_POSTED = 2u };
        WaveState wstate[kWormholeNumWaves]{WAITING_GPU, WAITING_GPU, WAITING_GPU, WAITING_GPU};
        int waves_r2_done = 0;
        int highest_gpu_wave = -1;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg_.timeout_ms);
        uint32_t spins = 0u;

        while (waves_r2_done < kWormholeNumWaves) {
            bool progress = false;
            for (int w = 0; w < kWormholeNumWaves; ++w) {
                if (wstate[w] == WAITING_GPU) {
                    if (!ds41::comm::ring_seq_reached(
                            ds41::comm::ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), seq)) {
                        continue;
                    }
                    if (w < highest_gpu_wave) {
                        out_of_order_waves_.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        highest_gpu_wave = w;
                    }
                    // Post Round 1: Symmetric 320-col FP32 ReduceScatter for wave w
                    for (int step = 1; step < static_cast<int>(kWormholeWorldSize); ++step) {
                        const int peer = (cfg_.rank + step) % static_cast<int>(kWormholeWorldSize);
                        const int pidx = ds41::comm::ring_peer_index(cfg_.rank, peer);
                        size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
                        if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag_r1[pidx][w][0].seq, f0_off) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag_r1[pidx][w][1].seq, f1_off)) {
                            slot_posting_complete_[slot_idx] = true;
                            return ds41::comm::kRingStatusTransportFailed;
                        }
                        const size_t local_off  = tx_base_off + static_cast<size_t>(w * 4 + peer) * subq_f32_bytes;
                        const size_t remote_off = rx_off + r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes;
                        if (!post_direct_peer_split(
                                slot_idx, peer, local_off, remote_off,
                                subq_f32_bytes, f0_off, f1_off, seq, r1_dual, r1_inl,
                                /*count_round=*/(w == 0 && step == 1))) {
                            slot_posting_complete_[slot_idx] = true;
                            return ds41::comm::kRingStatusTransportFailed;
                        }
                    }
                    wstate[w] = R1_POSTED;
                    progress = true;
                }

                if (wstate[w] == R1_POSTED) {
                    bool all_r1_arrived = true;
                    for (int k = 0; k < static_cast<int>(kWormholePeers); ++k) {
                        const bool ok0 = ds41::comm::ring_seq_reached(
                            ds41::comm::ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k][w][0].seq), seq);
                        const bool ok1 = !r1_dual || ds41::comm::ring_seq_reached(
                            ds41::comm::ring_host_load_acquire(&slot.peer_wave_rx_flag_r1[k][w][1].seq), seq);
                        if (!ok0 || !ok1) {
                            all_r1_arrived = false;
                            break;
                        }
                    }
                    if (!all_r1_arrived) continue;

                    // Local 0-ULP canonical 4-way FP32 sum -> RNE BF16 pack straight into `aux_buf`!
                    const float* r_ptrs[4]{nullptr, nullptr, nullptr, nullptr};
                    r_ptrs[cfg_.rank] = reinterpret_cast<const float*>(
                        slot.tx_buf + static_cast<size_t>(w * 4 + cfg_.rank) * subq_f32_bytes);
                    for (int k = 0; k < static_cast<int>(kWormholePeers); ++k) {
                        r_ptrs[ds41::comm::ring_peer_rank(cfg_.rank, k)] = reinterpret_cast<const float*>(
                            slot.rx_buf[k] + r1_rx_base + static_cast<size_t>(w) * subq_f32_bytes);
                    }
                    auto* aux_dst = reinterpret_cast<uint16_t*>(
                        slot.aux_buf + static_cast<size_t>(w) * subq_bf16_bytes);
                    wormhole_add4_f32_to_bf16_rn(r_ptrs[0], r_ptrs[1], r_ptrs[2], r_ptrs[3], aux_dst, subq_elems);
                    ds41::comm::ring_host_to_gpu_dma_fence();
                    ds41::comm::ring_host_store_release(&slot.local_wave_aux_ready_seq[w].seq, seq);

                    // Post Round 2: Symmetric 320-col BF16 AllGather for wave w
                    const size_t aux_w_off = aux_base_off + static_cast<size_t>(w) * subq_bf16_bytes;
                    for (int step = 1; step < static_cast<int>(kWormholeWorldSize); ++step) {
                        const int peer = (cfg_.rank + step) % static_cast<int>(kWormholeWorldSize);
                        const int pidx = ds41::comm::ring_peer_index(cfg_.rank, peer);
                        size_t rx_off = 0u, f0_off = 0u, f1_off = 0u;
                        if (!direct_slab_offset(slot.rx_buf[pidx], rx_off) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag[pidx][w][0].seq, f0_off) ||
                            !direct_slab_offset(&slot.peer_wave_rx_flag[pidx][w][1].seq, f1_off)) {
                            slot_posting_complete_[slot_idx] = true;
                            return ds41::comm::kRingStatusTransportFailed;
                        }
                        const size_t remote_off = rx_off + static_cast<size_t>(w) * subq_bf16_bytes;
                        if (!post_direct_peer_split(
                                slot_idx, peer, aux_w_off, remote_off,
                                subq_bf16_bytes, f0_off, f1_off, seq, r2_dual, r2_inl,
                                /*count_round=*/(w == 0 && step == 1))) {
                            slot_posting_complete_[slot_idx] = true;
                            return ds41::comm::kRingStatusTransportFailed;
                        }
                    }

                    wstate[w] = R2_POSTED;
                    ++waves_r2_done;
                    waves_dispatched_.fetch_add(1u, std::memory_order_relaxed);
                    progress = true;
                }
            }

            if (!progress) {
                if (total_pending_sends_ > 0u && ((spins & 3u) == 0u)) {
                    if (!reap_direct_send_cqes()) {
                        slot_posting_complete_[slot_idx] = true;
                        return ds41::comm::kRingStatusTransportFailed;
                    }
                }
                if (stop_requested_.load(std::memory_order_acquire) ||
                    ds41::comm::ring_host_load_acquire_u32(&ctrl_->fault) != 0u) {
                    slot_posting_complete_[slot_idx] = true;
                    return ds41::comm::kRingStatusShutdown;
                }
                if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) {
                    slot_posting_complete_[slot_idx] = true;
                    return ds41::comm::kRingStatusTimeout;
                }
                ds41::comm::ring_cpu_pause();
            }
        }

        slot_posting_complete_[slot_idx] = true;
        if (!reap_direct_send_cqes()) return ds41::comm::kRingStatusTransportFailed;
        if (slot_pending_sends_[slot_idx] == 0u) {
            ds41::comm::ring_host_store_release(&slot.send_done_seq, seq);
        }
        slot.last_wire_rounds = 2u;
        high_m_ops_.fetch_add(1u, std::memory_order_relaxed);
        direct_peer_flag_out = true;
        return ds41::comm::kRingStatusOk;
    }

    uint32_t dispatch_slot_waves(
        WormholeSlot& slot, uint32_t slot_idx, uint64_t seq, bool& direct_peer_flag_out
    ) noexcept {
        slot.last_wire_rounds = 0u;
        direct_peer_flag_out  = false;
        if (slot.M == 0u || slot.H != static_cast<uint32_t>(kWormholeHiddenSize)) {
            return ds41::comm::kRingStatusInvalidBounds;
        }
        switch (slot.mode) {
            case WormholeMode::LOW_M_1HOP_AR:
                return dispatch_low_m_waves(slot, slot_idx, seq, slot.M, direct_peer_flag_out);
            case WormholeMode::HIGH_M_RS_F32_AG_BF16:
                return dispatch_high_m_waves(slot, slot_idx, seq, slot.M, direct_peer_flag_out);
            case WormholeMode::DISABLED:
            default:
                return ds41::comm::kRingStatusInvalidOp;
        }
    }

    void thread_main() {
#if defined(__linux__)
        if (cfg_.pin_cpu >= 0 && cfg_.pin_cpu < CPU_SETSIZE) {
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cfg_.pin_cpu, &set);
            (void)::sched_setaffinity(0, sizeof(set), &set);
        }
#endif
        uint64_t expected_seq = cfg_.initial_seq + 1ull;
        uint32_t slot_idx     = 0u;
        auto last_active_tp   = std::chrono::steady_clock::now();
        uint32_t empty_spins  = 0u;
        uint32_t reap_div     = 0u;

        while (!stop_requested_.load(std::memory_order_acquire)) {
            WormholeSlot& slot = ctrl_->slots[slot_idx];
            bool any_wave_ready = false;
            for (int w = 0; w < kWormholeNumWaves; ++w) {
                if (ds41::comm::ring_seq_reached(
                        ds41::comm::ring_host_load_acquire(&slot.gpu_wave_ready_seq[w].seq), expected_seq)) {
                    any_wave_ready = true;
                    break;
                }
            }

            if (any_wave_ready) {
                bool direct_peer_flag_done = false;
                const uint32_t prior_fault = ds41::comm::ring_host_load_acquire_u32(&ctrl_->fault);
                const uint32_t st = (prior_fault != 0u)
                    ? prior_fault
                    : dispatch_slot_waves(slot, slot_idx, expected_seq, direct_peer_flag_done);
                slot.status = st;
                if (st != ds41::comm::kRingStatusOk) {
                    fault_count_.fetch_add(1u, std::memory_order_relaxed);
                    ds41::comm::ring_host_latch_fault_release_u32(&ctrl_->fault, st);
                    ds41::comm::ring_host_to_gpu_dma_fence();
                    ds41::comm::ring_host_store_release(&slot.cpu_done_seq, expected_seq);
                    ds41::comm::ring_host_store_release(&slot.send_done_seq, expected_seq);
                } else if (!direct_peer_flag_done) {
                    ds41::comm::ring_host_to_gpu_dma_fence();
                    ds41::comm::ring_host_store_release(&slot.cpu_done_seq, expected_seq);
                    ds41::comm::ring_host_store_release(&slot.send_done_seq, expected_seq);
                }

                ops_completed_.fetch_add(1u, std::memory_order_release);
                last_completed_seq_.store(expected_seq, std::memory_order_release);
                expected_seq += 1ull;
                slot_idx = (slot_idx + 1u) % kWormholeSlots;
                empty_spins = 0u;
                reap_div = 0u;
                last_active_tp = std::chrono::steady_clock::now();
                continue;
            }

            if (direct_mr_active_ && total_pending_sends_ > 0u) {
                if (slot_pending_sends_[slot_idx] > 0u || ((++reap_div & 3u) == 0u)) {
                    (void)reap_direct_send_cqes();
                }
            }

            if (total_pending_sends_ == 0u && (++empty_spins & 255u) == 0u) {
                const auto now = std::chrono::steady_clock::now();
                const uint64_t idle_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(now - last_active_tp).count());
                if (idle_ns >= cfg_.idle_spin_ns) {
                    std::unique_lock<std::mutex> lk(wake_mtx_);
                    wake_cv_.wait_for(lk, std::chrono::microseconds(cfg_.idle_sleep_us), [&]() {
                        return stop_requested_.load(std::memory_order_acquire);
                    });
                    continue;
                }
            }
            ds41::comm::ring_cpu_pause();
        }

        if (direct_mr_active_ && total_pending_sends_ > 0u) {
            const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
            while (total_pending_sends_ > 0u && std::chrono::steady_clock::now() < dl) {
                if (!reap_direct_send_cqes()) break;
                ds41::comm::ring_cpu_pause();
            }
        }
        running_.store(false, std::memory_order_release);
    }

    WormholeControl*            ctrl_      = nullptr;
    ds41::comm::IRingTransport* transport_ = nullptr;
    WormholeProxyConfig         cfg_{};
    bool                        direct_mr_active_ = false;

    uint32_t slot_pending_sends_[kWormholeSlots]{0u, 0u, 0u};
    bool     slot_posting_complete_[kWormholeSlots]{true, true, true};
    uint64_t slot_pending_seq_[kWormholeSlots]{0ull, 0ull, 0ull};
    uint32_t peer_rail_pending_[kWormholePeers][2]{{0u, 0u}, {0u, 0u}, {0u, 0u}};
    uint32_t total_pending_sends_ = 0u;

    std::atomic<bool>     stop_requested_{false};
    std::atomic<bool>     running_{false};
    std::atomic<uint64_t> ops_completed_{0u};
    std::atomic<uint64_t> waves_dispatched_{0u};
    std::atomic<uint64_t> low_m_ops_{0u};
    std::atomic<uint64_t> high_m_ops_{0u};
    std::atomic<uint64_t> out_of_order_waves_{0u};
    std::atomic<uint64_t> fault_count_{0u};
    std::atomic<uint64_t> last_completed_seq_{0u};

    std::mutex              wake_mtx_;
    std::condition_variable wake_cv_;
    std::thread             worker_;
};

// ============================================================================
// Host-Side Producer / Consumer Helpers (for 4-Rank Loopback & Verification)
// ============================================================================
inline bool wormhole_host_begin_op(
    WormholeControl* ctrl,
    WormholeMode mode,
    uint32_t M,
    uint64_t* seq_out,
    uint32_t flags = ds41::comm::kRingFlagDefault,
    uint32_t timeout_ms = 5000u
) noexcept {
    if (!ctrl || !seq_out) return false;
    const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
    const uint32_t sidx = wormhole_slot_index(next_seq, ctrl->initial_seq);
    WormholeSlot& slot = ctrl->slots[sidx];

    if (ctrl->direct_mr_enabled != 0u &&
        (next_seq - ctrl->initial_seq) > static_cast<uint64_t>(kWormholeSlots)) {
        const uint64_t prev_seq = next_seq - static_cast<uint64_t>(kWormholeSlots);
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        uint32_t spins = 0u;
        while (!ds41::comm::ring_seq_reached(
                   ds41::comm::ring_host_load_acquire(&slot.send_done_seq), prev_seq)) {
            if (ds41::comm::ring_host_load_acquire_u32(&ctrl->fault) != 0u) return false;
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) return false;
            ds41::comm::ring_cpu_pause();
        }
    }

    ctrl->gpu_seq_counter = next_seq;
    slot.mode      = mode;
    slot.flags     = flags;
    slot.M         = M;
    slot.H         = static_cast<uint32_t>(kWormholeHiddenSize);
    slot.armed_seq = next_seq;
    std::atomic_thread_fence(std::memory_order_release);
    *seq_out = next_seq;
    return true;
}

inline void wormhole_host_signal_wave(
    WormholeControl* ctrl,
    uint64_t seq,
    int wave
) noexcept {
    const uint32_t sidx = wormhole_slot_index(seq, ctrl->initial_seq);
    WormholeSlot& slot = ctrl->slots[sidx];
    std::atomic_thread_fence(std::memory_order_release);
    ds41::comm::ring_host_store_release(&slot.gpu_wave_ready_seq[wave].seq, seq);
}

inline bool wormhole_host_wait_waves(
    WormholeControl* ctrl,
    uint64_t seq,
    uint32_t timeout_ms = 5000u
) noexcept {
    if (!ctrl) return false;
    const uint32_t sidx = wormhole_slot_index(seq, ctrl->initial_seq);
    WormholeSlot& slot = ctrl->slots[sidx];
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    if (ctrl->direct_mr_enabled == 0u) {
        uint32_t spins = 0u;
        while (!ds41::comm::ring_seq_reached(
                   ds41::comm::ring_host_load_acquire(&slot.cpu_done_seq), seq)) {
            if (ds41::comm::ring_host_load_acquire_u32(&ctrl->fault) != 0u) return false;
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) return false;
            ds41::comm::ring_cpu_pause();
        }
        return slot.status == ds41::comm::kRingStatusOk;
    }

    const bool is_high_m = (slot.mode == WormholeMode::HIGH_M_RS_F32_AG_BF16);
    const size_t wire_bytes = is_high_m
        ? wormhole_subq_bf16_bytes(static_cast<int>(slot.M))
        : wormhole_wave_bytes_low_m(static_cast<int>(slot.M));
    const bool dual = ds41::comm::ring_use_dual_rail(
        wire_bytes, slot.flags, ctrl->rsbal_enabled != 0u, static_cast<size_t>(ctrl->rsbal_min_bytes));

    // Poll Wave 3 first (tail wave), then verify Waves 2, 1, 0!
    const int check_order[4] = {3, 2, 1, 0};
    for (int idx = 0; idx < 4; ++idx) {
        const int w = check_order[idx];
        uint32_t spins = 0u;
        for (;;) {
            if (ds41::comm::ring_host_load_acquire_u32(&ctrl->fault) != 0u) return false;
            bool ok = true;
            if (is_high_m) {
                ok = ds41::comm::ring_seq_reached(
                    ds41::comm::ring_host_load_acquire(&slot.local_wave_aux_ready_seq[w].seq), seq);
            }
            if (ok) {
                for (int k = 0; k < static_cast<int>(kWormholePeers); ++k) {
                    if (!ds41::comm::ring_seq_reached(
                            ds41::comm::ring_host_load_acquire(&slot.peer_wave_rx_flag[k][w][0].seq), seq)) {
                        ok = false;
                        break;
                    }
                    if (dual && !ds41::comm::ring_seq_reached(
                            ds41::comm::ring_host_load_acquire(&slot.peer_wave_rx_flag[k][w][1].seq), seq)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) break;
            if ((++spins & 4095u) == 0u && std::chrono::steady_clock::now() > dl) return false;
            ds41::comm::ring_cpu_pause();
        }
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return ds41::comm::ring_host_load_acquire_u32(&ctrl->fault) == 0u;
}

// Host-side canonical Low-M 1-Hop AR reduction: wave-major -> row-major [M, 5120]
inline void wormhole_host_reduce_low_m(
    const WormholeControl* ctrl,
    uint64_t seq,
    float* out_f32,
    uint16_t* out_bf16
) noexcept {
    const uint32_t sidx = wormhole_slot_index(seq, ctrl->initial_seq);
    const WormholeSlot& slot = ctrl->slots[sidx];
    const int M = static_cast<int>(slot.M);
    const int self_rank = static_cast<int>(ctrl->self_rank);

    const float* r[4]{nullptr, nullptr, nullptr, nullptr};
    r[self_rank] = reinterpret_cast<const float*>(slot.tx_buf);
    for (int k = 0; k < static_cast<int>(kWormholePeers); ++k) {
        r[ds41::comm::ring_peer_rank(self_rank, k)] = reinterpret_cast<const float*>(slot.rx_buf[k]);
    }

    for (int m = 0; m < M; ++m) {
        for (int c = 0; c < kWormholeHiddenSize; ++c) {
            const size_t src_i = wormhole_tx_index_low_m(M, m, c);
            const size_t dst_i = static_cast<size_t>(m) * static_cast<size_t>(kWormholeHiddenSize) + static_cast<size_t>(c);
            const float sum = (r[0][src_i] + r[1][src_i]) + (r[2][src_i] + r[3][src_i]);
            if (out_f32)  out_f32[dst_i]  = sum;
            if (out_bf16) out_bf16[dst_i] = ds41::comm::float_to_bf16_rn(sum);
        }
    }
}

// Host-side canonical High-M BF16 unpack: wave+subq -> row-major [M, 5120]
inline void wormhole_host_unpack_high_m_bf16(
    const WormholeControl* ctrl,
    uint64_t seq,
    uint16_t* out_bf16
) noexcept {
    const uint32_t sidx = wormhole_slot_index(seq, ctrl->initial_seq);
    const WormholeSlot& slot = ctrl->slots[sidx];
    const int M = static_cast<int>(slot.M);
    const int self_rank = static_cast<int>(ctrl->self_rank);

    const uint16_t* q[4]{nullptr, nullptr, nullptr, nullptr};
    q[self_rank] = reinterpret_cast<const uint16_t*>(slot.aux_buf);
    for (int k = 0; k < static_cast<int>(kWormholePeers); ++k) {
        q[ds41::comm::ring_peer_rank(self_rank, k)] = reinterpret_cast<const uint16_t*>(slot.rx_buf[k]);
    }

    for (int m = 0; m < M; ++m) {
        for (int w = 0; w < kWormholeNumWaves; ++w) {
            for (int owner = 0; owner < 4; ++owner) {
                const size_t src_base = wormhole_subq_buf_index(M, m, w, 0);
                const size_t dst_base = static_cast<size_t>(m) * static_cast<size_t>(kWormholeHiddenSize) +
                                        static_cast<size_t>(w * kWormholeWaveCols + owner * kWormholeSubQuarterCols);
                std::memcpy(out_bf16 + dst_base, q[owner] + src_base,
                            static_cast<size_t>(kWormholeSubQuarterCols) * sizeof(uint16_t));
            }
        }
    }
}

} // namespace ds41::wormhole
