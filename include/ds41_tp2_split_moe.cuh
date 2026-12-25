#pragma once

// ============================================================================
// include/ds41_tp2_split_moe.cuh — TP=2 (I_rank = 1152) 0-ULP Split-Dispatch
//   Hybrid RAM (`cudaMalloc`) + Cold NVMe (`HOST_NUMA` VMM) MoE Kernels
//
// Target hardware: NVIDIA GB10 (sm_121a), 48 SMs, 24 MiB L2, 100 KiB SMEM/SM,
//   unified Grace-Blackwell coherent memory.
//
// Architectural Invariants:
//   1. ZERO Staging Copy Before Cold Compute:
//      - Hot resident experts live in `cudaMalloc` (`hot_w*_ptrs[e]`), giving
//        high L2 cache reuse across active tokens.
//      - Cold NVMe experts land via zero-copy `O_DIRECT` `io_uring` directly
//        into fixed 9.000 MiB `CU_MEM_LOCATION_TYPE_HOST_NUMA` VMM slots.
//      - Phase B decode kernels read cold weights/scales directly from those
//        `HOST_NUMA` slots via system-scope acquire pointer loads
//        (`ld.acquire.sys.global.u64` on `cold_slot_ptrs[e]` after
//        `ld.acquire.sys.global.u64` + `fence.acq_rel.sys`).
//      - Mode A promotions (`HOST_NUMA` staging -> `cudaMalloc` resident slot)
//        execute on GPU via `rt_tp2_promote_staging_to_resident_kernel` (NEVER
//        CPU `std::memcpy` onto `cudaMalloc`!), clearing transient
//        `cold_staging_ptrs` and releasing `promo_done_seq` back to the proxy.
//      - Prefill cold sweeps reuse pre-encoded per-physical-slot `CUtensorMap`
//        descriptors (`Tp2PhysicalSlotTmaBank`, encoded once at boot — zero
//        runtime TMA encoding, zero weight copy!).
//   2. HARD 0-ULP CANONICAL COMBINE INVARIANT:
//      - NEVER accumulate hot experts into `d_moe_out` before cold experts!
//        Floating-point addition is non-associative, so accumulating hot first
//        and cold second breaks exact bit-for-bit parity whenever hot/cold
//        residency changes.
//      - Decode (Method 1): BOTH Phase A (hot `cudaMalloc`) and Phase B (cold
//        `HOST_NUMA` VMM) write ONLY into disjoint per-`(tok, k_slot)` FP32
//        partials `d_partials[(tok * 6 + slot) * H + col]`.
//      - Phase C executes ONE canonical ascending-slot (`s = 0..5`, matching
//        canonical ascending `expert_id` order) `__fadd_rn` fold from
//        `d_shared_out` + `d_partials` into `d_moe_out`, guaranteeing exact
//        0-ULP bit-for-bit equality across ALL 64 `(hot/cold)^6` residency
//        patterns and identical bits to all-resident `p13c<1152>` / `LPT<1152>`.
//      - Prefill (Method 2): Dedicated double-buffered `HOST_NUMA` cold bank
//        (`2 x 64 = 128` slots) never mutates the decode hot cache / LRU.
//        Single-sweep layers patch effective pointer/TMA tables and feed
//        unmodified ticket-ordered `P24A<1152>` (canonical ascending-slot
//        accumulation); multi-sweep layers (`num_cold > bank_slots`) write
//        disjoint partials per sweep and fold with Phase C canonical combine.
//   3. SMEM / Occupancy Budgets (GB10, 100 KiB SMEM/SM):
//      - Decode W1+W3 (`M_TILE=8`): ~20.7 KiB -> 4 CTAs/SM, 0 spills.
//      - Decode W2 (`K_DIM=1152`, `K_CHUNK=576`):
//          * `M_SUB=1` (`M_TILE=16`): 21,652 B (<= 32 KiB) -> 4 CTAs/SM.
//          * `M_SUB=2` (`M_TILE=32`): 32,292 B (<= 32 KiB) -> 3 CTAs/SM.
// ============================================================================

#include "ds41_config.h"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_nvme_offload_spec.hpp"
#include "ds41_ptx_l2_hints.cuh"
#include "ds41_split_strips.cuh"
#include "ds41_tp2_cold_shield.hpp"
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_doorbell_abi.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#include "ds41_decode_moe_opt.cuh"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_prefill_tma.cuh"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

namespace ds41::tp2_split_moe {

// ============================================================================
// 1. Streaming Offload Expert Record Geometry & VMM Slab Constants (TP=1 & TP=2)
// ============================================================================
inline constexpr int kTp2Hidden          = ds41::kHiddenSize;            // 5120
inline constexpr int kTp2InterRank       = ds41::moe_w2::kTp2InterPerRank; // 1152
inline constexpr int kTp1InterRank       = ds41::moe_w2::kTp1InterPerRank; // 2304
inline constexpr int kTp2TopK            = ds41::kTopK;                  // 6
inline constexpr int kTp2NumExperts      = ds41::kNumRoutedExperts;      // 384
inline constexpr int kTp2BitmapWords     = (kTp2NumExperts + 63) / 64;   // 6 uint64_t = 384 bits
inline constexpr int kTp2KBlksH          = kTp2Hidden / 32;              // 160
inline constexpr int kTp2KBlksI          = kTp2InterRank / 32;           // 36
inline constexpr int kTp1KBlksI          = kTp1InterRank / 32;           // 72
inline constexpr int kTp2ChunkDim        = 576;
inline constexpr int kTp2ChunkBlks       = 18;
inline constexpr size_t kTp2NvmeMdtsBytes = 128u * 1024u;

inline constexpr size_t tp2_align_up(size_t v, size_t a) noexcept {
    return (a <= 1u) ? v : ((v + (a - 1u)) & ~(a - 1u));
}

// Slot geometry: `ds41_nvme_offload_spec.hpp` is the only definition (TP=2: 1152 -> 9.000 MiB, TP=1: 2304 -> 18.000 MiB).
using OffloadBlobOffsets = ds41::tp::OffloadBlobOffsets;
using ds41::tp::make_offload_blob_offsets;

inline constexpr OffloadBlobOffsets kTp2BlobOffsets = make_offload_blob_offsets(kTp2InterRank);
inline constexpr OffloadBlobOffsets kTp1BlobOffsets = make_offload_blob_offsets(kTp1InterRank);

// Expert widths that the split kernels below are compiled for.
inline constexpr bool offload_width_supported(int inter_rank) noexcept {
    return inter_rank == kTp1InterRank || inter_rank == kTp2InterRank;
}

template <class Fn>
inline constexpr auto with_offload_k_dim(int inter_rank, Fn&& fn) {
    if (inter_rank == kTp1InterRank) return fn(std::integral_constant<int, kTp1InterRank>{});
    return fn(std::integral_constant<int, kTp2InterRank>{});
}

// Exact byte sizes of one TP=2 (`H=5120, I_rank=1152`) MXFP4 + raw UE8M0 expert.
inline constexpr size_t kTp2W1Bytes        = kTp2BlobOffsets.w1_bytes;         // 2,949,120 B
inline constexpr size_t kTp2W3Bytes        = kTp2BlobOffsets.w3_bytes;         // 2,949,120 B
inline constexpr size_t kTp2W2Bytes        = kTp2BlobOffsets.w2_bytes;         // 2,949,120 B
inline constexpr size_t kTp2S1Bytes        = kTp2BlobOffsets.s1_bytes;         //   184,320 B
inline constexpr size_t kTp2S3Bytes        = kTp2BlobOffsets.s3_bytes;         //   184,320 B
inline constexpr size_t kTp2S2Bytes        = kTp2BlobOffsets.s2_bytes;         //   184,320 B

// Role-Major W13/W2 offsets inside a physical 9.000 MiB streaming slot:
//   W13 (6.000 MiB = 48 x 128 KiB = 6 x 8 SQEs): [W1, W3, S1, S3, 24 KiB zero pad]
//   W2  (3.000 MiB = 24 x 128 KiB = 3 x 8 SQEs): [W2, S2, 12 KiB zero tail pad]
inline constexpr size_t kTp2OffW1          = kTp2BlobOffsets.off_w1;           //         0 B
inline constexpr size_t kTp2OffW3          = kTp2BlobOffsets.off_w3;           // 2,949,120 B (64 KiB TMA)
inline constexpr size_t kTp2OffS1          = kTp2BlobOffsets.off_s1;           // 5,898,240 B (64 KiB / 4 KiB)
inline constexpr size_t kTp2OffS3          = kTp2BlobOffsets.off_s3;           // 6,082,560 B (4 KiB)
inline constexpr size_t kTp2W13BlockBytes  = kTp2BlobOffsets.w13_block_bytes;  // 6,291,456 B (6.000 MiB)
inline constexpr size_t kTp2W13PadBytes    = kTp2BlobOffsets.w13_pad_bytes;    //    24,576 B
inline constexpr size_t kTp2OffW2          = kTp2BlobOffsets.off_w2;           // 6,291,456 B (1 MiB / 64 KiB TMA)
inline constexpr size_t kTp2OffS2          = kTp2BlobOffsets.off_s2;           // 9,240,576 B (64 KiB / 4 KiB)
inline constexpr size_t kTp2RawRecordBytes = kTp2BlobOffsets.payload_bytes; // 9,424,896 B (Role-Major payload)

// Padded physical slot stride: 9.000 MiB = 72 x 128 KiB = 9 x (8 x 128 KiB) mod-8 IRQ-coalesced.
inline constexpr size_t kTp2SlotStrideBytes   = kTp2BlobOffsets.slot_bytes; // 9,437,184 B
inline constexpr size_t kTp2SlotPadBytes      = kTp2BlobOffsets.tail_pad_bytes;    //    12,288 B
inline constexpr int    kTp2MdtsChunksPerSlot = static_cast<int>(kTp2BlobOffsets.mdts_total_chunks); // 72

// Slab split cap: 112 slots x 9 MiB = 1,008 MiB < 1 GiB (4 slabs cover all 384 experts/layer).
inline constexpr int    kTp2SlabSplitSlots    = static_cast<int>(kTp2BlobOffsets.slab_layout().split_slots);     // 112
inline constexpr int    kTp2SlabsPerLayer     = static_cast<int>(kTp2BlobOffsets.slab_layout().slabs_per_layer); // 4
inline constexpr size_t kTp2MaxSlabBytes      = kTp2BlobOffsets.slab_layout().max_slab_bytes;

// Prefill Method 2 dedicated double-buffered cold scratch bank (never mutates decode LRU!).
inline constexpr int    kTp2PrefillBankHalfSlots  = 64;
inline constexpr int    kTp2PrefillBankTotalSlots = 2 * kTp2PrefillBankHalfSlots; // 128 slots = 1,152 MiB
inline constexpr float  kTp2PrefillSparseRatio    = 0.25f;

static_assert(kTp2OffW1 % 65536u == 0u && kTp2OffW3 % 65536u == 0u && kTp2OffW2 % 65536u == 0u);
static_assert(kTp2OffW2 == 6291456u && (kTp2OffW2 % kTp2NvmeMdtsBytes) == 0u);
static_assert(kTp2OffS1 % 4096u == 0u && kTp2OffS3 % 4096u == 0u && kTp2OffS2 % 4096u == 0u);
static_assert(kTp2W13PadBytes == 24576u);
static_assert(kTp2RawRecordBytes == 9424896u);
static_assert(kTp2SlotPadBytes == 12288u);
static_assert(kTp2SlotStrideBytes == 9437184u);
static_assert(kTp2SlotStrideBytes >= kTp2RawRecordBytes);
static_assert(kTp2SlotStrideBytes % kTp2NvmeMdtsBytes == 0u);
static_assert((kTp2MdtsChunksPerSlot % 8) == 0);
static_assert(kTp2MaxSlabBytes < (1024ull * 1024ull * 1024ull));
static_assert(kTp2SlabsPerLayer == 4);

// ============================================================================
// 2. Canonical 4-Slot Ring GPU <-> CPU Doorbell ABI (`ds41_tp2_doorbell_abi.hpp`)
//    Single source of truth shared between CUDA split-MoE kernels and the host NVMe proxy.
// ============================================================================
using Tp2DoorbellAbi     = ds41::tp2::Tp2DoorbellAbi;
using Tp2ColdDoorbell    = ds41::tp2::Tp2DoorbellAbi;
using Tp2DoorbellSlot    = ds41::tp2::Tp2DoorbellSlot;
using Tp2PromotionRecord = ds41::tp2::Tp2PromotionRecord;
using Tp2SplitSlotTable  = ds41::tp2::Tp2SplitSlotTable;
using Tp2DoorbellFault   = ds41::tp2::Tp2DoorbellFault;

inline constexpr uint32_t kTp2FaultNone                 = ds41::tp2::kTp2FaultNone;
inline constexpr uint32_t kTp2FaultTimeout              = ds41::tp2::kTp2FaultTimeout;
inline constexpr uint32_t kTp2FaultIoError              = ds41::tp2::kTp2FaultIoError;
inline constexpr uint32_t kTp2FaultInvalid              = ds41::tp2::kTp2FaultInvalid;
inline constexpr uint32_t kTp2FaultOverCap              = ds41::tp2::kTp2FaultOverCap;
inline constexpr uint32_t kTp2FaultAborted              = ds41::tp2::kTp2FaultAborted;
inline constexpr uint32_t kTp2RingStatusTransportFailed = ds41::tp2::kTp2RingStatusTransportFailed;

static_assert(kTp2OffW1 == ds41::tp2::kTp2AbiOffW1);
static_assert(kTp2OffW3 == ds41::tp2::kTp2AbiOffW3);
static_assert(kTp2OffW2 == ds41::tp2::kTp2AbiOffW2);
static_assert(kTp2OffS1 == ds41::tp2::kTp2AbiOffS1);
static_assert(kTp2OffS3 == ds41::tp2::kTp2AbiOffS3);
static_assert(kTp2OffS2 == ds41::tp2::kTp2AbiOffS2);
static_assert(kTp2RawRecordBytes == ds41::tp2::kTp2AbiRawRecordBytes);
static_assert(kTp2SlotStrideBytes == ds41::tp2::kTp2AbiSlotStrideBytes);

// Device counters of the promotion kernel: [0] CTAs done, [1 + i] wide-row pool bytes reserved by promotion i.
inline constexpr uint32_t kTp2PromoCtrWords = 1u + ds41::tp2::kTp2DoorbellMaxPromotions;

// What the two copy kernels of a layer take from the proxy, in device memory. The words lie in host memory, which serves
// loads of one word by many blocks one after the other, 0.2 us each. So the wait kernels in front of the copies, one block
// each, read them for all: that of W13 for the early copy, that of W2 for the last one.
struct PromoOrders {
    uint64_t target;      // the request they belong to
    uint32_t n;           // records in use
    bool     faulted;
    bool     w13_written; // the early kernel writes the first half
    Tp2PromotionRecord records[ds41::tp2::kTp2DoorbellMaxPromotions];
};
static_assert(offsetof(PromoOrders, records) % 16u == 0u && offsetof(ds41::tp2::Tp2DoorbellAbi, out_promotions) % 16u == 0u);

// ============================================================================
// 3. SMEM Budget & Occupancy Verification Constants (Host-Testable!)
// ============================================================================
template <int K_DIM>
struct TpSplitSmemBudget {
    static_assert(K_DIM == kTp2InterRank || K_DIM == kTp1InterRank);
    static constexpr size_t kGb10SmemPerSm = 100u * 1024u; // 102,400 B usable SMEM/SM
    static constexpr size_t kThreeCtaCap   = 32u * 1024u;  // 32,768 B -> >= 3 CTAs/SM
    static constexpr size_t kOneCtaCap     = 99u * 1024u;  // 101,376 B -> 1 CTA/SM

    // Decode W1+W3 indirect kernel (`M_TILE=8`, `smA[8][32]` + `smW1[32][16]` + `smW3[32][16]` + meta)
    static constexpr size_t kDecodeW1W3SmemBytes =
        (8u * 32u + 32u * 16u + 32u * 16u) * 16u + 8u * 4u * 4u + 8u * 8u + 4u; // 20,676 B -> 4 CTAs/SM

    // Batched Decode / Prefill W1+W3 tiled kernel (`M_TILE=32`, `smA[32][32]` + `smW1[32][16]` + `smW3[32][16]` + meta)
    static constexpr size_t kDecodeW1W3M32SmemBytes =
        (32u * 32u + 32u * 16u + 32u * 16u) * 16u + 32u * 4u * 4u + 32u * 8u + 4u; // 33,540 B -> 3 CTAs/SM

    // Decode W2 partials kernel (`K_DIM` in {1152, 2304}, `K_CHUNK=576`, `Geom<K_DIM>`)
    static constexpr size_t kDecodeW2Sub1SmemBytes = ds41::moe_w2::Geom<K_DIM>::smem_bytes(16); // 21,652 B
    static constexpr size_t kDecodeW2Sub2SmemBytes = ds41::moe_w2::Geom<K_DIM>::smem_bytes(32); // 32,292 B

    static constexpr int kDecodeW1W3CtasPerSm    = 4;
    static constexpr int kDecodeW1W3M32CtasPerSm = 3;
    static constexpr int kDecodeW2Sub1CtasPerSm  = ds41::moe_w2::Geom<K_DIM>::kCtasSub1; // 4
    static constexpr int kDecodeW2Sub2CtasPerSm  = ds41::moe_w2::Geom<K_DIM>::kCtasSub2; // 3
};

using Tp2SplitSmemBudget = TpSplitSmemBudget<kTp2InterRank>;
using Tp1SplitSmemBudget = TpSplitSmemBudget<kTp1InterRank>;

static_assert(Tp2SplitSmemBudget::kDecodeW1W3SmemBytes <= Tp2SplitSmemBudget::kThreeCtaCap);
static_assert(Tp2SplitSmemBudget::kDecodeW2Sub1SmemBytes <= Tp2SplitSmemBudget::kThreeCtaCap);
static_assert(Tp2SplitSmemBudget::kDecodeW2Sub2SmemBytes <= Tp2SplitSmemBudget::kThreeCtaCap);
static_assert(Tp1SplitSmemBudget::kDecodeW2Sub1SmemBytes == Tp2SplitSmemBudget::kDecodeW2Sub1SmemBytes);
static_assert(Tp1SplitSmemBudget::kDecodeW2Sub2SmemBytes == Tp2SplitSmemBudget::kDecodeW2Sub2SmemBytes);
static_assert(Tp2SplitSmemBudget::kDecodeW1W3SmemBytes * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm <=
              Tp2SplitSmemBudget::kGb10SmemPerSm);
static_assert(Tp2SplitSmemBudget::kDecodeW1W3M32SmemBytes * Tp2SplitSmemBudget::kDecodeW1W3M32CtasPerSm <=
              Tp2SplitSmemBudget::kGb10SmemPerSm);
static_assert(Tp2SplitSmemBudget::kDecodeW2Sub1SmemBytes * Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm <=
              Tp2SplitSmemBudget::kGb10SmemPerSm);
static_assert(Tp2SplitSmemBudget::kDecodeW2Sub2SmemBytes * Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm <=
              Tp2SplitSmemBudget::kGb10SmemPerSm);

// ============================================================================
// 3B. Wave B2 Decode Dispatch & Epilogue Planners (Host-Testable, 0-ULP)
// ============================================================================
// Batched decode W13 M_TILE=32 dispatch threshold & env gate (`DS41_TP2_DECODE_W13_M32`, default ON).
// At M >= 12 (C8 batched decode M = 16..48), popular experts receive 9..32 tokens; M_TILE=32
// reads W1+W3 weights ONCE per 32 rows instead of 2..4x with M_TILE=8, preserving exact K=0..159
// MMA order and exact1214 SwiGLU + UE8M0 quantization (0-ULP bit-identical).
inline constexpr int kTp2DecodeW13M32MinM  = 12;
inline constexpr int kTp2PrefillW13M32MinM = 64;

inline bool parse_tp2_decode_w13_m32_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return true;
    return std::atoi(v) != 0;
}

inline bool env_tp2_decode_w13_m32_enabled() noexcept {
    static const bool on = parse_tp2_decode_w13_m32_env(std::getenv("DS41_TP2_DECODE_W13_M32"));
    return on;
}

inline constexpr bool tp2_should_use_w1w3_m32(int M, bool decode_m32_enabled) noexcept {
    return (M >= kTp2PrefillW13M32MinM) || (decode_m32_enabled && M >= kTp2DecodeW13M32MinM);
}

// DS41_TP2_DECODE_STREAM, on by default: a decode pass reads its experts straight into registers in address order
// (ds41_split_strips.cuh): the resident ones in one launch, and W2 of the cold ones. 0: staged in shared memory.
inline constexpr bool kTp2DecodeStreamDefault = true;

inline bool parse_tp2_decode_stream_env(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' ? kTp2DecodeStreamDefault : v[0] != '0';
}

inline bool env_tp2_decode_stream() noexcept {
    static const bool on = parse_tp2_decode_stream_env(std::getenv("DS41_TP2_DECODE_STREAM"));
    return on;
}

// Mode A vs Mode B promotion epilogue launch plan (100% CUDA-Graph safe).
struct Tp2PromoteLaunchConfig {
    bool is_mode_a      = false;
    int  grid_ctas      = 1;
    bool overlap_on_aux = false;
};

inline constexpr Tp2PromoteLaunchConfig plan_tp2_promote_launch(
    bool is_mode_a,
    bool has_aux_stream,
    bool has_sync_events
) noexcept {
    Tp2PromoteLaunchConfig cfg{};
    cfg.is_mode_a      = is_mode_a;
    cfg.grid_ctas      = is_mode_a ? 32 : 1; // 48 are slower beside other work
    cfg.overlap_on_aux = is_mode_a && has_aux_stream && has_sync_events;
    return cfg;
}

// The default of the next three switches: on at W=2, where they were measured together, off at W=1. W=3 and W=4 keep every
// expert in memory and have no use for them.
inline bool on_at_two_ranks(int world_size, const char* env) noexcept {
    return (env != nullptr && env[0] != '\0') ? std::atoi(env) != 0 : world_size == 2;
}

// DS41_TP2_PROMO_STREAM: the promotions of a layer get a stream of their own, which the next layer joins before its split
// writes the request state that they read. Without it they end before the all-reduce of their own layer.
inline bool promo_stream_on(bool is_mode_a, int world_size, const char* env) noexcept {
    return is_mode_a && on_at_two_ranks(world_size, env);
}

// DS41_TP2_COLD_BESIDE: the cold experts of a decode layer, with both waits for the drive, run beside the resident ones on
// the promotion stream, not behind them. A layer without misses then no longer pays for their empty launches in turn.
inline bool cold_beside_on(bool is_mode_a, int world_size, const char* env) noexcept {
    return is_mode_a && on_at_two_ranks(world_size, env);
}

// DS41_TP2_COMBINE_TX: the sum of a decode layer goes straight into the send buffer of its all-reduce.
inline bool combine_tx_on(int world_size, const char* env) noexcept {
    return world_size > 1 && on_at_two_ranks(world_size, env);
}

// Written by the kernel in front of a combine, read by its blocks.
struct Tp2CombineState {
    uint32_t fault;   // the fault word of the host as this layer sees it
    uint32_t arrived; // blocks of the combine that have written their part of `tx`
    float*   tx;      // send buffer of the next all-reduce, null if the ring gave no send credit
};

// Doorbell flags of every decode request. DS41_TP2_EARLY_PROMOTE: write the W13 half of a promotion while the GPU waits
// for W2. It needs the two-phase read and resident slots that the GPU fills (Mode A). Default: on at W=1, where it
// measured 1 to 2 % faster, off at W=2, where it made no difference.
inline uint32_t decode_doorbell_flags(
    bool role_major, bool is_mode_a, int world_size, const char* early_promote_env) noexcept {
    if (!role_major) return ds41::tp2::kTp2DoorbellFlagNone;
    const bool wanted = (early_promote_env != nullptr && early_promote_env[0] != '\0') ? std::atoi(early_promote_env) != 0
                                                                                       : world_size == 1;
    const bool early = is_mode_a && wanted;
    return ds41::tp2::kTp2DoorbellFlagRoleMajorSplit |
           (early ? ds41::tp2::kTp2DoorbellFlagEarlyPromote : ds41::tp2::kTp2DoorbellFlagNone);
}

// ============================================================================
// 4. Host Reference Helpers (Split Schedule, Canonical Combine, Prefill Bank
//    Sweep Planner, and 36-Block Hybrid Scale Chunk Decoder)
// ============================================================================
struct Tp2SplitScheduleHost {
    std::vector<int32_t> hot_ei_map;
    std::vector<int32_t> cold_ei_map;
    std::vector<int32_t> cold_eids;
    std::vector<uint8_t> tok_cold_mask; // [M], bit s set iff token's slot s is cold
    std::array<uint64_t, kTp2BitmapWords> hot_bm{};
    std::array<uint64_t, kTp2BitmapWords> cold_bm{};
    int num_nvme_misses = 0;
};

// Mirrors `rt_tp2_split_hot_cold_csr_kernel` bit-for-bit on host.
// `hot_resident[e]` = true iff expert `e` resides in `cudaMalloc`.
// `cold_slot_loaded[e]` = true iff cold expert `e` is already staged in `HOST_NUMA` VMM.
inline Tp2SplitScheduleHost split_hot_cold_schedule_host(
    int M,
    int n_act,
    const int32_t* active_exp,
    const int32_t* expert_offs,
    const int32_t* expert_rows,
    const uint8_t* pair_slot,
    const bool* hot_resident,
    const bool* cold_slot_loaded = nullptr,
    ds41::cold_shield::Rows* cold_shield = nullptr, // `live` falls here as it does on the GPU
    float cold_shield_tau = 0.0f
) {
    Tp2SplitScheduleHost out{};
    out.tok_cold_mask.assign(static_cast<size_t>(M > 0 ? M : 0), 0u);
    std::vector<int> first_row(static_cast<size_t>(n_act > 0 ? n_act : 0), 0);
    if (cold_shield != nullptr) {
        uint32_t new_cold[ds41::cold_shield::kMaxRows]{};
        for (int ei = 0; ei < n_act; ++ei) {
            int first = cold_shield->rows;
            for (int p = expert_offs[ei]; p < expert_offs[ei + 1]; ++p) {
                first = std::min(first, ds41::cold_shield::deciding_row(expert_rows[p], cold_shield->rows));
            }
            first_row[static_cast<size_t>(ei)] = first;
            const int e = active_exp[ei];
            if (first > 0 && first < cold_shield->rows && e >= 0 && e < kTp2NumExperts && !hot_resident[e]) ++new_cold[first];
        }
        cold_shield->live = ds41::cold_shield::live_prefix(
            cold_shield->live, cold_shield->surv, new_cold, cold_shield_tau);
    }
    for (int ei = 0; ei < n_act; ++ei) {
        const int e = active_exp[ei];
        if (e < 0 || e >= kTp2NumExperts) continue;
        if (cold_shield != nullptr &&
            ds41::cold_shield::is_cut(first_row[static_cast<size_t>(ei)], cold_shield->rows, cold_shield->live)) continue;
        const int w = e >> 6;
        const uint64_t bit = 1ull << (e & 63);
        if (hot_resident[e]) {
            out.hot_ei_map.push_back(ei);
            out.hot_bm[static_cast<size_t>(w)] |= bit;
        } else {
            out.cold_ei_map.push_back(ei);
            out.cold_eids.push_back(e);
            out.cold_bm[static_cast<size_t>(w)] |= bit;
            if (!cold_slot_loaded || !cold_slot_loaded[e]) {
                ++out.num_nvme_misses;
            }
            const int p0 = expert_offs[ei];
            const int p1 = expert_offs[ei + 1];
            for (int p = p0; p < p1; ++p) {
                const int tok = expert_rows[p];
                const int slot = static_cast<int>(pair_slot[p]);
                if (tok >= 0 && tok < M && slot >= 0 && slot < kTp2TopK) {
                    out.tok_cold_mask[static_cast<size_t>(tok)] |= static_cast<uint8_t>(1u << slot);
                }
            }
        }
    }
    return out;
}

// Exact IEEE-754 left-associated FP32 canonical combine matching `rt_tp2_canonical_combine_f32_kernel`,
// `p13c`, `LPT`, and `P24A`: `((((((shared + p[0]) + p[1]) + p[2]) + p[3]) + p[4]) + p[5])`.
// Supports column-tiled partials of width `H` written into `[M, out_stride]` at `[col0, col0 + H)`.
// Fail-closed: when `fault != kTp2FaultNone`, zeros the target columns of `moe_out` instead of summing stale partials.
inline void canonical_combine_f32_host(
    const float* shared_out, // [M, out_stride] (nullable; may alias moe_out)
    const float* partials,   // [M * kTp2TopK, H] indexed by (tok * kTp2TopK + slot)
    float* moe_out,          // [M, out_stride]
    int M,
    int H,
    uint32_t fault = kTp2FaultNone,
    int out_stride = 0,
    int col0 = 0,
    const ds41::cold_shield::Rows* cold_shield = nullptr
) noexcept {
    if (M <= 0 || H <= 0) return;
    const int eff_stride = (out_stride > 0) ? out_stride : H;
    if (fault != kTp2FaultNone) {
        for (int tok = 0; tok < M; ++tok) {
            std::memset(
                moe_out + static_cast<size_t>(tok) * static_cast<size_t>(eff_stride) + static_cast<size_t>(col0),
                0,
                static_cast<size_t>(H) * sizeof(float));
        }
        return;
    }
    for (int tok = 0; tok < M; ++tok) {
        const size_t row_off = static_cast<size_t>(tok) * static_cast<size_t>(eff_stride) + static_cast<size_t>(col0);
        const size_t pbase = static_cast<size_t>(tok) * static_cast<size_t>(kTp2TopK);
        const bool cut = cold_shield != nullptr && ds41::cold_shield::is_cut(tok, cold_shield->rows, cold_shield->live);
        for (int col = 0; col < H; ++col) {
            float acc = shared_out ? shared_out[row_off + static_cast<size_t>(col)] : 0.0f;
            for (int s = 0; s < kTp2TopK && !cut; ++s) {
                volatile float sum = acc + partials[(pbase + static_cast<size_t>(s)) * static_cast<size_t>(H) +
                                                    static_cast<size_t>(col)];
                acc = sum;
            }
            moe_out[row_off + static_cast<size_t>(col)] = acc;
        }
    }
}

// Method 2 Prefill cold scratch bank planner (ZERO mutation of decode hot cache / LRU!).
struct Tp2PrefillSweep {
    int bank_half;        // 0 or 1 (double-buffered ping-pong)
    int slot_offset;      // First physical slot index inside bank
    int cold_begin;       // Index into `cold_eids`
    int cold_count;       // Number of cold experts loaded in this sweep
};

struct Tp2PrefillBankPlan {
    int  num_hot               = 0;
    int  num_cold              = 0;
    bool sparse_demand_mode    = false; // True when touched cold < 25% of cold partition
    bool single_shot_p24a      = false; // True when all cold fit in bank -> direct ticketed P24A<1152>!
    bool requires_partials_fold = false; // True when num_cold > bank_slots -> multi-sweep partials + Phase C
    bool mutates_decode_cache  = false; // Architectural invariant: ALWAYS false!
    std::vector<Tp2PrefillSweep> sweeps;
};

inline constexpr bool use_sparse_demand_reads(int touched_cold, int total_cold_in_layer) noexcept {
    if (total_cold_in_layer <= 0) return true;
    return static_cast<float>(touched_cold) < (kTp2PrefillSparseRatio * static_cast<float>(total_cold_in_layer));
}

inline Tp2PrefillBankPlan plan_prefill_cold_sweeps(
    int num_hot,
    int num_cold,
    int total_cold_in_layer,
    int half_slots = kTp2PrefillBankHalfSlots
) {
    Tp2PrefillBankPlan plan{};
    plan.num_hot = num_hot;
    plan.num_cold = num_cold;
    plan.sparse_demand_mode = use_sparse_demand_reads(num_cold, total_cold_in_layer);
    plan.mutates_decode_cache = false;

    const int eff_half = (half_slots > 0) ? half_slots : kTp2PrefillBankHalfSlots;
    const int total_bank = 2 * eff_half;
    if (num_cold <= 0) {
        plan.single_shot_p24a = true;
        plan.requires_partials_fold = false;
        return plan;
    }

    plan.single_shot_p24a = (num_cold <= total_bank);
    plan.requires_partials_fold = !plan.single_shot_p24a;

    int pos = 0;
    int half = 0;
    while (pos < num_cold) {
        const int take = std::min(eff_half, num_cold - pos);
        plan.sweeps.push_back(Tp2PrefillSweep{half, half * eff_half, pos, take});
        pos += take;
        half ^= 1;
    }
    return plan;
}

// Zero-extra-RAM Prefill Hot-Bank Interleaving slice planner (0-ULP):
// Splits `n_hot` active hot experts into `max(1, num_chunks)` contiguous,
// disjoint slices (when `num_chunks >= 2`) so GPU hot compute interleaves
// 1:1 with double-buffered cold-bank NVMe chunks instead of stalling NVMe
// behind an entire 252-expert hot wave.
struct Tp2HotSliceRange {
    int32_t begin = 0;
    int32_t count = 0;
};

inline constexpr uint32_t tp2_prefill_num_hot_slices(int32_t n_hot, uint32_t num_chunks) noexcept {
    if (n_hot <= 0) return 0u;
    return (num_chunks >= 2u) ? num_chunks : 1u;
}

inline constexpr Tp2HotSliceRange tp2_prefill_hot_slice(
    int32_t n_hot,
    uint32_t num_chunks,
    uint32_t slice_idx
) noexcept {
    if (n_hot <= 0) return {0, 0};
    const uint32_t slices = (num_chunks >= 2u) ? num_chunks : 1u;
    if (slice_idx >= slices) return {n_hot, 0};
    const uint32_t base = static_cast<uint32_t>(n_hot) / slices;
    const uint32_t rem  = static_cast<uint32_t>(n_hot) % slices;
    const uint32_t beg  = slice_idx * base + (slice_idx < rem ? slice_idx : rem);
    const uint32_t cnt  = base + (slice_idx < rem ? 1u : 0u);
    return {static_cast<int32_t>(beg), static_cast<int32_t>(cnt)};
}

// ============================================================================
// Zero-Extra-RAM 1-Sweep Column-Tiled W2 + Arena Stash Planner (0-ULP):
//   Partitions output width `H = 5120` into `T in {1, 2, 4, 8}` equal column
//   tiles of width `N_tile = H / T` (multiples of 64). Inside a TP=2 9.000 MiB
//   expert slot (`W2` @ 6,291,456, `S2` @ 9,240,576), W2 columns `[N_tile..H)`
//   are directly contiguous with `S2` (`(H - N_tile) * 576 + H * 36` bytes =
//   1,658,880 B at T=2). One single GPU D2D copy per active cold expert retains
//   all remaining W2 tiles + S2 scales in the idle scratch arena, turning 16K
//   prefill from 2 NVMe sweeps -> 1 NVMe sweep with ZERO extra RAM!
// ============================================================================
inline constexpr size_t kTp2PrefillArenaCsrTailBytes = 16ULL << 20; // 16 MiB

struct Tp2PrefillW2TilePlan {
    bool   use_arena         = false; // True when reusing d_pf_scratch_arena_
    int    num_tiles         = 1;     // T in {1, 2, 4, 8}
    int    tile_width        = 0;     // N_tile = H / T (multiple of 64 when T > 1)
    int    win_cap           = 1;     // Max rows per window (== M for 1-sweep)
    int    num_windows       = 1;     // ceil(M / win_cap) (== 1 for 1-sweep!)
    int    max_stashed_cold  = 0;     // Max active cold experts fitting in stash region
    size_t partials_offset   = 0u;    // Byte offset of pf_partials inside arena (0)
    size_t partials_bytes    = 0u;    // Byte size of [win_rows, 6, N_tile] FP32 partials
    size_t stash_offset      = 0u;    // 256B-aligned offset of cold W2-tail + S2 stash in arena
    size_t stash_src_off     = 0u;    // Byte offset inside the slot: off_w2 + N_tile * inter_rank/2
    size_t stash_copy_bytes  = 0u;    // Bytes copied per active cold expert: (H - N_tile)*inter_rank/2 + H*inter_rank/32
    size_t stash_slot_stride = 0u;    // 256B-aligned stride per stashed cold expert
    size_t stash_s2_off      = 0u;    // Byte offset of S2[0] inside a stashed slot: (H - N_tile)*inter_rank/2
    size_t stash_total_bytes = 0u;    // max_stashed_cold * stash_slot_stride
    size_t csr_tail_offset   = 0u;    // arena_bytes - csr_tail_bytes
    size_t csr_tail_bytes    = 0u;    // Reserved CSR tail bytes
    size_t arena_slack_bytes = 0u;    // Unused bytes between stash_end and csr_tail_offset
};

inline constexpr Tp2PrefillW2TilePlan plan_tp2_prefill_w2_tiles(
    int M,
    const OffloadBlobOffsets& blob, // geometry of the expert width of this rank (carries H)
    size_t arena_bytes,
    int n_cold_experts,
    int default_win_cap,
    bool enable_1sweep = true,
    size_t csr_tail_bytes = kTp2PrefillArenaCsrTailBytes
) noexcept {
    Tp2PrefillW2TilePlan plan{};
    const int H          = blob.hidden;
    const int inter_rank = blob.inter_per_rank;
    const int eff_default = (default_win_cap > 0) ? default_win_cap : 1;
    const int eff_m       = (M > 0) ? M : 0;
    const int eff_cold    = (n_cold_experts > 0) ? n_cold_experts : 0;
    plan.use_arena   = false;
    plan.num_tiles   = 1;
    plan.tile_width  = (H > 0) ? H : 0;
    plan.win_cap     = eff_default;
    plan.num_windows = (eff_m > 0) ? ((eff_m + eff_default - 1) / eff_default) : 0;

    if (eff_m <= 0 || H <= 0 || inter_rank <= 0) return plan;

    const size_t row_partials_t1 = static_cast<size_t>(kTp2TopK) * static_cast<size_t>(H) * sizeof(float);
    if (eff_m <= eff_default) {
        plan.partials_bytes = static_cast<size_t>(eff_m) * row_partials_t1;
        plan.num_windows    = 1;
        return plan;
    }

    if (arena_bytes <= csr_tail_bytes + row_partials_t1) {
        plan.partials_bytes = static_cast<size_t>(eff_default) * row_partials_t1;
        return plan;
    }

    const size_t usable_arena = arena_bytes - csr_tail_bytes;
    const int arena_cap_t1    = static_cast<int>(usable_arena / row_partials_t1);

    // 1. Prefer T = 1 single-window arena reuse when full-width partials already fit (zero stash copy).
    if (eff_m <= arena_cap_t1) {
        plan.use_arena         = true;
        plan.num_tiles         = 1;
        plan.tile_width        = H;
        plan.win_cap           = arena_cap_t1;
        plan.num_windows       = 1;
        plan.partials_offset   = 0u;
        plan.partials_bytes    = static_cast<size_t>(eff_m) * row_partials_t1;
        plan.stash_offset      = tp2_align_up(plan.partials_bytes, 256u);
        plan.csr_tail_offset   = usable_arena;
        plan.csr_tail_bytes    = csr_tail_bytes;
        plan.arena_slack_bytes = usable_arena - plan.partials_bytes;
        return plan;
    }

    // 2. Otherwise try smallest T in {2, 4, 8} so [M, 6, H/T] partials + cold W2/S2 stash fit in 1 sweep!
    const size_t kW2RowBytes = static_cast<size_t>(inter_rank / 2);
    const size_t kS2RowBytes = static_cast<size_t>(blob.k_blks_i);
    const bool slot_w2_s2_contiguous = (static_cast<size_t>(H) * kW2RowBytes == (blob.off_s2 - blob.off_w2));
    if (enable_1sweep && slot_w2_s2_contiguous) {
        constexpr int kTileChoices[3] = {2, 4, 8};
        for (int ti = 0; ti < 3; ++ti) {
            const int T = kTileChoices[ti];
            if ((H % (T * 64)) != 0) continue;
            const int n_tile = H / T;
            const size_t p_bytes = static_cast<size_t>(eff_m) * static_cast<size_t>(kTp2TopK) *
                                   static_cast<size_t>(n_tile) * sizeof(float);
            const size_t s_off = tp2_align_up(p_bytes, 256u);
            if (s_off > usable_arena) continue;
            const size_t w2_tail_b  = static_cast<size_t>(H - n_tile) * kW2RowBytes;
            const size_t s2_b       = static_cast<size_t>(H) * kS2RowBytes;
            const size_t copy_b     = w2_tail_b + s2_b;
            const size_t slot_str   = tp2_align_up(copy_b, 256u);
            const size_t stash_tot  = static_cast<size_t>(eff_cold) * slot_str;
            if (stash_tot <= (usable_arena - s_off)) {
                plan.use_arena         = true;
                plan.num_tiles         = T;
                plan.tile_width        = n_tile;
                plan.win_cap           = eff_m;
                plan.num_windows       = 1;
                plan.max_stashed_cold  = eff_cold;
                plan.partials_offset   = 0u;
                plan.partials_bytes    = p_bytes;
                plan.stash_offset      = s_off;
                plan.stash_src_off     = blob.off_w2 + static_cast<size_t>(n_tile) * kW2RowBytes;
                plan.stash_copy_bytes  = copy_b;
                plan.stash_slot_stride = slot_str;
                plan.stash_s2_off      = w2_tail_b;
                plan.stash_total_bytes = stash_tot;
                plan.csr_tail_offset   = usable_arena;
                plan.csr_tail_bytes    = csr_tail_bytes;
                plan.arena_slack_bytes = usable_arena - (s_off + stash_tot);
                return plan;
            }
        }
    }

    // 3. Fallback: existing T = 1 windowed loop (arena-backed when arena_cap_t1 > eff_default).
    if (arena_cap_t1 > eff_default) {
        plan.use_arena         = true;
        plan.num_tiles         = 1;
        plan.tile_width        = H;
        plan.win_cap           = arena_cap_t1;
        plan.num_windows       = (eff_m + arena_cap_t1 - 1) / arena_cap_t1;
        plan.partials_offset   = 0u;
        plan.partials_bytes    = static_cast<size_t>(arena_cap_t1) * row_partials_t1;
        plan.csr_tail_offset   = usable_arena;
        plan.csr_tail_bytes    = csr_tail_bytes;
        plan.arena_slack_bytes = usable_arena - plan.partials_bytes;
    } else {
        plan.partials_bytes = static_cast<size_t>(eff_default) * row_partials_t1;
    }
    return plan;
}

// Mirrors device-side monotonic `d_step_id_dev` progression in `rt_tp2_split_hot_cold_csr_kernel`
// (ensures CUDA Graph replay emits strictly monotonic `step_id` across steps while keeping all
// layers of a single step on the same `step_id`).
inline constexpr uint64_t tp2_advance_dev_step_id(
    uint64_t& cur_dev_step_id,
    uint32_t layer,
    uint64_t arg_step_id
) noexcept {
    if (layer == 0u || cur_dev_step_id == 0ull) {
        cur_dev_step_id = (cur_dev_step_id == 0ull && arg_step_id > 0ull)
            ? arg_step_id
            : (cur_dev_step_id + 1ull);
    }
    return cur_dev_step_id;
}

// Host reference mirroring the fused CSR + 4-slot ring doorbell state transition inside
// `rt_tp2_split_hot_cold_csr_kernel` (single 256T CTA: CSR partition + `req_seq` publish).
struct Tp2CsrDoorbellResultHost {
    bool     rang_doorbell   = false;
    bool     wait_required   = false;
    bool     faulted         = false;
    uint32_t fault           = kTp2FaultNone;
    uint64_t published_seq   = 0ull;
    uint32_t slot_flags      = ds41::tp2::kTp2DoorbellFlagNone;
    int      effective_cold  = 0;
};

inline Tp2CsrDoorbellResultHost tp2_csr_doorbell_transition_host(
    const Tp2SplitScheduleHost& sched,
    Tp2DoorbellAbi& doorbell,
    uint64_t& req_seq_state,
    uint64_t& step_id_dev,
    uint32_t layer,
    uint32_t phase_kind,
    uint32_t bank_half,
    uint64_t arg_step_id,
    bool always_notify_lru,
    uint32_t doorbell_flags,
    uint32_t& gpu_fault_latch
) noexcept {
    Tp2CsrDoorbellResultHost out{};
    const int nh = static_cast<int>(sched.hot_ei_map.size());
    const int nc = static_cast<int>(sched.cold_ei_map.size());
    const int nm = sched.num_nvme_misses;
    out.effective_cold = nc;

    const uint64_t eff_step_id = tp2_advance_dev_step_id(step_id_dev, layer, arg_step_id);
    const bool ring = (nm > 0) || (always_notify_lru && (nh > 0 || nc > 0));
    out.wait_required = ring && (nm > 0);
    if (!ring) return out;

    const uint64_t next_seq = req_seq_state + 1ull;
    uint32_t bp_fault = gpu_fault_latch;
    if (bp_fault == kTp2FaultNone) {
        bp_fault = doorbell.load_fault_acquire();
    }
    if (bp_fault == kTp2FaultNone && !doorbell.can_write_slot_acquire(next_seq)) {
        bp_fault = kTp2FaultTimeout;
    }

    if (bp_fault != kTp2FaultNone) {
        gpu_fault_latch |= bp_fault;
        doorbell.fault  |= bp_fault;
        out.faulted        = true;
        out.fault          = bp_fault;
        out.effective_cold = 0;
        out.wait_required  = true;
        return out;
    }

    req_seq_state = next_seq;
    Tp2DoorbellSlot& slot = doorbell.slot_for_seq(next_seq);
    slot.step_id          = eff_step_id;
    slot.layer            = layer;
    slot.flags            = (nc == 0)
        ? (doorbell_flags | ds41::tp2::kTp2DoorbellFlagLruOnly)
        : doorbell_flags;
    slot.phase_kind       = static_cast<uint16_t>(phase_kind);
    slot.bank_half        = static_cast<uint16_t>(bank_half);
    slot.num_hot          = static_cast<uint16_t>(nh);
    slot.num_cold         = static_cast<uint16_t>(nc);
    slot.num_nvme_misses  = static_cast<uint16_t>(nm);
    slot.reserved0        = 0u;
    slot.gen_seq          = static_cast<uint32_t>(eff_step_id);
    for (int w = 0; w < kTp2BitmapWords; ++w) {
        slot.hot_bm[w]  = sched.hot_bm[static_cast<size_t>(w)];
        slot.cold_bm[w] = sched.cold_bm[static_cast<size_t>(w)];
    }
    doorbell.store_req_seq_release(next_seq);

    out.rang_doorbell = true;
    out.published_seq = next_seq;
    out.slot_flags    = slot.flags;
    return out;
}

// Host reference of `rt_tp2_promote_w13_early_kernel`. `pool_used`: the pool counters, one per promotion. Returns the
// promotions whose first half it wrote.
inline uint32_t tp2_promote_w13_early_host(
    Tp2DoorbellAbi& doorbell, uint64_t req_seq_target, uint32_t wait_required, uint32_t gpu_fault, uint32_t layer,
    size_t copy_bytes, std::vector<uint32_t>& pool_used
) {
    if (wait_required == 0u || gpu_fault != kTp2FaultNone || doorbell.load_fault_acquire() != kTp2FaultNone ||
        ds41::tp2::abi_host_load_acquire_u64(&doorbell.early_promo_seq) != req_seq_target) {
        return 0u;
    }
    const uint32_t n = std::min(doorbell.out_num_promotions, ds41::tp2::kTp2DoorbellMaxPromotions);
    pool_used.assign(n, 0u);
    uint32_t written = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        const Tp2PromotionRecord& pr = doorbell.out_promotions[i];
        if (pr.layer != layer || pr.expert_id >= kTp2NumExperts ||
            pr.src_staging_ptr == nullptr || pr.dst_resident_ptr == nullptr) {
            continue;
        }
        if (!ds41::tp2::write_resident_slot_part(pr.dst_resident_ptr, pr.src_staging_ptr, copy_bytes,
                                                 ds41::tp2::SlotPart::kW13, pool_used[i])) {
            doorbell.store_fault_release(kTp2FaultInvalid);
            break;
        }
        ++written;
    }
    return written;
}

// Host reference mirroring `rt_tp2_promote_staging_to_resident_kernel` with fused dead-scratch L2
// discard (executes dead-scratch interior 128B discard on BOTH hot-hit and cold-miss, Mode A D2D
// promotion + `hot_slot_ptrs`/`hot_slot_ids` publish, sparse `cold_staging_ptrs` clear, and
// `promo_done_seq` release with fail-closed fault handling).
struct Tp2PromoteAndDiscardResultHost {
    size_t   discarded_act_lines  = 0u;
    size_t   discarded_sc_lines   = 0u;
    uint32_t promotions_copied    = 0u;
    uint32_t hot_ptrs_published   = 0u;
    uint32_t cold_ptrs_cleared    = 0u;
    bool     promo_seq_advanced   = false;
    bool     early_exited_hot_hit = false;
};

inline Tp2PromoteAndDiscardResultHost tp2_promote_and_discard_host(
    Tp2DoorbellAbi* doorbell,
    uint64_t req_seq_target,
    uint32_t wait_required,
    uint32_t gpu_fault,
    const uint8_t** hot_slot_ptrs,
    int32_t* hot_slot_ids,
    const uint8_t** cold_staging_ptrs,
    int32_t* cold_staging_slots,
    const int32_t* cold_eids,
    int num_cold,
    uint32_t layer,
    size_t copy_bytes,
    uintptr_t act_addr,
    size_t act_bytes,
    uintptr_t sc_addr,
    size_t sc_bytes,
    bool l2_discard_enabled = true,
    std::vector<uint32_t>* early_pool_used = nullptr // counters of tp2_promote_w13_early_host if it ran for this layer
) {
    Tp2PromoteAndDiscardResultHost res{};
    if (l2_discard_enabled) {
        res.discarded_act_lines =
            ds41::ptx_l2::compute_interior_l2_discard_range(act_addr, act_bytes).num_lines;
        res.discarded_sc_lines =
            ds41::ptx_l2::compute_interior_l2_discard_range(sc_addr, sc_bytes).num_lines;
    }

    if (doorbell == nullptr || wait_required == 0u) {
        res.early_exited_hot_hit = true;
        return res;
    }

    bool faulted = (gpu_fault != kTp2FaultNone) || (doorbell->load_fault_acquire() != kTp2FaultNone);
    uint32_t n_promos = 0u;
    if (!faulted && doorbell->out_promo_seq == req_seq_target) {
        n_promos = (doorbell->out_num_promotions > ds41::tp2::kTp2DoorbellMaxPromotions)
            ? ds41::tp2::kTp2DoorbellMaxPromotions
            : doorbell->out_num_promotions;
    }

    for (uint32_t i = 0u; i < n_promos; ++i) {
        const Tp2PromotionRecord& pr = doorbell->out_promotions[i];
        if (pr.layer != layer || pr.expert_id >= kTp2NumExperts ||
            pr.src_staging_ptr == nullptr || pr.dst_resident_ptr == nullptr) {
            continue;
        }
        const bool w13_written = early_pool_used != nullptr && i < early_pool_used->size() &&
            ds41::tp2::abi_host_load_acquire_u64(&doorbell->early_promo_seq) == req_seq_target;
        const bool copied = w13_written
            ? ds41::tp2::write_resident_slot_part(pr.dst_resident_ptr, pr.src_staging_ptr, copy_bytes,
                                                  ds41::tp2::SlotPart::kW2, (*early_pool_used)[i])
            : ds41::tp2::write_resident_slot(
                  pr.dst_resident_ptr, pr.src_staging_ptr, copy_bytes,
                  [](uint8_t* dst, const uint8_t* src, size_t n) { std::memcpy(dst, src, n); return true; });
        if (!copied) {
            doorbell->store_fault_release(kTp2FaultInvalid);
            faulted = true;
            break;
        }
        ++res.promotions_copied;
    }

    if (!faulted && hot_slot_ptrs != nullptr) {
        for (uint32_t i = 0u; i < n_promos; ++i) {
            const Tp2PromotionRecord& pr = doorbell->out_promotions[i];
            if (pr.layer == layer && pr.expert_id < kTp2NumExperts && pr.dst_resident_ptr != nullptr) {
                if (hot_slot_ids != nullptr) hot_slot_ids[pr.expert_id] = pr.resident_slot_id;
                hot_slot_ptrs[pr.expert_id] = pr.dst_resident_ptr;
                ++res.hot_ptrs_published;
            }
        }
    }

    if (cold_staging_ptrs != nullptr) {
        if (!faulted && cold_eids != nullptr) {
            const int nc = (num_cold < 0) ? 0 : (num_cold > kTp2NumExperts ? kTp2NumExperts : num_cold);
            for (int i = 0; i < nc; ++i) {
                const int e = cold_eids[i];
                if (e >= 0 && e < kTp2NumExperts) {
                    if (cold_staging_slots != nullptr) cold_staging_slots[e] = -1;
                    cold_staging_ptrs[e] = nullptr;
                    ++res.cold_ptrs_cleared;
                }
            }
        } else {
            for (int e = 0; e < kTp2NumExperts; ++e) {
                if (cold_staging_ptrs[e] != nullptr) {
                    if (cold_staging_slots != nullptr) cold_staging_slots[e] = -1;
                    cold_staging_ptrs[e] = nullptr;
                    ++res.cold_ptrs_cleared;
                }
            }
        }
    }

    if (!faulted && req_seq_target > doorbell->load_promo_done_seq_acquire()) {
        doorbell->store_promo_done_seq_release(req_seq_target);
        res.promo_seq_advanced = true;
    }
    return res;
}

// Host reference mirroring `ds41::decode_moe_opt::detail::decode_row_scales_chunk<K_TOTAL_BLKS>` bit-for-bit.
template <int K_TOTAL_BLKS = 36>
inline void decode_row_scales_chunk_host(
    const uint8_t* s2_e,
    const uint32_t* o2_e,
    int gn,
    int N,
    int kc,
    uint32_t out[5]
) noexcept {
    static_assert(K_TOTAL_BLKS == 36 || K_TOTAL_BLKS == 72);
    constexpr int kNumChunks = K_TOTAL_BLKS / 18;
    for (int i = 0; i < 5; ++i) out[i] = 0x7F7F7F7Fu;
    if (gn < 0 || gn >= N || kc < 0 || kc >= kNumChunks) return;
    const int blk_off = kc * 18;
    auto ld_u32 = [](const uint8_t* p) -> uint32_t {
        return static_cast<uint32_t>(p[0])
             | (static_cast<uint32_t>(p[1]) << 8)
             | (static_cast<uint32_t>(p[2]) << 16)
             | (static_cast<uint32_t>(p[3]) << 24);
    };
    if (o2_e == nullptr) {
        const uint8_t* p = s2_e + static_cast<size_t>(gn) * static_cast<size_t>(K_TOTAL_BLKS) +
                           static_cast<size_t>(blk_off);
        out[0] = ld_u32(p + 0);
        out[1] = ld_u32(p + 4);
        out[2] = ld_u32(p + 8);
        out[3] = ld_u32(p + 12);
        out[4] = static_cast<uint32_t>(p[16]) | (static_cast<uint32_t>(p[17]) << 8) | 0x7F7F0000u;
        return;
    }
    const uint8_t* sp = s2_e + o2_e[gn];
    const uint8_t mode = sp[0];
    if (mode == 1u) {
        const uint32_t base = sp[1];
        const int byte_idx  = blk_off >> 3;
        const int bit_shift = blk_off & 7;
        const uint32_t raw24 = static_cast<uint32_t>(sp[2 + byte_idx])
                             | (static_cast<uint32_t>(sp[3 + byte_idx]) << 8)
                             | (static_cast<uint32_t>(sp[4 + byte_idx]) << 16);
        const uint32_t cb = (raw24 >> bit_shift) & 0x3FFFFu;
        auto p4_1 = [&](uint32_t b) -> uint32_t {
            return (base + ((b >> 0) & 1u)) | ((base + ((b >> 1) & 1u)) << 8)
                 | ((base + ((b >> 2) & 1u)) << 16) | ((base + ((b >> 3) & 1u)) << 24);
        };
        out[0] = p4_1(cb >> 0);
        out[1] = p4_1(cb >> 4);
        out[2] = p4_1(cb >> 8);
        out[3] = p4_1(cb >> 12);
        out[4] = (base + ((cb >> 16) & 1u)) | ((base + ((cb >> 17) & 1u)) << 8) | 0x7F7F0000u;
    } else if (mode == 2u) {
        const uint32_t base = sp[1];
        const int byte_idx  = (kc * 9) >> 1;
        const int bit_shift = (kc & 1) * 4;
        const uint8_t* bp   = sp + 2 + byte_idx;
        const uint64_t raw40 = static_cast<uint64_t>(bp[0])
                             | (static_cast<uint64_t>(bp[1]) << 8)
                             | (static_cast<uint64_t>(bp[2]) << 16)
                             | (static_cast<uint64_t>(bp[3]) << 24)
                             | (static_cast<uint64_t>(bp[4]) << 32);
        const uint64_t cb = raw40 >> bit_shift;
        auto p4_2 = [&](uint32_t byte) -> uint32_t {
            return (base + ((byte >> 0) & 3u)) | ((base + ((byte >> 2) & 3u)) << 8)
                 | ((base + ((byte >> 4) & 3u)) << 16) | ((base + ((byte >> 6) & 3u)) << 24);
        };
        out[0] = p4_2(static_cast<uint32_t>(cb >> 0));
        out[1] = p4_2(static_cast<uint32_t>(cb >> 8));
        out[2] = p4_2(static_cast<uint32_t>(cb >> 16));
        out[3] = p4_2(static_cast<uint32_t>(cb >> 24));
        out[4] = (base + static_cast<uint32_t>((cb >> 32) & 3u))
               | ((base + static_cast<uint32_t>((cb >> 34) & 3u)) << 8)
               | 0x7F7F0000u;
    } else {
        const uint8_t* p = sp + 1 + blk_off;
        out[0] = ld_u32(p + 0);
        out[1] = ld_u32(p + 4);
        out[2] = ld_u32(p + 8);
        out[3] = ld_u32(p + 12);
        out[4] = static_cast<uint32_t>(p[16]) | (static_cast<uint32_t>(p[17]) << 8) | 0x7F7F0000u;
    }
}

inline void decode_row_scales_36_chunk_host(
    const uint8_t* s2_e,
    const uint32_t* o2_e,
    int gn,
    int N,
    int kc,
    uint32_t out[5]
) noexcept {
    decode_row_scales_chunk_host<36>(s2_e, o2_e, gn, N, kc, out);
}

// Host 0-ULP reference dot product for chunked W2 (K_DIM in {1152, 2304}, 18-block chunks):
// evaluates strictly ascending `kc = 0..NUM_CHUNKS-1`, `kb = 0..17`, `i = 0..31` so chunked
// execution matches flat `k = 0..K_DIM-1` accumulation to 0 ULP.
template <int K_DIM>
inline float split_w2_chunked_dot_ref_host(
    const uint8_t* act_row_fp8,   // [K_DIM] E4M3 encoded bytes (dequantized via a_dequant)
    const uint8_t* act_row_sc,    // [K_DIM / 32] raw UE8M0
    const uint8_t* w2_row_fp4,    // [K_DIM / 2] packed MXFP4 nibbles (lo first, hi second)
    const uint8_t* s2_e,
    const uint32_t* o2_e,
    int gn,
    int N,
    const float* a_lut_256        // caller-provided [256] E4M3 -> float LUT (keeps header dependency-free)
) noexcept {
    static_assert(K_DIM == kTp2InterRank || K_DIM == kTp1InterRank);
    constexpr int kTotalBlks = K_DIM / 32;
    constexpr int kNumChunks = kTotalBlks / 18;
    auto ue8m0 = [](uint8_t s) noexcept -> float {
        if (s == 0xFFu) return 0.0f;
        uint32_t bits = static_cast<uint32_t>(s) << 23;
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    };
    auto fp4_e2m1 = [](uint8_t nibble) noexcept -> float {
        static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const float v = kMag[nibble & 7u];
        return (nibble & 8u) ? -v : v;
    };

    float acc = 0.0f;
    for (int kc = 0; kc < kNumChunks; ++kc) {
        uint32_t sfb_words[5];
        decode_row_scales_chunk_host<kTotalBlks>(s2_e, o2_e, gn, N, kc, sfb_words);
        for (int kb = 0; kb < 18; ++kb) {
            const int blk = kc * 18 + kb;
            const uint8_t sb_byte = static_cast<uint8_t>((sfb_words[kb >> 2] >> ((kb & 3) * 8)) & 0xFFu);
            const float sa = ue8m0(act_row_sc[blk]);
            const float sb = ue8m0(sb_byte);
            float blk_sum = 0.0f;
            const int k0 = blk * 32;
            for (int i = 0; i < 32; ++i) {
                const uint8_t ab = act_row_fp8[k0 + i];
                const uint8_t wb = w2_row_fp4[(k0 + i) >> 1];
                const uint8_t nib = ((k0 + i) & 1) ? ((wb >> 4) & 0xFu) : (wb & 0xFu);
                const float av = a_lut_256[ab] * sa;
                const float wv = fp4_e2m1(nib) * sb;
                volatile float prod = av * wv;
                volatile float bsum = blk_sum + prod;
                blk_sum = bsum;
            }
            volatile float tot = acc + blk_sum;
            acc = tot;
        }
    }
    return acc;
}

// Host 0-ULP reference mirroring Option B2 `rt_tp2_split_w2_wave_accum_kernel`
// (ticketless static column ownership, strictly ascending `ei` wave loop,
// exact `((((((shared + s0) + s1) + s2) + s3) + s4) + s5)` FP32 fold).
inline bool tp2_w2_wave_accum_ref_host(
    const int32_t* expert_offs,
    const int32_t* active_exp,
    int ei_count,
    const uint8_t* const* slot_ptrs,
    const int32_t* expert_rows,
    const uint8_t* pair_slot,
    const float* pair_w2_vals, // [total_pairs, H] synthetic W2 outputs indexed by p = p0 + m_off
    const float* shared_out,   // [M, H] (nullable; MAY alias moe_out!)
    float* moe_out,            // [M, H] accumulated in-place across waves
    int H,
    uint32_t* fault_out = nullptr
) noexcept {
    if (ei_count <= 0) return true;
    if (!expert_offs || !active_exp || !slot_ptrs || !expert_rows || !pair_slot || !pair_w2_vals || !moe_out || H <= 0) {
        return false;
    }
    const int n_ntiles = (H + 31) / 32;
    for (int nt = 0; nt < n_ntiles; ++nt) {
        const int col0 = nt * 32;
        const int col1 = std::min(H, col0 + 32);
        for (int ei = 0; ei < ei_count; ++ei) {
            const int p0 = expert_offs[ei];
            const int p1 = expert_offs[ei + 1];
            if (p1 <= p0) continue;
            const int e = active_exp[ei];
            if (e < 0 || e >= kTp2NumExperts || slot_ptrs[e] == nullptr) {
                if (fault_out) *fault_out |= kTp2FaultIoError;
                continue;
            }
            for (int p = p0; p < p1; ++p) {
                const int tok  = expert_rows[p];
                const int slot = static_cast<int>(pair_slot[p]);
                const size_t row_off = static_cast<size_t>(tok) * static_cast<size_t>(H);
                const size_t p_off   = static_cast<size_t>(p) * static_cast<size_t>(H);
                for (int col = col0; col < col1; ++col) {
                    const float base_v = (slot == 0)
                        ? (shared_out ? shared_out[row_off + static_cast<size_t>(col)] : 0.0f)
                        : moe_out[row_off + static_cast<size_t>(col)];
                    volatile float sum = base_v + pair_w2_vals[p_off + static_cast<size_t>(col)];
                    moe_out[row_off + static_cast<size_t>(col)] = sum;
                }
            }
        }
    }
    return true;
}

#ifdef __CUDACC__

// ============================================================================
// 5. System-Scope Coherent PTX Primitives (Grace-Blackwell Unified Memory)
//    NEVER use `__ldg` on CPU-mutated `slot_ptrs[e]` or `doorbell`!
// ============================================================================
namespace detail {

__device__ __forceinline__ const uint8_t* ld_acquire_sys_ptr(const uint8_t* const* addr) {
    return ds41::tp2::abi_dev_ld_acquire_sys_ptr(addr);
}

__device__ __forceinline__ const uint8_t* ldg_dev_ptr(const uint8_t* const* addr) {
    static_assert(sizeof(const uint8_t*) == sizeof(unsigned long long));
    const unsigned long long raw = __ldg(reinterpret_cast<const unsigned long long*>(addr));
    return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(raw));
}

// One W1/W3 scale row, in the arguments `read_4sc_hoisted` takes.
struct ScaleRow {
    const uint8_t* sp   = nullptr;
    uint8_t        mode = 255u;
    uint8_t        base = 0u;
};

// `offs`: hybrid row offsets (nullable). `packed`: `scales` is the packed table of a compact slot with pool `wide`.
__device__ __forceinline__ ScaleRow open_scale_row(
    const uint8_t* scales, const uint32_t* offs, bool packed, const uint8_t* wide, int gn, int k_blocks
) {
    ScaleRow r;
    if (packed) {
        const ds41::tp2::ScaleRowRef p = ds41::tp2::open_packed_scale_row(
            scales, static_cast<uint32_t>(gn), static_cast<uint32_t>(k_blocks), wide);
        r.sp   = p.row;
        r.mode = static_cast<uint8_t>(p.mode);
        r.base = static_cast<uint8_t>(p.base);
    } else if (offs != nullptr) {
        r.sp   = scales + __ldg(offs + gn);
        r.mode = __ldg(r.sp);
        if (r.mode == 1u || r.mode == 2u) r.base = __ldg(r.sp + 1);
    } else {
        r.sp = scales + static_cast<size_t>(gn) * k_blocks;
    }
    return r;
}

// 18 W2 scale blocks of row `gn` (see `decode_row_scales_chunk`), from raw, hybrid or packed rows. `K_BLKS`: blocks
// per row, 36 at W=2 and 72 at W=1. `wide`: the wide-row pool of a compact slot.
template <int K_BLKS>
__device__ __forceinline__ void read_w2_scale_chunk(
    const uint8_t* s2, const uint32_t* o2, bool packed, const uint8_t* wide, int gn, int n_rows, int kc,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, uint32_t& w4
) {
    if (packed) {
        constexpr uint32_t kSplit = ds41::tp2::compact_slot_layout(K_BLKS * 32).w2_split;
        static_assert(kSplit != 0u);
        ds41::tp2::unpack_w2_scale_chunk(s2, wide, kSplit, gn, n_rows, kc, w0, w1, w2, w3, w4);
        return;
    }
    ds41::decode_moe_opt::detail::decode_row_scales_chunk<K_BLKS>(s2, o2, gn, n_rows, kc, w0, w1, w2, w3, w4);
}

// This thread's share of a grid-wide copy of `bytes` from cold staging memory. The `L2::evict_first` hint is
// ONLY on the staging source; the resident destination stays L2-cacheable.
__device__ __forceinline__ void copy_from_staging_strided(
    uint8_t* dst, const uint8_t* src, size_t bytes, size_t global_tid, size_t global_stride
) {
    size_t done = 0u;
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4*       dst4 = reinterpret_cast<uint4*>(dst);
        const size_t n_u4 = bytes >> 4;
        for (size_t i = global_tid; i < n_u4; i += global_stride) {
            dst4[i] = ds41::ptx_l2::ld_global_nc_evict_first_u4(src4 + i);
        }
        done = n_u4 << 4;
    }
    for (size_t i = done + global_tid; i < bytes; i += global_stride) dst[i] = src[i];
}

// Device twin of `ds41::tp2::write_resident_slot`: this thread's share of writing `part` of the blob `src_ref` of a file
// with stride `blob_bytes` into the resident slot `ref`, in the layout the reference names. Compact blobs are copied as
// they are. Wide scale rows that need packing reserve room at `d_pool_used` (zero before the first part) in whatever
// order threads arrive. Returns false if one does not fit.
__device__ __forceinline__ bool write_resident_slot_strided(
    uint8_t* ref, const uint8_t* src_ref, size_t blob_bytes, uint32_t* d_pool_used, size_t global_tid, size_t global_stride,
    ds41::tp2::SlotPart part = ds41::tp2::SlotPart::kAll
) {
    uint8_t* const       dst = ds41::tp2::slot_ref_address(ref);
    const uint8_t* const src = ds41::tp2::slot_ref_address(src_ref);
    const ds41::tp2::SlotWritePlan plan =
        ds41::tp2::slot_write_plan(blob_bytes, ds41::tp2::slot_ref_is_compact(ref), part);
    if (!plan.valid) return false;
    copy_from_staging_strided(dst + plan.copy[0].dst, src + plan.copy[0].src, plan.copy[0].bytes, global_tid, global_stride);
    copy_from_staging_strided(dst + plan.copy[1].dst, src + plan.copy[1].src, plan.copy[1].bytes, global_tid, global_stride);
    const ds41::tp2::CompactSlotLayout& l = plan.l;
    uint8_t* const scales = dst + l.off_s1;
    bool           fits   = true;
    for (size_t r = plan.row_begin + global_tid; r < plan.row_end; r += global_stride) {
        const uint32_t row  = static_cast<uint32_t>(r);
        const uint32_t need = ds41::tp2::pack_slot_scale_row(l, src, row, scales);
        if (need != 0u) {
            fits &= d_pool_used != nullptr &&
                ds41::tp2::store_wide_slot_row(l, src, row, scales, atomicAdd(d_pool_used, need));
        }
    }
    return fits;
}

// Fills `*d_orders` for request `target`, by the 32 threads of a wait kernel behind its wait. `announced`: the word that
// says the records are complete, W13 or both halves. `ok`: no fault. Only lane 0 needs to know `target` and `ok`.
__device__ __forceinline__ void put_promo_orders(
    const Tp2DoorbellAbi* doorbell, const uint64_t* announced, uint64_t target, bool ok, bool early, PromoOrders* d_orders
) {
    uint32_t n = 0u;
    if (threadIdx.x == 0u) {
        const bool known = ok && ds41::tp2::abi_dev_ld_acquire_sys_u64(announced) == target;
        if (known) n = ds41::tp2::abi_dev_ld_acquire_sys_u32(&doorbell->out_num_promotions);
        if (n > ds41::tp2::kTp2DoorbellMaxPromotions) n = ds41::tp2::kTp2DoorbellMaxPromotions;
        d_orders->w13_written = early ? known : d_orders->target == target && d_orders->w13_written;
        d_orders->target      = target;
        d_orders->n           = n;
        d_orders->faulted     = !ok;
    }
    __syncthreads();
    n = __shfl_sync(0xFFFFFFFFu, n, 0);
    constexpr uint32_t kEach = sizeof(Tp2PromotionRecord) / sizeof(uint4);
    if (n == 0u) return;
    const uint4* const from = reinterpret_cast<const uint4*>(doorbell->out_promotions);
    uint4* const       to   = reinterpret_cast<uint4*>(d_orders->records);
    for (uint32_t i = threadIdx.x; i < n * kEach; i += 32u) to[i] = from[i];
}

// The orders are those of the request at hand. Behind the wait kernels they always are. If not, the fault word of the proxy
// tells, nothing is copied and nothing published.
__device__ __forceinline__ bool promo_orders_current(
    Tp2DoorbellAbi* doorbell, const uint64_t* d_req_seq_state, const PromoOrders* d_orders
) {
    if (d_orders->target == *d_req_seq_state) return true;
    if (blockIdx.x == 0u && threadIdx.x == 0u) ds41::tp2::abi_dev_atomic_or_sys_u32(&doorbell->fault, kTp2FaultInvalid);
    return false;
}

// This thread's share of `part` of the first `n_promos` promotions of `layer`. `d_pool_used`: one counter per promotion
// (nullable). Returns false if the scales of one did not fit.
__device__ __forceinline__ bool write_promotions_strided(
    const Tp2PromotionRecord* records, uint32_t n_promos, uint32_t layer, size_t blob_bytes, uint32_t* d_pool_used,
    size_t global_tid, size_t global_stride, ds41::tp2::SlotPart part
) {
    bool fits = true;
    for (uint32_t i = 0u; i < n_promos; ++i) {
        const Tp2PromotionRecord& pr = records[i];
        if (pr.layer != layer || pr.expert_id >= kTp2NumExperts ||
            pr.src_staging_ptr == nullptr || pr.dst_resident_ptr == nullptr) {
            continue;
        }
        fits &= write_resident_slot_strided(pr.dst_resident_ptr, pr.src_staging_ptr, blob_bytes,
                                            d_pool_used != nullptr ? d_pool_used + i : nullptr, global_tid, global_stride, part);
    }
    return fits;
}

// Work queues: thread 0 writes the next task number to shared memory at the top of the loop. A task that ends early has no
// barrier behind the read of its own number, so a slow thread could read the next one. The normal path ends in a barrier.
__device__ __forceinline__ void sync_before_next_task(const uint32_t* work_ctr) {
    if (work_ctr != nullptr) __syncthreads();
}

__device__ __forceinline__ void st_release_sys_ptr(const uint8_t** addr, const uint8_t* val) {
    ds41::tp2::abi_dev_st_release_sys_ptr(addr, val);
}

__device__ __forceinline__ int32_t ld_acquire_sys_i32(const int32_t* addr) {
    return ds41::tp2::abi_dev_ld_acquire_sys_i32(addr);
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* addr) {
    return ds41::tp2::abi_dev_ld_acquire_sys_u32(addr);
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* addr) {
    return ds41::tp2::abi_dev_ld_acquire_sys_u64(addr);
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* addr, uint64_t val) {
    ds41::tp2::abi_dev_st_release_sys_u64(addr, val);
}

__device__ __forceinline__ void fence_acq_rel_sys() {
    ds41::tp2::abi_dev_fence_acq_rel_sys();
}

__device__ __forceinline__ uint32_t atomic_or_sys_u32(uint32_t* addr, uint32_t mask) {
    return ds41::tp2::abi_dev_atomic_or_sys_u32(addr, mask);
}

__device__ __forceinline__ void discard_l2_128b(void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

} // namespace detail

// ============================================================================
// 6. Pre-Encoded Per-Physical-Slot TMA Descriptor Bank (Encoded ONCE at Boot!)
//    Zero runtime `cuTensorMapEncodeTiled` calls, zero staging copy.
// ============================================================================
struct Tp2PhysicalSlotTmaBank {
    int          num_slots   = 0;
    CUtensorMap* d_w1_p24d   = nullptr; // [num_slots], box=(64B, 96), SWIZZLE_64B
    CUtensorMap* d_w3_p24d   = nullptr; // [num_slots], box=(64B, 96), SWIZZLE_64B
    CUtensorMap* d_w1_pipe   = nullptr; // [num_slots], box=(32B, 96), SWIZZLE_32B
    CUtensorMap* d_w3_pipe   = nullptr; // [num_slots], box=(32B, 96), SWIZZLE_32B

    void destroy() noexcept {
        if (d_w1_p24d) { cudaFree(d_w1_p24d); d_w1_p24d = nullptr; }
        if (d_w3_p24d) { cudaFree(d_w3_p24d); d_w3_p24d = nullptr; }
        if (d_w1_pipe) { cudaFree(d_w1_pipe); d_w1_pipe = nullptr; }
        if (d_w3_pipe) { cudaFree(d_w3_pipe); d_w3_pipe = nullptr; }
        num_slots = 0;
    }

    // Pre-encode W1 and W3 TMA descriptors for every physical `HOST_NUMA` VMM slot.
    // `slot_bases[s]` is the GPU-accessible base pointer of physical slot `s`
    // (must be 16B-aligned; 4 KiB-aligned in production `HOST_NUMA` VMM pools).
    bool init(const uint8_t* const* slot_bases, int count,
              int H, int I_rank) noexcept {
        destroy();
        if (!slot_bases || count <= 0 || (H & 127) != 0 || (I_rank % 96) != 0) return false;
        auto fn = ds41::prefill_tma::get_tma_encode_fn();
        if (!fn) return false;

        auto encode_one = [&](CUtensorMap& dst, const void* ptr, uint32_t box_c, CUtensorMapSwizzle swz) -> bool {
            if (!ptr || (reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u) return false;
            cuuint64_t gdim[2] = {static_cast<cuuint64_t>(H / 2), static_cast<cuuint64_t>(I_rank)};
            cuuint64_t gstr[1] = {static_cast<cuuint64_t>(H / 2)};
            cuuint32_t bdim[2] = {box_c, 96u};
            cuuint32_t estr[2] = {1u, 1u};
            return fn(&dst, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr),
                      gdim, gstr, bdim, estr,
                      CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                      CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
        };

        const OffloadBlobOffsets blob = make_offload_blob_offsets(I_rank, H);
        std::vector<CUtensorMap> h_w1_p24d(static_cast<size_t>(count));
        std::vector<CUtensorMap> h_w3_p24d(static_cast<size_t>(count));
        std::vector<CUtensorMap> h_w1_pipe(static_cast<size_t>(count));
        std::vector<CUtensorMap> h_w3_pipe(static_cast<size_t>(count));
        for (int s = 0; s < count; ++s) {
            const uint8_t* base = slot_bases[s];
            if (!base) return false;
            const void* p_w1 = base + blob.off_w1;
            const void* p_w3 = base + blob.off_w3;
            if (!encode_one(h_w1_p24d[static_cast<size_t>(s)], p_w1, 64u, CU_TENSOR_MAP_SWIZZLE_64B) ||
                !encode_one(h_w3_p24d[static_cast<size_t>(s)], p_w3, 64u, CU_TENSOR_MAP_SWIZZLE_64B) ||
                !encode_one(h_w1_pipe[static_cast<size_t>(s)], p_w1, 32u, CU_TENSOR_MAP_SWIZZLE_32B) ||
                !encode_one(h_w3_pipe[static_cast<size_t>(s)], p_w3, 32u, CU_TENSOR_MAP_SWIZZLE_32B)) {
                return false;
            }
        }

        const size_t bytes = static_cast<size_t>(count) * sizeof(CUtensorMap);
        if (cudaMalloc(&d_w1_p24d, bytes) != cudaSuccess ||
            cudaMalloc(&d_w3_p24d, bytes) != cudaSuccess ||
            cudaMalloc(&d_w1_pipe, bytes) != cudaSuccess ||
            cudaMalloc(&d_w3_pipe, bytes) != cudaSuccess ||
            cudaMemcpy(d_w1_p24d, h_w1_p24d.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w3_p24d, h_w3_p24d.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w1_pipe, h_w1_pipe.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_w3_pipe, h_w3_pipe.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaGetLastError();
            destroy();
            return false;
        }
        num_slots = count;
        return true;
    }
};

// ============================================================================
// 7. Step 0: Partition Active Experts into Hot (`cudaMalloc`) & Cold (`HOST_NUMA`)
//    and Ring Canonical 4-Slot `Tp2DoorbellAbi` (1 CTA x 256T, < 2 us!)
//    - Enforces producer backpressure (`done_seq >= seq - 4`) before writing
//      `slots[seq & 3]`, eliminating overwrite races on all-hot LRU updates.
//    - Rings doorbell on `nc == 0 && nh > 0` when `always_notify_lru == true`
//      (fire-and-forget LRU update with `*d_wait_required = 0u`).
//    - With `cold_shield` (ds41_tp2_cold_shield.hpp): ends the live prefix of the pass where the drafts are no longer
//      worth their new cold experts, and leaves the experts that only cut rows use out of both sides. At most 256
//      active experts then.
// ============================================================================
static __global__ void rt_tp2_split_hot_cold_csr_kernel(
    const int32_t* __restrict__ active_exp,          // [n_act]
    const int32_t* __restrict__ expert_offs,         // [n_act + 1]
    const int32_t* __restrict__ expert_rows,         // [M * 6]
    const uint8_t* __restrict__ pair_slot,           // [M * 6]
    const int32_t* __restrict__ d_num_active,        // [1]
    const uint8_t* const* __restrict__ hot_w2_ptrs,  // [384], non-null iff hot resident (ld.acquire.sys)
    const uint8_t* const* __restrict__ cold_slot_ptrs, // [384], nullable; non-null iff staged in `HOST_NUMA`
    int32_t* __restrict__ d_hot_ei_map,              // [384]
    int32_t* __restrict__ d_cold_ei_map,             // [384]
    int32_t* __restrict__ d_cold_eids,               // [384]
    int32_t* __restrict__ d_num_hot,                 // [1]
    int32_t* __restrict__ d_num_cold,                // [1]
    int32_t* __restrict__ d_num_nvme_misses,         // [1]
    uint32_t* __restrict__ d_wait_required,          // [1] (1 iff wait_cold must spin on done_seq or fault)
    uint8_t* __restrict__ d_tok_cold_mask,           // [M] (nullable)
    uint32_t* __restrict__ d_work_ctrs,              // [4] (nullable, zeroed for Phase A/B work queues)
    Tp2DoorbellAbi* __restrict__ doorbell,           // HOST_NUMA coherent 4-slot doorbell (nullable)
    uint64_t* __restrict__ d_req_seq_state,          // [1] monotonic GPU sequence counter (nullable)
    int M,
    uint32_t layer,
    uint32_t phase_kind,
    uint32_t bank_half,
    uint64_t step_id,
    bool always_notify_lru,
    uint32_t* __restrict__ d_fault_out = nullptr,    // [1] (nullable, latched fail-closed)
    uint32_t doorbell_flags = ds41::tp2::kTp2DoorbellFlagNone,
    uint32_t max_backpressure_spins = 200000000u,
    const uint8_t** __restrict__ d_hot_active_ptrs = nullptr, // [384] cudaMalloc device-side hot slot ptrs
    uint64_t* __restrict__ d_step_id_dev = nullptr,           // [1] cudaMalloc monotonic step_id (CUDA Graph safe)
    ds41::cold_shield::Rows* __restrict__ cold_shield = nullptr, // [1] (nullable)
    float cold_shield_tau = 0.0f,                             // threshold of this layer
    uint32_t* __restrict__ d_strip_ctrs = nullptr             // [split_strips::kCounterWords] (nullable)
) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (d_work_ctrs != nullptr && tid < 4) {
        d_work_ctrs[tid] = 0u;
    }
    if (d_strip_ctrs != nullptr) {
        for (int i = tid; i < ds41::split_strips::kMaxGroups; i += 256) d_strip_ctrs[i] = 0u;
    }
    if (d_tok_cold_mask != nullptr) {
        for (int tok = tid; tok < M; tok += 256) {
            d_tok_cold_mask[tok] = 0u;
        }
    }

    __shared__ uint32_t sm_hot_bm_u32[kTp2BitmapWords * 2];
    __shared__ uint32_t sm_cold_bm_u32[kTp2BitmapWords * 2];
    __shared__ int32_t  sm_wh[12]; // 384 / 32 = 12 warp chunks
    __shared__ int32_t  sm_wc[12];
    __shared__ int32_t  sm_wm[12];
    __shared__ int32_t  sm_nh;
    __shared__ int32_t  sm_nc;
    __shared__ int32_t  sm_nm;
    __shared__ int32_t  sm_n_cold;

    if (tid < kTp2BitmapWords * 2) {
        sm_hot_bm_u32[tid]  = 0u;
        sm_cold_bm_u32[tid] = 0u;
    }
    if (tid < 12) {
        sm_wh[tid] = 0;
        sm_wc[tid] = 0;
        sm_wm[tid] = 0;
    }
    __syncthreads();

    const int raw_n_act = *d_num_active;
    const int n_act = (raw_n_act < 0) ? 0 : (raw_n_act > kTp2NumExperts ? kTp2NumExperts : raw_n_act);

    bool cut0 = false; // only cut rows use the expert `ei == tid`
    if (cold_shield != nullptr) {
        __shared__ uint32_t sm_new_cold[ds41::cold_shield::kMaxRows];
        __shared__ int32_t  sm_live;
        if (tid < ds41::cold_shield::kMaxRows) sm_new_cold[tid] = 0u;
        __syncthreads();
        const int rows = cold_shield->rows;
        int first = rows;
        if (rows > 0 && tid < n_act) {
            const int p1 = expert_offs[tid + 1];
            for (int p = expert_offs[tid]; p < p1; ++p) {
                const int r = ds41::cold_shield::deciding_row(expert_rows[p], rows);
                if (r < first) first = r;
            }
            const int e = active_exp[tid];
            if (first > 0 && first < rows && e >= 0 && e < kTp2NumExperts &&
                (hot_w2_ptrs == nullptr || detail::ld_acquire_sys_ptr(hot_w2_ptrs + e) == nullptr)) {
                atomicAdd(&sm_new_cold[first], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            const int live = cold_shield->live;
            sm_live = ds41::cold_shield::live_prefix(live, cold_shield->surv, sm_new_cold, cold_shield_tau);
            if (sm_live != live) cold_shield->live = sm_live;
        }
        __syncthreads();
        cut0 = ds41::cold_shield::is_cut(first, rows, sm_live);
    }

    // Parallel active-expert classification across all 256 threads (concurrent C2C loads +
    // direct population of cudaMalloc `d_hot_active_ptrs[e]`), preserving canonical ascending
    // `ei` order via warp-ballot + 12-warp exclusive prefix sum!
    auto classify_ei = [&](int ei, bool cut, int& out_e, bool& out_h, bool& out_c, bool& out_m) {
        out_e = -1;
        out_h = false;
        out_c = false;
        out_m = false;
        if (ei >= n_act || cut) return;
        const int e = active_exp[ei];
        if (e < 0 || e >= kTp2NumExperts) return;
        out_e = e;
        const uint8_t* hptr = (hot_w2_ptrs != nullptr)
            ? detail::ld_acquire_sys_ptr(hot_w2_ptrs + e)
            : nullptr;
        if (hptr != nullptr) {
            out_h = true;
            if (d_hot_active_ptrs != nullptr) d_hot_active_ptrs[e] = hptr;
            atomicOr(&sm_hot_bm_u32[e >> 5], 1u << (e & 31));
        } else {
            out_c = true;
            if (d_hot_active_ptrs != nullptr) d_hot_active_ptrs[e] = nullptr;
            atomicOr(&sm_cold_bm_u32[e >> 5], 1u << (e & 31));
            const uint8_t* staged = (cold_slot_ptrs != nullptr)
                ? detail::ld_acquire_sys_ptr(cold_slot_ptrs + e)
                : nullptr;
            out_m = (staged == nullptr);
        }
    };

    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    // Round 0: ei in [0..255] across warps 0..7
    const int ei0 = tid;
    int e0 = -1;
    bool h0 = false, c0 = false, m0 = false;
    classify_ei(ei0, cut0, e0, h0, c0, m0);
    const uint32_t hm0 = __ballot_sync(0xFFFFFFFFu, h0);
    const uint32_t cm0 = __ballot_sync(0xFFFFFFFFu, c0);
    const uint32_t mm0 = __ballot_sync(0xFFFFFFFFu, m0);
    const int32_t h_in0 = static_cast<int32_t>(__popc(hm0 & lane_lt_mask));
    const int32_t c_in0 = static_cast<int32_t>(__popc(cm0 & lane_lt_mask));
    if (lane == 0) {
        sm_wh[warp] = static_cast<int32_t>(__popc(hm0));
        sm_wc[warp] = static_cast<int32_t>(__popc(cm0));
        sm_wm[warp] = static_cast<int32_t>(__popc(mm0));
    }

    // Round 1: ei in [256..383] across warps 0..3 (skipped uniformly for all decode batches M <= 42!)
    const bool has_round1 = (n_act > 256);
    const int ei1 = tid + 256;
    int e1 = -1;
    bool h1 = false, c1 = false, m1 = false;
    int32_t h_in1 = 0, c_in1 = 0;
    if (has_round1) {
        if (ei1 < kTp2NumExperts) {
            classify_ei(ei1, false, e1, h1, c1, m1);
        }
        const uint32_t hm1 = __ballot_sync(0xFFFFFFFFu, h1);
        const uint32_t cm1 = __ballot_sync(0xFFFFFFFFu, c1);
        const uint32_t mm1 = __ballot_sync(0xFFFFFFFFu, m1);
        h_in1 = static_cast<int32_t>(__popc(hm1 & lane_lt_mask));
        c_in1 = static_cast<int32_t>(__popc(cm1 & lane_lt_mask));
        if (lane == 0 && warp < 4) {
            sm_wh[8 + warp] = static_cast<int32_t>(__popc(hm1));
            sm_wc[8 + warp] = static_cast<int32_t>(__popc(cm1));
            sm_wm[8 + warp] = static_cast<int32_t>(__popc(mm1));
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t nh = 0, nc = 0, nm = 0;
        const int n_w = has_round1 ? 12 : 8;
        for (int w = 0; w < n_w; ++w) {
            const int32_t wh = sm_wh[w];
            const int32_t wc = sm_wc[w];
            sm_wh[w] = nh;
            sm_wc[w] = nc;
            nh += wh;
            nc += wc;
            nm += sm_wm[w];
        }
        sm_nh = nh;
        sm_nc = nc;
        sm_nm = nm;
    }
    __syncthreads();

    // Parallel canonical ascending-ei scatter into d_hot_ei_map / d_cold_ei_map / d_cold_eids
    if (h0) {
        d_hot_ei_map[sm_wh[warp] + h_in0] = ei0;
    }
    if (c0) {
        const int32_t idx = sm_wc[warp] + c_in0;
        d_cold_ei_map[idx] = ei0;
        d_cold_eids[idx]   = e0;
    }
    if (has_round1 && warp < 4) {
        if (h1) {
            d_hot_ei_map[sm_wh[8 + warp] + h_in1] = ei1;
        }
        if (c1) {
            const int32_t idx = sm_wc[8 + warp] + c_in1;
            d_cold_ei_map[idx] = ei1;
            d_cold_eids[idx]   = e1;
        }
    }

    if (tid == 0) {
        const int nh = sm_nh;
        const int nc = sm_nc;
        const int nm = sm_nm;
        sm_n_cold = nc;
        *d_num_hot = nh;
        *d_num_cold = nc;
        if (d_num_nvme_misses != nullptr) *d_num_nvme_misses = nm;

        // Device-side monotonic step_id so CUDA Graph replay never sends a frozen step_id!
        uint64_t eff_step_id = step_id;
        if (d_step_id_dev != nullptr) {
            uint64_t cur = *d_step_id_dev;
            if (layer == 0u || cur == 0ull) {
                cur = (cur == 0ull && step_id > 0ull) ? step_id : (cur + 1ull);
                *d_step_id_dev = cur;
            }
            eff_step_id = cur;
        }

        // Always ring doorbell on all-hot layers (`nc == 0 && nh > 0`) when `always_notify_lru` is true,
        // keeping Rank 0 & Rank 1 LRU clocks in strict lockstep without stalling GPU compute!
        const bool ring = (doorbell != nullptr) && (nm > 0 || (always_notify_lru && (nh > 0 || nc > 0)));
        const bool wait_req = ring && (nm > 0);
        if (d_wait_required != nullptr) *d_wait_required = wait_req ? 1u : 0u;
        if (ring) {
            uint64_t next_seq = 1ull;
            if (d_req_seq_state != nullptr) {
                next_seq = (*d_req_seq_state) + 1ull;
            } else {
                next_seq = detail::ld_acquire_sys_u64(&doorbell->req_seq) + 1ull;
            }

            uint32_t bp_fault = (d_fault_out != nullptr)
                ? detail::ld_acquire_sys_u32(d_fault_out)
                : kTp2FaultNone;
            if (bp_fault == kTp2FaultNone) {
                bp_fault = detail::ld_acquire_sys_u32(&doorbell->fault);
            }

            // 4-slot ring producer backpressure: wait until `done_seq >= next_seq - 4` before
            // overwriting `slots[next_seq & 3]`!
            if (bp_fault == kTp2FaultNone &&
                next_seq > static_cast<uint64_t>(ds41::tp2::kTp2DoorbellRingSlots)) {
                const uint64_t min_done = next_seq - static_cast<uint64_t>(ds41::tp2::kTp2DoorbellRingSlots);
                uint32_t bp_spins = 0u;
                while (detail::ld_acquire_sys_u64(&doorbell->done_seq) < min_done) {
                    if ((bp_spins & 63u) == 0u) {
                        const uint32_t f = detail::ld_acquire_sys_u32(&doorbell->fault);
                        if (f != kTp2FaultNone) {
                            bp_fault = f;
                            break;
                        }
                    }
                    if (++bp_spins >= max_backpressure_spins) {
                        bp_fault = kTp2FaultTimeout;
                        break;
                    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(64u);
#endif
                }
            }

            if (bp_fault != kTp2FaultNone) {
                if (d_fault_out != nullptr) {
                    detail::atomic_or_sys_u32(d_fault_out, bp_fault);
                }
                if (doorbell != nullptr) {
                    detail::atomic_or_sys_u32(&doorbell->fault, bp_fault);
                }
                detail::fence_acq_rel_sys();
                *d_num_cold = 0;
                sm_n_cold = 0;
                if (d_wait_required != nullptr) *d_wait_required = 1u;
            } else {
                if (d_req_seq_state != nullptr) *d_req_seq_state = next_seq;
                Tp2DoorbellSlot& slot = doorbell->slots[next_seq & ds41::tp2::kTp2DoorbellRingMask];
                slot.step_id         = eff_step_id;
                slot.layer           = layer;
                slot.flags           = (nc == 0)
                    ? (doorbell_flags | ds41::tp2::kTp2DoorbellFlagLruOnly)
                    : doorbell_flags;
                slot.phase_kind      = static_cast<uint16_t>(phase_kind);
                slot.bank_half       = static_cast<uint16_t>(bank_half);
                slot.num_hot         = static_cast<uint16_t>(nh);
                slot.num_cold        = static_cast<uint16_t>(nc);
                slot.num_nvme_misses = static_cast<uint16_t>(nm);
                slot.reserved0       = 0u;
                slot.gen_seq         = static_cast<uint32_t>(eff_step_id);
                #pragma unroll
                for (int w = 0; w < kTp2BitmapWords; ++w) {
                    slot.hot_bm[w]  = static_cast<uint64_t>(sm_hot_bm_u32[w * 2]) |
                                      (static_cast<uint64_t>(sm_hot_bm_u32[w * 2 + 1]) << 32);
                    slot.cold_bm[w] = static_cast<uint64_t>(sm_cold_bm_u32[w * 2]) |
                                      (static_cast<uint64_t>(sm_cold_bm_u32[w * 2 + 1]) << 32);
                }
                detail::fence_acq_rel_sys();
                detail::st_release_sys_u64(&doorbell->req_seq, next_seq);
            }
        }
    }
    // Populate optional per-token cold bitmask in parallel across 256 threads
    // (skip barrier & scatter completely when unused in decode runtime!).
    if (d_tok_cold_mask != nullptr) {
        __syncthreads();
        if (sm_n_cold > 0) {
            for (int ci = tid; ci < sm_n_cold; ci += 256) {
                const int ei = d_cold_ei_map[ci];
                const int p0 = expert_offs[ei];
                const int p1 = expert_offs[ei + 1];
                for (int p = p0; p < p1; ++p) {
                    const int tok = expert_rows[p];
                    const int slot = static_cast<int>(pair_slot[p]);
                    if (tok >= 0 && tok < M && slot >= 0 && slot < kTp2TopK) {
                        // Use atomicOr on aligned 32-bit word enclosing byte `tok` to avoid data races.
                        uint32_t* word_ptr = reinterpret_cast<uint32_t*>(
                            reinterpret_cast<uintptr_t>(d_tok_cold_mask + tok) & ~static_cast<uintptr_t>(3u));
                        const unsigned int shift = static_cast<unsigned int>((reinterpret_cast<uintptr_t>(d_tok_cold_mask + tok) & 3u) * 8u);
                        atomicOr(word_ptr, (1u << slot) << shift);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 8. Cold NVMe Completion Fence Kernel (1 CTA x 32T)
//    - Spins strictly until `done_seq >= target` (only breaking early on
//      watchdog `max_spins` timeout, never racing ahead of proxy fault cleanup!).
//    - Fail-closed: latches `*d_fault_out`, zeros `*d_num_cold`, and poisons
//      optional `d_ring_fault` with `kTp2RingStatusTransportFailed` so peer
//      collectives abort cleanly instead of hanging or reducing stale data!
// ============================================================================
static __global__ void rt_tp2_wait_cold_kernel(
    Tp2DoorbellAbi* __restrict__ doorbell,
    const uint64_t* __restrict__ d_req_seq_state,
    const uint32_t* __restrict__ d_wait_required,
    int32_t* __restrict__ d_num_cold,
    uint32_t* __restrict__ d_fault_out,
    uint32_t max_spins = 200000000u,
    uint32_t* __restrict__ d_ring_fault = nullptr,
    const uint8_t* const* __restrict__ cold_staging_ptrs = nullptr,
    const int32_t* __restrict__ d_cold_eids = nullptr,
    const uint8_t** __restrict__ d_cold_active_ptrs = nullptr,
    PromoOrders* __restrict__ d_orders = nullptr // what the copy behind this wait shall do (nullable)
) {
    const int lane = static_cast<int>(threadIdx.x);
    int32_t copy_n_cold = 0;
    bool ok = true; // of lane 0

    if (lane == 0) {
        auto fail_closed = [&](uint32_t f) {
            ok = false;
            if (d_fault_out != nullptr) {
                detail::atomic_or_sys_u32(d_fault_out, f);
            }
            if (doorbell != nullptr) {
                detail::atomic_or_sys_u32(&doorbell->fault, f);
            }
            // Fail-closed: suppress Phase B compute on corrupted/timed-out cold reads.
            if (d_num_cold != nullptr) *d_num_cold = 0;
            if (d_ring_fault != nullptr) {
                detail::atomic_or_sys_u32(d_ring_fault, kTp2RingStatusTransportFailed);
            }
            detail::fence_acq_rel_sys();
        };

        // Propagate any pre-existing fault latched by Step 0 immediately.
        if (d_fault_out != nullptr) {
            const uint32_t prev_f = detail::ld_acquire_sys_u32(d_fault_out);
            if (prev_f != kTp2FaultNone) {
                fail_closed(prev_f);
            }
        }

        if (ok) {
            // All-hot / no-wait path: still check sticky doorbell fault before Phase C.
            if (d_wait_required != nullptr && *d_wait_required == 0u) {
                if (doorbell != nullptr) {
                    const uint32_t f = detail::ld_acquire_sys_u32(&doorbell->fault);
                    if (f != kTp2FaultNone) {
                        fail_closed(f);
                    }
                }
            } else if (doorbell == nullptr) {
                fail_closed(kTp2FaultInvalid);
            } else {
                const uint64_t target = (d_req_seq_state != nullptr)
                    ? *d_req_seq_state
                    : detail::ld_acquire_sys_u64(&doorbell->req_seq);
                uint32_t spins = 0u;
                uint32_t fault = kTp2FaultNone;
                while (detail::ld_acquire_sys_u64(&doorbell->done_seq) < target) {
                    if (++spins >= max_spins) {
                        fault = kTp2FaultTimeout;
                        break;
                    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(64u);
#endif
                }

                detail::fence_acq_rel_sys();
                const uint32_t db_fault = detail::ld_acquire_sys_u32(&doorbell->fault);
                if (db_fault != kTp2FaultNone) {
                    fault = db_fault;
                }
                if (fault != kTp2FaultNone) {
                    fail_closed(fault);
                }
            }
        }

        if (ok && d_num_cold != nullptr) {
            const int32_t nc = *d_num_cold;
            copy_n_cold = (nc > 0) ? ((nc > kTp2NumExperts) ? kTp2NumExperts : nc) : 0;
        }
    }

    // Copy ONLY the `n_cold` active cold slot pointers from mapped `cold_staging_ptrs` into
    // device `cudaMalloc` `d_cold_active_ptrs` so Phase B W2 executes with ZERO per-tile C2C loads!
    copy_n_cold = __shfl_sync(0xFFFFFFFFu, copy_n_cold, 0);
    if (copy_n_cold > 0 && cold_staging_ptrs != nullptr &&
        d_cold_eids != nullptr && d_cold_active_ptrs != nullptr) {
        for (int i = lane; i < copy_n_cold; i += 32) {
            const int e = d_cold_eids[i];
            if (e >= 0 && e < kTp2NumExperts) {
                d_cold_active_ptrs[e] = detail::ld_acquire_sys_ptr(cold_staging_ptrs + e);
            }
        }
    }

    if (d_orders != nullptr && doorbell != nullptr && (d_wait_required == nullptr || *d_wait_required != 0u)) {
        detail::put_promo_orders(doorbell, &doorbell->out_promo_seq, *d_req_seq_state, ok, /*early=*/false, d_orders);
    }
}

// ============================================================================
// 8B. Role-Major W13 (`6.000 MiB`) Early Completion Fence Kernel (1 CTA x 32T)
//     Credit: Christopher Owen (`spark-ds41f` `_reader.c` ABI v5).
//     - Spins strictly until `doorbell->w13_done_seq >= target` so the GPU
//       launches Cold `W13 + SwiGLU` IMMEDIATELY while NVMe streams Role-1 `W2`
//       (`3.000 MiB`) in parallel (`-33%` cold-miss stall!).
//     - Fail-closed: latches `*d_fault_out`, zeros `*d_num_cold`, and poisons
//       optional `d_ring_fault` with `kTp2RingStatusTransportFailed` on fault!
// ============================================================================
static __global__ void rt_tp2_wait_cold_w13_kernel(
    Tp2DoorbellAbi* __restrict__ doorbell,
    const uint64_t* __restrict__ d_req_seq_state,
    const uint32_t* __restrict__ d_wait_required,
    int32_t* __restrict__ d_num_cold,
    uint32_t* __restrict__ d_fault_out,
    uint32_t max_spins = 200000000u,
    uint32_t* __restrict__ d_ring_fault = nullptr,
    const uint8_t* const* __restrict__ cold_staging_ptrs = nullptr,
    const int32_t* __restrict__ d_cold_eids = nullptr,
    const uint8_t** __restrict__ d_cold_active_ptrs = nullptr,
    PromoOrders* __restrict__ d_orders = nullptr // what the copy behind this wait shall do (nullable)
) {
    const int lane = static_cast<int>(threadIdx.x);
    // Hot-hit zero-waste fast exit (100% CUDA-Graph safe): when n_cold == 0 and no wait is
    // required, skip redundant C2C fault loads here (the subsequent wait_cold kernel still
    // checks sticky doorbell/GPU fault before Phase C canonical combine).
    if (d_wait_required != nullptr && *d_wait_required == 0u &&
        d_num_cold != nullptr && *d_num_cold <= 0) {
        return;
    }
    int32_t copy_n_cold = 0;
    bool ok = true; // of lane 0

    if (lane == 0) {
        auto fail_closed = [&](uint32_t f) {
            ok = false;
            if (d_fault_out != nullptr) {
                detail::atomic_or_sys_u32(d_fault_out, f);
            }
            if (doorbell != nullptr) {
                detail::atomic_or_sys_u32(&doorbell->fault, f);
            }
            if (d_num_cold != nullptr) *d_num_cold = 0;
            if (d_ring_fault != nullptr) {
                detail::atomic_or_sys_u32(d_ring_fault, kTp2RingStatusTransportFailed);
            }
            detail::fence_acq_rel_sys();
        };

        if (d_fault_out != nullptr) {
            const uint32_t prev_f = detail::ld_acquire_sys_u32(d_fault_out);
            if (prev_f != kTp2FaultNone) {
                fail_closed(prev_f);
            }
        }

        if (ok) {
            if (d_wait_required != nullptr && *d_wait_required == 0u) {
                if (doorbell != nullptr) {
                    const uint32_t f = detail::ld_acquire_sys_u32(&doorbell->fault);
                    if (f != kTp2FaultNone) {
                        fail_closed(f);
                    }
                }
            } else if (doorbell == nullptr) {
                fail_closed(kTp2FaultInvalid);
            } else {
                const uint64_t target = (d_req_seq_state != nullptr)
                    ? *d_req_seq_state
                    : detail::ld_acquire_sys_u64(&doorbell->req_seq);
                uint32_t spins = 0u;
                uint32_t fault = kTp2FaultNone;
                while (detail::ld_acquire_sys_u64(&doorbell->w13_done_seq) < target) {
                    if (++spins >= max_spins) {
                        fault = kTp2FaultTimeout;
                        break;
                    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                    __nanosleep(64u);
#endif
                }

                detail::fence_acq_rel_sys();
                const uint32_t db_fault = detail::ld_acquire_sys_u32(&doorbell->fault);
                if (db_fault != kTp2FaultNone) {
                    fault = db_fault;
                }
                if (fault != kTp2FaultNone) {
                    fail_closed(fault);
                }
            }
        }

        if (ok && d_num_cold != nullptr) {
            const int32_t nc = *d_num_cold;
            copy_n_cold = (nc > 0) ? ((nc > kTp2NumExperts) ? kTp2NumExperts : nc) : 0;
        }
    }

    // Copy ONLY the `n_cold` active cold slot pointers into device `cudaMalloc` `d_cold_active_ptrs`
    // so Cold W13+SwiGLU executes with ZERO per-tile C2C `ld.acquire.sys` loads!
    copy_n_cold = __shfl_sync(0xFFFFFFFFu, copy_n_cold, 0);
    if (copy_n_cold > 0 && cold_staging_ptrs != nullptr &&
        d_cold_eids != nullptr && d_cold_active_ptrs != nullptr) {
        for (int i = lane; i < copy_n_cold; i += 32) {
            const int e = d_cold_eids[i];
            if (e >= 0 && e < kTp2NumExperts) {
                d_cold_active_ptrs[e] = detail::ld_acquire_sys_ptr(cold_staging_ptrs + e);
            }
        }
    }

    if (d_orders != nullptr && doorbell != nullptr && (d_wait_required == nullptr || *d_wait_required != 0u)) {
        detail::put_promo_orders(doorbell, &doorbell->early_promo_seq, *d_req_seq_state, ok, /*early=*/true, d_orders);
    }
}

// ============================================================================
// 9. Split-Dispatch Decode W1+W3+SwiGLU+MXFP8 Quant Kernel (Hot OR Cold!)
//    - `INDIRECT_SLOTS = false`: Phase A hot `cudaMalloc` experts (`w1/w3_ptrs[e]`).
//    - `INDIRECT_SLOTS = true` : Phase B cold `HOST_NUMA` VMM slots (or
//      hot slots, raw or compact) via `ld.acquire.sys.global.u64` on
//      `cold_slot_ptrs[e]`; `view_expert_slot` maps the reference to W1/W3/S1/S3.
//    - Writes canonical CSR `act_fp8`/`act_scale` rows at original `p0..p1-1`.
//    - 20.7 KiB SMEM -> 4 CTAs/SM, 0 spills, 0-ULP bit-exact to `ds41_decode_moe_opt`!
// ============================================================================
template <bool INDIRECT_SLOTS, bool IS_COLD = true, bool DEV_PTR_TABLE = false>
__global__ __launch_bounds__(128, 4)
void rt_tp2_split_w1w3_kernel(
    const uint8_t* __restrict__ x_fp8,                // [M, K]
    const uint8_t* __restrict__ x_scale,              // [M, K/32]
    const int32_t* __restrict__ expert_rows,          // [M*6]
    const float*   __restrict__ pair_rw,              // [M*6]
    const int32_t* __restrict__ expert_offs,          // [n_act+1]
    const int32_t* __restrict__ active_exp,           // [n_act]
    const int32_t* __restrict__ ei_map,               // [num_subset] (hot or cold canonical ei)
    const int32_t* __restrict__ d_num_subset,         // [1]
    // Hot (`INDIRECT_SLOTS == false`) pointer tables:
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const uint32_t* const* __restrict__ s1_offs,
    const uint8_t* const* __restrict__ w3_ptrs,
    const uint8_t* const* __restrict__ s3_ptrs,
    const uint32_t* const* __restrict__ s3_offs,
    // Cold / uniform-slot (`INDIRECT_SLOTS == true`) slot base pointer table:
    const uint8_t* const* __restrict__ cold_slot_ptrs, // [384], __ldg if DEV_PTR_TABLE else ld.acquire.sys
    uint8_t* __restrict__ act_fp8_out,                // [M*6, N]
    uint8_t* __restrict__ act_sc_out,                 // [M*6, N/32]
    int K,
    int N,
    uint32_t* __restrict__ work_ctr,                  // [1] (nullable)
    uint32_t* __restrict__ d_fault_out,               // [1] (nullable, latched fail-closed on null slot)
    OffloadBlobOffsets blob_offs
) {
    using namespace ds41::decode_moe_opt::detail;
    constexpr int M_TILE = 8;

    const int n_sub = *d_num_subset;
    if (n_sub <= 0) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int hw       = lane >> 4;
    const int hl       = lane & 15;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w    = warp_id * 8 + g;

    const int n_ntiles      = (N + 31) >> 5;
    const int total_tasks   = n_sub * n_ntiles;
    const int k_blocks      = K >> 5;
    const int k_steps       = k_blocks >> 4;
    const int n_blocks      = N >> 5;
    const int row_u4_stride = K >> 5;

    const uint64_t el = evict_last_pol();
    const uint64_t ef = IS_COLD ? evict_first_pol() : el;

    __shared__ __align__(16) union {
        struct {
            uint4 smA[M_TILE][32];
            uint4 smW1[32][16];
            uint4 smW3[32][16];
        } p;
        float smAct[M_TILE][36];
    } sm;
    __shared__ __align__(16) uint32_t smSFA[M_TILE][4];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];
    __shared__ int32_t sm_task;

    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
            __syncthreads();
            task = sm_task;
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        const int sub_idx = task / n_ntiles;
        const int nb      = task - sub_idx * n_ntiles;
        const int ei      = (ei_map != nullptr) ? __ldg(ei_map + sub_idx) : sub_idx;
        const int n_tile  = nb * 32;
        if (n_tile >= N) { detail::sync_before_next_task(work_ctr); continue; }

        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) { detail::sync_before_next_task(work_ctr); continue; }

        const int e = active_exp[ei];
        const uint8_t*  w1_e = nullptr;
        const uint8_t*  s1_e = nullptr;
        const uint32_t* o1_e = nullptr;
        const uint8_t*  w3_e = nullptr;
        const uint8_t*  s3_e = nullptr;
        const uint32_t* o3_e = nullptr;
        const uint8_t*  wide_rows = nullptr;
        bool packed_scales   = false;

        if constexpr (INDIRECT_SLOTS) {
            const uint8_t* slot_base = DEV_PTR_TABLE
                ? detail::ldg_dev_ptr(cold_slot_ptrs + e)
                : detail::ld_acquire_sys_ptr(cold_slot_ptrs + e);
            if (slot_base == nullptr) {
                if (tid == 0 && d_fault_out != nullptr) {
                    detail::atomic_or_sys_u32(d_fault_out, kTp2FaultIoError);
                    detail::fence_acq_rel_sys();
                }
                detail::sync_before_next_task(work_ctr);
                continue; // fail-closed guard
            }
            const ds41::tp2::Tp2SlotView slot = ds41::tp2::view_expert_slot(slot_base, blob_offs);
            w1_e = slot.w1;
            w3_e = slot.w3;
            s1_e = slot.s1;
            s3_e = slot.s3;
            wide_rows     = slot.wide;
            packed_scales = slot.compact;
        } else {
            w1_e = w1_ptrs[e];
            s1_e = s1_ptrs[e];
            o1_e = s1_offs ? s1_offs[e] : nullptr;
            w3_e = w3_ptrs[e];
            s3_e = s3_ptrs[e];
            o3_e = s3_offs ? s3_offs[e] : nullptr;
            if (w1_e == nullptr || w3_e == nullptr) {
                if (tid == 0 && d_fault_out != nullptr) {
                    detail::atomic_or_sys_u32(d_fault_out, kTp2FaultIoError);
                    detail::fence_acq_rel_sys();
                }
                detail::sync_before_next_task(work_ctr);
                continue;
            }
        }

        const int gn_g = n_tile + col_w;
        const bool gn_g_valid = (gn_g < N);
        detail::ScaleRow row1{}, row3{};
        if (gn_g_valid) {
            row1 = detail::open_scale_row(s1_e, o1_e, packed_scales, wide_rows, gn_g, k_blocks);
            row3 = detail::open_scale_row(s3_e, o3_e, packed_scales, wide_rows, gn_g, k_blocks);
        }

        const int warp_n_base = n_tile + warp_id * 8;
        const uint4* w1_warp = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const uint4* w3_warp = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const bool warp_full8 = (warp_n_base + 8 <= N);

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            // Keep hot resident weights cacheable in GB10 24 MiB L2 (`el`); tag ONLY one-shot
            // cold streamed experts (`IS_COLD == true`) with `L2::evict_first` (`ef`).
            const uint64_t w_pol = IS_COLD ? ef : el;

            if (tid < M_TILE) {
                sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + tid] : -1;
                sm_rw[tid]   = (tid < m_valid) ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
            }
            if (m_valid < M_TILE) {
                const int pad_u4 = (M_TILE - m_valid) * 32;
                for (int u = tid; u < pad_u4; u += 128) {
                    sm.p.smA[m_valid + (u >> 5)][u & 31] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tid >= m_valid && tid < M_TILE) {
                    smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                    smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                }
            }
            __syncthreads();

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 16;

                const int tot_a = m_valid * 32;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr = u >> 5, c16 = u & 31;
                    const int rid = sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    sm.p.smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                if (tid < m_valid) {
                    const int rid = sm_rids[tid];
                    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                        x_scale + static_cast<size_t>(rid) * k_blocks + kb0));
                    smSFA[tid][0] = sv.x; smSFA[tid][1] = sv.y; smSFA[tid][2] = sv.z; smSFA[tid][3] = sv.w;
                }

                #pragma unroll
                for (int r2 = 0; r2 < 4; ++r2) {
                    const int r  = r2 * 2 + hw;
                    const int lr = warp_id * 8 + r;
                    const bool ok = warp_full8 || (warp_n_base + r < N);
                    uint4 v1 = ok ? ld_u4_pol(w1_warp + static_cast<size_t>(r) * row_u4_stride + kb0 + hl, w_pol)
                                  : make_uint4(0u, 0u, 0u, 0u);
                    uint4 v3 = ok ? ld_u4_pol(w3_warp + static_cast<size_t>(r) * row_u4_stride + kb0 + hl, w_pol)
                                  : make_uint4(0u, 0u, 0u, 0u);
                    const int sw = hl ^ (lr & 7);
                    sm.p.smW1[lr][sw] = v1;
                    sm.p.smW3[lr][sw] = v3;
                }
                const uint32_t my_sf1 = gn_g_valid
                    ? read_4sc_hoisted(row1.sp, row1.mode, row1.base, kb0 + t * 4, k_blocks) : 0x7F7F7F7Fu;
                const uint32_t my_sf3 = gn_g_valid
                    ? read_4sc_hoisted(row3.sp, row3.mode, row3.base, kb0 + t * 4, k_blocks) : 0x7F7F7F7Fu;
                __syncthreads();

                const uint32_t sf1_q[4] = {
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 0),
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 1),
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 2),
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 3)
                };
                const uint32_t sf3_q[4] = {
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 0),
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 1),
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 2),
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 3)
                };
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t sfa_pk  = smSFA[g][q];
                    const uint32_t sfb1_pk = sf1_q[q];
                    const uint32_t sfb3_pk = sf3_q[q];
                    const int base_kb = q * 4;
                    auto one = [&](auto bid_tag) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const int kb_in = base_kb + bid;
                        const int swb = kb_in ^ (col_w & 7);
                        const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&sm.p.smW1[col_w][swb]);
                        const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&sm.p.smW3[col_w][swb]);
                        const uint32_t pk1 = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + 8 + t * 2)), 0x5410u);
                        const uint32_t pk3 = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + 8 + t * 2)), 0x5410u);
                        uint32_t b1_0, b1_1, b3_0, b3_1;
                        expand_8fp4_to_mxf8f6f4_b(pk1, b1_0, b1_1);
                        expand_8fp4_to_mxf8f6f4_b(pk3, b3_0, b3_1);
                        const int ar = a_lane_r & 7;
                        const int ac = kb_in * 2 + a_lane_c;
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ar][ac ^ (ar & 7)]);
                        a1 = 0u; a3 = 0u;
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(g0, g1, g2, g3, a0, a1, a2, a3, b1_0, b1_1, sfa_pk, sfb1_pk);
                        mma_m16n8k32_e4m3_e2m1_bid<bid>(u0, u1, u2, u3, a0, a1, a2, a3, b3_0, b3_1, sfa_pk, sfb3_pk);
                    };
                    one(std::integral_constant<int, 0>{});
                    one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{});
                    one(std::integral_constant<int, 3>{});
                }
                __syncthreads();
            }

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            if (g < m_valid) {
                const float rw = sm_rw[g];
                sm.smAct[g][local_c0] = exact1214_swiglu_rw(g0, u0, rw);
                sm.smAct[g][local_c1] = exact1214_swiglu_rw(g1, u1, rw);
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_valid; mr += 4) {
                const float v = (n_tile + lane < N) ? sm.smAct[mr][lane] : 0.0f;
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                if (n_tile + lane < N) st_u8_pol(act_fp8_out + pair_idx * N + n_tile + lane, q, el);
                if (lane == 0) st_u8_pol(act_sc_out + pair_idx * n_blocks + nb, s, el);
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
}

// ============================================================================
// 9b. Wide Prefill Split-Dispatch W1+W3+SwiGLU+MXFP8 Quant Kernel (M_TILE = 32)
//     - Processes 32 tokens/expert per W1+W3 weight sweep (2x mma.m16n8k32 halves)
//       -> 4x fewer W1+W3 DRAM reads vs M_TILE=8 during TP=2 prefill!
//     - 32.5 KiB SMEM -> 3 CTAs/SM on GB10, 0-ULP bit-exact to M_TILE=8!
// ============================================================================
template <bool INDIRECT_SLOTS, bool IS_COLD = true, bool DEV_PTR_TABLE = false>
__global__ __launch_bounds__(128, 3)
void rt_tp2_split_w1w3_m32_kernel(
    const uint8_t* __restrict__ x_fp8,                // [M, K]
    const uint8_t* __restrict__ x_scale,              // [M, K/32]
    const int32_t* __restrict__ expert_rows,          // [M*6]
    const float*   __restrict__ pair_rw,              // [M*6]
    const int32_t* __restrict__ expert_offs,          // [n_act+1]
    const int32_t* __restrict__ active_exp,           // [n_act]
    const int32_t* __restrict__ ei_map,               // [num_subset]
    const int32_t* __restrict__ d_num_subset,         // [1]
    const uint8_t* const* __restrict__ cold_slot_ptrs,// [384], __ldg if DEV_PTR_TABLE else ld.acquire.sys
    uint8_t* __restrict__ act_fp8_out,                // [M*6, N]
    uint8_t* __restrict__ act_sc_out,                 // [M*6, N/32]
    int K,
    int N,
    uint32_t* __restrict__ work_ctr,                  // [1] (nullable)
    uint32_t* __restrict__ d_fault_out,               // [1] (nullable, latched fail-closed on null slot)
    OffloadBlobOffsets blob_offs
) {
    using namespace ds41::decode_moe_opt::detail;
    constexpr int M_TILE = 32;
    constexpr int M_SUB  = 2;

    const int n_sub = *d_num_subset;
    if (n_sub <= 0) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int hw       = lane >> 4;
    const int hl       = lane & 15;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int col_w    = warp_id * 8 + g;

    const int n_ntiles      = (N + 31) >> 5;
    const int total_tasks   = n_sub * n_ntiles;
    const int k_blocks      = K >> 5;
    const int k_steps       = k_blocks >> 4;
    const int n_blocks      = N >> 5;
    const int row_u4_stride = K >> 5;

    const uint64_t el = evict_last_pol();
    const uint64_t ef = IS_COLD ? evict_first_pol() : el;

    __shared__ __align__(16) union {
        struct {
            uint4 smA[M_TILE][32];
            uint4 smW1[32][16];
            uint4 smW3[32][16];
        } p;
        float smAct[M_TILE][36];
    } sm;
    __shared__ __align__(16) uint32_t smSFA[M_TILE][4];
    __shared__ int32_t sm_rids[M_TILE];
    __shared__ float   sm_rw[M_TILE];
    __shared__ int32_t sm_task;

    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
            __syncthreads();
            task = sm_task;
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        const int sub_idx = task / n_ntiles;
        const int nb      = task - sub_idx * n_ntiles;
        const int ei      = (ei_map != nullptr) ? __ldg(ei_map + sub_idx) : sub_idx;
        const int n_tile  = nb * 32;
        if (n_tile >= N) { detail::sync_before_next_task(work_ctr); continue; }

        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) { detail::sync_before_next_task(work_ctr); continue; }

        const int e = active_exp[ei];
        const uint8_t* slot_base = DEV_PTR_TABLE
            ? detail::ldg_dev_ptr(cold_slot_ptrs + e)
            : detail::ld_acquire_sys_ptr(cold_slot_ptrs + e);
        if (slot_base == nullptr) {
            if (tid == 0 && d_fault_out != nullptr) {
                detail::atomic_or_sys_u32(d_fault_out, kTp2FaultIoError);
                detail::fence_acq_rel_sys();
            }
            detail::sync_before_next_task(work_ctr);
            continue;
        }
        const ds41::tp2::Tp2SlotView slot = ds41::tp2::view_expert_slot(slot_base, blob_offs);

        const int gn_g = n_tile + col_w;
        const bool gn_g_valid = (gn_g < N);
        detail::ScaleRow row1{}, row3{};
        if (gn_g_valid) {
            row1 = detail::open_scale_row(slot.s1, nullptr, slot.compact, slot.wide, gn_g, k_blocks);
            row3 = detail::open_scale_row(slot.s3, nullptr, slot.compact, slot.wide, gn_g, k_blocks);
        }

        const int warp_n_base = n_tile + warp_id * 8;
        const uint4* w1_warp = reinterpret_cast<const uint4*>(slot.w1 + static_cast<size_t>(warp_n_base) * (K >> 1));
        const uint4* w3_warp = reinterpret_cast<const uint4*>(slot.w3 + static_cast<size_t>(warp_n_base) * (K >> 1));
        const bool warp_full8 = (warp_n_base + 8 <= N);

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid   = min(M_TILE, m_cnt - m_off);
            const int m_sub_act = (m_valid + 15) >> 4;
            const int r_end     = m_sub_act * 16;
            const uint64_t w_pol = IS_COLD ? ((m_off + M_TILE >= m_cnt) ? ef : el) : el;

            if (tid < M_TILE) {
                sm_rids[tid] = (tid < m_valid) ? expert_rows[p0 + m_off + tid] : -1;
                sm_rw[tid]   = (tid < m_valid) ? __ldg(pair_rw + p0 + m_off + tid) : 0.0f;
            }
            if (m_valid < r_end) {
                const int pad_u4 = (r_end - m_valid) * 32;
                for (int u = tid; u < pad_u4; u += 128) {
                    const int mr = m_valid + (u >> 5);
                    sm.p.smA[mr][(u & 31) ^ (mr & 7)] = make_uint4(0u, 0u, 0u, 0u);
                }
                if (tid >= m_valid && tid < r_end) {
                    smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                    smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                }
            }
            __syncthreads();

            float g0[M_SUB] = {}, g1[M_SUB] = {}, g2[M_SUB] = {}, g3[M_SUB] = {};
            float u0[M_SUB] = {}, u1[M_SUB] = {}, u2[M_SUB] = {}, u3[M_SUB] = {};

            #pragma unroll 1
            for (int ks = 0; ks < k_steps; ++ks) {
                const int kb0 = ks * 16;

                const int tot_a = m_valid * 32;
                for (int u = tid; u < tot_a; u += 128) {
                    const int mr = u >> 5, c16 = u & 31;
                    const int rid = sm_rids[mr];
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<size_t>(rid) * K + kb0 * 32);
                    sm.p.smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                if (tid < m_valid) {
                    const int rid = sm_rids[tid];
                    const uint4 sv = __ldg(reinterpret_cast<const uint4*>(
                        x_scale + static_cast<size_t>(rid) * k_blocks + kb0));
                    smSFA[tid][0] = sv.x; smSFA[tid][1] = sv.y; smSFA[tid][2] = sv.z; smSFA[tid][3] = sv.w;
                }

                #pragma unroll
                for (int r2 = 0; r2 < 4; ++r2) {
                    const int r  = r2 * 2 + hw;
                    const int lr = warp_id * 8 + r;
                    const bool ok = warp_full8 || (warp_n_base + r < N);
                    uint4 v1 = ok ? ld_u4_pol(w1_warp + static_cast<size_t>(r) * row_u4_stride + kb0 + hl, w_pol)
                                  : make_uint4(0u, 0u, 0u, 0u);
                    uint4 v3 = ok ? ld_u4_pol(w3_warp + static_cast<size_t>(r) * row_u4_stride + kb0 + hl, w_pol)
                                  : make_uint4(0u, 0u, 0u, 0u);
                    const int sw = hl ^ (lr & 7);
                    sm.p.smW1[lr][sw] = v1;
                    sm.p.smW3[lr][sw] = v3;
                }
                const uint32_t my_sf1 = gn_g_valid
                    ? read_4sc_hoisted(row1.sp, row1.mode, row1.base, kb0 + t * 4, k_blocks) : 0x7F7F7F7Fu;
                const uint32_t my_sf3 = gn_g_valid
                    ? read_4sc_hoisted(row3.sp, row3.mode, row3.base, kb0 + t * 4, k_blocks) : 0x7F7F7F7Fu;
                __syncthreads();

                const uint32_t sf1_q[4] = {
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 0),
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 1),
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 2),
                    __shfl_sync(0xFFFFFFFFu, my_sf1, g * 4 + 3)
                };
                const uint32_t sf3_q[4] = {
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 0),
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 1),
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 2),
                    __shfl_sync(0xFFFFFFFFu, my_sf3, g * 4 + 3)
                };
                uint32_t sfa[M_SUB][4];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    if (ms < m_sub_act) {
                        const int r0 = ms * 16 + g;
                        const int sr = (t & 1) ? (r0 + 8) : r0;
                        sfa[ms][0] = smSFA[sr][0]; sfa[ms][1] = smSFA[sr][1];
                        sfa[ms][2] = smSFA[sr][2]; sfa[ms][3] = smSFA[sr][3];
                    }
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const uint32_t sfb1_pk = sf1_q[q];
                    const uint32_t sfb3_pk = sf3_q[q];
                    const int base_kb = q * 4;
                    auto one = [&](auto bid_tag) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const int kb_in = base_kb + bid;
                        const int swb = kb_in ^ (col_w & 7);
                        const uint8_t* pb1 = reinterpret_cast<const uint8_t*>(&sm.p.smW1[col_w][swb]);
                        const uint8_t* pb3 = reinterpret_cast<const uint8_t*>(&sm.p.smW3[col_w][swb]);
                        const uint32_t pk1 = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb1 + 8 + t * 2)), 0x5410u);
                        const uint32_t pk3 = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb3 + 8 + t * 2)), 0x5410u);
                        uint32_t b1_0, b1_1, b3_0, b3_1;
                        expand_8fp4_to_mxf8f6f4_b(pk1, b1_0, b1_1);
                        expand_8fp4_to_mxf8f6f4_b(pk3, b3_0, b3_1);
                        const int ac = kb_in * 2 + a_lane_c;
                        #pragma unroll
                        for (int ms = 0; ms < M_SUB; ++ms) {
                            if (ms < m_sub_act) {
                                const int ar = ms * 16 + a_lane_r;
                                uint32_t a0, a1, a2, a3;
                                ldmatrix_x4(a0, a1, a2, a3, &sm.p.smA[ar][ac ^ (ar & 7)]);
                                mma_m16n8k32_e4m3_e2m1_bid<bid>(g0[ms], g1[ms], g2[ms], g3[ms], a0, a1, a2, a3, b1_0, b1_1, sfa[ms][q], sfb1_pk);
                                mma_m16n8k32_e4m3_e2m1_bid<bid>(u0[ms], u1[ms], u2[ms], u3[ms], a0, a1, a2, a3, b3_0, b3_1, sfa[ms][q], sfb3_pk);
                            }
                        }
                    };
                    one(std::integral_constant<int, 0>{});
                    one(std::integral_constant<int, 1>{});
                    one(std::integral_constant<int, 2>{});
                    one(std::integral_constant<int, 3>{});
                }
                __syncthreads();
            }

            const int local_c0 = warp_id * 8 + t * 2;
            const int local_c1 = local_c0 + 1;
            #pragma unroll
            for (int ms = 0; ms < M_SUB; ++ms) {
                if (ms < m_sub_act) {
                    const int r0 = ms * 16 + g;
                    const int r1 = r0 + 8;
                    if (r0 < m_valid) {
                        const float rw = sm_rw[r0];
                        sm.smAct[r0][local_c0] = exact1214_swiglu_rw(g0[ms], u0[ms], rw);
                        sm.smAct[r0][local_c1] = exact1214_swiglu_rw(g1[ms], u1[ms], rw);
                    }
                    if (r1 < m_valid) {
                        const float rw = sm_rw[r1];
                        sm.smAct[r1][local_c0] = exact1214_swiglu_rw(g2[ms], u2[ms], rw);
                        sm.smAct[r1][local_c1] = exact1214_swiglu_rw(g3[ms], u3[ms], rw);
                    }
                }
            }
            __syncthreads();

            for (int mr = warp_id; mr < m_valid; mr += 4) {
                const float v = (n_tile + lane < N) ? sm.smAct[mr][lane] : 0.0f;
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                const uint8_t s = ue8m0_from_amax_fp8(amax);
                const float inv_s = ue8m0_to_inv_float(s);
                const uint8_t q = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, v * inv_s)));
                const size_t pair_idx = static_cast<size_t>(p0 + m_off + mr);
                if (n_tile + lane < N) st_u8_pol(act_fp8_out + pair_idx * N + n_tile + lane, q, el);
                if (lane == 0) st_u8_pol(act_sc_out + pair_idx * n_blocks + nb, s, el);
            }
            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
}

// ============================================================================
// 10. Split-Dispatch Width-{1152,2304} W2 Disjoint-Partials Kernel (Hot OR Cold!)
//     - HARD 0-ULP INVARIANT: Writes ONLY to disjoint
//       `d_partials[(tok * kTp2TopK + slot) * N + col]` — NEVER `d_moe_out`!
//     - Uses `K_CHUNK = 576` (`NUM_CHUNKS = K_DIM / 576` chunks x 18 blocks) in strict
//       ascending `k=0..K_BLKS-1` order, keeping SMEM `<= 32 KiB` (`4 CTAs/SM` @ M16, `3 CTAs/SM` @ M32).
//     - `INDIRECT_SLOTS = false`: reads hot `cudaMalloc` `w2_ptrs[e]`/`s2_ptrs[e]`/`s2_offs[e]`.
//     - `INDIRECT_SLOTS = true` : reads cold `HOST_NUMA` VMM slots (or hot slots, raw or
//       compact) via `ld.acquire.sys.global.u64` on `cold_slot_ptrs[e]` directly (ZERO staging copy!).
// ============================================================================
namespace detail {

template <int M_SUB, bool INDIRECT_SLOTS, bool IS_COLD, bool DEV_PTR_TABLE, int K_DIM>
__device__ __forceinline__ void tp2_split_w2_partials_impl(
    const uint8_t* __restrict__ act_fp8,             // [M*6, K_DIM]
    const uint8_t* __restrict__ act_scale,           // [M*6, K_DIM/32]
    const int32_t* __restrict__ expert_offs,         // [n_act + 1]
    const int32_t* __restrict__ active_exp,          // [n_act]
    const int32_t* __restrict__ ei_map,              // [num_subset] (hot or cold canonical ei)
    const int32_t* __restrict__ d_num_subset,        // [1]
    const uint8_t* const* __restrict__ w2_ptrs,      // hot `cudaMalloc` W2 table (nullable if INDIRECT_SLOTS)
    const uint8_t* const* __restrict__ s2_ptrs,      // hot `cudaMalloc` S2 table
    const uint32_t* const* __restrict__ s2_offs,     // hot hybrid scale offsets (nullable for raw UE8M0)
    const uint8_t* const* __restrict__ cold_slot_ptrs, // [384] slot bases (__ldg if DEV_PTR_TABLE else ld.acquire.sys)
    const int32_t* __restrict__ expert_rows,         // [M*6]
    const uint8_t* __restrict__ pair_slot,           // [M*6] in {0..5}
    float* __restrict__ d_partials,                  // [M * 6, N] indexed by (tok * 6 + slot)
    int N,                                           // Output tile width (5120 for T=1, 2560 for T=2, ...)
    uint32_t* __restrict__ work_ctr,                 // [1] (nullable)
    uint32_t* __restrict__ d_fault_out,              // [1] (nullable, latched fail-closed on null slot)
    int col0,                                        // Global output column offset of this tile
    int w2_col_base,                                 // Global W2 column stored at byte offset w2_slot_off
    size_t w2_slot_off,                              // Raw slots: byte offset of W2 row w2_col_base
    size_t s2_slot_off,                              // Raw slots: byte offset of S2 row 0
    int fixed_num_subset                             // Used when d_num_subset == nullptr
) {
    static_assert(M_SUB == 1 || M_SUB == 2);
    static_assert(K_DIM == kTp2InterRank || K_DIM == kTp1InterRank);
    using namespace ds41::decode_moe_opt::detail;
    using W2Geom = ds41::moe_w2::Geom<K_DIM>;
    constexpr int K_BLKS       = W2Geom::kTotalBlks; // 36 or 72
    constexpr int CHUNK_DIM    = W2Geom::kChunkDim;  // 576
    constexpr int CHUNK_BLKS   = W2Geom::kBlks;      // 18
    constexpr int NUM_CHUNKS   = W2Geom::kNumChunks; // 2 or 4
    constexpr int CHUNK_U4     = 36;
    constexpr int M_TILE       = M_SUB * 16;
    constexpr int N_LOOPS      = 2;
    constexpr int N_CTA        = 64;
    constexpr int W2_ROW_BYTES = K_DIM >> 1;         // 576 B (36 uint4) or 1152 B (72 uint4)

    const int n_sub = (d_num_subset != nullptr) ? *d_num_subset : fixed_num_subset;
    if (n_sub <= 0) return;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r     = tid >> 3;
    const int ep_sub   = tid & 7;
    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;

    const int n_ntiles    = (N + N_CTA - 1) / N_CTA;
    const int total_tasks = n_sub * n_ntiles;

    const uint64_t el = evict_last_pol();
    const uint64_t ef = IS_COLD ? evict_first_pol() : el;

    __shared__ __align__(16) uint4    smA[M_TILE][40];
    __shared__ __align__(16) uint32_t smSFA[M_TILE][5];
    __shared__ __align__(16) union {
        uint4 smB[32][19];
        float smOut[16][36];
    } smb;
    __shared__ uint32_t smSFB[N_CTA][5];
    __shared__ int32_t  sm_tok[M_TILE];
    __shared__ uint8_t  sm_slot[M_TILE];
    __shared__ int32_t  sm_task;

    int static_task = static_cast<int>(blockIdx.x);
    while (true) {
        int task;
        if (work_ctr != nullptr) {
            if (tid == 0) sm_task = static_cast<int>(atomicAdd(work_ctr, 1u));
            __syncthreads();
            task = sm_task;
            if (task >= total_tasks) break;
        } else {
            task = static_task;
            if (task >= total_tasks) break;
            static_task += static_cast<int>(gridDim.x);
        }

        const int sub_idx    = task / n_ntiles;
        const int nt         = task - sub_idx * n_ntiles;
        const int n_cta_base = nt * N_CTA;
        if (n_cta_base >= N) { detail::sync_before_next_task(work_ctr); continue; }

        const int ei    = (ei_map != nullptr) ? __ldg(ei_map + sub_idx) : sub_idx;
        if (ei < 0) { detail::sync_before_next_task(work_ctr); continue; }
        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) { detail::sync_before_next_task(work_ctr); continue; }

        const int e = active_exp[ei];
        const uint8_t*  w2_e = nullptr;
        const uint8_t*  s2_e = nullptr;
        const uint32_t* o2_e = nullptr;
        const uint8_t*  wide_rows = nullptr;
        bool packed_scales   = false;
        if constexpr (INDIRECT_SLOTS) {
            const uint8_t* slot_base = DEV_PTR_TABLE
                ? detail::ldg_dev_ptr(cold_slot_ptrs + e)
                : detail::ld_acquire_sys_ptr(cold_slot_ptrs + e);
            if (slot_base == nullptr) {
                if (tid == 0 && d_fault_out != nullptr) {
                    detail::atomic_or_sys_u32(d_fault_out, kTp2FaultIoError);
                    detail::fence_acq_rel_sys();
                }
                detail::sync_before_next_task(work_ctr);
                continue; // fail-closed guard
            }
            const ds41::tp2::Tp2SlotViewW2 slot = ds41::tp2::view_expert_slot_w2(slot_base, w2_slot_off, s2_slot_off, K_DIM);
            w2_e = slot.w2;
            s2_e = slot.s2;
            wide_rows     = slot.wide;
            packed_scales = slot.compact;
        } else {
            w2_e = w2_ptrs[e];
            s2_e = s2_ptrs[e];
            o2_e = s2_offs ? s2_offs[e] : nullptr;
            if (w2_e == nullptr) {
                if (tid == 0 && d_fault_out != nullptr) {
                    detail::atomic_or_sys_u32(d_fault_out, kTp2FaultIoError);
                    detail::fence_acq_rel_sys();
                }
                detail::sync_before_next_task(work_ctr);
                continue;
            }
        }

        const int num_nl = min(N_LOOPS, (N - n_cta_base + 31) >> 5);

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid   = min(M_TILE, m_cnt - m_off);
            const int m_sub_act = (m_valid + 15) >> 4;
            const bool half_m   = (m_valid <= 8);
            const uint64_t w_pol = IS_COLD ? ((m_off + M_TILE >= m_cnt) ? ef : el) : el;

            if (tid < m_valid) {
                sm_tok[tid]  = __ldg(expert_rows + p0 + m_off + tid);
                sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
            }

            const int w2_col_delta = col0 - w2_col_base;
            auto issue_nl_chunk = [&](int nl_idx, int kc, uint4 wreg[5]) {
                const int n_tile = n_cta_base + nl_idx * 32;
                const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(w2_col_delta + n_tile) * W2_ROW_BYTES);
                const bool full32 = (n_tile + 32 <= N);
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r  = (u * 3641) >> 16;
                        const int kb = u - r * CHUNK_BLKS;
                        wreg[it] = (full32 || (n_tile + r < N))
                            ? ld_u4_l1na_pol(w2_tile_u4 + r * K_BLKS + kc * CHUNK_BLKS + kb, w_pol)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            };
            auto store_nl_chunk = [&](const uint4 wreg[5]) {
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r  = (u * 3641) >> 16;
                        const int kb = u - r * CHUNK_BLKS;
                        smb.smB[r][kb] = wreg[it];
                    }
                }
            };

            float dc0[N_LOOPS][M_SUB], dc1[N_LOOPS][M_SUB], dc2[N_LOOPS][M_SUB], dc3[N_LOOPS][M_SUB];
            #pragma unroll
            for (int nl = 0; nl < N_LOOPS; ++nl) {
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    dc0[nl][ms] = dc1[nl][ms] = dc2[nl][ms] = dc3[nl][ms] = 0.0f;
                }
            }

            uint4 wreg[5];
            issue_nl_chunk(0, 0, wreg);

            const int r_end = half_m ? 8 : (m_sub_act * 16);
            const int tot_a_u4 = m_valid * CHUNK_U4;

            #pragma unroll 1
            for (int kc = 0; kc < NUM_CHUNKS; ++kc) {
                if (kc > 0) __syncthreads();

                if (tid < N_CTA) {
                    uint32_t w0, w1, w2, w3, w4;
                    detail::read_w2_scale_chunk<K_BLKS>(s2_e, o2_e, packed_scales, wide_rows, col0 + n_cta_base + tid, col0 + N, kc,
                                                w0, w1, w2, w3, w4);
                    smSFB[tid][0] = w0; smSFB[tid][1] = w1; smSFB[tid][2] = w2;
                    smSFB[tid][3] = w3; smSFB[tid][4] = w4;
                }

                for (int u = tid; u < tot_a_u4; u += 128) {
                    const int mr  = u / CHUNK_U4;
                    const int c16 = u - mr * CHUNK_U4;
                    const uint4* src = reinterpret_cast<const uint4*>(
                        act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM + kc * CHUNK_DIM);
                    smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                }
                if (kc == 0 && m_valid < r_end) {
                    const int pad_u4 = (r_end - m_valid) * 40;
                    for (int u = tid; u < pad_u4; u += 128) {
                        const int mr = m_valid + u / 40;
                        const int c  = u - (mr - m_valid) * 40;
                        smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                if (tid < r_end) {
                    if (tid < m_valid) {
                        const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS + kc * CHUNK_BLKS;
                        smSFA[tid][0] = load_u32_unaligned(sp + 0);
                        smSFA[tid][1] = load_u32_unaligned(sp + 4);
                        smSFA[tid][2] = load_u32_unaligned(sp + 8);
                        smSFA[tid][3] = load_u32_unaligned(sp + 12);
                        smSFA[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                      | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
                    } else if (kc == 0) {
                        smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                        smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                        smSFA[tid][4] = 0x7F7F7F7Fu;
                    }
                }

                store_nl_chunk(wreg);
                __syncthreads();

                uint32_t sfa[M_SUB][5];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    if (ms < m_sub_act) {
                        const int r0 = ms * 16 + g;
                        const int sr = half_m ? g : ((t & 1) ? (r0 + 8) : r0);
                        sfa[ms][0] = smSFA[sr][0]; sfa[ms][1] = smSFA[sr][1];
                        sfa[ms][2] = smSFA[sr][2]; sfa[ms][3] = smSFA[sr][3];
                        sfa[ms][4] = smSFA[sr][4];
                    }
                }

                #pragma unroll 1
                for (int nl = 0; nl < num_nl; ++nl) {
                    if (nl + 1 < num_nl)          issue_nl_chunk(nl + 1, kc, wreg);
                    else if (kc + 1 < NUM_CHUNKS) issue_nl_chunk(0, kc + 1, wreg);

                    const int sf_row = nl * 32 + col_w;
                    const uint32_t sf0 = smSFB[sf_row][0], sf1 = smSFB[sf_row][1],
                                   sf2 = smSFB[sf_row][2], sf3 = smSFB[sf_row][3], sf4 = smSFB[sf_row][4];

                    auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smb.smB[col_w][kb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        #pragma unroll
                        for (int ms = 0; ms < M_SUB; ++ms) {
                            if (ms < m_sub_act) {
                                const int ar = half_m ? (a_lane_r & 7) : (ms * 16 + a_lane_r);
                                const int ac = kb * 2 + a_lane_c;
                                uint32_t a0, a1, a2, a3;
                                ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                                mma_m16n8k32_e4m3_e2m1_bid<bid>(
                                    dc0[nl][ms], dc1[nl][ms], dc2[nl][ms], dc3[nl][ms],
                                    a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                            }
                        }
                    };

                    step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
                    step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
                    step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
                    step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
                    step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
                    step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
                    step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
                    step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
                    step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
                    step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
                    step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
                    step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
                    step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
                    step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
                    step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
                    step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);

                    if (nl + 1 < num_nl) {
                        __syncthreads();
                        store_nl_chunk(wreg);
                        __syncthreads();
                    }
                }
            }

            // Epilogue: store ONLY into disjoint `d_partials[(tok * 6 + slot) * N + col]`.
            #pragma unroll 1
            for (int nl = 0; nl < num_nl; ++nl) {
                const int n_tile = n_cta_base + nl * 32;
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    __syncthreads();
                    smb.smOut[g][local_c0 + 0] = dc0[nl][ms];
                    smb.smOut[g][local_c0 + 1] = dc1[nl][ms];
                    if (!half_m) {
                        smb.smOut[g + 8][local_c0 + 0] = dc2[nl][ms];
                        smb.smOut[g + 8][local_c0 + 1] = dc3[nl][ms];
                    }
                    __syncthreads();

                    if (ep_r < r_cnt && (n_tile + ep_sub * 4 + 3) < N) {
                        const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                        const int mr   = ms * 16 + ep_r;
                        const int tok  = sm_tok[mr];
                        const int slot = static_cast<int>(sm_slot[mr]);
                        float4* dst = reinterpret_cast<float4*>(
                            d_partials + (static_cast<size_t>(tok) * kTp2TopK + slot) * N + n_tile + ep_sub * 4);
                        st_f4_cg_pol(dst, ov, el);
                    }
                }
            }

            if (m_off + M_TILE < m_cnt) __syncthreads();
        }
        __syncthreads();
    }
}

} // namespace detail

// Preserves TP=2 (`K_DIM = 1152`) kernel template signature & SASS identically.
template <int M_SUB, bool INDIRECT_SLOTS, bool IS_COLD = true, bool DEV_PTR_TABLE = false>
__global__ __launch_bounds__(128, M_SUB == 1 ? 4 : 3)
void rt_tp2_split_w2_partials_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ ei_map,
    const int32_t* __restrict__ d_num_subset,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const uint8_t* const* __restrict__ cold_slot_ptrs,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    float* __restrict__ d_partials,
    int N,
    uint32_t* __restrict__ work_ctr,
    uint32_t* __restrict__ d_fault_out,
    int col0,
    int w2_col_base,
    size_t w2_slot_off,
    size_t s2_slot_off,
    int fixed_num_subset = 0
) {
    detail::tp2_split_w2_partials_impl<M_SUB, INDIRECT_SLOTS, IS_COLD, DEV_PTR_TABLE, kTp2InterRank>(
        act_fp8, act_scale, expert_offs, active_exp, ei_map, d_num_subset,
        w2_ptrs, s2_ptrs, s2_offs, cold_slot_ptrs, expert_rows, pair_slot,
        d_partials, N, work_ctr, d_fault_out, col0, w2_col_base,
        w2_slot_off, s2_slot_off, fixed_num_subset);
}

// Parameterized width variant (e.g. `K_DIM = 2304` for TP=1) sharing the identical device helper.
template <int M_SUB, bool INDIRECT_SLOTS, bool IS_COLD, bool DEV_PTR_TABLE, int K_DIM>
__global__ __launch_bounds__(128, M_SUB == 1 ? 4 : 3)
void rt_tp2_split_w2_partials_width_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_scale,
    const int32_t* __restrict__ expert_offs,
    const int32_t* __restrict__ active_exp,
    const int32_t* __restrict__ ei_map,
    const int32_t* __restrict__ d_num_subset,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const uint32_t* const* __restrict__ s2_offs,
    const uint8_t* const* __restrict__ cold_slot_ptrs,
    const int32_t* __restrict__ expert_rows,
    const uint8_t* __restrict__ pair_slot,
    float* __restrict__ d_partials,
    int N,
    uint32_t* __restrict__ work_ctr,
    uint32_t* __restrict__ d_fault_out,
    int col0,
    int w2_col_base,
    size_t w2_slot_off,
    size_t s2_slot_off,
    int fixed_num_subset = 0
) {
    detail::tp2_split_w2_partials_impl<M_SUB, INDIRECT_SLOTS, IS_COLD, DEV_PTR_TABLE, K_DIM>(
        act_fp8, act_scale, expert_offs, active_exp, ei_map, d_num_subset,
        w2_ptrs, s2_ptrs, s2_offs, cold_slot_ptrs, expert_rows, pair_slot,
        d_partials, N, work_ctr, d_fault_out, col0, w2_col_base,
        w2_slot_off, s2_slot_off, fixed_num_subset);
}

// ============================================================================
// 10b. Option B2: Zero-Partials Ascending-`eid` Wave-Accumulate W2 Kernel
//      - `N_CTA = 32` (`n_ntiles = 5120 / 32 = 160` column tiles; 144 CTAs/wave
//        at `M_SUB = 2`, 31.6 KiB SMEM, 3 CTAs/SM; 160 CTAs/wave at `M_SUB = 1`,
//        21.0 KiB SMEM, 4 CTAs/SM on GB10 48 SMs).
//      - Static column ownership (`nt = blockIdx.x; nt < n_ntiles; nt += gridDim.x`)
//        iterating `ei = 0 .. ei_count - 1` sequentially inside the SAME CTA:
//          * 0 B FP32 partials, 0 B ticket RAM, 0 atomics, 0 spin-wait!
//          * Mathematically deadlock-free!
//          * Exact 0-ULP bit-for-bit ascending-slot FP32 accumulation (`__fadd_rn`).
//          * `d_shared_out` MAY safely alias `d_moe_out`!
// ============================================================================
template <int M_SUB, bool IS_COLD, bool DEV_PTR_TABLE, int K_DIM>
__global__ __launch_bounds__(128, M_SUB == 1 ? 4 : 3)
void rt_tp2_split_w2_wave_accum_kernel(
    const uint8_t* __restrict__ act_fp8,             // [M*6, K_DIM]
    const uint8_t* __restrict__ act_scale,           // [M*6, K_DIM/32]
    const int32_t* __restrict__ expert_offs,         // [n_act + 1] (pass d_expert_offs_ + ei_begin)
    const int32_t* __restrict__ active_exp,          // [n_act]     (pass d_active_exp_ + ei_begin)
    int ei_count,                                    // wave CSR slice length
    const uint8_t* const* __restrict__ slot_ptrs,    // [384] unified eff slot_bases
    const int32_t* __restrict__ expert_rows,         // [M*6]
    const uint8_t* __restrict__ pair_slot,           // [M*6] in {0..5}
    const float* d_shared_out,                       // [M, H] (nullable; MAY alias d_moe_out!)
    float* d_moe_out,                                // [M, H] accumulated in-place across waves
    int H,                                           // 5120
    uint32_t* __restrict__ d_fault_out,
    OffloadBlobOffsets blob_offs
) {
    static_assert(M_SUB == 1 || M_SUB == 2);
    static_assert(K_DIM == kTp2InterRank || K_DIM == kTp1InterRank);
    if (ei_count <= 0) return;

    using namespace ds41::decode_moe_opt::detail;
    using W2Geom = ds41::moe_w2::Geom<K_DIM>;
    constexpr int K_BLKS       = W2Geom::kTotalBlks; // 36 or 72
    constexpr int CHUNK_DIM    = W2Geom::kChunkDim;  // 576
    constexpr int CHUNK_BLKS   = W2Geom::kBlks;      // 18
    constexpr int NUM_CHUNKS   = W2Geom::kNumChunks; // 2 or 4
    constexpr int CHUNK_U4     = 36;
    constexpr int M_TILE       = M_SUB * 16;
    constexpr int N_CTA        = 32;
    constexpr int W2_ROW_BYTES = K_DIM >> 1;         // 576 B or 1152 B

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int a_lane_r = lane & 15;
    const int a_lane_c = lane >> 4;
    const int ep_r     = tid >> 3;
    const int ep_sub   = tid & 7;
    const int col_w    = warp_id * 8 + g;
    const int local_c0 = warp_id * 8 + t * 2;
    const int n_ntiles = (H + N_CTA - 1) / N_CTA;

    const uint64_t el = evict_last_pol();
    const uint64_t ef = IS_COLD ? evict_first_pol() : el;

    __shared__ __align__(16) uint4    smA[M_TILE][40];
    __shared__ __align__(16) uint32_t smSFA[M_TILE][5];
    __shared__ __align__(16) union {
        uint4 smB[32][19];
        float smOut[16][36];
    } smb;
    __shared__ uint32_t smSFB[N_CTA][5];
    __shared__ int32_t  sm_tok[M_TILE];
    __shared__ uint8_t  sm_slot[M_TILE];

    for (int nt = static_cast<int>(blockIdx.x); nt < n_ntiles; nt += static_cast<int>(gridDim.x)) {
        const int n_cta_base = nt * N_CTA;
        if (n_cta_base >= H) continue;
        const bool full32 = (n_cta_base + 32 <= H);

        for (int ei = 0; ei < ei_count; ++ei) {
            const int p0    = expert_offs[ei];
            const int p1    = expert_offs[ei + 1];
            const int m_cnt = p1 - p0;
            if (m_cnt <= 0) continue;

            const int e = active_exp[ei];
            const uint8_t* slot_base = DEV_PTR_TABLE
                ? detail::ldg_dev_ptr(slot_ptrs + e)
                : detail::ld_acquire_sys_ptr(slot_ptrs + e);
            if (slot_base == nullptr) {
                if (tid == 0 && d_fault_out != nullptr) {
                    detail::atomic_or_sys_u32(d_fault_out, kTp2FaultIoError);
                    detail::fence_acq_rel_sys();
                }
                continue; // fail-closed guard
            }
            const ds41::tp2::Tp2SlotView slot_v = ds41::tp2::view_expert_slot(slot_base, blob_offs);

            for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
                const int m_valid   = min(M_TILE, m_cnt - m_off);
                const int m_sub_act = (m_valid + 15) >> 4;
                const bool half_m   = (m_valid <= 8);
                const uint64_t w_pol = IS_COLD ? ((m_off + M_TILE >= m_cnt) ? ef : el) : el;

                if (tid < m_valid) {
                    sm_tok[tid]  = __ldg(expert_rows + p0 + m_off + tid);
                    sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
                }

                auto issue_chunk = [&](int kc, uint4 wreg[5]) {
                    const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                        slot_v.w2 + static_cast<size_t>(n_cta_base) * W2_ROW_BYTES);
                    #pragma unroll
                    for (int it = 0; it < 5; ++it) {
                        const int u = it * 128 + tid;
                        if (it < 4 || u < 576) {
                            const int r  = (u * 3641) >> 16;
                            const int kb = u - r * CHUNK_BLKS;
                            wreg[it] = (full32 || (n_cta_base + r < H))
                                ? ld_u4_l1na_pol(w2_tile_u4 + r * K_BLKS + kc * CHUNK_BLKS + kb, w_pol)
                                : make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                };
                auto store_chunk = [&](const uint4 wreg[5]) {
                    #pragma unroll
                    for (int it = 0; it < 5; ++it) {
                        const int u = it * 128 + tid;
                        if (it < 4 || u < 576) {
                            const int r  = (u * 3641) >> 16;
                            const int kb = u - r * CHUNK_BLKS;
                            smb.smB[r][kb] = wreg[it];
                        }
                    }
                };

                float dc0[M_SUB], dc1[M_SUB], dc2[M_SUB], dc3[M_SUB];
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    dc0[ms] = dc1[ms] = dc2[ms] = dc3[ms] = 0.0f;
                }

                uint4 wreg[5];
                issue_chunk(0, wreg);

                const int r_end    = half_m ? 8 : (m_sub_act * 16);
                const int tot_a_u4 = m_valid * CHUNK_U4;

                #pragma unroll 1
                for (int kc = 0; kc < NUM_CHUNKS; ++kc) {
                    if (kc > 0) __syncthreads();

                    if (tid < N_CTA) {
                        uint32_t w0, w1, w2, w3, w4;
                        detail::read_w2_scale_chunk<K_BLKS>(slot_v.s2, nullptr, slot_v.compact, slot_v.wide, n_cta_base + tid, H, kc,
                                                    w0, w1, w2, w3, w4);
                        smSFB[tid][0] = w0; smSFB[tid][1] = w1; smSFB[tid][2] = w2;
                        smSFB[tid][3] = w3; smSFB[tid][4] = w4;
                    }

                    for (int u = tid; u < tot_a_u4; u += 128) {
                        const int mr  = u / CHUNK_U4;
                        const int c16 = u - mr * CHUNK_U4;
                        const uint4* src = reinterpret_cast<const uint4*>(
                            act_fp8 + static_cast<size_t>(p0 + m_off + mr) * K_DIM + kc * CHUNK_DIM);
                        smA[mr][c16 ^ (mr & 7)] = __ldg(src + c16);
                    }
                    if (kc == 0 && m_valid < r_end) {
                        const int pad_u4 = (r_end - m_valid) * 40;
                        for (int u = tid; u < pad_u4; u += 128) {
                            const int mr = m_valid + u / 40;
                            const int c  = u - (mr - m_valid) * 40;
                            smA[mr][c] = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                    if (tid < r_end) {
                        if (tid < m_valid) {
                            const uint8_t* sp = act_scale + static_cast<size_t>(p0 + m_off + tid) * K_BLKS + kc * CHUNK_BLKS;
                            smSFA[tid][0] = load_u32_unaligned(sp + 0);
                            smSFA[tid][1] = load_u32_unaligned(sp + 4);
                            smSFA[tid][2] = load_u32_unaligned(sp + 8);
                            smSFA[tid][3] = load_u32_unaligned(sp + 12);
                            smSFA[tid][4] = static_cast<uint32_t>(__ldg(sp + 16))
                                          | (static_cast<uint32_t>(__ldg(sp + 17)) << 8) | 0x7F7F0000u;
                        } else if (kc == 0) {
                            smSFA[tid][0] = 0x7F7F7F7Fu; smSFA[tid][1] = 0x7F7F7F7Fu;
                            smSFA[tid][2] = 0x7F7F7F7Fu; smSFA[tid][3] = 0x7F7F7F7Fu;
                            smSFA[tid][4] = 0x7F7F7F7Fu;
                        }
                    }

                    store_chunk(wreg);
                    __syncthreads();

                    if (kc + 1 < NUM_CHUNKS) issue_chunk(kc + 1, wreg);

                    uint32_t sfa[M_SUB][5];
                    #pragma unroll
                    for (int ms = 0; ms < M_SUB; ++ms) {
                        if (ms < m_sub_act) {
                            const int r0 = ms * 16 + g;
                            const int sr = half_m ? g : ((t & 1) ? (r0 + 8) : r0);
                            sfa[ms][0] = smSFA[sr][0]; sfa[ms][1] = smSFA[sr][1];
                            sfa[ms][2] = smSFA[sr][2]; sfa[ms][3] = smSFA[sr][3];
                            sfa[ms][4] = smSFA[sr][4];
                        }
                    }

                    const uint32_t sf0 = smSFB[col_w][0], sf1 = smSFB[col_w][1],
                                   sf2 = smSFB[col_w][2], sf3 = smSFB[col_w][3], sf4 = smSFB[col_w][4];

                    auto step_kb = [&](auto bid_tag, int kb, uint32_t sfb_pk, int q_idx) {
                        constexpr int bid = decltype(bid_tag)::value;
                        const uint8_t* pb = reinterpret_cast<const uint8_t*>(&smb.smB[col_w][kb]);
                        const uint32_t pk = __byte_perm(
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + t * 2)),
                            static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pb + 8 + t * 2)), 0x5410u);
                        uint32_t b0, b1;
                        expand_8fp4_to_mxf8f6f4_b(pk, b0, b1);
                        #pragma unroll
                        for (int ms = 0; ms < M_SUB; ++ms) {
                            if (ms < m_sub_act) {
                                const int ar = half_m ? (a_lane_r & 7) : (ms * 16 + a_lane_r);
                                const int ac = kb * 2 + a_lane_c;
                                uint32_t a0, a1, a2, a3;
                                ldmatrix_x4(a0, a1, a2, a3, &smA[ar][ac ^ (ar & 7)]);
                                mma_m16n8k32_e4m3_e2m1_bid<bid>(
                                    dc0[ms], dc1[ms], dc2[ms], dc3[ms],
                                    a0, a1, a2, a3, b0, b1, sfa[ms][q_idx], sfb_pk);
                            }
                        }
                    };

                    step_kb(std::integral_constant<int, 0>{},  0, sf0, 0);
                    step_kb(std::integral_constant<int, 1>{},  1, sf0, 0);
                    step_kb(std::integral_constant<int, 2>{},  2, sf0, 0);
                    step_kb(std::integral_constant<int, 3>{},  3, sf0, 0);
                    step_kb(std::integral_constant<int, 0>{},  4, sf1, 1);
                    step_kb(std::integral_constant<int, 1>{},  5, sf1, 1);
                    step_kb(std::integral_constant<int, 2>{},  6, sf1, 1);
                    step_kb(std::integral_constant<int, 3>{},  7, sf1, 1);
                    step_kb(std::integral_constant<int, 0>{},  8, sf2, 2);
                    step_kb(std::integral_constant<int, 1>{},  9, sf2, 2);
                    step_kb(std::integral_constant<int, 2>{}, 10, sf2, 2);
                    step_kb(std::integral_constant<int, 3>{}, 11, sf2, 2);
                    step_kb(std::integral_constant<int, 0>{}, 12, sf3, 3);
                    step_kb(std::integral_constant<int, 1>{}, 13, sf3, 3);
                    step_kb(std::integral_constant<int, 2>{}, 14, sf3, 3);
                    step_kb(std::integral_constant<int, 3>{}, 15, sf3, 3);
                    step_kb(std::integral_constant<int, 0>{}, 16, sf4, 4);
                    step_kb(std::integral_constant<int, 1>{}, 17, sf4, 4);
                }

                // Exact 0-ULP ascending-slot in-place FP32 accumulation (d_shared_out may alias d_moe_out!).
                #pragma unroll
                for (int ms = 0; ms < M_SUB; ++ms) {
                    const int r_cnt = min(16, max(0, m_valid - ms * 16));
                    if (r_cnt <= 0) break;
                    __syncthreads();
                    smb.smOut[g][local_c0 + 0] = dc0[ms];
                    smb.smOut[g][local_c0 + 1] = dc1[ms];
                    if (!half_m) {
                        smb.smOut[g + 8][local_c0 + 0] = dc2[ms];
                        smb.smOut[g + 8][local_c0 + 1] = dc3[ms];
                    }
                    __syncthreads();

                    if (ep_r < r_cnt && (n_cta_base + ep_sub * 4 + 3) < H) {
                        const float4 ov = *reinterpret_cast<const float4*>(&smb.smOut[ep_r][ep_sub * 4]);
                        const int mr    = ms * 16 + ep_r;
                        const int tok   = sm_tok[mr];
                        const int slot  = static_cast<int>(sm_slot[mr]);
                        const size_t off = static_cast<size_t>(tok) * static_cast<size_t>(H) +
                                           static_cast<size_t>(n_cta_base + ep_sub * 4);
                        float4* dst = reinterpret_cast<float4*>(d_moe_out + off);
                        float4 base_v;
                        if (slot == 0) {
                            base_v = (d_shared_out != nullptr)
                                ? *reinterpret_cast<const float4*>(d_shared_out + off)
                                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        } else {
                            base_v = *dst;
                        }
                        float4 acc;
                        acc.x = __fadd_rn(base_v.x, ov.x);
                        acc.y = __fadd_rn(base_v.y, ov.y);
                        acc.z = __fadd_rn(base_v.z, ov.z);
                        acc.w = __fadd_rn(base_v.w, ov.w);
                        *dst = acc;
                    }
                }
                __syncthreads();
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// 11. Phase C: ONE Canonical Ascending-Slot FP32 Combine (`0-ULP` Guaranteed!)
//     Folds `d_shared_out` + `d_partials[(tok*6 + 0..5)]` in strict ascending
//     order via `__fadd_rn` into `d_moe_out`, optionally discarding dead L2
//     lines of `d_partials` to avoid DRAM writeback.
//     Fail-closed: when `d_fault_out != nullptr && *d_fault_out != 0`, zeros
//     `d_moe_out` instead of summing stale cross-request cold partials!
//     Rows that `cold_shield` has cut take the shared expert only: no kernel has
//     written all of their partials, and finite states keep the numeric checks quiet.
// ============================================================================
// Copies the fault word for the combine that follows on the stream: this is the point up to which a layer takes note of
// faults. All kernels of the layer have run, and the acquire sees every fault that the host has latched so far. A later
// one belongs to reads for later layers, and the host refuses the results of the pass anyway.
static __global__ void rt_tp2_fault_snapshot_kernel(const uint32_t* d_fault_out, Tp2CombineState* state) {
    state->fault = detail::ld_acquire_sys_u32(d_fault_out);
}

// The all-reduce that takes its send data from the combine. `op` and `flags` are those of the staged one.
struct Tp2CombineTx {
    ds41::comm::GpuDirectRingControl* ctrl  = nullptr;
    ds41::comm::GpuRingDevState*      ds    = nullptr;
    ds41::comm::GpuDirectRingOp       op    = ds41::comm::GpuDirectRingOp::ALLREDUCE_F32_1HOP;
    uint32_t                          flags = 0u;
    bool on() const noexcept { return ctrl != nullptr && ds != nullptr; }
};

// The snapshot for a combine that writes the send buffer: it also waits until the ring may overwrite that buffer.
static __global__ void rt_tp2_combine_tx_begin_kernel(const uint32_t* d_fault_out, Tp2CombineState* state, Tp2CombineTx tx) {
    bool ok = tx.ds->fault_cached == 0u;
    uint32_t slot = 0u;
    if (ok) {
        const uint64_t seq = tx.ds->gpu_seq_counter + 1ull;
        slot = ds41::comm::ring_slot_index(seq, tx.ds->initial_seq);
        ok = ds41::comm::ds41_ring_wait_send_credit_warp_device(tx.ctrl, &tx.ctrl->slots[slot], tx.ds, seq);
    }
    if (threadIdx.x != 0) return;
    if (!ok) tx.ds->fault_cached = 1u;
    state->fault   = detail::ld_acquire_sys_u32(d_fault_out);
    state->arrived = 0u;
    state->tx      = ok ? reinterpret_cast<float*>(tx.ds->tx_buf[slot]) : nullptr;
}

// Every block (one warp) calls this behind its stores. The last one hands the buffer to the ring, whose fence in front of
// the doorbell pairs with the fences here.
__device__ __forceinline__ void tp2_combine_tx_arrive(Tp2CombineState* state, const Tp2CombineTx& tx, uint64_t elems) {
    __threadfence();
    __syncwarp(0xFFFFFFFFu);
    if (threadIdx.x != 0 || atomicAdd(&state->arrived, 1u) + 1u != gridDim.x * gridDim.y) return;
    (void)ds41::comm::ds41_ring_signal_ready_device(
        tx.ctrl, tx.op, elems, static_cast<uint32_t>(sizeof(float)), tx.flags, tx.ds, /*skip_ctrl_fault_check=*/true);
}

// TX: the target is `tx_state->tx` instead of `d_moe_out`, and `tx` sends it.
template <bool TX = false>
__global__ void rt_tp2_canonical_combine_f32_kernel(
    const float* d_shared_out,              // [M, eff_out_stride] (nullable; may safely alias d_moe_out!)
    float* __restrict__ d_partials,         // [M * 6, H] (tile stride == H)
    float* d_moe_out,                       // [M, eff_out_stride]
    int M,
    int H,                                  // Tile width (5120 for T=1, 2560 for T=2, ...)
    bool discard_partials_l2,
    const uint32_t* __restrict__ d_fault_out = nullptr,
    int out_stride = 0,                     // Full output row stride (0 -> H)
    int col0 = 0,                           // Global column offset in d_shared_out / d_moe_out
    const ds41::cold_shield::Rows* __restrict__ cold_shield = nullptr, // [1] (nullable)
    bool fault_is_snapshot = false,         // d_fault_out is the copy of rt_tp2_fault_snapshot_kernel
    Tp2CombineState* tx_state = nullptr,
    Tp2CombineTx tx = {}
) {
    using namespace ds41::decode_moe_opt::detail;
    if constexpr (TX) {
        d_moe_out = tx_state->tx;
        if (d_moe_out == nullptr) return; // the ring has failed, the wait for the peer reports it
    }
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (tok >= M) return;

    const int eff_out_stride = (out_stride > 0) ? out_stride : H;
    const bool aligned_out_f4 = (((col0 | eff_out_stride) & 3) == 0);

    // Warp-uniform fault check (1 C2C load per warp instead of 32, keeps all 32 lanes converged!)
    int faulted = 0;
    if (lane == 0 && d_fault_out != nullptr) {
        // A sys-scoped load goes to the host once per block, one block after the other: 0.27 us each, 1.3 ms for the
        // 40 layers of a decode step of three rows. The snapshot costs one such load per layer.
        faulted = ((fault_is_snapshot ? *d_fault_out : detail::ld_acquire_sys_u32(d_fault_out)) != kTp2FaultNone) ? 1 : 0;
    }
    faulted = __shfl_sync(0xFFFFFFFFu, faulted, 0);
    if (faulted != 0) {
        if (col + 3 < H && aligned_out_f4) {
            const size_t row_off = static_cast<size_t>(tok) * static_cast<size_t>(eff_out_stride) +
                                   static_cast<size_t>(col0 + col);
            *reinterpret_cast<float4*>(d_moe_out + row_off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else if (col < H) {
            for (int c = col; c < H && c < col + 4; ++c) {
                d_moe_out[static_cast<size_t>(tok) * static_cast<size_t>(eff_out_stride) +
                          static_cast<size_t>(col0 + c)] = 0.0f;
            }
        }
        if constexpr (TX) tp2_combine_tx_arrive(tx_state, tx, static_cast<uint64_t>(M) * H);
        return;
    }

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();
    const size_t pbase = static_cast<size_t>(tok) * static_cast<size_t>(kTp2TopK);
    const bool cut = cold_shield != nullptr && ds41::cold_shield::is_cut(tok, cold_shield->rows, cold_shield->live);

    if (col + 3 < H && aligned_out_f4) {
        const size_t row_off = static_cast<size_t>(tok) * static_cast<size_t>(eff_out_stride) +
                               static_cast<size_t>(col0 + col);
        float4 acc = (d_shared_out != nullptr)
            ? *reinterpret_cast<const float4*>(d_shared_out + row_off)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!cut) {
            #pragma unroll
            for (int s = 0; s < kTp2TopK; ++s) {
                const float4 pv = ld_f4_cg_pol(
                    reinterpret_cast<const float4*>(d_partials + (pbase + static_cast<size_t>(s)) * H + col), ef);
                acc.x = __fadd_rn(acc.x, pv.x);
                acc.y = __fadd_rn(acc.y, pv.y);
                acc.z = __fadd_rn(acc.z, pv.z);
                acc.w = __fadd_rn(acc.w, pv.w);
            }
        }
        st_f4_pol(reinterpret_cast<float4*>(d_moe_out + row_off), acc, el);
    } else if (col < H) {
        for (int c = col; c < H && c < col + 4; ++c) {
            const size_t off = static_cast<size_t>(tok) * static_cast<size_t>(eff_out_stride) +
                               static_cast<size_t>(col0 + c);
            float acc = (d_shared_out != nullptr) ? d_shared_out[off] : 0.0f;
            #pragma unroll
            for (int s = 0; s < kTp2TopK; ++s) {
                if (!cut) acc = __fadd_rn(acc, d_partials[(pbase + static_cast<size_t>(s)) * H + c]);
            }
            d_moe_out[off] = acc;
        }
    }
    if constexpr (TX) tp2_combine_tx_arrive(tx_state, tx, static_cast<uint64_t>(M) * H);

    // Converge ALL 32 lanes BEFORE any lane issues `discard.global.L2` on a shared 128B line
    // (each 8 consecutive lanes = 32 floats = 128 B).
    if (discard_partials_l2) {
        __syncwarp(0xFFFFFFFFu);
        if ((lane & 7) == 0 && (col + 31) < H) {
            #pragma unroll
            for (int s = 0; s < kTp2TopK; ++s) {
                detail::discard_l2_128b(d_partials + (pbase + static_cast<size_t>(s)) * H + col);
            }
        }
    }
}

// ============================================================================
// 11A. Zero-Extra-RAM 1-Sweep Cold W2-Tail + S2 GPU D2D Gather-Stash Kernel
//      Copies `[stash_src_off .. stash_src_off + stash_copy_bytes)` for all
//      `n_sub` active cold experts in the current bank into the arena stash
//      BEFORE `tp2_pf_bank_ev_[cur_bank]` is recorded, recording each stashed
//      base pointer in `d_stash_ptrs[e]` and `ei` in `d_all_cold_ei_map`!
// ============================================================================
static __global__ void rt_tp2_stash_cold_w2_tail_kernel(
    const int32_t* __restrict__ active_exp,            // [n_act]
    const int32_t* __restrict__ bank_ei_map,           // [n_sub]
    int n_sub,
    const uint8_t* const* __restrict__ bank_slot_ptrs, // [384] device ptr table for cur_bank
    uint8_t* __restrict__ stash_base,                  // arena stash start
    int stash_slot_begin,                              // first stash slot index for this bank
    int max_stash_slots,                               // fail-closed upper bound
    size_t stash_src_off,                              // off_w2 + N_tile * inter_rank/2
    size_t stash_copy_bytes,                           // (H - N_tile) * 576 + H * 36
    size_t stash_slot_stride,                          // 256B-aligned stride per stashed expert
    const uint8_t** __restrict__ d_stash_ptrs,         // [384] output stash pointer table
    int32_t* __restrict__ d_all_cold_ei_map,           // [384] output concatenated cold ei_map
    uint32_t* __restrict__ d_fault_out = nullptr       // [1] fail-closed fault latch
) {
    if (n_sub <= 0 || stash_copy_bytes == 0u) return;
    if (stash_slot_begin < 0 || stash_slot_begin + n_sub > max_stash_slots || stash_base == nullptr) {
        if (blockIdx.x == 0u && threadIdx.x == 0u && d_fault_out != nullptr) {
            detail::atomic_or_sys_u32(d_fault_out, kTp2FaultIoError);
            detail::fence_acq_rel_sys();
        }
        return;
    }

    if (blockIdx.x == 0u) {
        for (int i = static_cast<int>(threadIdx.x); i < n_sub; i += static_cast<int>(blockDim.x)) {
            const int ei = bank_ei_map[i];
            const int e  = active_exp[ei];
            const uint8_t* src_slot = (e >= 0 && e < kTp2NumExperts)
                ? detail::ldg_dev_ptr(bank_slot_ptrs + e)
                : nullptr;
            const int slot_idx = stash_slot_begin + i;
            if (src_slot == nullptr) {
                d_all_cold_ei_map[slot_idx] = -1;
                if (d_fault_out != nullptr) {
                    detail::atomic_or_sys_u32(d_fault_out, kTp2FaultIoError);
                    detail::fence_acq_rel_sys();
                }
            } else {
                uint8_t* dst = stash_base + static_cast<size_t>(slot_idx) * stash_slot_stride;
                d_stash_ptrs[e] = dst;
                d_all_cold_ei_map[slot_idx] = ei;
            }
        }
    }

    const size_t global_tid    = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                                 static_cast<size_t>(threadIdx.x);
    const size_t global_stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    const size_t n_u4          = stash_copy_bytes >> 4;
    const size_t tail_off      = n_u4 << 4;

    for (int i = 0; i < n_sub; ++i) {
        const int ei = bank_ei_map[i];
        const int e  = active_exp[ei];
        if (e < 0 || e >= kTp2NumExperts) continue;
        const uint8_t* src_slot = detail::ldg_dev_ptr(bank_slot_ptrs + e);
        if (src_slot == nullptr) continue;
        const uint8_t* src = src_slot + stash_src_off;
        uint8_t*       dst = stash_base + static_cast<size_t>(stash_slot_begin + i) * stash_slot_stride;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u;
        if (aligned16) {
            const uint4* src4 = reinterpret_cast<const uint4*>(src);
            uint4*       dst4 = reinterpret_cast<uint4*>(dst);
            for (size_t u = global_tid; u < n_u4; u += global_stride) {
                dst4[u] = src4[u];
            }
            for (size_t b = tail_off + global_tid; b < stash_copy_bytes; b += global_stride) {
                dst[b] = src[b];
            }
        } else {
            for (size_t b = global_tid; b < stash_copy_bytes; b += global_stride) {
                dst[b] = src[b];
            }
        }
    }
}

// ============================================================================
// 11B. Mode A In-Graph GPU D2D Promotion, Fused Dead-Scratch L2 Discard &
//      Transient Staging-Slot Release
//      - Copies `doorbell->out_promotions[0..out_num_promotions-1]` from
//        `HOST_NUMA` staging (using `L2::evict_first` on cold staging reads!)
//        into `cudaMalloc` resident victim slots via vectorized `uint4` GPU D2D
//        transfers (NEVER CPU `memcpy` on device mem!).
//      - Discards dead intermediate MoE SwiGLU FP8/scale scratch from GB10 L2
//        (`sm_120+` guarded, interior 128B aligned lines ONLY), eliminating 2
//        separate `launch_discard_dead_scratch_l2` launches/layer (80/step!):
//          * On hot-hit layers (`*d_wait_required == 0`): discards dead scratch
//            and returns immediately with ZERO C2C traffic and ZERO barrier ops!
//          * On cold-miss layers (`*d_wait_required != 0`): runs AFTER Mode A
//            promotion copy completes and BEFORE grid barrier + `promo_done_seq`
//            release (works cleanly for both `grid_ctas == 1` and `grid_ctas == 16`).
//      - Final arriving CTA (self-resetting `d_barrier_ctr` for CUDA Graphs):
//          1. Publishes `hot_slot_ids[e]` + `hot_slot_ptrs[e] = dst_resident_ptr` (`st.release.sys`).
//             A compact destination (`ds41_tp2_compact_slot.hpp`) gets its scales packed during the copy.
//          2. Clears transient `cold_staging_ptrs` (`st.release.sys`, sparse fast path).
//          3. Executes `fence.acq_rel.sys` + publishes `doorbell->promo_done_seq = target`
//             so the CPU proxy never wraps staging slots over live GPU reads!
// ============================================================================
static __global__ void rt_tp2_promote_staging_to_resident_kernel(
    Tp2DoorbellAbi* __restrict__ doorbell,
    const uint64_t* __restrict__ d_req_seq_state,
    const uint32_t* __restrict__ d_wait_required,
    const uint32_t* __restrict__ d_fault_out,
    const uint8_t** __restrict__ hot_slot_ptrs,       // [384] for `layer` (non-null in Mode A, nullable in Mode B)
    const uint8_t** __restrict__ cold_staging_ptrs,   // [384] for `layer` (nullable)
    uint32_t* __restrict__ d_barrier_ctr,             // [kTp2PromoCtrWords] zero-init once, self-resetting (nullable -> 1 CTA)
    uint32_t layer,
    size_t copy_bytes,                                // slot stride of the expert file (9 MiB or 18 MiB)
    int32_t* __restrict__ hot_slot_ids = nullptr,     // [384] optional diagnostic mirror
    int32_t* __restrict__ cold_staging_slots = nullptr, // [384] optional diagnostic mirror
    const int32_t* __restrict__ d_cold_eids = nullptr,  // [384] sparse active cold eids (avoids 384-elem C2C scan!)
    const int32_t* __restrict__ d_num_cold = nullptr,   // [1]
    uintptr_t discard_act_beg = 0u,                   // interior 128B-aligned dead act_fp8 base (0 = skip)
    size_t    discard_act_lines = 0u,                 // number of interior 128B lines in act_fp8
    uintptr_t discard_sc_beg = 0u,                    // interior 128B-aligned dead act_sc base (0 = skip)
    size_t    discard_sc_lines = 0u,                  // number of interior 128B lines in act_sc
    bool      early_w13 = false,                      // rt_tp2_promote_w13_early_kernel ran for this layer
    const PromoOrders* __restrict__ d_orders = nullptr // written by rt_tp2_wait_cold_kernel for this request
) {
    const size_t global_tid    = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                                 static_cast<size_t>(threadIdx.x);
    const size_t global_stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);

    auto discard_dead_scratch = [&]() {
        if (discard_act_lines > 0u) {
            for (size_t i = global_tid; i < discard_act_lines; i += global_stride) {
                ds41::ptx_l2::discard_global_l2_128b(
                    reinterpret_cast<void*>(discard_act_beg + i * ds41::ptx_l2::kL2CacheLineBytes));
            }
        }
        if (discard_sc_lines > 0u) {
            for (size_t i = global_tid; i < discard_sc_lines; i += global_stride) {
                ds41::ptx_l2::discard_global_l2_128b(
                    reinterpret_cast<void*>(discard_sc_beg + i * ds41::ptx_l2::kL2CacheLineBytes));
            }
        }
    };

    // Hot-hit fast path (`*d_wait_required == 0`): discard dead intermediate SwiGLU scratch and
    // return immediately with ZERO C2C doorbell loads and ZERO barrier atomics (CUDA-Graph safe!).
    if (doorbell == nullptr || (d_wait_required != nullptr && *d_wait_required == 0u)) {
        discard_dead_scratch();
        return;
    }

    // `rt_tp2_wait_cold_kernel` has read the words of the proxy for all blocks, see `PromoOrders`.
    const uint64_t target   = *d_req_seq_state;
    const bool     faulted  = !detail::promo_orders_current(doorbell, d_req_seq_state, d_orders) || d_orders->faulted;
    const uint32_t n_promos = faulted ? 0u : d_orders->n;
    const auto     part     = early_w13 && d_orders->w13_written ? ds41::tp2::SlotPart::kW2 : ds41::tp2::SlotPart::kAll;

    const bool scales_fit = detail::write_promotions_strided(
        d_orders->records, n_promos, layer, copy_bytes, d_barrier_ctr != nullptr ? d_barrier_ctr + 1u : nullptr,
        global_tid, global_stride, part);
    if (!scales_fit) {
        // Boot checked every expert of the file, so these bytes are not what the file held then.
        detail::atomic_or_sys_u32(&doorbell->fault, kTp2FaultInvalid);
    }

    // Discard dead intermediate SwiGLU FP8/scale scratch AFTER promotion copy completes and BEFORE
    // grid barrier + `promo_done_seq` release (100% race-free for any grid).
    discard_dead_scratch();

    __syncthreads();
    __shared__ uint32_t sm_is_last;
    if (threadIdx.x == 0u) {
        detail::fence_acq_rel_sys();
        if (gridDim.x <= 1u || d_barrier_ctr == nullptr) {
            sm_is_last = (blockIdx.x == 0u) ? 1u : 0u;
        } else {
            const uint32_t arrived = atomicAdd(d_barrier_ctr, 1u) + 1u;
            if (arrived == gridDim.x) {
                detail::fence_acq_rel_sys();
                *d_barrier_ctr = 0u; // Self-reset for CUDA Graph replay
                sm_is_last = 1u;
            } else {
                sm_is_last = 0u;
            }
        }
    }
    __syncthreads();
    if (sm_is_last == 0u) return;

    // Self-reset of the wide-row pool counters. All of them: a CTA that saw a fault earlier may have used fewer.
    if (d_barrier_ctr != nullptr) {
        for (uint32_t i = 1u + threadIdx.x; i < kTp2PromoCtrWords; i += blockDim.x) d_barrier_ctr[i] = 0u;
    }

    // A CTA that could not pack a scale row latched the fault before it arrived at the barrier, and a fault may have come
    // since the wait kernel looked. Both words are sticky, so the last CTA sees all of that here.
    __shared__ bool sm_publish;
    if (threadIdx.x == 0u) {
        sm_publish = !faulted && detail::ld_acquire_sys_u32(&doorbell->fault) == kTp2FaultNone &&
            (d_fault_out == nullptr || detail::ld_acquire_sys_u32(d_fault_out) == kTp2FaultNone);
    }
    __syncthreads();
    const bool publish = sm_publish;

    // Publish promoted resident pointers (`hot_slot_ptrs`) ONLY when fault-free.
    if (publish && hot_slot_ptrs != nullptr) {
        for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < n_promos; i += static_cast<uint32_t>(blockDim.x)) {
            const Tp2PromotionRecord& pr = d_orders->records[i];
            if (pr.layer == layer && pr.expert_id < kTp2NumExperts && pr.dst_resident_ptr != nullptr) {
                if (hot_slot_ids != nullptr) hot_slot_ids[pr.expert_id] = pr.resident_slot_id;
                detail::st_release_sys_ptr(hot_slot_ptrs + pr.expert_id, pr.dst_resident_ptr);
            }
        }
    }

    // Clear transient `cold_staging_ptrs` for this layer so recycled staging slots
    // can never appear as cached hits on a subsequent step.
    // Fast path: clear ONLY `d_cold_eids[0..n_cold-1]` (typically 0-2 experts instead of 384 C2C reads!).
    if (cold_staging_ptrs != nullptr) {
        if (!faulted && d_cold_eids != nullptr && d_num_cold != nullptr) {
            const int raw_nc = *d_num_cold;
            const int nc = (raw_nc < 0) ? 0 : (raw_nc > kTp2NumExperts ? kTp2NumExperts : raw_nc);
            for (int i = static_cast<int>(threadIdx.x); i < nc; i += static_cast<int>(blockDim.x)) {
                const int e = d_cold_eids[i];
                if (e >= 0 && e < kTp2NumExperts) {
                    if (cold_staging_slots != nullptr) cold_staging_slots[e] = -1;
                    detail::st_release_sys_ptr(cold_staging_ptrs + e, nullptr);
                }
            }
        } else {
            for (int e = static_cast<int>(threadIdx.x); e < kTp2NumExperts; e += static_cast<int>(blockDim.x)) {
                if (detail::ld_acquire_sys_ptr(cold_staging_ptrs + e) != nullptr) {
                    if (cold_staging_slots != nullptr) cold_staging_slots[e] = -1;
                    detail::st_release_sys_ptr(cold_staging_ptrs + e, nullptr);
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0u) {
        detail::fence_acq_rel_sys();
        if (publish && target > detail::ld_acquire_sys_u64(&doorbell->promo_done_seq)) {
            detail::st_release_sys_u64(&doorbell->promo_done_seq, target);
        }
    }
}

// ============================================================================
// 11B'. Early half of the promotion (DS41_TP2_EARLY_PROMOTE)
//      The drive delivers W13 of all cold experts of a layer before their W2, so the GPU waits for W2 with nothing to
//      do and an idle memory bus. This kernel runs in that gap, behind the cold W13 compute: it writes the W13 half of
//      every promotion, two thirds of the bytes. It publishes nothing. The victims have been out of `hot_slot_ptrs`
//      since before the read began, and no expert of this step is a victim, so nobody reads the slots it writes.
//      `rt_tp2_promote_staging_to_resident_kernel` writes the rest, publishes and releases.
// ============================================================================
static __global__ void rt_tp2_promote_w13_early_kernel(
    Tp2DoorbellAbi* __restrict__ doorbell,
    const uint64_t* __restrict__ d_req_seq_state,
    const uint32_t* __restrict__ d_wait_required,
    const PromoOrders* __restrict__ d_orders, // written by rt_tp2_wait_cold_w13_kernel for this request
    uint32_t* __restrict__ d_barrier_ctr, // [kTp2PromoCtrWords], the promotion kernel resets the pool counters
    uint32_t layer,
    size_t copy_bytes
) {
    if (*d_wait_required == 0u || !detail::promo_orders_current(doorbell, d_req_seq_state, d_orders)) return;
    if (!detail::write_promotions_strided(
            d_orders->records, d_orders->n, layer, copy_bytes, d_barrier_ctr + 1u,
            static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x, static_cast<size_t>(gridDim.x) * blockDim.x,
            ds41::tp2::SlotPart::kW13)) {
        detail::atomic_or_sys_u32(&doorbell->fault, kTp2FaultInvalid);
    }
}

// ============================================================================
// 11C. Prefill residency seed (DS41_TP2_PREFILL_SEED): one expert of a prefill bank -> a resident slot, in the
//      layout of the promotion above. Later work on the stream reads the new expert. The host has published it already.
// ============================================================================
static __global__ void rt_tp2_fill_resident_slot_kernel(
    uint8_t* dst_ref, const uint8_t* src, size_t blob_bytes, uint32_t* d_pool_used, uint32_t* d_fault_out
) {
    const size_t global_tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t global_stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    if (!detail::write_resident_slot_strided(dst_ref, src, blob_bytes, d_pool_used, global_tid, global_stride)) {
        detail::atomic_or_sys_u32(d_fault_out, kTp2FaultInvalid);
    }
}

// ============================================================================
// 12. Method 2 Prefill Table Patcher (ZERO Weight Copy, ZERO Runtime TMA Encode!)
//     Builds layer-local effective pointer & `CUtensorMap` tables combining hot
//     `cudaMalloc` experts + cold `HOST_NUMA` VMM bank slots (via `ld.acquire.sys`
//     on `cold_slot_ptrs[e]` & `cold_slot_idx[e]`), ready for unmodified
//     `P43A<1152>` / `W1W3_PIPE<1152>` and ticket-ordered `P24A<1152>`!
// ============================================================================
static __global__ void rt_tp2_prefill_patch_expert_tables_kernel(
    // Hot (`cudaMalloc`) per-layer tables [384]:
    const uint8_t* const* __restrict__ hot_w1_ptrs,
    const uint8_t* const* __restrict__ hot_s1_ptrs,
    const uint32_t* const* __restrict__ hot_s1_offs,
    const uint8_t* const* __restrict__ hot_w3_ptrs,
    const uint8_t* const* __restrict__ hot_s3_ptrs,
    const uint32_t* const* __restrict__ hot_s3_offs,
    const uint8_t* const* __restrict__ hot_w2_ptrs,
    const uint8_t* const* __restrict__ hot_s2_ptrs,
    const uint32_t* const* __restrict__ hot_s2_offs,
    const CUtensorMap* __restrict__ hot_w1_p24d_tmaps, // [384] (nullable)
    const CUtensorMap* __restrict__ hot_w3_p24d_tmaps, // [384] (nullable)
    const CUtensorMap* __restrict__ hot_w1_pipe_tmaps, // [384] (nullable)
    const CUtensorMap* __restrict__ hot_w3_pipe_tmaps, // [384] (nullable)
    // Cold (`HOST_NUMA` VMM bank) indirect state [384] + pre-encoded bank maps:
    const uint8_t* const* __restrict__ cold_slot_ptrs, // [384] (ld.acquire.sys)
    const int32_t* __restrict__ cold_slot_idx,         // [384] (ld.acquire.sys), <0 if unmapped
    const CUtensorMap* __restrict__ bank_w1_p24d_tmaps, // [num_bank_slots] (nullable)
    const CUtensorMap* __restrict__ bank_w3_p24d_tmaps, // [num_bank_slots] (nullable)
    const CUtensorMap* __restrict__ bank_w1_pipe_tmaps, // [num_bank_slots] (nullable)
    const CUtensorMap* __restrict__ bank_w3_pipe_tmaps, // [num_bank_slots] (nullable)
    int num_bank_slots,
    // Output layer-local effective tables [384] (nullable fields skipped):
    const uint8_t** __restrict__ eff_w1_ptrs,
    const uint8_t** __restrict__ eff_s1_ptrs,
    const uint32_t** __restrict__ eff_s1_offs,
    const uint8_t** __restrict__ eff_w3_ptrs,
    const uint8_t** __restrict__ eff_s3_ptrs,
    const uint32_t** __restrict__ eff_s3_offs,
    const uint8_t** __restrict__ eff_w2_ptrs,
    const uint8_t** __restrict__ eff_s2_ptrs,
    const uint32_t** __restrict__ eff_s2_offs,
    CUtensorMap* __restrict__ eff_w1_p24d_tmaps,
    CUtensorMap* __restrict__ eff_w3_p24d_tmaps,
    CUtensorMap* __restrict__ eff_w1_pipe_tmaps,
    CUtensorMap* __restrict__ eff_w3_pipe_tmaps,
    OffloadBlobOffsets blob_offs
) {
    const int tid = static_cast<int>(threadIdx.x);
    auto copy_tmap_128b = [](CUtensorMap* dst, const CUtensorMap* src) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        #pragma unroll
        for (int i = 0; i < 8; ++i) d4[i] = s4[i];
    };

    for (int e = tid; e < kTp2NumExperts; e += static_cast<int>(blockDim.x)) {
        const uint8_t* hw2 = (hot_w2_ptrs != nullptr) ? detail::ld_acquire_sys_ptr(hot_w2_ptrs + e) : nullptr;
        if (hw2 != nullptr) {
            if (eff_w1_ptrs) eff_w1_ptrs[e] = hot_w1_ptrs ? hot_w1_ptrs[e] : nullptr;
            if (eff_s1_ptrs) eff_s1_ptrs[e] = hot_s1_ptrs ? hot_s1_ptrs[e] : nullptr;
            if (eff_s1_offs) eff_s1_offs[e] = hot_s1_offs ? hot_s1_offs[e] : nullptr;
            if (eff_w3_ptrs) eff_w3_ptrs[e] = hot_w3_ptrs ? hot_w3_ptrs[e] : nullptr;
            if (eff_s3_ptrs) eff_s3_ptrs[e] = hot_s3_ptrs ? hot_s3_ptrs[e] : nullptr;
            if (eff_s3_offs) eff_s3_offs[e] = hot_s3_offs ? hot_s3_offs[e] : nullptr;
            if (eff_w2_ptrs) eff_w2_ptrs[e] = hw2;
            if (eff_s2_ptrs) eff_s2_ptrs[e] = hot_s2_ptrs ? hot_s2_ptrs[e] : nullptr;
            if (eff_s2_offs) eff_s2_offs[e] = hot_s2_offs ? hot_s2_offs[e] : nullptr;

            if (eff_w1_p24d_tmaps && hot_w1_p24d_tmaps) copy_tmap_128b(eff_w1_p24d_tmaps + e, hot_w1_p24d_tmaps + e);
            if (eff_w3_p24d_tmaps && hot_w3_p24d_tmaps) copy_tmap_128b(eff_w3_p24d_tmaps + e, hot_w3_p24d_tmaps + e);
            if (eff_w1_pipe_tmaps && hot_w1_pipe_tmaps) copy_tmap_128b(eff_w1_pipe_tmaps + e, hot_w1_pipe_tmaps + e);
            if (eff_w3_pipe_tmaps && hot_w3_pipe_tmaps) copy_tmap_128b(eff_w3_pipe_tmaps + e, hot_w3_pipe_tmaps + e);
        } else {
            const uint8_t* base = (cold_slot_ptrs != nullptr) ? detail::ld_acquire_sys_ptr(cold_slot_ptrs + e) : nullptr;
            const int32_t sidx  = (cold_slot_idx != nullptr)  ? detail::ld_acquire_sys_i32(cold_slot_idx + e)  : -1;
            if (base != nullptr) {
                if (eff_w1_ptrs) eff_w1_ptrs[e] = base + blob_offs.off_w1;
                if (eff_s1_ptrs) eff_s1_ptrs[e] = base + blob_offs.off_s1;
                if (eff_s1_offs) eff_s1_offs[e] = nullptr;
                if (eff_w3_ptrs) eff_w3_ptrs[e] = base + blob_offs.off_w3;
                if (eff_s3_ptrs) eff_s3_ptrs[e] = base + blob_offs.off_s3;
                if (eff_s3_offs) eff_s3_offs[e] = nullptr;
                if (eff_w2_ptrs) eff_w2_ptrs[e] = base + blob_offs.off_w2;
                if (eff_s2_ptrs) eff_s2_ptrs[e] = base + blob_offs.off_s2;
                if (eff_s2_offs) eff_s2_offs[e] = nullptr;
            } else {
                if (eff_w1_ptrs) eff_w1_ptrs[e] = nullptr;
                if (eff_s1_ptrs) eff_s1_ptrs[e] = nullptr;
                if (eff_s1_offs) eff_s1_offs[e] = nullptr;
                if (eff_w3_ptrs) eff_w3_ptrs[e] = nullptr;
                if (eff_s3_ptrs) eff_s3_ptrs[e] = nullptr;
                if (eff_s3_offs) eff_s3_offs[e] = nullptr;
                if (eff_w2_ptrs) eff_w2_ptrs[e] = nullptr;
                if (eff_s2_ptrs) eff_s2_ptrs[e] = nullptr;
                if (eff_s2_offs) eff_s2_offs[e] = nullptr;
            }
            if (sidx >= 0 && sidx < num_bank_slots) {
                if (eff_w1_p24d_tmaps && bank_w1_p24d_tmaps) copy_tmap_128b(eff_w1_p24d_tmaps + e, bank_w1_p24d_tmaps + sidx);
                if (eff_w3_p24d_tmaps && bank_w3_p24d_tmaps) copy_tmap_128b(eff_w3_p24d_tmaps + e, bank_w3_p24d_tmaps + sidx);
                if (eff_w1_pipe_tmaps && bank_w1_pipe_tmaps) copy_tmap_128b(eff_w1_pipe_tmaps + e, bank_w1_pipe_tmaps + sidx);
                if (eff_w3_pipe_tmaps && bank_w3_pipe_tmaps) copy_tmap_128b(eff_w3_pipe_tmaps + e, bank_w3_pipe_tmaps + sidx);
            }
        }
    }
}

// ============================================================================
// 13. Clean Drop-In Launchers
// ============================================================================
inline cudaError_t launch_tp2_split_hot_cold_csr(
    const int32_t* d_active_exp,
    const int32_t* d_expert_offs,
    const int32_t* d_expert_rows,
    const uint8_t* d_pair_slot,
    const int32_t* d_num_active,
    const uint8_t* const* d_hot_w2_ptrs,
    const uint8_t* const* d_cold_slot_ptrs,
    int32_t* d_hot_ei_map,
    int32_t* d_cold_ei_map,
    int32_t* d_cold_eids,
    int32_t* d_num_hot,
    int32_t* d_num_cold,
    int32_t* d_num_nvme_misses,
    uint32_t* d_wait_required,
    uint8_t* d_tok_cold_mask,
    uint32_t* d_work_ctrs,
    Tp2DoorbellAbi* doorbell,
    uint64_t* d_req_seq_state,
    int M,
    uint32_t layer,
    uint32_t phase_kind,
    uint32_t bank_half,
    uint64_t step_id,
    bool always_notify_lru,
    cudaStream_t stream,
    uint32_t* d_fault_out = nullptr,
    uint32_t doorbell_flags = ds41::tp2::kTp2DoorbellFlagNone,
    uint32_t max_backpressure_spins = 200000000u,
    const uint8_t** d_hot_active_ptrs = nullptr,
    uint64_t* d_step_id_dev = nullptr,
    ds41::cold_shield::Rows* d_cold_shield = nullptr,
    float cold_shield_tau = 0.0f,
    uint32_t* d_strip_ctrs = nullptr
) noexcept {
    if (d_cold_shield != nullptr && M > ds41::cold_shield::kMaxPassRows) return cudaErrorInvalidValue;
    rt_tp2_split_hot_cold_csr_kernel<<<1, 256, 0, stream>>>(
        d_active_exp, d_expert_offs, d_expert_rows, d_pair_slot, d_num_active,
        d_hot_w2_ptrs, d_cold_slot_ptrs,
        d_hot_ei_map, d_cold_ei_map, d_cold_eids,
        d_num_hot, d_num_cold, d_num_nvme_misses, d_wait_required,
        d_tok_cold_mask, d_work_ctrs, doorbell, d_req_seq_state,
        M, layer, phase_kind, bank_half, step_id, always_notify_lru,
        d_fault_out, doorbell_flags, max_backpressure_spins,
        d_hot_active_ptrs, d_step_id_dev, d_cold_shield, cold_shield_tau, d_strip_ctrs);
    return cudaPeekAtLastError();
}

inline cudaError_t launch_tp2_wait_cold(
    Tp2DoorbellAbi* doorbell,
    const uint64_t* d_req_seq_state,
    const uint32_t* d_wait_required,
    int32_t* d_num_cold,
    uint32_t* d_fault_out,
    cudaStream_t stream,
    uint32_t max_spins = 200000000u,
    uint32_t* d_ring_fault = nullptr,
    const uint8_t* const* cold_staging_ptrs = nullptr,
    const int32_t* d_cold_eids = nullptr,
    const uint8_t** d_cold_active_ptrs = nullptr,
    PromoOrders* d_orders = nullptr
) noexcept {
    if (d_orders != nullptr && d_req_seq_state == nullptr) return cudaErrorInvalidValue;
    rt_tp2_wait_cold_kernel<<<1, 32, 0, stream>>>(
        doorbell, d_req_seq_state, d_wait_required, d_num_cold, d_fault_out, max_spins, d_ring_fault,
        cold_staging_ptrs, d_cold_eids, d_cold_active_ptrs, d_orders);
    return cudaPeekAtLastError();
}

// Stage B W2: Role-Major W13 (`6.000 MiB`) early completion wait launcher.
inline cudaError_t launch_tp2_wait_cold_w13(
    Tp2DoorbellAbi* doorbell,
    const uint64_t* d_req_seq_state,
    const uint32_t* d_wait_required,
    int32_t* d_num_cold,
    uint32_t* d_fault_out,
    cudaStream_t stream,
    uint32_t max_spins = 200000000u,
    uint32_t* d_ring_fault = nullptr,
    const uint8_t* const* cold_staging_ptrs = nullptr,
    const int32_t* d_cold_eids = nullptr,
    const uint8_t** d_cold_active_ptrs = nullptr,
    PromoOrders* d_orders = nullptr
) noexcept {
    if (d_orders != nullptr && d_req_seq_state == nullptr) return cudaErrorInvalidValue;
    rt_tp2_wait_cold_w13_kernel<<<1, 32, 0, stream>>>(
        doorbell, d_req_seq_state, d_wait_required, d_num_cold, d_fault_out, max_spins, d_ring_fault,
        cold_staging_ptrs, d_cold_eids, d_cold_active_ptrs, d_orders);
    return cudaPeekAtLastError();
}

inline cudaError_t launch_tp2_decode_phase_a_hot(
    const uint8_t* d_x_fp8,
    const uint8_t* d_x_scale,
    const int32_t* d_expert_rows,
    const float* d_pair_rw,
    const uint8_t* d_pair_slot,
    const int32_t* d_expert_offs,
    const int32_t* d_active_exp,
    const int32_t* d_hot_ei_map,
    const int32_t* d_num_hot,
    const uint8_t* const* d_hot_w1_ptrs,
    const uint8_t* const* d_hot_s1_ptrs,
    const uint32_t* const* d_hot_s1_offs,
    const uint8_t* const* d_hot_w3_ptrs,
    const uint8_t* const* d_hot_s3_ptrs,
    const uint32_t* const* d_hot_s3_offs,
    const uint8_t* const* d_hot_w2_ptrs,
    const uint8_t* const* d_hot_s2_ptrs,
    const uint32_t* const* d_hot_s2_offs,
    uint8_t* d_act_fp8,
    uint8_t* d_act_scale,
    float* d_partials,
    uint32_t* d_work_ctrs, // [2]: [0]=w1w3, [1]=w2 (pre-zeroed by Step 0)
    int M,
    int H,
    int inter_rank,
    int sm_count,
    cudaStream_t stream,
    uint32_t* d_fault_out = nullptr
) noexcept {
    if (!offload_width_supported(inter_rank)) return cudaErrorInvalidValue;
    const OffloadBlobOffsets blob_offs = make_offload_blob_offsets(inter_rank, H);
    const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm;
    rt_tp2_split_w1w3_kernel<false, false, true><<<grid_w1, 128, 0, stream>>>(
        d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
        d_hot_ei_map, d_num_hot,
        d_hot_w1_ptrs, d_hot_s1_ptrs, d_hot_s1_offs,
        d_hot_w3_ptrs, d_hot_s3_ptrs, d_hot_s3_offs,
        nullptr,
        d_act_fp8, d_act_scale, H, inter_rank, d_work_ctrs ? (d_work_ctrs + 0) : nullptr,
        d_fault_out, blob_offs);
    cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;

    const bool use_m32 = (M >= 24);
    const int grid_w2 = (sm_count > 0 ? sm_count : 48) *
        (use_m32 ? Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm : Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm);
    with_offload_k_dim(inter_rank, [&](auto k_tag) {
        constexpr int KD = decltype(k_tag)::value;
        auto launch_w2 = [&](auto m_tag) {
            constexpr int MS = decltype(m_tag)::value;
            if constexpr (KD == kTp2InterRank) {
                rt_tp2_split_w2_partials_kernel<MS, false, false, true><<<grid_w2, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_hot_ei_map, d_num_hot,
                    d_hot_w2_ptrs, d_hot_s2_ptrs, d_hot_s2_offs, nullptr,
                    d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 1) : nullptr,
                    d_fault_out, 0, 0, blob_offs.off_w2, blob_offs.off_s2);
            } else {
                rt_tp2_split_w2_partials_width_kernel<MS, false, false, true, KD><<<grid_w2, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_hot_ei_map, d_num_hot,
                    d_hot_w2_ptrs, d_hot_s2_ptrs, d_hot_s2_offs, nullptr,
                    d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 1) : nullptr,
                    d_fault_out, 0, 0, blob_offs.off_w2, blob_offs.off_s2);
            }
        };
        if (use_m32) launch_w2(std::integral_constant<int, 2>{});
        else         launch_w2(std::integral_constant<int, 1>{});
    });
    return cudaPeekAtLastError();
}

// Phase A launcher for resident slots (9 MiB at two ranks and 18 MiB at one, raw or compact) or prefill bank slots.
// When `dev_ptr_table == true`, reads `d_hot_slot_ptrs[e]` via GPU `__ldg` (zero C2C `ld.acquire.sys`!).
// When `is_cold == false`, keeps weights L2-cacheable (`el`) instead of `L2::evict_first` (`ef`), unless
// `decode_stream` (DS41_TP2_DECODE_STREAM) says otherwise.
inline cudaError_t launch_tp2_decode_phase_a_hot_slots(
    const uint8_t* d_x_fp8,
    const uint8_t* d_x_scale,
    const int32_t* d_expert_rows,
    const float* d_pair_rw,
    const uint8_t* d_pair_slot,
    const int32_t* d_expert_offs,
    const int32_t* d_active_exp,
    const int32_t* d_hot_ei_map,
    const int32_t* d_num_hot,
    const uint8_t* const* d_hot_slot_ptrs,
    uint8_t* d_act_fp8,
    uint8_t* d_act_scale,
    float* d_partials,
    uint32_t* d_work_ctrs, // [4]: [0]=Phase A w1w3, [1]=Phase A w2 (pre-zeroed by Step 0)
    int M,
    int H,
    int inter_rank,
    int sm_count,
    cudaStream_t stream,
    bool dev_ptr_table = false,
    bool is_cold = false,
    uint32_t* d_fault_out = nullptr,
    bool decode_stream = env_tp2_decode_stream(),
    uint32_t* d_strip_ctrs = nullptr // [split_strips::kCounterWords], cleared by the CSR step; null: no single launch
    // The single launch also needs d_fault_out: a wait that runs out leaves its work undone and must be able to say so.
) noexcept {
    if (!offload_width_supported(inter_rank)) return cudaErrorInvalidValue;
    const OffloadBlobOffsets blob_offs = make_offload_blob_offsets(inter_rank, H);
    const bool use_w13_m32 = tp2_should_use_w1w3_m32(M, env_tp2_decode_w13_m32_enabled());
    if (decode_stream && dev_ptr_table && d_work_ctrs != nullptr && d_strip_ctrs != nullptr && d_fault_out != nullptr &&
        ds41::split_strips::supports(inter_rank, M, H)) {
        return ds41::split_strips::launch_split_experts(
            {d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_pair_slot, d_expert_offs, d_active_exp, d_hot_ei_map, d_num_hot,
             d_hot_slot_ptrs, d_act_fp8, d_act_scale, d_partials, d_work_ctrs, d_strip_ctrs, d_fault_out, blob_offs},
            sm_count, stream);
    }
    auto dispatch = [&](auto is_cold_tag, auto dev_tbl_tag) -> cudaError_t {
        constexpr bool kIsCold = decltype(is_cold_tag)::value;
        constexpr bool kDevTbl = decltype(dev_tbl_tag)::value;
        if (use_w13_m32) {
            const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3M32CtasPerSm;
            rt_tp2_split_w1w3_m32_kernel<true, kIsCold, kDevTbl><<<grid_w1, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_hot_ei_map, d_num_hot,
                d_hot_slot_ptrs,
                d_act_fp8, d_act_scale, H, inter_rank, d_work_ctrs ? (d_work_ctrs + 0) : nullptr,
                d_fault_out, blob_offs);
        } else {
            const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm;
            rt_tp2_split_w1w3_kernel<true, kIsCold, kDevTbl><<<grid_w1, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_hot_ei_map, d_num_hot,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                d_hot_slot_ptrs,
                d_act_fp8, d_act_scale, H, inter_rank, d_work_ctrs ? (d_work_ctrs + 0) : nullptr,
                d_fault_out, blob_offs);
        }
        cudaError_t err = cudaPeekAtLastError();
        if (err != cudaSuccess) return err;

        const bool use_m32 = (M >= 24);
        const int grid_w2 = (sm_count > 0 ? sm_count : 48) *
            (use_m32 ? Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm : Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm);
        with_offload_k_dim(inter_rank, [&](auto k_tag) {
            constexpr int KD = decltype(k_tag)::value;
            auto launch_w2 = [&](auto m_tag) {
                constexpr int MS = decltype(m_tag)::value;
                if constexpr (KD == kTp2InterRank) {
                    rt_tp2_split_w2_partials_kernel<MS, true, kIsCold, kDevTbl><<<grid_w2, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_hot_ei_map, d_num_hot,
                        nullptr, nullptr, nullptr, d_hot_slot_ptrs,
                        d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 1) : nullptr,
                        d_fault_out, 0, 0, blob_offs.off_w2, blob_offs.off_s2);
                } else {
                    rt_tp2_split_w2_partials_width_kernel<MS, true, kIsCold, kDevTbl, KD><<<grid_w2, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_hot_ei_map, d_num_hot,
                        nullptr, nullptr, nullptr, d_hot_slot_ptrs,
                        d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 1) : nullptr,
                        d_fault_out, 0, 0, blob_offs.off_w2, blob_offs.off_s2);
                }
            };
            if (use_m32) launch_w2(std::integral_constant<int, 2>{});
            else         launch_w2(std::integral_constant<int, 1>{});
        });
        return cudaPeekAtLastError();
    };
    const bool evict_first = is_cold || decode_stream >= 2;
    if (dev_ptr_table) {
        return evict_first ? dispatch(std::true_type{}, std::true_type{})
                           : dispatch(std::false_type{}, std::true_type{});
    }
    return evict_first ? dispatch(std::true_type{}, std::false_type{})
                       : dispatch(std::false_type{}, std::false_type{});
}

// Split prefill W1+W3+SwiGLU+MXFP8-quant launcher (for 1-sweep column-tiled W2!).
inline cudaError_t launch_tp2_prefill_w1w3_slots(
    const uint8_t* d_x_fp8,
    const uint8_t* d_x_scale,
    const int32_t* d_expert_rows,
    const float* d_pair_rw,
    const int32_t* d_expert_offs,
    const int32_t* d_active_exp,
    const int32_t* d_ei_map,
    const int32_t* d_num_subset,
    const uint8_t* const* d_slot_ptrs,
    uint8_t* d_act_fp8,
    uint8_t* d_act_scale,
    uint32_t* d_work_ctr,
    int M,
    int H,
    int inter_rank,
    int sm_count,
    cudaStream_t stream,
    bool dev_ptr_table = true,
    bool is_cold = false,
    uint32_t* d_fault_out = nullptr
) noexcept {
    if (!offload_width_supported(inter_rank)) return cudaErrorInvalidValue;
    const OffloadBlobOffsets blob_offs = make_offload_blob_offsets(inter_rank, H);
    const bool use_w13_m32 = tp2_should_use_w1w3_m32(M, env_tp2_decode_w13_m32_enabled());
    auto dispatch = [&](auto is_cold_tag, auto dev_tbl_tag) -> cudaError_t {
        constexpr bool kIsCold = decltype(is_cold_tag)::value;
        constexpr bool kDevTbl = decltype(dev_tbl_tag)::value;
        if (use_w13_m32) {
            const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3M32CtasPerSm;
            rt_tp2_split_w1w3_m32_kernel<true, kIsCold, kDevTbl><<<grid_w1, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_ei_map, d_num_subset, d_slot_ptrs,
                d_act_fp8, d_act_scale, H, inter_rank, d_work_ctr, d_fault_out, blob_offs);
        } else {
            const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm;
            rt_tp2_split_w1w3_kernel<true, kIsCold, kDevTbl><<<grid_w1, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_ei_map, d_num_subset,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                d_slot_ptrs,
                d_act_fp8, d_act_scale, H, inter_rank, d_work_ctr, d_fault_out, blob_offs);
        }
        return cudaPeekAtLastError();
    };
    if (dev_ptr_table) {
        return is_cold ? dispatch(std::true_type{}, std::true_type{})
                       : dispatch(std::false_type{}, std::true_type{});
    }
    return is_cold ? dispatch(std::true_type{}, std::false_type{})
                   : dispatch(std::false_type{}, std::false_type{});
}

// Split prefill column-tiled W2 partials launcher (supports both full 9/18 MiB slots and
// compact stashed W2-tail + S2 slots with zero pointer-underflow UB!).
inline cudaError_t launch_tp2_prefill_w2_tile_slots(
    const uint8_t* d_act_fp8,
    const uint8_t* d_act_scale,
    const int32_t* d_expert_rows,
    const uint8_t* d_pair_slot,
    const int32_t* d_expert_offs,
    const int32_t* d_active_exp,
    const int32_t* d_ei_map,
    const int32_t* d_num_subset,
    const uint8_t* const* d_slot_ptrs,
    float* d_partials,
    uint32_t* d_work_ctr,
    int M,
    int N_tile,
    int inter_rank,
    int sm_count,
    cudaStream_t stream,
    bool dev_ptr_table,
    bool is_cold,
    uint32_t* d_fault_out,
    int col0,
    int w2_col_base,
    size_t w2_slot_off,          // blob off_w2 for a full slot, 0 for a stashed W2 tail
    size_t s2_slot_off,          // blob off_s2 for a full slot, plan.stash_s2_off for a stashed W2 tail
    int fixed_num_subset = 0
) noexcept {
    if (!offload_width_supported(inter_rank)) return cudaErrorInvalidValue;
    auto dispatch = [&](auto is_cold_tag, auto dev_tbl_tag) -> cudaError_t {
        constexpr bool kIsCold = decltype(is_cold_tag)::value;
        constexpr bool kDevTbl = decltype(dev_tbl_tag)::value;
        const bool use_m32 = (M >= 24);
        const int grid_w2 = (sm_count > 0 ? sm_count : 48) *
            (use_m32 ? Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm : Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm);
        with_offload_k_dim(inter_rank, [&](auto k_tag) {
            constexpr int KD = decltype(k_tag)::value;
            auto launch_w2 = [&](auto m_tag) {
                constexpr int MS = decltype(m_tag)::value;
                if constexpr (KD == kTp2InterRank) {
                    rt_tp2_split_w2_partials_kernel<MS, true, kIsCold, kDevTbl><<<grid_w2, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_ei_map, d_num_subset,
                        nullptr, nullptr, nullptr, d_slot_ptrs,
                        d_expert_rows, d_pair_slot, d_partials, N_tile, d_work_ctr, d_fault_out,
                        col0, w2_col_base, w2_slot_off, s2_slot_off, fixed_num_subset);
                } else {
                    rt_tp2_split_w2_partials_width_kernel<MS, true, kIsCold, kDevTbl, KD><<<grid_w2, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_ei_map, d_num_subset,
                        nullptr, nullptr, nullptr, d_slot_ptrs,
                        d_expert_rows, d_pair_slot, d_partials, N_tile, d_work_ctr, d_fault_out,
                        col0, w2_col_base, w2_slot_off, s2_slot_off, fixed_num_subset);
                }
            };
            if (use_m32) launch_w2(std::integral_constant<int, 2>{});
            else         launch_w2(std::integral_constant<int, 1>{});
        });
        return cudaPeekAtLastError();
    };
    if (dev_ptr_table) {
        return is_cold ? dispatch(std::true_type{}, std::true_type{})
                       : dispatch(std::false_type{}, std::true_type{});
    }
    return is_cold ? dispatch(std::true_type{}, std::false_type{})
                   : dispatch(std::false_type{}, std::false_type{});
}

inline cudaError_t launch_tp2_prefill_w2_wave_accum_slots(
    const uint8_t* d_act_fp8,
    const uint8_t* d_act_scale,
    const int32_t* d_expert_offs,
    const int32_t* d_active_exp,
    int ei_count,
    const uint8_t* const* d_slot_ptrs,
    const int32_t* d_expert_rows,
    const uint8_t* d_pair_slot,
    const float* d_shared_out,
    float* d_moe_out,
    int M,
    int H,
    int inter_rank,
    int sm_count,
    cudaStream_t stream,
    bool dev_ptr_table = true,
    bool is_cold = true,
    uint32_t* d_fault_out = nullptr
) noexcept {
    if (ei_count <= 0 || M <= 0 || H <= 0) return cudaSuccess;
    if (!offload_width_supported(inter_rank)) return cudaErrorInvalidValue;
    const OffloadBlobOffsets blob_offs = make_offload_blob_offsets(inter_rank, H);
    const int n_ntiles = (H + 31) / 32;
    const bool use_m32 = (M >= 24);
    const int sms = (sm_count > 0 ? sm_count : 48);
    const int grid = std::min(n_ntiles, sms * (use_m32 ? 3 : 4));
    auto dispatch = [&](auto is_cold_tag, auto dev_tbl_tag) -> cudaError_t {
        constexpr bool kIsCold = decltype(is_cold_tag)::value;
        constexpr bool kDevTbl = decltype(dev_tbl_tag)::value;
        with_offload_k_dim(inter_rank, [&](auto k_tag) {
            constexpr int KD = decltype(k_tag)::value;
            if (use_m32) {
                rt_tp2_split_w2_wave_accum_kernel<2, kIsCold, kDevTbl, KD><<<grid, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, ei_count,
                    d_slot_ptrs, d_expert_rows, d_pair_slot, d_shared_out, d_moe_out, H,
                    d_fault_out, blob_offs);
            } else {
                rt_tp2_split_w2_wave_accum_kernel<1, kIsCold, kDevTbl, KD><<<grid, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, ei_count,
                    d_slot_ptrs, d_expert_rows, d_pair_slot, d_shared_out, d_moe_out, H,
                    d_fault_out, blob_offs);
            }
        });
        return cudaPeekAtLastError();
    };
    if (dev_ptr_table) {
        return is_cold ? dispatch(std::true_type{}, std::true_type{})
                       : dispatch(std::false_type{}, std::true_type{});
    }
    return is_cold ? dispatch(std::true_type{}, std::false_type{})
                   : dispatch(std::false_type{}, std::false_type{});
}

inline cudaError_t launch_tp2_stash_cold_w2_tail(
    const int32_t* d_active_exp,
    const int32_t* d_bank_ei_map,
    int n_sub,
    const uint8_t* const* d_bank_slot_ptrs,
    uint8_t* d_stash_base,
    int stash_slot_begin,
    int max_stash_slots,
    size_t stash_src_off,
    size_t stash_copy_bytes,
    size_t stash_slot_stride,
    const uint8_t** d_stash_ptrs,
    int32_t* d_all_cold_ei_map,
    int sm_count,
    cudaStream_t stream,
    uint32_t* d_fault_out = nullptr
) noexcept {
    if (n_sub <= 0 || stash_copy_bytes == 0u) return cudaSuccess;
    const int grid = (sm_count > 0 ? sm_count : 48) * 2;
    rt_tp2_stash_cold_w2_tail_kernel<<<grid, 256, 0, stream>>>(
        d_active_exp, d_bank_ei_map, n_sub, d_bank_slot_ptrs,
        d_stash_base, stash_slot_begin, max_stash_slots,
        stash_src_off, stash_copy_bytes, stash_slot_stride,
        d_stash_ptrs, d_all_cold_ei_map, d_fault_out);
    return cudaPeekAtLastError();
}

// Phase B launcher: consumes `d_work_ctrs[2]` (W1W3) and `d_work_ctrs[3]` (W2) directly from
// the 4-element `d_work_ctrs` array pre-zeroed by Step 0 (no manual `+ 2` offset needed!).
inline cudaError_t launch_tp2_decode_phase_b_cold(
    const uint8_t* d_x_fp8,
    const uint8_t* d_x_scale,
    const int32_t* d_expert_rows,
    const float* d_pair_rw,
    const uint8_t* d_pair_slot,
    const int32_t* d_expert_offs,
    const int32_t* d_active_exp,
    const int32_t* d_cold_ei_map,
    const int32_t* d_num_cold,
    const uint8_t* const* d_cold_slot_ptrs,
    uint8_t* d_act_fp8,
    uint8_t* d_act_scale,
    float* d_partials,
    uint32_t* d_work_ctrs, // [4]: [0..1]=Phase A, [2]=Phase B w1w3, [3]=Phase B w2
    int M,
    int H,
    int inter_rank,
    int sm_count,
    cudaStream_t stream,
    bool dev_ptr_table = false,
    uint32_t* d_fault_out = nullptr
) noexcept {
    if (!offload_width_supported(inter_rank)) return cudaErrorInvalidValue;
    const OffloadBlobOffsets blob_offs = make_offload_blob_offsets(inter_rank, H);
    const bool use_w13_m32 = tp2_should_use_w1w3_m32(M, env_tp2_decode_w13_m32_enabled());
    auto dispatch = [&](auto dev_tbl_tag) -> cudaError_t {
        constexpr bool kDevTbl = decltype(dev_tbl_tag)::value;
        if (use_w13_m32) {
            const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3M32CtasPerSm;
            rt_tp2_split_w1w3_m32_kernel<true, true, kDevTbl><<<grid_w1, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_cold_ei_map, d_num_cold,
                d_cold_slot_ptrs,
                d_act_fp8, d_act_scale, H, inter_rank, d_work_ctrs ? (d_work_ctrs + 2) : nullptr,
                d_fault_out, blob_offs);
        } else {
            const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm;
            rt_tp2_split_w1w3_kernel<true, true, kDevTbl><<<grid_w1, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_cold_ei_map, d_num_cold,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                d_cold_slot_ptrs,
                d_act_fp8, d_act_scale, H, inter_rank, d_work_ctrs ? (d_work_ctrs + 2) : nullptr,
                d_fault_out, blob_offs);
        }
        cudaError_t err = cudaPeekAtLastError();
        if (err != cudaSuccess) return err;

        const bool use_m32 = (M >= 24);
        const int grid_w2 = (sm_count > 0 ? sm_count : 48) *
            (use_m32 ? Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm : Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm);
        with_offload_k_dim(inter_rank, [&](auto k_tag) {
            constexpr int KD = decltype(k_tag)::value;
            auto launch_w2 = [&](auto m_tag) {
                constexpr int MS = decltype(m_tag)::value;
                if constexpr (KD == kTp2InterRank) {
                    rt_tp2_split_w2_partials_kernel<MS, true, true, kDevTbl><<<grid_w2, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_cold_ei_map, d_num_cold,
                        nullptr, nullptr, nullptr, d_cold_slot_ptrs,
                        d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 3) : nullptr,
                        d_fault_out, 0, 0, blob_offs.off_w2, blob_offs.off_s2);
                } else {
                    rt_tp2_split_w2_partials_width_kernel<MS, true, true, kDevTbl, KD><<<grid_w2, 128, 0, stream>>>(
                        d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_cold_ei_map, d_num_cold,
                        nullptr, nullptr, nullptr, d_cold_slot_ptrs,
                        d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 3) : nullptr,
                        d_fault_out, 0, 0, blob_offs.off_w2, blob_offs.off_s2);
                }
            };
            if (use_m32) launch_w2(std::integral_constant<int, 2>{});
            else         launch_w2(std::integral_constant<int, 1>{});
        });
        return cudaPeekAtLastError();
    };
    return dev_ptr_table ? dispatch(std::true_type{}) : dispatch(std::false_type{});
}

// Grid of rt_tp2_promote_w13_early_kernel. `grid_ctas == 0`: do not run it.
struct Tp2EarlyPromote {
    uint32_t*    d_barrier_ctr = nullptr;
    uint32_t     layer         = 0u;
    size_t       copy_bytes    = 0u;
    int          grid_ctas     = 0;
    PromoOrders* d_orders      = nullptr; // [1], also for the promotion kernel behind phase B
};

// Stage B W2: Role-Major W13 -> W2 Pipelined Phase B launcher (`-33%` cold-miss stall, 0-ULP bit-identical!):
//   1. `launch_tp2_wait_cold_w13()` wakes the microsecond Role-0 W13 lands and copies
//      ONLY `n_cold` pointers into device `d_cold_active_ptrs` (`cudaMalloc`).
//   2. Immediately runs Cold `W13 + SwiGLU` reading `d_cold_active_ptrs` via `__ldg` (zero C2C!)
//      while NVMe streams Role-1 `W2` in parallel!
//   3. `launch_tp2_wait_cold()` waits on `done_seq` (`w2_done_seq`) and checks sticky fault.
//   4. Runs Cold `W2` reading `d_cold_active_ptrs` via `__ldg` into disjoint `d_partials`!
// Credit: Christopher Owen (`spark-ds41f` `_reader.c` ABI v5).
inline cudaError_t launch_tp2_decode_phase_b_cold_pipelined(
    const uint8_t* d_x_fp8,
    const uint8_t* d_x_scale,
    const int32_t* d_expert_rows,
    const float* d_pair_rw,
    const uint8_t* d_pair_slot,
    const int32_t* d_expert_offs,
    const int32_t* d_active_exp,
    const int32_t* d_cold_ei_map,
    int32_t* d_num_cold,
    const uint8_t* const* d_cold_slot_ptrs,
    uint8_t* d_act_fp8,
    uint8_t* d_act_scale,
    float* d_partials,
    uint32_t* d_work_ctrs, // [4]: [0..1]=Phase A, [2]=Phase B w1w3, [3]=Phase B w2
    Tp2DoorbellAbi* doorbell,
    const uint64_t* d_req_seq_state,
    const uint32_t* d_wait_required,
    uint32_t* d_fault_out,
    int M,
    int H,
    int inter_rank,
    int sm_count,
    cudaStream_t stream,
    uint32_t max_spins = 200000000u,
    uint32_t* d_ring_fault = nullptr,
    const int32_t* d_cold_eids = nullptr,
    const uint8_t** d_cold_active_ptrs = nullptr,
    const Tp2EarlyPromote& early = Tp2EarlyPromote{},
    bool decode_stream = env_tp2_decode_stream()
) noexcept {
    if (!offload_width_supported(inter_rank)) return cudaErrorInvalidValue;
    // Unlike the waits, the early promotion has no fallback for a missing word.
    if (early.grid_ctas > 0 && (doorbell == nullptr || d_req_seq_state == nullptr || d_wait_required == nullptr ||
                                d_fault_out == nullptr || early.d_barrier_ctr == nullptr || early.d_orders == nullptr)) {
        return cudaErrorInvalidValue;
    }
    const OffloadBlobOffsets blob_offs = make_offload_blob_offsets(inter_rank, H);
    const bool use_dev_tbl = (d_cold_eids != nullptr && d_cold_active_ptrs != nullptr);
    const uint8_t* const* const compute_ptrs = use_dev_tbl
        ? static_cast<const uint8_t* const*>(d_cold_active_ptrs)
        : d_cold_slot_ptrs;

    cudaError_t err = launch_tp2_wait_cold_w13(
        doorbell, d_req_seq_state, d_wait_required, d_num_cold, d_fault_out, stream, max_spins, d_ring_fault,
        use_dev_tbl ? d_cold_slot_ptrs : nullptr, d_cold_eids, d_cold_active_ptrs,
        early.grid_ctas > 0 ? early.d_orders : nullptr);
    if (err != cudaSuccess) return err;

    const bool use_w13_m32 = tp2_should_use_w1w3_m32(M, env_tp2_decode_w13_m32_enabled());
    const bool strips = decode_stream && d_work_ctrs != nullptr && ds41::split_strips::supports(inter_rank, M, H);
    if (use_w13_m32) {
        const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3M32CtasPerSm;
        if (use_dev_tbl) {
            rt_tp2_split_w1w3_m32_kernel<true, true, true><<<grid_w1, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_cold_ei_map, d_num_cold,
                compute_ptrs,
                d_act_fp8, d_act_scale, H, inter_rank, d_work_ctrs ? (d_work_ctrs + 2) : nullptr,
                d_fault_out, blob_offs);
        } else {
            rt_tp2_split_w1w3_m32_kernel<true, true, false><<<grid_w1, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_cold_ei_map, d_num_cold,
                compute_ptrs,
                d_act_fp8, d_act_scale, H, inter_rank, d_work_ctrs ? (d_work_ctrs + 2) : nullptr,
                d_fault_out, blob_offs);
        }
    } else {
        const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm;
        if (use_dev_tbl) {
            rt_tp2_split_w1w3_kernel<true, true, true><<<grid_w1, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_cold_ei_map, d_num_cold,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                compute_ptrs,
                d_act_fp8, d_act_scale, H, inter_rank, d_work_ctrs ? (d_work_ctrs + 2) : nullptr,
                d_fault_out, blob_offs);
        } else {
            rt_tp2_split_w1w3_kernel<true, true, false><<<grid_w1, 128, 0, stream>>>(
                d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
                d_cold_ei_map, d_num_cold,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                compute_ptrs,
                d_act_fp8, d_act_scale, H, inter_rank, d_work_ctrs ? (d_work_ctrs + 2) : nullptr,
                d_fault_out, blob_offs);
        }
    }
    err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;

    if (early.grid_ctas > 0) {
        rt_tp2_promote_w13_early_kernel<<<early.grid_ctas, 256, 0, stream>>>(
            doorbell, d_req_seq_state, d_wait_required, early.d_orders, early.d_barrier_ctr, early.layer, early.copy_bytes);
        err = cudaPeekAtLastError();
        if (err != cudaSuccess) return err;
    }

    // `launch_tp2_wait_cold_w13` already populated `d_cold_active_ptrs` with identical staging
    // pointers, so skip redundant C2C pointer re-reads on the Role-1 W2 completion wait.
    err = launch_tp2_wait_cold(
        doorbell, d_req_seq_state, d_wait_required, d_num_cold, d_fault_out, stream, max_spins, d_ring_fault,
        nullptr, nullptr, nullptr, early.d_orders);
    if (err != cudaSuccess) return err;

    if (strips) {
        const ds41::split_strips::Pass w2{
            nullptr, nullptr, d_expert_rows, nullptr, d_pair_slot, d_expert_offs, d_active_exp, d_cold_ei_map, d_num_cold,
            compute_ptrs, d_act_fp8, d_act_scale, d_partials, d_work_ctrs + 3, nullptr, d_fault_out, blob_offs};
        return ds41::split_strips::launch_split_w2_strips(w2, use_dev_tbl, sm_count, stream);
    }
    const bool use_m32 = (M >= 24);
    const int grid_w2 = (sm_count > 0 ? sm_count : 48) *
        (use_m32 ? Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm : Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm);
    with_offload_k_dim(inter_rank, [&](auto k_tag) {
        constexpr int KD = decltype(k_tag)::value;
        auto launch_w2 = [&](auto dev_tbl_tag, auto m_tag) {
            constexpr bool DT = decltype(dev_tbl_tag)::value;
            constexpr int MS = decltype(m_tag)::value;
            if constexpr (KD == kTp2InterRank) {
                rt_tp2_split_w2_partials_kernel<MS, true, true, DT><<<grid_w2, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_cold_ei_map, d_num_cold,
                    nullptr, nullptr, nullptr, compute_ptrs,
                    d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 3) : nullptr,
                    d_fault_out, 0, 0, blob_offs.off_w2, blob_offs.off_s2);
            } else {
                rt_tp2_split_w2_partials_width_kernel<MS, true, true, DT, KD><<<grid_w2, 128, 0, stream>>>(
                    d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_cold_ei_map, d_num_cold,
                    nullptr, nullptr, nullptr, compute_ptrs,
                    d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 3) : nullptr,
                    d_fault_out, 0, 0, blob_offs.off_w2, blob_offs.off_s2);
            }
        };
        if (use_dev_tbl) {
            if (use_m32) launch_w2(std::true_type{}, std::integral_constant<int, 2>{});
            else         launch_w2(std::true_type{}, std::integral_constant<int, 1>{});
        } else {
            if (use_m32) launch_w2(std::false_type{}, std::integral_constant<int, 2>{});
            else         launch_w2(std::false_type{}, std::integral_constant<int, 1>{});
        }
    });
    return cudaPeekAtLastError();
}

inline cudaError_t launch_tp2_canonical_combine_f32(
    const float* d_shared_out,
    float* d_partials,
    float* d_moe_out,
    int M,
    int H,
    cudaStream_t stream,
    bool discard_partials_l2 = true,
    const uint32_t* d_fault_out = nullptr,
    int out_stride = 0,
    int col0 = 0,
    const ds41::cold_shield::Rows* d_cold_shield = nullptr,
    Tp2CombineState* d_state = nullptr, // [1] on the device, of this stream only, null: every block asks the host
    const Tp2CombineTx& tx = {}         // on(): the sum goes into the send buffer, d_moe_out stays as it is
) noexcept {
    if (M <= 0 || H <= 0) return cudaSuccess;
    const bool snapshot = d_fault_out != nullptr && d_state != nullptr;
    constexpr int kMaxGridY = 65535;
    const int eff_stride = (out_stride > 0) ? out_stride : H;
    if (tx.on() && (!snapshot || eff_stride != H || col0 != 0 || M > kMaxGridY)) return cudaErrorInvalidValue;
    if (snapshot) {
        if (tx.on()) rt_tp2_combine_tx_begin_kernel<<<1, 32, 0, stream>>>(d_fault_out, d_state, tx);
        else         rt_tp2_fault_snapshot_kernel<<<1, 1, 0, stream>>>(d_fault_out, d_state);
        const cudaError_t err = cudaPeekAtLastError();
        if (err != cudaSuccess) return err;
    }
    const bool can_discard = discard_partials_l2 &&
        ((reinterpret_cast<uintptr_t>(d_partials) & 127u) == 0u) && ((H & 31) == 0);
    for (int m0 = 0; m0 < M; m0 += kMaxGridY) {
        const int chunk_m = (M - m0 < kMaxGridY) ? (M - m0) : kMaxGridY;
        const dim3 grid(static_cast<unsigned int>((H + 127) / 128), static_cast<unsigned int>(chunk_m));
        const float* sh_ptr = d_shared_out
            ? (d_shared_out + static_cast<size_t>(m0) * static_cast<size_t>(eff_stride))
            : nullptr;
        float* part_ptr = d_partials + static_cast<size_t>(m0) * static_cast<size_t>(kTp2TopK) * static_cast<size_t>(H);
        float* out_ptr  = d_moe_out + static_cast<size_t>(m0) * static_cast<size_t>(eff_stride);
        const uint32_t* const fault = snapshot ? &d_state->fault : d_fault_out;
        const auto* const shield = m0 == 0 ? d_cold_shield : nullptr;
        if (tx.on()) {
            rt_tp2_canonical_combine_f32_kernel<true><<<grid, 32, 0, stream>>>(
                sh_ptr, part_ptr, out_ptr, chunk_m, H, can_discard, fault, eff_stride, col0, shield, snapshot, d_state, tx);
        } else {
            rt_tp2_canonical_combine_f32_kernel<false><<<grid, 32, 0, stream>>>(
                sh_ptr, part_ptr, out_ptr, chunk_m, H, can_discard, fault, eff_stride, col0, shield, snapshot);
        }
        const cudaError_t err = cudaPeekAtLastError();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

inline cudaError_t launch_tp2_promote_staging_to_resident(
    Tp2DoorbellAbi* doorbell,
    const uint64_t* d_req_seq_state,
    const uint32_t* d_wait_required,
    const uint32_t* d_fault_out,
    const uint8_t** hot_slot_ptrs,
    const uint8_t** cold_staging_ptrs,
    uint32_t* d_barrier_ctr,
    uint32_t layer,
    cudaStream_t stream,
    size_t copy_bytes,
    int grid_ctas = 16,
    int32_t* hot_slot_ids = nullptr,
    int32_t* cold_staging_slots = nullptr,
    const int32_t* d_cold_eids = nullptr,
    const int32_t* d_num_cold = nullptr,
    void* discard_act_ptr = nullptr,
    size_t discard_act_bytes = 0u,
    void* discard_sc_ptr = nullptr,
    size_t discard_sc_bytes = 0u,
    bool early_w13 = false,
    const PromoOrders* d_orders = nullptr
) noexcept {
    if (doorbell != nullptr && (d_req_seq_state == nullptr || d_orders == nullptr)) return cudaErrorInvalidValue;
    ds41::ptx_l2::AlignedDiscardRange act_r{};
    ds41::ptx_l2::AlignedDiscardRange sc_r{};
    if (ds41::ptx_l2::env_l2_discard_enabled()) {
        if (discard_act_ptr != nullptr && discard_act_bytes >= ds41::ptx_l2::kL2CacheLineBytes) {
            act_r = ds41::ptx_l2::compute_interior_l2_discard_range(
                reinterpret_cast<uintptr_t>(discard_act_ptr), discard_act_bytes);
        }
        if (discard_sc_ptr != nullptr && discard_sc_bytes >= ds41::ptx_l2::kL2CacheLineBytes) {
            sc_r = ds41::ptx_l2::compute_interior_l2_discard_range(
                reinterpret_cast<uintptr_t>(discard_sc_ptr), discard_sc_bytes);
        }
    }
    const int eff_grid = (d_barrier_ctr == nullptr || grid_ctas <= 1) ? 1 : grid_ctas;
    rt_tp2_promote_staging_to_resident_kernel<<<eff_grid, 256, 0, stream>>>(
        doorbell, d_req_seq_state, d_wait_required, d_fault_out,
        hot_slot_ptrs, cold_staging_ptrs, d_barrier_ctr,
        layer, copy_bytes, hot_slot_ids, cold_staging_slots,
        d_cold_eids, d_num_cold,
        act_r.begin_addr, act_r.num_lines,
        sc_r.begin_addr, sc_r.num_lines, early_w13, d_orders);
    return cudaPeekAtLastError();
}

// `d_pool_used`: one device word that no other work in flight uses.
inline cudaError_t launch_tp2_fill_resident_slot(
    uint8_t* dst_ref, const uint8_t* src, size_t blob_bytes, uint32_t* d_pool_used, uint32_t* d_fault_out,
    int sm_count, cudaStream_t stream
) noexcept {
    const cudaError_t err = cudaMemsetAsync(d_pool_used, 0, sizeof(uint32_t), stream);
    if (err != cudaSuccess) return err;
    rt_tp2_fill_resident_slot_kernel<<<sm_count > 0 ? sm_count : 48, 256, 0, stream>>>(
        dst_ref, src, blob_bytes, d_pool_used, d_fault_out);
    return cudaPeekAtLastError();
}

inline cudaError_t launch_tp2_prefill_patch_expert_tables(
    const uint8_t* const* hot_w1_ptrs,
    const uint8_t* const* hot_s1_ptrs,
    const uint32_t* const* hot_s1_offs,
    const uint8_t* const* hot_w3_ptrs,
    const uint8_t* const* hot_s3_ptrs,
    const uint32_t* const* hot_s3_offs,
    const uint8_t* const* hot_w2_ptrs,
    const uint8_t* const* hot_s2_ptrs,
    const uint32_t* const* hot_s2_offs,
    const CUtensorMap* hot_w1_p24d_tmaps,
    const CUtensorMap* hot_w3_p24d_tmaps,
    const CUtensorMap* hot_w1_pipe_tmaps,
    const CUtensorMap* hot_w3_pipe_tmaps,
    const uint8_t* const* cold_slot_ptrs,
    const int32_t* cold_slot_idx,
    const Tp2PhysicalSlotTmaBank* slot_bank,
    const uint8_t** eff_w1_ptrs,
    const uint8_t** eff_s1_ptrs,
    const uint32_t** eff_s1_offs,
    const uint8_t** eff_w3_ptrs,
    const uint8_t** eff_s3_ptrs,
    const uint32_t** eff_s3_offs,
    const uint8_t** eff_w2_ptrs,
    const uint8_t** eff_s2_ptrs,
    const uint32_t** eff_s2_offs,
    CUtensorMap* eff_w1_p24d_tmaps,
    CUtensorMap* eff_w3_p24d_tmaps,
    CUtensorMap* eff_w1_pipe_tmaps,
    CUtensorMap* eff_w3_pipe_tmaps,
    int inter_rank,
    cudaStream_t stream
) noexcept {
    if (!offload_width_supported(inter_rank)) return cudaErrorInvalidValue;
    const OffloadBlobOffsets blob_offs = make_offload_blob_offsets(inter_rank);
    rt_tp2_prefill_patch_expert_tables_kernel<<<1, 256, 0, stream>>>(
        hot_w1_ptrs, hot_s1_ptrs, hot_s1_offs,
        hot_w3_ptrs, hot_s3_ptrs, hot_s3_offs,
        hot_w2_ptrs, hot_s2_ptrs, hot_s2_offs,
        hot_w1_p24d_tmaps, hot_w3_p24d_tmaps, hot_w1_pipe_tmaps, hot_w3_pipe_tmaps,
        cold_slot_ptrs, cold_slot_idx,
        slot_bank ? slot_bank->d_w1_p24d : nullptr,
        slot_bank ? slot_bank->d_w3_p24d : nullptr,
        slot_bank ? slot_bank->d_w1_pipe : nullptr,
        slot_bank ? slot_bank->d_w3_pipe : nullptr,
        slot_bank ? slot_bank->num_slots : 0,
        eff_w1_ptrs, eff_s1_ptrs, eff_s1_offs,
        eff_w3_ptrs, eff_s3_ptrs, eff_s3_offs,
        eff_w2_ptrs, eff_s2_ptrs, eff_s2_offs,
        eff_w1_p24d_tmaps, eff_w3_p24d_tmaps, eff_w1_pipe_tmaps, eff_w3_pipe_tmaps,
        blob_offs);
    return cudaPeekAtLastError();
}

#endif // __CUDACC__

} // namespace ds41::tp2_split_moe
