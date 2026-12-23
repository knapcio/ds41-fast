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
#include "ds41_tp2_doorbell_abi.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef __CUDACC__
#include "ds41_decode_moe_opt.cuh"
#include "ds41_prefill_tma.cuh"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

namespace ds41::tp2_split_moe {

// ============================================================================
// 1. TP=2 Streaming Expert Record Geometry & VMM Slab Constants (Host + Device)
// ============================================================================
inline constexpr int kTp2Hidden          = ds41::kHiddenSize;            // 5120
inline constexpr int kTp2InterRank       = ds41::moe_w2::kTp2InterPerRank; // 1152
inline constexpr int kTp2TopK            = ds41::kTopK;                  // 6
inline constexpr int kTp2NumExperts      = ds41::kNumRoutedExperts;      // 384
inline constexpr int kTp2BitmapWords     = (kTp2NumExperts + 63) / 64;   // 6 uint64_t = 384 bits
inline constexpr int kTp2KBlksH          = kTp2Hidden / 32;              // 160
inline constexpr int kTp2KBlksI          = kTp2InterRank / 32;           // 36
inline constexpr int kTp2ChunkDim        = 576;
inline constexpr int kTp2ChunkBlks       = 18;

// Exact byte sizes of one TP=2 (`H=5120, I_rank=1152`) MXFP4 + raw UE8M0 expert.
inline constexpr size_t kTp2W1Bytes        = static_cast<size_t>(kTp2InterRank) * (kTp2Hidden / 2); // 2,949,120 B
inline constexpr size_t kTp2W3Bytes        = kTp2W1Bytes;                                            // 2,949,120 B
inline constexpr size_t kTp2W2Bytes        = static_cast<size_t>(kTp2Hidden) * (kTp2InterRank / 2); // 2,949,120 B
inline constexpr size_t kTp2S1Bytes        = static_cast<size_t>(kTp2InterRank) * kTp2KBlksH;       //   184,320 B
inline constexpr size_t kTp2S3Bytes        = kTp2S1Bytes;                                            //   184,320 B
inline constexpr size_t kTp2S2Bytes        = static_cast<size_t>(kTp2Hidden) * kTp2KBlksI;          //   184,320 B

// Role-Major W13/W2 offsets inside a physical 9.000 MiB streaming slot:
//   W13 (6.000 MiB = 48 x 128 KiB = 6 x 8 SQEs): [W1, W3, S1, S3, 24 KiB zero pad]
//   W2  (3.000 MiB = 24 x 128 KiB = 3 x 8 SQEs): [W2, S2, 12 KiB zero tail pad]
inline constexpr size_t kTp2OffW1          = 0u;
inline constexpr size_t kTp2OffW3          = kTp2OffW1 + kTp2W1Bytes;    // 2,949,120 B (64 KiB TMA)
inline constexpr size_t kTp2OffS1          = kTp2OffW3 + kTp2W3Bytes;    // 5,898,240 B (64 KiB / 4 KiB)
inline constexpr size_t kTp2OffS3          = kTp2OffS1 + kTp2S1Bytes;    // 6,082,560 B (4 KiB)
inline constexpr size_t kTp2W13BlockBytes  = 6u * 1024u * 1024u;         // 6,291,456 B (6.000 MiB)
inline constexpr size_t kTp2W13PadBytes    = kTp2W13BlockBytes - (kTp2OffS3 + kTp2S3Bytes); // 24,576 B
inline constexpr size_t kTp2OffW2          = kTp2W13BlockBytes;          // 6,291,456 B (1 MiB / 64 KiB TMA)
inline constexpr size_t kTp2OffS2          = kTp2OffW2 + kTp2W2Bytes;    // 9,240,576 B (64 KiB / 4 KiB)
inline constexpr size_t kTp2RawRecordBytes = kTp2OffS2 + kTp2S2Bytes;    // 9,424,896 B (Role-Major payload)

// Padded physical slot stride: 9.000 MiB = 72 x 128 KiB = 9 x (8 x 128 KiB) mod-8 IRQ-coalesced.
inline constexpr size_t kTp2NvmeMdtsBytes   = 128u * 1024u;
inline constexpr size_t kTp2SlotStrideBytes = 9u * 1024u * 1024u;        // 9,437,184 B
inline constexpr size_t kTp2SlotPadBytes    = kTp2SlotStrideBytes - kTp2RawRecordBytes; // 12,288 B
inline constexpr int    kTp2MdtsChunksPerSlot = static_cast<int>(kTp2SlotStrideBytes / kTp2NvmeMdtsBytes); // 72

// Slab split cap: 112 slots x 9 MiB = 1,008 MiB < 1 GiB (4 slabs cover all 384 experts/layer).
inline constexpr int    kTp2SlabSplitSlots  = 112;
inline constexpr int    kTp2SlabsPerLayer   = (kTp2NumExperts + kTp2SlabSplitSlots - 1) / kTp2SlabSplitSlots; // 4
inline constexpr size_t kTp2MaxSlabBytes    = static_cast<size_t>(kTp2SlabSplitSlots) * kTp2SlotStrideBytes;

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

// ============================================================================
// 3. SMEM Budget & Occupancy Verification Constants (Host-Testable!)
// ============================================================================
struct Tp2SplitSmemBudget {
    static constexpr size_t kGb10SmemPerSm = 100u * 1024u; // 102,400 B usable SMEM/SM
    static constexpr size_t kThreeCtaCap   = 32u * 1024u;  // 32,768 B -> >= 3 CTAs/SM
    static constexpr size_t kOneCtaCap     = 99u * 1024u;  // 101,376 B -> 1 CTA/SM

    // Decode W1+W3 indirect kernel (`M_TILE=8`, `smA[8][32]` + `smW1[32][16]` + `smW3[32][16]` + meta)
    static constexpr size_t kDecodeW1W3SmemBytes =
        (8u * 32u + 32u * 16u + 32u * 16u) * 16u + 8u * 4u * 4u + 8u * 8u + 4u; // 20,676 B -> 4 CTAs/SM

    // Decode W2 partials kernel (`K_DIM=1152`, `K_CHUNK=576`, `Geom<1152>`)
    static constexpr size_t kDecodeW2Sub1SmemBytes = ds41::moe_w2::Geom<kTp2InterRank>::smem_bytes(16); // 21,652 B
    static constexpr size_t kDecodeW2Sub2SmemBytes = ds41::moe_w2::Geom<kTp2InterRank>::smem_bytes(32); // 32,292 B

    static constexpr int kDecodeW1W3CtasPerSm = 4;
    static constexpr int kDecodeW2Sub1CtasPerSm = ds41::moe_w2::Geom<kTp2InterRank>::kCtasSub1; // 4
    static constexpr int kDecodeW2Sub2CtasPerSm = ds41::moe_w2::Geom<kTp2InterRank>::kCtasSub2; // 3
};

static_assert(Tp2SplitSmemBudget::kDecodeW1W3SmemBytes <= Tp2SplitSmemBudget::kThreeCtaCap);
static_assert(Tp2SplitSmemBudget::kDecodeW2Sub1SmemBytes <= Tp2SplitSmemBudget::kThreeCtaCap);
static_assert(Tp2SplitSmemBudget::kDecodeW2Sub2SmemBytes <= Tp2SplitSmemBudget::kThreeCtaCap);
static_assert(Tp2SplitSmemBudget::kDecodeW1W3SmemBytes * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm <=
              Tp2SplitSmemBudget::kGb10SmemPerSm);
static_assert(Tp2SplitSmemBudget::kDecodeW2Sub1SmemBytes * Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm <=
              Tp2SplitSmemBudget::kGb10SmemPerSm);
static_assert(Tp2SplitSmemBudget::kDecodeW2Sub2SmemBytes * Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm <=
              Tp2SplitSmemBudget::kGb10SmemPerSm);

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
    const bool* cold_slot_loaded = nullptr
) {
    Tp2SplitScheduleHost out{};
    out.tok_cold_mask.assign(static_cast<size_t>(M > 0 ? M : 0), 0u);
    for (int ei = 0; ei < n_act; ++ei) {
        const int e = active_exp[ei];
        if (e < 0 || e >= kTp2NumExperts) continue;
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
// Fail-closed: when `fault != kTp2FaultNone`, zeros `moe_out` instead of summing stale partials.
inline void canonical_combine_f32_host(
    const float* shared_out, // [M, H] (nullable)
    const float* partials,   // [M * kTp2TopK, H] indexed by (tok * kTp2TopK + slot)
    float* moe_out,          // [M, H]
    int M,
    int H,
    uint32_t fault = kTp2FaultNone
) noexcept {
    if (M <= 0 || H <= 0) return;
    if (fault != kTp2FaultNone) {
        std::memset(moe_out, 0, static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(float));
        return;
    }
    for (int tok = 0; tok < M; ++tok) {
        const size_t row_off = static_cast<size_t>(tok) * static_cast<size_t>(H);
        const size_t pbase = static_cast<size_t>(tok) * static_cast<size_t>(kTp2TopK);
        for (int col = 0; col < H; ++col) {
            float acc = shared_out ? shared_out[row_off + static_cast<size_t>(col)] : 0.0f;
            for (int s = 0; s < kTp2TopK; ++s) {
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

// Host reference mirroring `ds41::decode_moe_opt::detail::decode_row_scales_36_chunk` bit-for-bit.
inline void decode_row_scales_36_chunk_host(
    const uint8_t* s2_e,
    const uint32_t* o2_e,
    int gn,
    int N,
    int kc,
    uint32_t out[5]
) noexcept {
    for (int i = 0; i < 5; ++i) out[i] = 0x7F7F7F7Fu;
    if (gn < 0 || gn >= N || (kc != 0 && kc != 1)) return;
    const int blk_off = kc * 18;
    auto ld_u32 = [](const uint8_t* p) -> uint32_t {
        return static_cast<uint32_t>(p[0])
             | (static_cast<uint32_t>(p[1]) << 8)
             | (static_cast<uint32_t>(p[2]) << 16)
             | (static_cast<uint32_t>(p[3]) << 24);
    };
    if (o2_e == nullptr) {
        const uint8_t* p = s2_e + static_cast<size_t>(gn) * 36u + static_cast<size_t>(blk_off);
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
        const uint64_t bits = static_cast<uint64_t>(sp[2])
                            | (static_cast<uint64_t>(sp[3]) << 8)
                            | (static_cast<uint64_t>(sp[4]) << 16)
                            | (static_cast<uint64_t>(sp[5]) << 24)
                            | (static_cast<uint64_t>(sp[6]) << 32);
        const uint32_t cb = static_cast<uint32_t>((bits >> blk_off) & 0x3FFFFu);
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
        auto p4_2 = [&](uint32_t byte) -> uint32_t {
            return (base + ((byte >> 0) & 3u)) | ((base + ((byte >> 2) & 3u)) << 8)
                 | ((base + ((byte >> 4) & 3u)) << 16) | ((base + ((byte >> 6) & 3u)) << 24);
        };
        if (kc == 0) {
            out[0] = p4_2(sp[2]);
            out[1] = p4_2(sp[3]);
            out[2] = p4_2(sp[4]);
            out[3] = p4_2(sp[5]);
            const uint32_t b4 = sp[6];
            out[4] = (base + (b4 & 3u)) | ((base + ((b4 >> 2) & 3u)) << 8) | 0x7F7F0000u;
        } else {
            const uint64_t hi = (static_cast<uint64_t>(sp[6]) >> 4)
                              | (static_cast<uint64_t>(sp[7]) << 4)
                              | (static_cast<uint64_t>(sp[8]) << 12)
                              | (static_cast<uint64_t>(sp[9]) << 20)
                              | (static_cast<uint64_t>(sp[10]) << 28);
            out[0] = p4_2(static_cast<uint32_t>(hi >> 0));
            out[1] = p4_2(static_cast<uint32_t>(hi >> 8));
            out[2] = p4_2(static_cast<uint32_t>(hi >> 16));
            out[3] = p4_2(static_cast<uint32_t>(hi >> 24));
            out[4] = (base + static_cast<uint32_t>((hi >> 32) & 3u))
                   | ((base + static_cast<uint32_t>((hi >> 34) & 3u)) << 8)
                   | 0x7F7F0000u;
        }
    } else {
        const uint8_t* p = sp + 1 + blk_off;
        out[0] = ld_u32(p + 0);
        out[1] = ld_u32(p + 4);
        out[2] = ld_u32(p + 8);
        out[3] = ld_u32(p + 12);
        out[4] = static_cast<uint32_t>(p[16]) | (static_cast<uint32_t>(p[17]) << 8) | 0x7F7F0000u;
    }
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
              int H = kTp2Hidden, int I_rank = kTp2InterRank) noexcept {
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

        std::vector<CUtensorMap> h_w1_p24d(static_cast<size_t>(count));
        std::vector<CUtensorMap> h_w3_p24d(static_cast<size_t>(count));
        std::vector<CUtensorMap> h_w1_pipe(static_cast<size_t>(count));
        std::vector<CUtensorMap> h_w3_pipe(static_cast<size_t>(count));
        for (int s = 0; s < count; ++s) {
            const uint8_t* base = slot_bases[s];
            if (!base) return false;
            const void* p_w1 = base + kTp2OffW1;
            const void* p_w3 = base + kTp2OffW3;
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
    uint32_t max_backpressure_spins = 200000000u
) {
    const int tid = static_cast<int>(threadIdx.x);
    if (d_work_ctrs != nullptr && tid < 4) {
        d_work_ctrs[tid] = 0u;
    }
    if (d_tok_cold_mask != nullptr) {
        for (int tok = tid; tok < M; tok += 256) {
            d_tok_cold_mask[tok] = 0u;
        }
    }

    __shared__ uint64_t sm_hot_bm[kTp2BitmapWords];
    __shared__ uint64_t sm_cold_bm[kTp2BitmapWords];
    __shared__ int32_t  sm_n_cold;

    if (tid < kTp2BitmapWords) {
        sm_hot_bm[tid] = 0ull;
        sm_cold_bm[tid] = 0ull;
    }
    __syncthreads();

    const int raw_n_act = *d_num_active;
    const int n_act = (raw_n_act < 0) ? 0 : (raw_n_act > kTp2NumExperts ? kTp2NumExperts : raw_n_act);

    // Thread 0 performs canonical single-pass order-preserving partition (n_act <= 384 -> ~1.2 us).
    if (tid == 0) {
        int nh = 0;
        int nc = 0;
        int nm = 0;
        for (int ei = 0; ei < n_act; ++ei) {
            const int e = active_exp[ei];
            if (e < 0 || e >= kTp2NumExperts) continue;
            const int w = e >> 6;
            const uint64_t bit = 1ull << (e & 63);
            const uint8_t* hptr = (hot_w2_ptrs != nullptr)
                ? detail::ld_acquire_sys_ptr(hot_w2_ptrs + e)
                : nullptr;
            if (hptr != nullptr) {
                d_hot_ei_map[nh++] = ei;
                sm_hot_bm[w] |= bit;
            } else {
                d_cold_ei_map[nc] = ei;
                d_cold_eids[nc]   = e;
                ++nc;
                sm_cold_bm[w] |= bit;
                const uint8_t* staged = (cold_slot_ptrs != nullptr)
                    ? detail::ld_acquire_sys_ptr(cold_slot_ptrs + e)
                    : nullptr;
                if (staged == nullptr) ++nm;
            }
        }
        sm_n_cold = nc;
        *d_num_hot = nh;
        *d_num_cold = nc;
        if (d_num_nvme_misses != nullptr) *d_num_nvme_misses = nm;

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
                slot.step_id         = step_id;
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
                slot.gen_seq         = static_cast<uint32_t>(step_id);
                #pragma unroll
                for (int w = 0; w < kTp2BitmapWords; ++w) {
                    slot.hot_bm[w]  = sm_hot_bm[w];
                    slot.cold_bm[w] = sm_cold_bm[w];
                }
                detail::fence_acq_rel_sys();
                detail::st_release_sys_u64(&doorbell->req_seq, next_seq);
            }
        }
    }
    __syncthreads();

    // Populate optional per-token cold bitmask in parallel across 256 threads.
    if (d_tok_cold_mask != nullptr && sm_n_cold > 0) {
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
    uint32_t* __restrict__ d_ring_fault = nullptr
) {
    if (threadIdx.x != 0) return;

    auto fail_closed = [&](uint32_t f) {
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
            return;
        }
    }

    // All-hot / no-wait path: still check sticky doorbell fault before Phase C.
    if (d_wait_required != nullptr && *d_wait_required == 0u) {
        if (doorbell != nullptr) {
            const uint32_t f = detail::ld_acquire_sys_u32(&doorbell->fault);
            if (f != kTp2FaultNone) {
                fail_closed(f);
            }
        }
        return;
    }

    if (doorbell == nullptr) {
        fail_closed(kTp2FaultInvalid);
        return;
    }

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
    uint32_t* __restrict__ d_ring_fault = nullptr
) {
    if (threadIdx.x != 0) return;

    auto fail_closed = [&](uint32_t f) {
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
            return;
        }
    }

    if (d_wait_required != nullptr && *d_wait_required == 0u) {
        if (doorbell != nullptr) {
            const uint32_t f = detail::ld_acquire_sys_u32(&doorbell->fault);
            if (f != kTp2FaultNone) {
                fail_closed(f);
            }
        }
        return;
    }

    if (doorbell == nullptr) {
        fail_closed(kTp2FaultInvalid);
        return;
    }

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

// ============================================================================
// 9. Split-Dispatch Decode W1+W3+SwiGLU+MXFP8 Quant Kernel (Hot OR Cold!)
//    - `INDIRECT_SLOTS = false`: Phase A hot `cudaMalloc` experts (`w1/w3_ptrs[e]`).
//    - `INDIRECT_SLOTS = true` : Phase B cold `HOST_NUMA` VMM slots (or
//      uniform 9.000 MiB hot slots) via `ld.acquire.sys.global.u64` on
//      `cold_slot_ptrs[e]` + `kTp2OffW1/W3/S1/S3`.
//    - Writes canonical CSR `act_fp8`/`act_scale` rows at original `p0..p1-1`.
//    - 20.7 KiB SMEM -> 4 CTAs/SM, 0 spills, 0-ULP bit-exact to `ds41_decode_moe_opt`!
// ============================================================================
template <bool INDIRECT_SLOTS>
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
    const uint8_t* const* __restrict__ cold_slot_ptrs, // [384], read via ld.acquire.sys.global.u64
    uint8_t* __restrict__ act_fp8_out,                // [M*6, N]
    uint8_t* __restrict__ act_sc_out,                 // [M*6, N/32]
    int K,
    int N,
    uint32_t* __restrict__ work_ctr                   // [1] (nullable)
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

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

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
        if (n_tile >= N) continue;

        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t*  w1_e = nullptr;
        const uint8_t*  s1_e = nullptr;
        const uint32_t* o1_e = nullptr;
        const uint8_t*  w3_e = nullptr;
        const uint8_t*  s3_e = nullptr;
        const uint32_t* o3_e = nullptr;

        if constexpr (INDIRECT_SLOTS) {
            const uint8_t* slot_base = detail::ld_acquire_sys_ptr(cold_slot_ptrs + e);
            if (slot_base == nullptr) continue; // fail-closed guard
            w1_e = slot_base + kTp2OffW1;
            w3_e = slot_base + kTp2OffW3;
            s1_e = slot_base + kTp2OffS1;
            s3_e = slot_base + kTp2OffS3;
            o1_e = nullptr;
            o3_e = nullptr;
        } else {
            w1_e = w1_ptrs[e];
            s1_e = s1_ptrs[e];
            o1_e = s1_offs ? s1_offs[e] : nullptr;
            w3_e = w3_ptrs[e];
            s3_e = s3_ptrs[e];
            o3_e = s3_offs ? s3_offs[e] : nullptr;
            if (w1_e == nullptr || w3_e == nullptr) continue;
        }

        const int gn_g = n_tile + col_w;
        const bool gn_g_valid = (gn_g < N);
        const uint8_t* sp1_row = nullptr;
        const uint8_t* sp3_row = nullptr;
        uint8_t mode1_row = 255u, base1_row = 0u;
        uint8_t mode3_row = 255u, base3_row = 0u;
        if (gn_g_valid) {
            if (o1_e != nullptr) {
                sp1_row   = s1_e + __ldg(o1_e + gn_g);
                mode1_row = __ldg(sp1_row);
                if (mode1_row == 1u || mode1_row == 2u) base1_row = __ldg(sp1_row + 1);
            } else {
                sp1_row = s1_e + static_cast<size_t>(gn_g) * k_blocks;
            }
            if (o3_e != nullptr) {
                sp3_row   = s3_e + __ldg(o3_e + gn_g);
                mode3_row = __ldg(sp3_row);
                if (mode3_row == 1u || mode3_row == 2u) base3_row = __ldg(sp3_row + 1);
            } else {
                sp3_row = s3_e + static_cast<size_t>(gn_g) * k_blocks;
            }
        }

        const int warp_n_base = n_tile + warp_id * 8;
        const uint4* w1_warp = reinterpret_cast<const uint4*>(w1_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const uint4* w3_warp = reinterpret_cast<const uint4*>(w3_e + static_cast<size_t>(warp_n_base) * (K >> 1));
        const bool warp_full8 = (warp_n_base + 8 <= N);

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid = min(M_TILE, m_cnt - m_off);
            // Tag all cold/streamed HOST_NUMA loads unconditionally with L2::evict_first
            // so one-shot cold experts never evict hot cudaMalloc experts out of GB10 24 MiB L2.
            const uint64_t w_pol = INDIRECT_SLOTS ? ef : ((m_off + M_TILE >= m_cnt) ? ef : el);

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
                    ? read_4sc_hoisted(sp1_row, mode1_row, base1_row, kb0 + t * 4, k_blocks) : 0x7F7F7F7Fu;
                const uint32_t my_sf3 = gn_g_valid
                    ? read_4sc_hoisted(sp3_row, mode3_row, base3_row, kb0 + t * 4, k_blocks) : 0x7F7F7F7Fu;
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
// 10. Split-Dispatch Width-1152 W2 Disjoint-Partials Kernel (Hot OR Cold!)
//     - HARD 0-ULP INVARIANT: Writes ONLY to disjoint
//       `d_partials[(tok * kTp2TopK + slot) * N + col]` — NEVER `d_moe_out`!
//     - Uses `K_CHUNK = 576` (2 chunks x 18 blocks) in strict ascending `k=0..35`
//       order, keeping SMEM `<= 32 KiB` (`4 CTAs/SM` @ M16, `3 CTAs/SM` @ M32).
//     - `INDIRECT_SLOTS = false`: reads hot `cudaMalloc` `w2_ptrs[e]`/`s2_ptrs[e]`/`s2_offs[e]`.
//     - `INDIRECT_SLOTS = true` : reads cold `HOST_NUMA` VMM (or uniform 9.000 MiB
//       hot slots) via `ld.acquire.sys.global.u64` on `cold_slot_ptrs[e] + kTp2OffW2/S2`
//       directly (ZERO staging copy!).
// ============================================================================
template <int M_SUB, bool INDIRECT_SLOTS>
__global__ __launch_bounds__(128, M_SUB == 1 ? 4 : 3)
void rt_tp2_split_w2_partials_kernel(
    const uint8_t* __restrict__ act_fp8,             // [M*6, 1152]
    const uint8_t* __restrict__ act_scale,           // [M*6, 36]
    const int32_t* __restrict__ expert_offs,         // [n_act + 1]
    const int32_t* __restrict__ active_exp,          // [n_act]
    const int32_t* __restrict__ ei_map,              // [num_subset] (hot or cold canonical ei)
    const int32_t* __restrict__ d_num_subset,        // [1]
    const uint8_t* const* __restrict__ w2_ptrs,      // hot `cudaMalloc` W2 table (nullable if INDIRECT_SLOTS)
    const uint8_t* const* __restrict__ s2_ptrs,      // hot `cudaMalloc` S2 table
    const uint32_t* const* __restrict__ s2_offs,     // hot hybrid scale offsets (nullable for raw UE8M0)
    const uint8_t* const* __restrict__ cold_slot_ptrs, // [384] HOST_NUMA slot bases (INDIRECT_SLOTS)
    const int32_t* __restrict__ expert_rows,         // [M*6]
    const uint8_t* __restrict__ pair_slot,           // [M*6] in {0..5}
    float* __restrict__ d_partials,                  // [M * 6, N] indexed by (tok * 6 + slot)
    int N,
    uint32_t* __restrict__ work_ctr                  // [1] (nullable)
) {
    static_assert(M_SUB == 1 || M_SUB == 2);
    using namespace ds41::decode_moe_opt::detail;
    constexpr int K_DIM        = kTp2InterRank; // 1152
    constexpr int K_BLKS       = kTp2KBlksI;    // 36
    constexpr int CHUNK_DIM    = kTp2ChunkDim;  // 576
    constexpr int CHUNK_BLKS   = kTp2ChunkBlks; // 18
    constexpr int CHUNK_U4     = 36;
    constexpr int M_TILE       = M_SUB * 16;
    constexpr int N_LOOPS      = 2;
    constexpr int N_CTA        = 64;
    constexpr int W2_ROW_BYTES = K_DIM >> 1;    // 576 B = 36 uint4/row

    const int n_sub = *d_num_subset;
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

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();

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
        if (n_cta_base >= N) continue;

        const int ei    = (ei_map != nullptr) ? __ldg(ei_map + sub_idx) : sub_idx;
        const int p0    = expert_offs[ei];
        const int p1    = expert_offs[ei + 1];
        const int m_cnt = p1 - p0;
        if (m_cnt <= 0) continue;

        const int e = active_exp[ei];
        const uint8_t*  w2_e = nullptr;
        const uint8_t*  s2_e = nullptr;
        const uint32_t* o2_e = nullptr;
        if constexpr (INDIRECT_SLOTS) {
            const uint8_t* slot_base = detail::ld_acquire_sys_ptr(cold_slot_ptrs + e);
            if (slot_base == nullptr) continue; // fail-closed guard
            w2_e = slot_base + kTp2OffW2;
            s2_e = slot_base + kTp2OffS2;
            o2_e = nullptr;
        } else {
            w2_e = w2_ptrs[e];
            s2_e = s2_ptrs[e];
            o2_e = s2_offs ? s2_offs[e] : nullptr;
            if (w2_e == nullptr) continue;
        }

        const int num_nl = min(N_LOOPS, (N - n_cta_base + 31) >> 5);

        for (int m_off = 0; m_off < m_cnt; m_off += M_TILE) {
            const int m_valid   = min(M_TILE, m_cnt - m_off);
            const int m_sub_act = (m_valid + 15) >> 4;
            const bool half_m   = (m_valid <= 8);
            const uint64_t w_pol = INDIRECT_SLOTS ? ef : ((m_off + M_TILE >= m_cnt) ? ef : el);

            if (tid < m_valid) {
                sm_tok[tid]  = __ldg(expert_rows + p0 + m_off + tid);
                sm_slot[tid] = __ldg(pair_slot   + p0 + m_off + tid);
            }

            auto issue_nl_chunk = [&](int nl_idx, int kc, uint4 wreg[5]) {
                const int n_tile = n_cta_base + nl_idx * 32;
                const uint4* w2_tile_u4 = reinterpret_cast<const uint4*>(
                    w2_e + static_cast<size_t>(n_tile) * W2_ROW_BYTES);
                const bool full32 = (n_tile + 32 <= N);
                #pragma unroll
                for (int it = 0; it < 5; ++it) {
                    const int u = it * 128 + tid;
                    if (it < 4 || u < 576) {
                        const int r  = (u * 3641) >> 16;
                        const int kb = u - r * CHUNK_BLKS;
                        wreg[it] = (full32 || (n_tile + r < N))
                            ? ld_u4_l1na_pol(w2_tile_u4 + r * 36 + kc * CHUNK_BLKS + kb, w_pol)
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
            for (int kc = 0; kc < 2; ++kc) {
                if (kc > 0) __syncthreads();

                if (tid < N_CTA) {
                    uint32_t w0, w1, w2, w3, w4;
                    decode_row_scales_36_chunk(s2_e, o2_e, n_cta_base + tid, N, kc, w0, w1, w2, w3, w4);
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
                    if (nl + 1 < num_nl) issue_nl_chunk(nl + 1, kc, wreg);
                    else if (kc == 0)    issue_nl_chunk(0, 1, wreg);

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

// ============================================================================
// 11. Phase C: ONE Canonical Ascending-Slot FP32 Combine (`0-ULP` Guaranteed!)
//     Folds `d_shared_out` + `d_partials[(tok*6 + 0..5)]` in strict ascending
//     order via `__fadd_rn` into `d_moe_out`, optionally discarding dead L2
//     lines of `d_partials` to avoid DRAM writeback.
//     Fail-closed: when `d_fault_out != nullptr && *d_fault_out != 0`, zeros
//     `d_moe_out` instead of summing stale cross-request cold partials!
// ============================================================================
static __global__ void rt_tp2_canonical_combine_f32_kernel(
    const float* __restrict__ d_shared_out, // [M, H] (nullable)
    float* __restrict__ d_partials,         // [M * 6, H]
    float* __restrict__ d_moe_out,          // [M, H]
    int M,
    int H,
    bool discard_partials_l2,
    const uint32_t* __restrict__ d_fault_out = nullptr
) {
    using namespace ds41::decode_moe_opt::detail;
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int col = static_cast<int>(blockIdx.x) * 128 + lane * 4;
    if (tok >= M || col >= H) return;

    const size_t row_off = static_cast<size_t>(tok) * static_cast<size_t>(H) + static_cast<size_t>(col);
    if (d_fault_out != nullptr && detail::ld_acquire_sys_u32(d_fault_out) != kTp2FaultNone) {
        if (col + 3 < H) {
            *reinterpret_cast<float4*>(d_moe_out + row_off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            for (int c = col; c < H && c < col + 4; ++c) {
                d_moe_out[static_cast<size_t>(tok) * static_cast<size_t>(H) + static_cast<size_t>(c)] = 0.0f;
            }
        }
        return;
    }

    const uint64_t ef = evict_first_pol();
    const uint64_t el = evict_last_pol();
    const size_t pbase   = static_cast<size_t>(tok) * static_cast<size_t>(kTp2TopK);

    if (col + 3 < H) {
        float4 acc = (d_shared_out != nullptr)
            ? __ldg(reinterpret_cast<const float4*>(d_shared_out + row_off))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < kTp2TopK; ++s) {
            const float4 pv = ld_f4_cg_pol(
                reinterpret_cast<const float4*>(d_partials + (pbase + static_cast<size_t>(s)) * H + col), ef);
            acc.x = __fadd_rn(acc.x, pv.x);
            acc.y = __fadd_rn(acc.y, pv.y);
            acc.z = __fadd_rn(acc.z, pv.z);
            acc.w = __fadd_rn(acc.w, pv.w);
        }
        st_f4_pol(reinterpret_cast<float4*>(d_moe_out + row_off), acc, el);

        // Discard 128B L2 lines of dead partials (each 8 consecutive lanes = 32 floats = 128 B).
        if (discard_partials_l2 && (lane & 7) == 0 && (col + 31) < H) {
            __syncwarp();
            #pragma unroll
            for (int s = 0; s < kTp2TopK; ++s) {
                detail::discard_l2_128b(d_partials + (pbase + static_cast<size_t>(s)) * H + col);
            }
        }
    } else {
        for (int c = col; c < H && c < col + 4; ++c) {
            const size_t off = static_cast<size_t>(tok) * H + c;
            float acc = (d_shared_out != nullptr) ? __ldg(d_shared_out + off) : 0.0f;
            #pragma unroll
            for (int s = 0; s < kTp2TopK; ++s) {
                acc = __fadd_rn(acc, d_partials[(pbase + static_cast<size_t>(s)) * H + c]);
            }
            d_moe_out[off] = acc;
        }
    }
}

// ============================================================================
// 11B. Mode A In-Graph GPU D2D Promotion & Transient Staging-Slot Release
//      - Copies `doorbell->out_promotions[0..out_num_promotions-1]` from
//        `HOST_NUMA` staging into `cudaMalloc` resident victim slots via
//        vectorized `uint4` GPU D2D transfers (NEVER CPU `memcpy` on device mem!).
//      - Final arriving CTA (self-resetting `d_barrier_ctr` for CUDA Graphs):
//          1. Publishes `hot_slot_ptrs[e] = dst_resident_ptr` (`st.release.sys`).
//          2. Clears transient `cold_staging_ptrs[0..383] = nullptr` (`st.release.sys`).
//          3. Executes `fence.acq_rel.sys` + publishes `doorbell->promo_done_seq = target`
//             so the CPU proxy never wraps staging slots over live GPU reads!
// ============================================================================
static __global__ void rt_tp2_promote_staging_to_resident_kernel(
    Tp2DoorbellAbi* __restrict__ doorbell,
    const uint64_t* __restrict__ d_req_seq_state,
    const uint32_t* __restrict__ d_wait_required,
    const uint32_t* __restrict__ d_fault_out,
    const uint8_t** __restrict__ hot_slot_ptrs,       // [384] for `layer` (nullable in Mode B)
    const uint8_t** __restrict__ cold_staging_ptrs,   // [384] for `layer` (nullable)
    uint32_t* __restrict__ d_barrier_ctr,             // [1] zero-init once, self-resetting (nullable -> 1 CTA)
    uint32_t layer,
    size_t copy_bytes = kTp2SlotStrideBytes,
    int32_t* __restrict__ hot_slot_ids = nullptr,     // [384] optional diagnostic mirror
    int32_t* __restrict__ cold_staging_slots = nullptr // [384] optional diagnostic mirror
) {
    if (doorbell == nullptr) return;
    if (d_wait_required != nullptr && *d_wait_required == 0u) return;

    const uint64_t target = (d_req_seq_state != nullptr)
        ? *d_req_seq_state
        : detail::ld_acquire_sys_u64(&doorbell->req_seq);
    const bool faulted =
        (d_fault_out != nullptr && detail::ld_acquire_sys_u32(d_fault_out) != kTp2FaultNone) ||
        (detail::ld_acquire_sys_u32(&doorbell->fault) != kTp2FaultNone);

    uint32_t n_promos = 0u;
    if (!faulted && detail::ld_acquire_sys_u64(&doorbell->out_promo_seq) == target) {
        const uint32_t raw_np = detail::ld_acquire_sys_u32(&doorbell->out_num_promotions);
        n_promos = (raw_np > ds41::tp2::kTp2DoorbellMaxPromotions)
            ? ds41::tp2::kTp2DoorbellMaxPromotions
            : raw_np;
    }

    const size_t global_tid    = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                                 static_cast<size_t>(threadIdx.x);
    const size_t global_stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
    const size_t n_u4          = copy_bytes >> 4;
    const size_t tail_off      = n_u4 << 4;

    for (uint32_t i = 0u; i < n_promos; ++i) {
        const Tp2PromotionRecord& pr = doorbell->out_promotions[i];
        if (pr.layer != layer || pr.expert_id >= kTp2NumExperts ||
            pr.src_staging_ptr == nullptr || pr.dst_resident_ptr == nullptr) {
            continue;
        }
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(pr.src_staging_ptr) |
                                 reinterpret_cast<uintptr_t>(pr.dst_resident_ptr)) & 15u) == 0u;
        if (aligned16) {
            const uint4* src4 = reinterpret_cast<const uint4*>(pr.src_staging_ptr);
            uint4*       dst4 = reinterpret_cast<uint4*>(pr.dst_resident_ptr);
            for (size_t idx = global_tid; idx < n_u4; idx += global_stride) {
                dst4[idx] = src4[idx];
            }
            for (size_t idx = tail_off + global_tid; idx < copy_bytes; idx += global_stride) {
                pr.dst_resident_ptr[idx] = pr.src_staging_ptr[idx];
            }
        } else {
            for (size_t idx = global_tid; idx < copy_bytes; idx += global_stride) {
                pr.dst_resident_ptr[idx] = pr.src_staging_ptr[idx];
            }
        }
    }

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

    // Publish promoted resident pointers (`hot_slot_ptrs`) ONLY when fault-free.
    if (!faulted && hot_slot_ptrs != nullptr) {
        for (uint32_t i = static_cast<uint32_t>(threadIdx.x); i < n_promos; i += static_cast<uint32_t>(blockDim.x)) {
            const Tp2PromotionRecord& pr = doorbell->out_promotions[i];
            if (pr.layer == layer && pr.expert_id < kTp2NumExperts && pr.dst_resident_ptr != nullptr) {
                if (hot_slot_ids != nullptr) hot_slot_ids[pr.expert_id] = pr.resident_slot_id;
                detail::st_release_sys_ptr(hot_slot_ptrs + pr.expert_id, pr.dst_resident_ptr);
            }
        }
    }

    // Clear ALL transient `cold_staging_ptrs` for this layer so recycled staging slots
    // can never appear as cached hits on a subsequent step.
    if (cold_staging_ptrs != nullptr) {
        for (int e = static_cast<int>(threadIdx.x); e < kTp2NumExperts; e += static_cast<int>(blockDim.x)) {
            if (detail::ld_acquire_sys_ptr(cold_staging_ptrs + e) != nullptr) {
                if (cold_staging_slots != nullptr) cold_staging_slots[e] = -1;
                detail::st_release_sys_ptr(cold_staging_ptrs + e, nullptr);
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0u) {
        detail::fence_acq_rel_sys();
        if (!faulted && target > detail::ld_acquire_sys_u64(&doorbell->promo_done_seq)) {
            detail::st_release_sys_u64(&doorbell->promo_done_seq, target);
        }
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
    CUtensorMap* __restrict__ eff_w3_pipe_tmaps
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
                if (eff_w1_ptrs) eff_w1_ptrs[e] = base + kTp2OffW1;
                if (eff_s1_ptrs) eff_s1_ptrs[e] = base + kTp2OffS1;
                if (eff_s1_offs) eff_s1_offs[e] = nullptr;
                if (eff_w3_ptrs) eff_w3_ptrs[e] = base + kTp2OffW3;
                if (eff_s3_ptrs) eff_s3_ptrs[e] = base + kTp2OffS3;
                if (eff_s3_offs) eff_s3_offs[e] = nullptr;
                if (eff_w2_ptrs) eff_w2_ptrs[e] = base + kTp2OffW2;
                if (eff_s2_ptrs) eff_s2_ptrs[e] = base + kTp2OffS2;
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
    uint32_t max_backpressure_spins = 200000000u
) noexcept {
    rt_tp2_split_hot_cold_csr_kernel<<<1, 256, 0, stream>>>(
        d_active_exp, d_expert_offs, d_expert_rows, d_pair_slot, d_num_active,
        d_hot_w2_ptrs, d_cold_slot_ptrs,
        d_hot_ei_map, d_cold_ei_map, d_cold_eids,
        d_num_hot, d_num_cold, d_num_nvme_misses, d_wait_required,
        d_tok_cold_mask, d_work_ctrs, doorbell, d_req_seq_state,
        M, layer, phase_kind, bank_half, step_id, always_notify_lru,
        d_fault_out, doorbell_flags, max_backpressure_spins);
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
    uint32_t* d_ring_fault = nullptr
) noexcept {
    rt_tp2_wait_cold_kernel<<<1, 32, 0, stream>>>(
        doorbell, d_req_seq_state, d_wait_required, d_num_cold, d_fault_out, max_spins, d_ring_fault);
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
    uint32_t* d_ring_fault = nullptr
) noexcept {
    rt_tp2_wait_cold_w13_kernel<<<1, 32, 0, stream>>>(
        doorbell, d_req_seq_state, d_wait_required, d_num_cold, d_fault_out, max_spins, d_ring_fault);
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
    int sm_count,
    cudaStream_t stream
) noexcept {
    const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm;
    rt_tp2_split_w1w3_kernel<false><<<grid_w1, 128, 0, stream>>>(
        d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
        d_hot_ei_map, d_num_hot,
        d_hot_w1_ptrs, d_hot_s1_ptrs, d_hot_s1_offs,
        d_hot_w3_ptrs, d_hot_s3_ptrs, d_hot_s3_offs,
        nullptr,
        d_act_fp8, d_act_scale, H, kTp2InterRank, d_work_ctrs ? (d_work_ctrs + 0) : nullptr);
    cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;

    const bool use_m32 = (M >= 24);
    const int grid_w2 = (sm_count > 0 ? sm_count : 48) *
        (use_m32 ? Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm : Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm);
    if (use_m32) {
        rt_tp2_split_w2_partials_kernel<2, false><<<grid_w2, 128, 0, stream>>>(
            d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_hot_ei_map, d_num_hot,
            d_hot_w2_ptrs, d_hot_s2_ptrs, d_hot_s2_offs, nullptr,
            d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 1) : nullptr);
    } else {
        rt_tp2_split_w2_partials_kernel<1, false><<<grid_w2, 128, 0, stream>>>(
            d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_hot_ei_map, d_num_hot,
            d_hot_w2_ptrs, d_hot_s2_ptrs, d_hot_s2_offs, nullptr,
            d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 1) : nullptr);
    }
    return cudaPeekAtLastError();
}

// Phase A launcher for uniform 9.000 MiB raw-UE8M0 resident slots (`Tp2SplitSlotTable::hot_slot_ptrs[L]`).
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
    int sm_count,
    cudaStream_t stream
) noexcept {
    const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm;
    rt_tp2_split_w1w3_kernel<true><<<grid_w1, 128, 0, stream>>>(
        d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
        d_hot_ei_map, d_num_hot,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_hot_slot_ptrs,
        d_act_fp8, d_act_scale, H, kTp2InterRank, d_work_ctrs ? (d_work_ctrs + 0) : nullptr);
    cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;

    const bool use_m32 = (M >= 24);
    const int grid_w2 = (sm_count > 0 ? sm_count : 48) *
        (use_m32 ? Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm : Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm);
    if (use_m32) {
        rt_tp2_split_w2_partials_kernel<2, true><<<grid_w2, 128, 0, stream>>>(
            d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_hot_ei_map, d_num_hot,
            nullptr, nullptr, nullptr, d_hot_slot_ptrs,
            d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 1) : nullptr);
    } else {
        rt_tp2_split_w2_partials_kernel<1, true><<<grid_w2, 128, 0, stream>>>(
            d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_hot_ei_map, d_num_hot,
            nullptr, nullptr, nullptr, d_hot_slot_ptrs,
            d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 1) : nullptr);
    }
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
    int sm_count,
    cudaStream_t stream
) noexcept {
    const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm;
    rt_tp2_split_w1w3_kernel<true><<<grid_w1, 128, 0, stream>>>(
        d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
        d_cold_ei_map, d_num_cold,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_cold_slot_ptrs,
        d_act_fp8, d_act_scale, H, kTp2InterRank, d_work_ctrs ? (d_work_ctrs + 2) : nullptr);
    cudaError_t err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;

    const bool use_m32 = (M >= 24);
    const int grid_w2 = (sm_count > 0 ? sm_count : 48) *
        (use_m32 ? Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm : Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm);
    if (use_m32) {
        rt_tp2_split_w2_partials_kernel<2, true><<<grid_w2, 128, 0, stream>>>(
            d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_cold_ei_map, d_num_cold,
            nullptr, nullptr, nullptr, d_cold_slot_ptrs,
            d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 3) : nullptr);
    } else {
        rt_tp2_split_w2_partials_kernel<1, true><<<grid_w2, 128, 0, stream>>>(
            d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_cold_ei_map, d_num_cold,
            nullptr, nullptr, nullptr, d_cold_slot_ptrs,
            d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 3) : nullptr);
    }
    return cudaPeekAtLastError();
}

// Stage B W2: Role-Major W13 -> W2 Pipelined Phase B launcher (`-33%` cold-miss stall, 0-ULP bit-identical!):
//   1. `launch_tp2_wait_cold_w13()` wakes the microsecond Role-0 W13 (`6.000 MiB`) lands.
//   2. Immediately runs Cold `W13 + SwiGLU` while NVMe streams Role-1 `W2` (`3.000 MiB`) in parallel!
//   3. `launch_tp2_wait_cold()` waits on `done_seq` (`w2_done_seq`) and checks sticky fault.
//   4. Runs Cold `W2` writing disjoint `d_partials` for Phase C canonical ascending-slot combine!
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
    int sm_count,
    cudaStream_t stream,
    uint32_t max_spins = 200000000u,
    uint32_t* d_ring_fault = nullptr
) noexcept {
    cudaError_t err = launch_tp2_wait_cold_w13(
        doorbell, d_req_seq_state, d_wait_required, d_num_cold, d_fault_out, stream, max_spins, d_ring_fault);
    if (err != cudaSuccess) return err;

    const int grid_w1 = (sm_count > 0 ? sm_count : 48) * Tp2SplitSmemBudget::kDecodeW1W3CtasPerSm;
    rt_tp2_split_w1w3_kernel<true><<<grid_w1, 128, 0, stream>>>(
        d_x_fp8, d_x_scale, d_expert_rows, d_pair_rw, d_expert_offs, d_active_exp,
        d_cold_ei_map, d_num_cold,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        d_cold_slot_ptrs,
        d_act_fp8, d_act_scale, H, kTp2InterRank, d_work_ctrs ? (d_work_ctrs + 2) : nullptr);
    err = cudaPeekAtLastError();
    if (err != cudaSuccess) return err;

    err = launch_tp2_wait_cold(
        doorbell, d_req_seq_state, d_wait_required, d_num_cold, d_fault_out, stream, max_spins, d_ring_fault);
    if (err != cudaSuccess) return err;

    const bool use_m32 = (M >= 24);
    const int grid_w2 = (sm_count > 0 ? sm_count : 48) *
        (use_m32 ? Tp2SplitSmemBudget::kDecodeW2Sub2CtasPerSm : Tp2SplitSmemBudget::kDecodeW2Sub1CtasPerSm);
    if (use_m32) {
        rt_tp2_split_w2_partials_kernel<2, true><<<grid_w2, 128, 0, stream>>>(
            d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_cold_ei_map, d_num_cold,
            nullptr, nullptr, nullptr, d_cold_slot_ptrs,
            d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 3) : nullptr);
    } else {
        rt_tp2_split_w2_partials_kernel<1, true><<<grid_w2, 128, 0, stream>>>(
            d_act_fp8, d_act_scale, d_expert_offs, d_active_exp, d_cold_ei_map, d_num_cold,
            nullptr, nullptr, nullptr, d_cold_slot_ptrs,
            d_expert_rows, d_pair_slot, d_partials, H, d_work_ctrs ? (d_work_ctrs + 3) : nullptr);
    }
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
    const uint32_t* d_fault_out = nullptr
) noexcept {
    if (M <= 0 || H <= 0) return cudaSuccess;
    const bool can_discard = discard_partials_l2 &&
        ((reinterpret_cast<uintptr_t>(d_partials) & 127u) == 0u) && ((H & 31) == 0);
    const dim3 grid(static_cast<unsigned int>((H + 127) / 128), static_cast<unsigned int>(M));
    rt_tp2_canonical_combine_f32_kernel<<<grid, 32, 0, stream>>>(
        d_shared_out, d_partials, d_moe_out, M, H, can_discard, d_fault_out);
    return cudaPeekAtLastError();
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
    size_t copy_bytes = kTp2SlotStrideBytes,
    int grid_ctas = 16,
    int32_t* hot_slot_ids = nullptr,
    int32_t* cold_staging_slots = nullptr
) noexcept {
    const int eff_grid = (d_barrier_ctr == nullptr || grid_ctas <= 1) ? 1 : grid_ctas;
    rt_tp2_promote_staging_to_resident_kernel<<<eff_grid, 256, 0, stream>>>(
        doorbell, d_req_seq_state, d_wait_required, d_fault_out,
        hot_slot_ptrs, cold_staging_ptrs, d_barrier_ctr,
        layer, copy_bytes, hot_slot_ids, cold_staging_slots);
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
    cudaStream_t stream
) noexcept {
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
        eff_w1_p24d_tmaps, eff_w3_p24d_tmaps, eff_w1_pipe_tmaps, eff_w3_pipe_tmaps);
    return cudaPeekAtLastError();
}

#endif // __CUDACC__

} // namespace ds41::tp2_split_moe
