#pragma once

// ============================================================================
// include/ds41_tp2_memory_budget.hpp — Exact TP=2 Memory Budget, -8.5 GiB
//   Reclamation Policy Flags & Deterministic Nonuniform Layer Cap Solver
//
// Pure C++17 header-only library (`namespace ds41::tp2_budget`).
// Zero CUDA dependency. Models per-rank unified LPDDR5X capacity on 2-rank
// systems (`121.60 GiB` usable RAM per rank, `I_rank = 1152`, `32` heads,
// `64,640` vocab rows, `40` transformer layers x `384` routed experts).
//
// Fail-closed invariants:
//   1. `floor_mib >= 3,072 MiB` (`kMinAllowedFreeRamMiB`) always enforced.
//   2. `approve_runtime_budget()` rejects (returns `approved = false`) when
//      `MemAvailable` is unknown (`!has_mem_avail`) or `< floor_mib`.
//   3. `compute_nonuniform_layer_caps()` is deterministic across ranks,
//      guarantees `sum(cap[0..39]) == total_slots`, `192 <= cap[L] <= 384`
//      (so `M <= 32` always fits single-pass), and prioritizes `L0..L3`.
// ============================================================================

#include "ds41_config.h"
#include "ds41_gb10_display_carveout.hpp"
#include "ds41_packed_bf16.hpp"
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_vision_nvme_offload.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>

namespace ds41::tp2_budget {

inline constexpr int      kTp2WorldSize          = 2;
inline constexpr int      kTp2NumLayers          = kNumLayers;        // 40
inline constexpr int      kTp2EncoderLayers      = kNumEncoderLayers; // 20
inline constexpr int      kTp2DecoderLayers      = kNumDecoderLayers; // 20
inline constexpr int      kTp2NumExperts         = kNumRoutedExperts; // 384
inline constexpr int      kTp2InterPerRank       = kMoeInterSize / kTp2WorldSize; // 1152
inline constexpr int      kTp2HeadsPerRank       = kNumHeads / kTp2WorldSize;     // 32
inline constexpr int      kTp2VocabPerRank       = kVocabSize / kTp2WorldSize;    // 64640
inline constexpr uint32_t kTp2MinCtxTokens       = 327680u;           // >= 320K (256K + output reserve)
inline constexpr uint32_t kTp2RecommendedSlots   = 16u;               // 8 active + 8 headroom
inline constexpr uint64_t kTp2DirectMrMiB        = 153ULL;            // 3 x (36 + 12 + 3) MiB, 1 peer
inline constexpr uint64_t kTp2AbsMinFreeRamMiB   = kMinAllowedFreeRamMiB; // 3072 MiB
inline constexpr uint32_t kTp2MinLayerCap        = 192u;              // 32 x top-6 always fits
inline constexpr uint32_t kTp2MaxLayerCap        = static_cast<uint32_t>(kTp2NumExperts); // 384

// Exact 1-expert TP=2 byte accounting (H=5120, I_rank=1152)
inline constexpr uint64_t kTp2ExpertW1Bytes      = 1152ULL * 2560ULL; // 2,949,120 B (45 x 64 KiB)
inline constexpr uint64_t kTp2ExpertW3Bytes      = 1152ULL * 2560ULL; // 2,949,120 B (45 x 64 KiB)
inline constexpr uint64_t kTp2ExpertW2Bytes      = 5120ULL * 576ULL;  // 2,949,120 B (45 x 64 KiB)
inline constexpr uint64_t kTp2ExpertNibbleBytes  = kTp2ExpertW1Bytes + kTp2ExpertW3Bytes + kTp2ExpertW2Bytes; // 8,847,360 B (8.4375 MiB)
inline constexpr uint64_t kTp2ExpertCompactSlotBytes =
    ds41::tp2::compact_slot_layout(ds41::tp2::kExpbTp2Geometry).stride_bytes; // 9,048,064 B (8.629 MiB)
inline constexpr uint64_t kTp2ExpertStreamSlotBytes  = 9437184ULL;    // 9.000 MiB (72 x 128 KiB mod-8)

inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;

// 121.60 GiB Linux usable unified LPDDR5X per rank (124,518 MiB)
inline constexpr uint64_t kTp2DefaultUsableRamBytes = 130567005798ULL;

constexpr uint64_t bytes_from_mib(uint64_t mib) noexcept { return mib * kMiB; }
constexpr uint64_t mib_floor(uint64_t bytes) noexcept { return bytes / kMiB; }
constexpr uint64_t mib_ceil(uint64_t bytes) noexcept { return (bytes + kMiB - 1ULL) / kMiB; }
constexpr double   bytes_to_gib(uint64_t bytes) noexcept { return static_cast<double>(bytes) / static_cast<double>(kGiB); }
constexpr uint64_t gib_to_bytes_approx(double gib) noexcept {
    return static_cast<uint64_t>(gib * static_cast<double>(kGiB) + 0.5);
}

enum class VisionMode : uint8_t {
    Replicated       = 0, // Full 0.904 GiB + 0.21 GiB ws on each rank
    ShardedTp2       = 1, // TP=2 sharded Vision (-0.430 GiB weights, 0.13 GiB ws)
    ExternalOnDemand = 2, // Unloaded during text decode/prefill (-0.904 GiB + -0.21 GiB ws)
};

enum class BudgetPreset : uint8_t {
    V0Naive              = 0,
    V1PackSharded        = 1,
    V2Recommended        = 2,
    V3MaxRam             = 3,
    V3WithLoan           = 4,
    StageB1UniformVmm    = 5, // +1968 MiB Carve-Out + 12b BF16 + NVMe Vision (9.00 MiB VMM -> ~11,207 slots = 73.0%)
    StageB2HybridCompact = 6, // +8.629 MiB cudaMalloc hot + enc wq_b/wo_a (-> ~11,802 slots = 76.8%)
    StageB2HybridWithLoan = 7, // Stage B-2 + 1536 MiB Elastic KV Loan (floor >= 3072 MiB -> ~11,980 slots = 78.0%)
};

struct Tp2ReclamationPolicy {
    bool       z2b_mxfp8             = false; // Default OFF on TP=2 (saves +1.15 GiB duplicate buffer)
    bool       shard_wo_b            = true;  // All 40L (-0.806 GiB)
    bool       shard_embed           = true;  // -0.616 GiB
    bool       shard_decoder_wq_wo   = true;  // L20..L39 (-0.725 GiB)
    bool       shard_encoder_wq_wo   = false; // L0..L19 (-0.725 GiB in V3 / Stage B-2)
    bool       shard_wq_a_wkv        = false; // 43L (-0.190 GiB in V3 / Stage C)
    bool       shard_dspark_attn     = true;  // 3L DSpark (-0.169 GiB)
    bool       shard_engram_wkv      = true;  // L1 & L14 (-0.151 GiB)
    VisionMode vision_mode           = VisionMode::Replicated; // Honest until TP=2 ViT sharding / NVMe offload
    bool       inline_w2_u64         = true;  // Replaces w2 row_offs with 64-bit inline desc
    bool       resident_row_offs_only = true; // Cold w1/w3 row_offs stay on NVMe
    bool       drop_cert_router_copy = true;  // Drop redundant cert_router copy
    bool       drop_caches_preboot   = true;  // 3.50 GiB OS footprint vs 4.60 GiB un-flushed
    bool       clean_boot_runtime    = false; // Tighter runtime ctx/alloc footprint
    // Stage B W1 physical memory max-out extensions (default OFF for 100% Stage-A backwards compatibility):
    uint64_t   display_carveout_mib  = 0ULL;  // Tier-0 GB10 RM Display Carve-Out (+1,968 MiB outside Linux RAM)
    bool       packed_bf16_lm_embed  = false; // Exact 12-bit packed BF16 (0-ULP, -25% head/embed/comp = ~316..356 MiB)
    uint64_t   packed_bf16_reclaim_mib = ds41::packed_bf16::kTp2TotalReclaimMiB; // 356 MiB (configurable 316..356 MiB)
    bool       raw_ue8m0_no_row_offs = false; // True in Stage B-1 uniform 9.000 MiB raw UE8M0 mode (0 MiB row_offs)
    bool       compact_hot_cuda_malloc = false; // True in Stage B-2: compact cudaMalloc hot slots
    bool       global_slot_pool      = false; // Unified cross-layer GlobalExpertSlotPool
    uint64_t   extra_kernel_uvm_mib  = 0ULL;  // Optional Stage C 64 KiB kernel + UVM leaf packing (+1,824 MiB)
    uint32_t   max_model_len         = kTp2MinCtxTokens;     // >= 327,680 (320K)
    uint32_t   max_slots             = kTp2RecommendedSlots; // 16 slots
    uint64_t   engram_cache_mib      = 768ULL;               // 384..768 MiB on TP=2
    uint64_t   direct_mr_mib         = kTp2DirectMrMiB;      // 153 MiB (1 peer)
    uint64_t   nvme_staging_mib      = 576ULL;               // Exact 64 x 9.000 MiB HOST_NUMA demand staging
    uint64_t   kv_loan_mib           = 0ULL;                 // 0 (V0..V3 / B-2) or 1536..2048 (Loan)
    uint64_t   floor_mib             = 5632ULL;              // 5.50 GiB (3.5 GiB floor + 2.0 GiB KV growth)
    uint64_t   expert_slot_bytes     = kTp2ExpertStreamSlotBytes; // Canonical 9.000 MiB (9,437,184 B) stride!

    static constexpr Tp2ReclamationPolicy v0_naive() noexcept {
        Tp2ReclamationPolicy p{};
        p.z2b_mxfp8              = true;
        p.shard_wo_b             = false;
        p.shard_embed            = false;
        p.shard_decoder_wq_wo    = false;
        p.shard_encoder_wq_wo    = false;
        p.shard_wq_a_wkv         = false;
        p.shard_dspark_attn      = false;
        p.shard_engram_wkv       = false;
        p.vision_mode            = VisionMode::Replicated;
        p.inline_w2_u64          = false;
        p.resident_row_offs_only = false;
        p.drop_cert_router_copy  = false;
        p.drop_caches_preboot    = true;
        p.max_model_len          = kMaxCtx;
        p.max_slots              = static_cast<uint32_t>(kMaxActiveRequests);
        p.engram_cache_mib       = 2048ULL;
        p.direct_mr_mib          = kTp2DirectMrMiB;
        p.nvme_staging_mib       = 963ULL; // ~0.94 GiB
        p.kv_loan_mib            = 0ULL;
        p.floor_mib              = 6144ULL; // 6.00 GiB
        return p;
    }

    static constexpr Tp2ReclamationPolicy v1_pack_sharded() noexcept {
        Tp2ReclamationPolicy p{};
        p.z2b_mxfp8              = false;
        p.shard_wo_b             = true;
        p.shard_embed            = true;
        p.shard_decoder_wq_wo    = true;
        p.shard_encoder_wq_wo    = false;
        p.shard_wq_a_wkv         = false;
        p.shard_dspark_attn      = true;
        p.shard_engram_wkv       = true;
        p.vision_mode            = VisionMode::Replicated;
        p.inline_w2_u64          = true;
        p.resident_row_offs_only = false;
        p.drop_cert_router_copy  = true;
        p.engram_cache_mib       = 1024ULL;
        p.nvme_staging_mib       = 576ULL;
        p.floor_mib              = 6144ULL; // 6.00 GiB
        return p;
    }

    static constexpr Tp2ReclamationPolicy v2_recommended() noexcept {
        return Tp2ReclamationPolicy{};
    }

    static constexpr Tp2ReclamationPolicy v3_max_ram() noexcept {
        Tp2ReclamationPolicy p = v2_recommended();
        p.shard_encoder_wq_wo = true;
        p.shard_wq_a_wkv      = true;
        p.vision_mode         = VisionMode::ExternalOnDemand;
        p.engram_cache_mib    = 512ULL;
        p.floor_mib           = 5120ULL; // 5.00 GiB (3.0 GiB hard floor + 2.0 GiB KV growth)
        return p;
    }

    static constexpr Tp2ReclamationPolicy v3_with_loan(uint64_t loan_mib = 1536ULL,
                                                       bool clean_boot = false) noexcept {
        Tp2ReclamationPolicy p = v3_max_ram();
        p.kv_loan_mib        = loan_mib; // Reclaims idle KV headroom out of floor_mib down to >= 3072 MiB!
        p.clean_boot_runtime = clean_boot;
        p.floor_mib          = 5120ULL;
        return p;
    }

    static constexpr Tp2ReclamationPolicy stage_b1_uniform_vmm() noexcept {
        Tp2ReclamationPolicy p = v2_recommended();
        p.vision_mode             = VisionMode::ExternalOnDemand;
        p.display_carveout_mib    = ds41::gb10_carveout::kDefaultCarveoutMiB; // +1,968 MiB Tier-0
        p.packed_bf16_lm_embed    = true;
        p.packed_bf16_reclaim_mib = ds41::packed_bf16::kTp2TotalReclaimMiB;   // 356 MiB
        p.raw_ue8m0_no_row_offs   = true;
        p.global_slot_pool        = true;
        p.engram_cache_mib        = 384ULL;
        p.nvme_staging_mib        = 576ULL;
        p.floor_mib               = 4608ULL; // 3.0 GiB hard floor + 1.5 GiB KV growth
        p.expert_slot_bytes       = kTp2ExpertStreamSlotBytes; // 9.000 MiB uniform VMM
        return p;
    }

    static constexpr Tp2ReclamationPolicy stage_b2_hybrid_compact(
        uint64_t packed_bf16_mib = ds41::packed_bf16::kTp2TotalReclaimMiB
    ) noexcept {
        Tp2ReclamationPolicy p = stage_b1_uniform_vmm();
        p.shard_encoder_wq_wo     = true;
        p.compact_hot_cuda_malloc = true; // packed rows have a fixed stride: still no row offset tables
        p.packed_bf16_reclaim_mib = packed_bf16_mib;
        p.expert_slot_bytes       = kTp2ExpertCompactSlotBytes; // compact hot tier
        return p;
    }

    static constexpr Tp2ReclamationPolicy stage_b2_hybrid_with_loan(
        uint64_t loan_mib = 1536ULL,
        uint64_t packed_bf16_mib = ds41::packed_bf16::kTp2TotalReclaimMiB
    ) noexcept {
        Tp2ReclamationPolicy p = stage_b2_hybrid_compact(packed_bf16_mib);
        p.kv_loan_mib = loan_mib; // Reclaims idle KV headroom while preserving hard floor >= 3,072 MiB!
        return p;
    }

    static constexpr Tp2ReclamationPolicy wave_b_mode_a() noexcept {
        Tp2ReclamationPolicy p = v2_recommended();
        p.vision_mode          = VisionMode::ExternalOnDemand;               // +1,137 MiB (Vision 100% ON via NVMe reload)
        p.display_carveout_mib = ds41::gb10_carveout::kDefaultCarveoutMiB;   // +1,968 MiB outside Linux MemTotal
        p.nvme_staging_mib     = 216ULL;                                     // 24 x 9.000 MiB (+360 MiB vs 64 slots)
        p.floor_mib            = 4608ULL;                                    // 4.50 GiB free headroom floor
        p.expert_slot_bytes    = kTp2ExpertStreamSlotBytes;                  // 9.000 MiB Mode A cudaMalloc
        return p;
    }

    static constexpr Tp2ReclamationPolicy from_preset(BudgetPreset preset) noexcept {
        switch (preset) {
            case BudgetPreset::V0Naive:               return v0_naive();
            case BudgetPreset::V1PackSharded:         return v1_pack_sharded();
            case BudgetPreset::V2Recommended:         return v2_recommended();
            case BudgetPreset::V3MaxRam:              return v3_max_ram();
            case BudgetPreset::V3WithLoan:            return v3_with_loan();
            case BudgetPreset::StageB1UniformVmm:     return stage_b1_uniform_vmm();
            case BudgetPreset::StageB2HybridCompact:  return stage_b2_hybrid_compact();
            case BudgetPreset::StageB2HybridWithLoan: return stage_b2_hybrid_with_loan();
        }
        return v2_recommended();
    }
};

// Default of DS41_Z2B_MXFP8, from the shared topology policy: OFF where experts stream from NVMe (W <= 2, saves the
// duplicate buffer), ON at W=3 and W=4.
inline bool resolve_z2b_mxfp8_for_world(int world_size, const char* env_override) noexcept {
    return ds41::parse_bool_with_default(
        env_override, ds41::tp::TpTopologySpec::for_world(world_size).default_z2b_mxfp8);
}

inline bool env_z2b_mxfp8_for_world(int world_size) noexcept {
    return resolve_z2b_mxfp8_for_world(world_size, std::getenv("DS41_Z2B_MXFP8"));
}

// Default Vision mode at W <= 2 is ExternalOnDemand (0 MiB resident during text decode/prefill,
// 100% Vision ON via SHA-256-verified NVMe reload + 60s idle unload) unless explicitly
// disabled via DS41_TP2_VISION_OFFLOAD=0; TP=3/TP=4 keep VisionMode::Replicated.
inline VisionMode resolve_default_vision_mode_for_world(
    int world_size,
    const char* env_override = nullptr
) noexcept {
    if (ds41::vision_offload::resolve_tp2_vision_offload_enabled(
            world_size, /*budget_requests_offload=*/ds41::tp::TpTopologySpec::for_world(world_size).default_lazy_vision,
            env_override)) {
        return VisionMode::ExternalOnDemand;
    }
    return VisionMode::Replicated;
}

inline uint64_t resolve_tp2_min_free_mib_from_env() noexcept {
    const char* raw = std::getenv("DS41_MIN_FREE_MIB");
    if (!raw || !*raw) return kTp2AbsMinFreeRamMiB;
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(raw, &end, 10);
    if (end == raw || (end && *end != '\0')) return kTp2AbsMinFreeRamMiB;
    return ds41::resolve_min_free_ram_mib(static_cast<uint64_t>(parsed));
}

struct Tp2MemoryBreakdown {
    uint64_t usable_ram_bytes          = 0;
    uint64_t display_carveout_bytes    = 0;
    uint64_t extra_kernel_uvm_bytes    = 0;
    uint64_t total_physical_ram_bytes  = 0;
    uint64_t packed_bf16_reclaim_bytes = 0;
    uint64_t os_and_drivers_bytes      = 0;
    uint64_t non_routed_pack_bytes     = 0;
    uint64_t z2b_duplicate_bytes       = 0;
    uint64_t engram_cache_bytes        = 0;
    uint64_t kv_vmm_init_bytes         = 0;
    uint64_t vision_workspace_bytes    = 0;
    uint64_t prefill_scratch_bytes     = 0;
    uint64_t lmhead_derived_bytes      = 0;
    uint64_t row_offs_bytes            = 0;
    uint64_t runtime_ctx_direct_mr_bytes = 0;
    uint64_t nvme_staging_bytes        = 0;
    uint64_t effective_floor_bytes     = 0;
    uint64_t total_non_moe_and_floor_bytes = 0;
    uint64_t available_for_routed_moe_bytes = 0;
    uint32_t max_resident_per_layer    = 0;
    uint32_t max_total_resident_slots  = 0;
    uint32_t cold_per_layer            = 0;
    uint64_t cold_nvme_bytes_per_rank  = 0;
    uint64_t reclaimed_vs_v0_bytes     = 0;
    bool     ctx_ok                    = false;
    bool     slots_ok                  = false;
    bool     floor_ok                  = false;
    bool     viable                    = false;

    double available_moe_gib() const noexcept { return bytes_to_gib(available_for_routed_moe_bytes); }
    double total_non_moe_gib() const noexcept { return bytes_to_gib(total_non_moe_and_floor_bytes); }
    double reclaimed_vs_v0_gib() const noexcept { return bytes_to_gib(reclaimed_vs_v0_bytes); }
    double residency_pct() const noexcept {
        constexpr double kTotalSlots = static_cast<double>(kTp2NumLayers * kTp2NumExperts);
        return (static_cast<double>(max_total_resident_slots) * 100.0) / kTotalSlots;
    }
    double mean_slots_per_layer() const noexcept {
        return static_cast<double>(max_total_resident_slots) / static_cast<double>(kTp2NumLayers);
    }
};

inline uint64_t compute_non_routed_pack_bytes(const Tp2ReclamationPolicy& p) noexcept {
    // Baseline TP=2 non-routed + DSpark pack size = 12.749 GiB:
    //   DSpark routed (3.197) + shared (0.731) + lm_head (0.616) + router (0.150)
    //   + mHC/norms/idx/dspark_main (0.388) + attn (5.228) + embed (1.233)
    //   + vision (0.904) + engram.wkv (0.302) = 12.749 GiB.
    double gib = 12.749;
    if (p.shard_wo_b)           gib -= 0.806;
    if (p.shard_decoder_wq_wo)  gib -= 0.725;
    if (p.shard_encoder_wq_wo)  gib -= 0.725;
    if (p.shard_wq_a_wkv)       gib -= 0.190;
    if (p.shard_dspark_attn)    gib -= 0.169;
    if (p.shard_embed)          gib -= 0.616;
    if (p.shard_engram_wkv)     gib -= 0.151;
    if (p.vision_mode == VisionMode::ShardedTp2) {
        gib -= 0.430;
    } else if (p.vision_mode == VisionMode::ExternalOnDemand) {
        gib -= 0.904;
    }
    uint64_t raw = (gib > 0.0) ? gib_to_bytes_approx(gib) : 0ULL;
    if (p.packed_bf16_lm_embed) {
        const uint64_t pbf16_reclaim = bytes_from_mib(p.packed_bf16_reclaim_mib);
        raw = (raw > pbf16_reclaim) ? (raw - pbf16_reclaim) : 0ULL;
    }
    return raw;
}

inline Tp2MemoryBreakdown compute_tp2_memory_budget(
    const Tp2ReclamationPolicy& p,
    uint64_t usable_ram_bytes = kTp2DefaultUsableRamBytes
) noexcept {
    Tp2MemoryBreakdown b{};
    b.usable_ram_bytes          = usable_ram_bytes;
    b.display_carveout_bytes    = bytes_from_mib(p.display_carveout_mib);
    b.extra_kernel_uvm_bytes    = bytes_from_mib(p.extra_kernel_uvm_mib);
    b.total_physical_ram_bytes  = usable_ram_bytes + b.display_carveout_bytes + b.extra_kernel_uvm_bytes;
    b.packed_bf16_reclaim_bytes = p.packed_bf16_lm_embed ? bytes_from_mib(p.packed_bf16_reclaim_mib) : 0ULL;
    b.os_and_drivers_bytes      = gib_to_bytes_approx(p.drop_caches_preboot ? 3.50 : 4.60);
    b.non_routed_pack_bytes     = compute_non_routed_pack_bytes(p);
    b.z2b_duplicate_bytes       = p.z2b_mxfp8 ? gib_to_bytes_approx(1.15) : 0ULL;
    b.engram_cache_bytes        = bytes_from_mib(p.engram_cache_mib);
    b.kv_vmm_init_bytes         = gib_to_bytes_approx(0.53);

    if (p.vision_mode == VisionMode::Replicated) {
        b.vision_workspace_bytes = gib_to_bytes_approx(0.21);
    } else if (p.vision_mode == VisionMode::ShardedTp2) {
        b.vision_workspace_bytes = gib_to_bytes_approx(0.13);
    } else {
        b.vision_workspace_bytes = 0ULL;
    }

    // Prefill scratch drops from 2.52 GiB (64 slots / 1M ctx) to 2.05 GiB (16 slots / 320K ctx),
    // with intermediate savings when slots <= 16 or sharding reduces buffers.
    double pf_gib = 2.52;
    if (p.max_slots <= 16u && p.max_model_len <= 524288u) {
        pf_gib = (p.vision_mode == VisionMode::Replicated && !p.shard_wo_b) ? 2.33 : 2.05;
    } else if (p.shard_wo_b) {
        pf_gib = 2.33;
    }
    b.prefill_scratch_bytes  = gib_to_bytes_approx(pf_gib);
    b.lmhead_derived_bytes   = gib_to_bytes_approx(p.drop_cert_router_copy ? 0.47 : 0.59);

    double row_offs_gib = 0.43;
    if (p.raw_ue8m0_no_row_offs)                         row_offs_gib = 0.00;
    else if (p.inline_w2_u64 && p.resident_row_offs_only) row_offs_gib = 0.10;
    else if (p.inline_w2_u64)                             row_offs_gib = 0.15;
    b.row_offs_bytes = gib_to_bytes_approx(row_offs_gib);

    // CUDA ctx + cuBLASLt + 1-peer Direct-MR (153 MiB) + graphs
    double rt_base_gib = 4.00;
    if (!p.shard_wo_b) {
        rt_base_gib = 5.35;
    } else if (!p.resident_row_offs_only) {
        rt_base_gib = 4.45;
    } else if (p.vision_mode == VisionMode::ExternalOnDemand) {
        rt_base_gib = p.clean_boot_runtime ? 2.85 : 3.85;
    } else {
        rt_base_gib = 4.05;
    }
    b.runtime_ctx_direct_mr_bytes = gib_to_bytes_approx(rt_base_gib) + bytes_from_mib(p.direct_mr_mib);
    b.nvme_staging_bytes          = bytes_from_mib(p.nvme_staging_mib);

    const uint64_t eff_floor_mib   = std::max<uint64_t>(kTp2AbsMinFreeRamMiB, p.floor_mib);
    const uint64_t base_floor_bytes = bytes_from_mib(eff_floor_mib);
    const uint64_t hard_floor_bytes = bytes_from_mib(kTp2AbsMinFreeRamMiB);
    const uint64_t loan_bytes      = bytes_from_mib(p.kv_loan_mib);

    // Elastic KV loan reclaims idle KV headroom strictly out of the above-hard-floor
    // reserve so post-loan effective_floor_bytes NEVER drops below 3,072 MiB!
    const uint64_t max_safe_loan = (base_floor_bytes > hard_floor_bytes)
        ? (base_floor_bytes - hard_floor_bytes)
        : 0ULL;
    const uint64_t applied_loan  = std::min(loan_bytes, max_safe_loan);
    b.effective_floor_bytes      = base_floor_bytes - applied_loan;

    b.total_non_moe_and_floor_bytes =
        b.os_and_drivers_bytes +
        b.non_routed_pack_bytes +
        b.z2b_duplicate_bytes +
        b.engram_cache_bytes +
        b.kv_vmm_init_bytes +
        b.vision_workspace_bytes +
        b.prefill_scratch_bytes +
        b.lmhead_derived_bytes +
        b.row_offs_bytes +
        b.runtime_ctx_direct_mr_bytes +
        b.nvme_staging_bytes +
        b.effective_floor_bytes;

    if (b.total_physical_ram_bytes > b.total_non_moe_and_floor_bytes) {
        b.available_for_routed_moe_bytes = b.total_physical_ram_bytes - b.total_non_moe_and_floor_bytes;
    } else {
        b.available_for_routed_moe_bytes = 0ULL;
    }

    const uint64_t slot_b = (p.expert_slot_bytes > 0ULL) ? p.expert_slot_bytes : kTp2ExpertStreamSlotBytes;
    const uint64_t per_layer_all40_cost = static_cast<uint64_t>(kTp2NumLayers) * slot_b;
    const uint64_t raw_cap = (per_layer_all40_cost > 0ULL)
        ? (b.available_for_routed_moe_bytes / per_layer_all40_cost)
        : 0ULL;
    b.max_resident_per_layer = static_cast<uint32_t>(
        std::min<uint64_t>(raw_cap, static_cast<uint64_t>(kTp2MaxLayerCap)));
    b.max_total_resident_slots = static_cast<uint32_t>(
        std::min<uint64_t>(b.available_for_routed_moe_bytes / slot_b,
                           static_cast<uint64_t>(kTp2NumLayers) * kTp2MaxLayerCap));
    b.cold_per_layer = static_cast<uint32_t>(kTp2NumExperts) - b.max_resident_per_layer;
    b.cold_nvme_bytes_per_rank = static_cast<uint64_t>(kTp2NumLayers) *
                                 static_cast<uint64_t>(b.cold_per_layer) * slot_b;

    const Tp2ReclamationPolicy v0 = Tp2ReclamationPolicy::v0_naive();
    const uint64_t v0_non_moe =
        gib_to_bytes_approx(v0.drop_caches_preboot ? 3.50 : 4.60) +
        compute_non_routed_pack_bytes(v0) +
        gib_to_bytes_approx(1.15) +
        bytes_from_mib(v0.engram_cache_mib) +
        gib_to_bytes_approx(0.53) +
        gib_to_bytes_approx(0.21) +
        gib_to_bytes_approx(2.52) +
        gib_to_bytes_approx(0.59) +
        gib_to_bytes_approx(0.43) +
        gib_to_bytes_approx(5.35) + bytes_from_mib(v0.direct_mr_mib) +
        bytes_from_mib(v0.nvme_staging_mib) +
        bytes_from_mib(v0.floor_mib);
    const uint64_t v0_non_moe_plus_extra = v0_non_moe + b.display_carveout_bytes + b.extra_kernel_uvm_bytes;
    b.reclaimed_vs_v0_bytes = (v0_non_moe_plus_extra > b.total_non_moe_and_floor_bytes)
        ? (v0_non_moe_plus_extra - b.total_non_moe_and_floor_bytes)
        : 0ULL;

    b.ctx_ok   = (p.max_model_len >= kTp2MinCtxTokens);
    b.slots_ok = (p.max_slots >= kTp2RecommendedSlots);
    b.floor_ok = (eff_floor_mib >= kTp2AbsMinFreeRamMiB) && (b.effective_floor_bytes >= hard_floor_bytes);
    b.viable   = b.ctx_ok && b.slots_ok && b.floor_ok &&
                 (b.max_resident_per_layer >= kTp2MinLayerCap);
    return b;
}

// ============================================================================
// Fail-Closed Runtime Admission Against Live Observed MemAvailable
// ============================================================================

struct Tp2BudgetApproval {
    bool     approved                = false;
    uint32_t approved_total_slots    = 0u;
    uint32_t approved_avg_cap        = 0u;
    uint64_t effective_floor_mib     = 0ULL;
    uint64_t observed_mem_avail_mib  = 0ULL;
    uint64_t post_alloc_free_mib     = 0ULL;
    const char* reason               = "uninitialized";
};

inline Tp2BudgetApproval approve_tp2_moe_budget(
    const Tp2MemoryBreakdown& budget,
    uint64_t observed_mem_avail_mib,
    bool has_mem_avail,
    uint64_t expert_slot_bytes = kTp2ExpertStreamSlotBytes,
    uint64_t min_floor_mib = kTp2AbsMinFreeRamMiB,
    uint64_t carveout_backed_mib = 0ULL
) noexcept {
    Tp2BudgetApproval out{};
    out.effective_floor_mib    = std::max<uint64_t>(kTp2AbsMinFreeRamMiB, min_floor_mib);
    out.observed_mem_avail_mib = observed_mem_avail_mib;

    if (!has_mem_avail) {
        out.reason = "mem_available_unknown";
        return out;
    }
    if (!budget.ctx_ok) {
        out.reason = "ctx_below_320k";
        return out;
    }
    if (!budget.slots_ok) {
        out.reason = "slots_below_16";
        return out;
    }
    if (observed_mem_avail_mib < out.effective_floor_mib) {
        out.reason = "below_hard_mem_floor";
        return out;
    }
    if (expert_slot_bytes == 0ULL) {
        out.reason = "invalid_slot_bytes";
        return out;
    }

    const uint64_t linux_headroom_mib = observed_mem_avail_mib - out.effective_floor_mib;
    const uint64_t total_headroom_bytes = (linux_headroom_mib + carveout_backed_mib) * kMiB;
    const uint64_t live_cap_slots = total_headroom_bytes / expert_slot_bytes;
    const uint64_t target_slots   = std::min<uint64_t>(
        budget.max_total_resident_slots,
        std::min<uint64_t>(live_cap_slots, static_cast<uint64_t>(kTp2NumLayers) * kTp2MaxLayerCap));

    const uint64_t min_total_slots = static_cast<uint64_t>(kTp2NumLayers) * kTp2MinLayerCap;
    if (target_slots < min_total_slots) {
        out.reason = "insufficient_slots_for_m32_min_cap";
        return out;
    }

    const uint64_t alloc_mib = mib_ceil(target_slots * expert_slot_bytes);
    const uint64_t linux_alloc_mib = (alloc_mib > carveout_backed_mib) ? (alloc_mib - carveout_backed_mib) : 0ULL;
    if (observed_mem_avail_mib < out.effective_floor_mib + linux_alloc_mib) {
        // Trim slots down by ceiling rounding difference if needed
        const uint64_t safe_bytes = (linux_headroom_mib + carveout_backed_mib) * kMiB;
        const uint64_t safe_slots = safe_bytes / expert_slot_bytes;
        if (safe_slots < min_total_slots) {
            out.reason = "insufficient_headroom_after_rounding";
            return out;
        }
        out.approved_total_slots = static_cast<uint32_t>(safe_slots);
    } else {
        out.approved_total_slots = static_cast<uint32_t>(target_slots);
    }

    const uint64_t final_alloc_mib = mib_ceil(static_cast<uint64_t>(out.approved_total_slots) * expert_slot_bytes);
    const uint64_t final_linux_alloc_mib = (final_alloc_mib > carveout_backed_mib)
        ? (final_alloc_mib - carveout_backed_mib)
        : 0ULL;
    if (observed_mem_avail_mib < out.effective_floor_mib + final_linux_alloc_mib) {
        out.approved_total_slots = 0u;
        out.reason = "floor_breach_rejected";
        return out;
    }

    out.post_alloc_free_mib = observed_mem_avail_mib - final_linux_alloc_mib;
    out.approved_avg_cap    = out.approved_total_slots / static_cast<uint32_t>(kTp2NumLayers);
    out.approved            = true;
    out.reason              = "approved";
    return out;
}

// ============================================================================
// Calibrated 1214 Entropy Weights & Deterministic Nonuniform Layer Cap Solver
// ============================================================================

// Calibrated 40-layer routing entropy weights anchored to real 1214 routing traces:
// L0..L3 are broad/high-entropy (prioritized near 336..384), while middle layers
// (e.g., L14, L16) are sharper and need fewer slots (~245..270).
inline constexpr std::array<double, kTp2NumLayers> default_1214_entropy_weights() noexcept {
    return {{
        2.10, 2.20, 1.95, 1.85, // L00..L03 (high-entropy early layers, prioritized 336..384)
        1.05, 1.10, 0.96, 1.10, // L04..L07
        0.90, 1.04, 0.88, 0.90, // L08..L11
        1.08, 0.95, 0.62, 1.10, // L12..L15 (L14 sharp)
        0.58, 0.95, 0.84, 1.14, // L16..L19 (L16 sharp)
        1.08, 1.02, 0.98, 0.94, // L20..L23 (CED decoder)
        0.92, 0.89, 0.86, 0.84, // L24..L27
        0.82, 0.80, 0.78, 0.77, // L28..L31
        0.78, 0.81, 0.85, 0.90, // L32..L35
        0.94, 0.98, 1.02, 1.08  // L36..L39
    }};
}

// How the resident slots are spread over the layers (`DS41_TP2_CAP_PROFILE`, the same value on both ranks).
//   Entropy: the calibrated weights above.
//   Tail:    all 384 experts of L0, and three times the weight for the CED decoder L20..L39 relative to L1..L19.
//            The total stays the same, so L1..L19 pay for it with more cold reads in every prefill chunk.
//   Routed:  the weights with the fewest cold experts per decode step, see `routed_1214_weights`.
enum class CapProfile : uint8_t { Entropy = 0, Tail = 1, Routed = 2 };

inline constexpr int kCapProfileTailFirstLayer = 20;

// Default with expert offload: Routed. Three and four ranks keep every expert in memory and use no profile.
inline constexpr CapProfile default_cap_profile(int world_size) noexcept {
    return world_size <= 2 ? CapProfile::Routed : CapProfile::Entropy;
}

// False for an unknown name, so a typo stops the boot instead of picking a profile silently.
inline bool parse_cap_profile(const char* name, int world_size, CapProfile& out) noexcept {
    out = default_cap_profile(world_size);
    if (name == nullptr || name[0] == '\0') return true;
    if (std::strcmp(name, "entropy") == 0) {
        out = CapProfile::Entropy;
        return true;
    }
    if (std::strcmp(name, "tail") == 0) {
        out = CapProfile::Tail;
        return true;
    }
    if (std::strcmp(name, "routed") != 0) return false;
    out = CapProfile::Routed;
    return true;
}

inline constexpr const char* cap_profile_name(CapProfile profile) noexcept {
    return profile == CapProfile::Tail ? "tail" : profile == CapProfile::Routed ? "routed" : "entropy";
}

// Fitted to recorded decode routes of our own prompts only, never to those of a benchmark: the expert directory was
// replayed over them with every cap, and a coordinate search moved the weights through the slot solver to the fewest cold
// experts, for one Spark (5,325 slots) and two (10,720) at once, both with co-routed eviction. On one Spark the smallest
// layer limits the rows of a step, so it never gets fewer slots than from the entropy set. A fit on one half of the
// recording gives 2.7 to 3.0 % fewer cold experts on the other half on one Spark and 3.9 to 4.2 % on two.
inline constexpr std::array<double, kTp2NumLayers> routed_1214_weights() noexcept {
    return {{
        2.21, 2.06, 1.44, 1.13, 1.45, 1.05, 0.60, 0.58, // L00..L07
        0.72, 0.53, 0.56, 0.60, 0.76, 1.21, 0.61, 1.50, // L08..L15
        0.55, 0.77, 0.59, 1.93, 0.56, 0.60, 0.59, 1.43, // L16..L23
        0.54, 0.53, 0.54, 0.75, 0.54, 0.62, 0.55, 0.73, // L24..L31
        0.93, 0.89, 0.89, 1.00, 1.04, 1.33, 1.29, 1.37  // L32..L39
    }};
}

inline constexpr std::array<double, kTp2NumLayers> cap_profile_weights(CapProfile profile) noexcept {
    if (profile == CapProfile::Routed) return routed_1214_weights();
    std::array<double, kTp2NumLayers> w = default_1214_entropy_weights();
    if (profile != CapProfile::Tail) return w;
    // The solver never exceeds 384, so this weight fills L0 before any other layer gets a slot above the floor.
    w[0] = 1.0e6;
    for (int l = kCapProfileTailFirstLayer; l < kTp2NumLayers; ++l) w[static_cast<size_t>(l)] *= 3.0;
    return w;
}

// Deterministic bounded Hamilton water-filling allocator.
// Produces bit-identical `out_caps[0..39]` on both TP=2 ranks:
//   - sum(out_caps[0..39]) == total_slots
//   - kTp2MinLayerCap (192) <= out_caps[L] <= kTp2MaxLayerCap (384)
//   - Prioritizes L0..L3 on equal/tied weights and water-filling allocation.
// Returns false (fail-closed, zeroes out_caps) on invalid total_slots or non-positive/NaN weights.
inline bool compute_nonuniform_layer_caps(
    uint32_t total_slots,
    const double (&entropy_weights)[kTp2NumLayers],
    uint32_t (&out_caps)[kTp2NumLayers],
    uint32_t min_layer_cap = kTp2MinLayerCap
) noexcept {
    for (int l = 0; l < kTp2NumLayers; ++l) out_caps[l] = 0u;

    if (min_layer_cap == 0u || min_layer_cap > kTp2MaxLayerCap) {
        return false;
    }
    const uint32_t min_total = static_cast<uint32_t>(kTp2NumLayers) * min_layer_cap;
    const uint32_t max_total = static_cast<uint32_t>(kTp2NumLayers) * kTp2MaxLayerCap; // 15360
    if (total_slots < min_total || total_slots > max_total) {
        return false;
    }

    // Quantize entropy weights to deterministic 64-bit integers (scale = 1,000,000).
    // Apply a tiny tie-break priority for L0..L3 (+1 ppm) so equal weights still prefer L0..L3.
    std::array<uint64_t, kTp2NumLayers> w_q{};
    for (int l = 0; l < kTp2NumLayers; ++l) {
        const double w = entropy_weights[l];
        if (!std::isfinite(w) || w <= 0.0) return false;
        const double scaled = w * 1000000.0;
        if (scaled > 1e12) return false;
        uint64_t q = static_cast<uint64_t>(std::llround(scaled));
        if (q == 0ULL) q = 1ULL;
        w_q[static_cast<size_t>(l)] = q;
    }

    for (int l = 0; l < kTp2NumLayers; ++l) {
        out_caps[l] = min_layer_cap;
    }

    uint32_t remaining = total_slots - min_total;
    std::array<bool, kTp2NumLayers> saturated{};

    while (remaining > 0u) {
        uint64_t sum_w = 0ULL;
        for (int l = 0; l < kTp2NumLayers; ++l) {
            if (!saturated[static_cast<size_t>(l)]) {
                sum_w += w_q[static_cast<size_t>(l)];
            }
        }
        if (sum_w == 0ULL) break;

        uint32_t granted_this_round = 0u;
        bool any_saturated = false;
        std::array<uint64_t, kTp2NumLayers> rem_num{};

        for (int l = 0; l < kTp2NumLayers; ++l) {
            if (saturated[static_cast<size_t>(l)]) continue;
            const uint64_t prod = static_cast<uint64_t>(remaining) * w_q[static_cast<size_t>(l)];
            const uint32_t whole = static_cast<uint32_t>(prod / sum_w);
            rem_num[static_cast<size_t>(l)] = prod % sum_w;
            const uint32_t room = kTp2MaxLayerCap - out_caps[l];
            const uint32_t add = std::min(whole, room);
            out_caps[l] += add;
            granted_this_round += add;
            if (out_caps[l] >= kTp2MaxLayerCap) {
                saturated[static_cast<size_t>(l)] = true;
                any_saturated = true;
            }
        }

        remaining -= granted_this_round;
        if (remaining == 0u) break;

        // If some layer hit the ceiling (384), redistribute leftover budget across unsaturated layers first.
        if (any_saturated && granted_this_round > 0u) {
            continue;
        }

        // Distribute remaining < active_layers slots by largest fractional remainder,
        // breaking ties by prioritizing L0..L3 first, then ascending layer index.
        std::array<int, kTp2NumLayers> order{};
        int active_cnt = 0;
        for (int l = 0; l < kTp2NumLayers; ++l) {
            if (!saturated[static_cast<size_t>(l)]) {
                order[static_cast<size_t>(active_cnt++)] = l;
            }
        }
        std::sort(order.begin(), order.begin() + active_cnt, [&](int a, int b) {
            const uint64_t ra = rem_num[static_cast<size_t>(a)];
            const uint64_t rb = rem_num[static_cast<size_t>(b)];
            if (ra != rb) return ra > rb;
            const bool a_early = (a < 4);
            const bool b_early = (b < 4);
            if (a_early != b_early) return a_early;
            return a < b;
        });

        for (int i = 0; i < active_cnt && remaining > 0u; ++i) {
            const int l = order[static_cast<size_t>(i)];
            if (out_caps[l] < kTp2MaxLayerCap) {
                ++out_caps[l];
                --remaining;
                if (out_caps[l] >= kTp2MaxLayerCap) {
                    saturated[static_cast<size_t>(l)] = true;
                }
            }
        }
    }

    return remaining == 0u;
}

inline bool compute_nonuniform_layer_caps(
    uint32_t total_slots,
    const std::array<double, kTp2NumLayers>& entropy_weights,
    std::array<uint32_t, kTp2NumLayers>& out_caps,
    uint32_t min_layer_cap = kTp2MinLayerCap
) noexcept {
    double w_raw[kTp2NumLayers];
    uint32_t c_raw[kTp2NumLayers];
    for (int l = 0; l < kTp2NumLayers; ++l) w_raw[l] = entropy_weights[static_cast<size_t>(l)];
    const bool ok = compute_nonuniform_layer_caps(total_slots, w_raw, c_raw, min_layer_cap);
    for (int l = 0; l < kTp2NumLayers; ++l) out_caps[static_cast<size_t>(l)] = c_raw[l];
    return ok;
}

// Layer caps for any number of resident slots, not only a multiple of 40.
//
// The multiple of 40 below `total_slots` is split as above. The 0 to 39 slots that are left go one by one
// to the layers with the highest weight that are not full yet, the lower layer id first on a tie. Without
// a remainder the caps are those of the average cap, bit for bit. The floor of a layer is `min_layer_cap`
// or, if the average is lower, the average.
inline bool compute_layer_caps_for_total_slots(
    uint32_t total_slots,
    const std::array<double, kTp2NumLayers>& entropy_weights,
    std::array<uint32_t, kTp2NumLayers>& out_caps,
    uint32_t min_layer_cap = kTp2MinLayerCap
) noexcept {
    constexpr uint32_t kLayers = static_cast<uint32_t>(kTp2NumLayers);
    const uint32_t avg_cap = total_slots / kLayers;
    out_caps.fill(0u);
    if (avg_cap == 0u || total_slots > kLayers * kTp2MaxLayerCap) return false;
    const uint32_t floor_cap = std::min(avg_cap, std::max(1u, min_layer_cap));
    if (!compute_nonuniform_layer_caps(avg_cap * kLayers, entropy_weights, out_caps, floor_cap)) return false;

    std::array<uint32_t, kTp2NumLayers> order{};
    for (uint32_t l = 0u; l < kLayers; ++l) order[l] = l;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return entropy_weights[a] != entropy_weights[b] ? entropy_weights[a] > entropy_weights[b] : a < b;
    });
    uint32_t left = total_slots % kLayers;
    while (left > 0u) { // ends: total_slots fits below the ceiling, so some layer always has room
        for (uint32_t i = 0u; i < kLayers && left > 0u; ++i) {
            uint32_t& cap = out_caps[order[i]];
            if (cap < kTp2MaxLayerCap) {
                ++cap;
                --left;
            }
        }
    }
    return true;
}

} // namespace ds41::tp2_budget
