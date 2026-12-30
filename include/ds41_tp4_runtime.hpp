#pragma once

// ============================================================================
// ds41_tp4_runtime.hpp — Real, 100% Lossless, Full 40-Layer TP4 CUDA Forward
//                        Runtime for DeepSeek-V4.1-Flash-1214 (GB10 sm_121a)
//
// Matches `tools/golden_teacher_1214.py` and `pack/pack_model_1214.py`
// bit-for-bit across every equation, tensor name, dtype, and TP4 shard:
//   1. Zero-copy unified-memory weight binding from `PackVmmLoader` (`rank{r}.ds41`)
//      handling both raw `DTYPE_F8_E8M0` and hybrid `DTYPE_SCALE_HYB` scales.
//   2. Per-slot paged KV cache (`Ds41KvPool`):
//        - Per-layer BF16 sliding-window ring buffers (40 layers x 128 tokens x 512)
//        - Packed CSA2 compressed KV (288 B) + index keys (68 B) for all 4
//          KV source layers `{2, 8, 14, 20}` (ratios `{2, 2, 2, 1}`) with exact
//          odd-token 2:1 softmax-pooling carry state.
//   3. Full 40-layer forward pass (`forward_tokens`) supporting both prefill
//      (`M = 1..4096`) and decode (`M = 1..64`):
//        - Exact pipelined 4-stream mHC Sinkhorn-20 (`hc_attn_*`, `hc_ffn_*`)
//        - Exact Engram conditional memory injection on layers 1 & 14 (with
//          optional `RawUringEngramReader` NVMe direct-seek or pre-fetched rows)
//        - Exact CSA2 attention (`wq_a -> q_norm -> wq_b`, `wkv -> kv_norm + RoPE`,
//          2:1/1:1 compressor, 32-head FP4 sparse indexer + L20 candidate block
//          pruner, `attn_sink` FlashAttention, inverse-RoPE, grouped LoRA `wo_a/wo_b`)
//        - Exact 1214 MXFP4 MoE (`sqrtsoftplus + bias` canonical Top-6 router,
//          `rw * a` BEFORE `BF16 -> block-32 MXFP8 e4m3 -> W2`, ZERO post-W2 multiply,
//          canonical ascending-expert-ID FP32 reduction + FP8 shared expert)
//        - Pluggable TP4 AllReduce (`world_size > 1` via Direct-4 RoCE; no-op on TP1)
//        - Final `pre_mix` 4-stream collapse -> `norm.weight` -> row-sharded
//          `head.weight` (`[32320, 5120]`/rank) -> exact distributed Top-1 /
//          FP64 Philox4x32 Gumbel-Max sampling!
// ============================================================================

#include "ds41_gb10_display_carveout.hpp"
#include "ds41_nvme_offload_spec.hpp"
#include "ds41_nvme_router_pred.hpp"
#include "ds41_tp2_cold_shield.hpp"
#include "ds41_tp2_doorbell_abi.hpp"
#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_experts_format.hpp"
#include "ds41_tp2_memory_budget.hpp"
#include "ds41_tp2_nvme_proxy.hpp"
#include "ds41_tp2_prefill_stream.hpp"
#include "ds41_tp2_nvme_uring.hpp"
#include "ds41_tp2_prefill_tma.hpp"
#include "ds41_tp2_one_w2.hpp"
#include "ds41_prefill_w2_group.hpp"
#include "ds41_tp1_layer_major.hpp"
#include "ds41_tp2_idle_load.hpp"
#include "ds41_tp2_ws_loan.hpp"
#include "ds41_shared_prefill.hpp"
#include "ds41_small_switches.hpp"
#include "ds41_staged_swa.hpp"
#include "ds41_ced_tail_rows.hpp"
#include "ds41_packed_sp_gather.hpp"
#include "ds41_fork_slot_reserve.hpp"
#include "ds41_cold_prefill_opt.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ds41::runtime::tp2_stage_a {

inline constexpr uint32_t kDefaultAvgCap                = ds41::tp::NvmeOffloadSpec::for_world(2).default_avg_cap; // 267: ~69.5% residency (~93.9 GiB)
inline constexpr uint32_t kDefaultPrefillBankSlots      = 16u;  // Stage A default (2 x 16 x 9 MiB = 288 MiB)
inline constexpr uint32_t kDefaultModeBPrefillBankSlots = 8u;   // 2 x 8 x 9 MiB = 144 MiB (reclaims 144 MiB)
// Two nodes: decode borrows the slots of both banks for its misses, and split_decode_row_limit() counts them. With 8 only
// 13 rows fit, with 48 all rows that the smallest layer allows (234 experts: 39), which 8 and 16 chats need. The 720 MiB
// more come out of the memory for experts, so this holds only with DS41_TP2_AVG_CAP=auto, and see large_banks_fit().
inline constexpr uint32_t kTwoNodePrefillBankSlots      = 48u;
// One node: 12 rows instead of 8, for copies of up to 11 tokens (DS41_EDIT_COPY). Each row more takes six places of 18 MiB.
inline constexpr uint32_t kOneNodePrefillBankSlots      = 20u;
inline constexpr uint32_t large_prefill_bank_slots(int world_size) noexcept {
    return world_size == 1 ? kOneNodePrefillBankSlots : kTwoNodePrefillBankSlots;
}
inline constexpr uint32_t kDefaultModeAStagingSlots     = 64u;  // 64 x 9 MiB = 576 MiB (covers M<=10 worst-case 60 misses: all C=1 + c1_opt_tree!)
inline constexpr uint32_t kMinModeAStagingSlots         = 8u;   // Minimum Mode A staging ring (>= top-6 single-token miss)
inline constexpr uint32_t kMaxModeAStagingSlots         = 96u;  // Maximum Mode A staging ring (864 MiB < 1 GiB)
inline constexpr uint32_t kDefaultStagingSlots          = kDefaultModeAStagingSlots; // Mode A default: 64 slots (576 MiB)
inline constexpr uint32_t kDefaultModeBStagingSlots     = 1u;   // 1 x 9 MiB in Mode B (direct-to-resident; reclaims 567 MiB!)
inline constexpr int      kDefaultPartialsMaxM          = 2048; // Fallback when DS41_PF_SCRATCH=0 (240 MiB cap)
inline constexpr int      kDefaultModeBPartialsMaxM     = 64;   // 64 x 6 x 5120 x 4 B = 7.5 MiB when prefill reuses d_pf_scratch_arena_ (reclaims 232.5 MiB!)
inline constexpr uint64_t kDefaultMinFreeRamFloorMiB    = 3072ULL; // 3 GiB hard OS/driver floor
// DS41_TP2_AVG_CAP=auto leaves this much before KV, Engram and the graphs are allocated, about 6.2 GiB after startup.
// Buffers allocated on first use take about 0.9 GiB of that. The rest holds either the full KV pool (1.7 GiB) or the
// vision weights (1.1 GiB with their workspace) and about 0.8 GiB of KV, above the 3.5 GiB admission floor. With 7680 the
// vision weights did not fit again after their first idle unload, and images were refused. The cluster watchdog stops a
// server that stays below 3 GiB.
inline constexpr uint64_t kDefaultAutoHeadroomMiB       = 8704ULL;
// Two nodes serve more requests at once. After many prompts of 300K tokens in parallel, rank 0 keeps about 0.9 GiB more in
// host buffers than one node, and with 8704 the vision weights no longer fit, even on an idle server.
inline constexpr uint64_t kTwoNodeAutoHeadroomMiB       = 9728ULL;
// DS41_TP2_HOLD_MIB: free 2 MiB pages kept away from the experts at the start, for the buffers of the first requests.
inline constexpr uint32_t kDefaultHoldMiB               = 1024u;
// One node with sorted expert slots (DS41_PAGE_KINDS=1) leaves this much more. In 11 starts 59 +- 336 MiB less were free with
// them than without while the server ran.
inline constexpr uint64_t kSortedSlotsHeadroomMiB       = 128ULL;
inline constexpr uint64_t auto_headroom_mib(int world_size, bool sorted_slots = false) noexcept {
    return world_size == 2 ? kTwoNodeAutoHeadroomMiB : kDefaultAutoHeadroomMiB + (world_size == 1 && sorted_slots ? kSortedSlotsHeadroomMiB : 0ULL);
}

// Resolves `rank{r}.experts.bin` path from env override (`DS41_TP2_EXPERTS_BIN`) or
// sibling `.ds41` -> `.experts.bin` substitution.
inline std::string resolve_tp2_experts_bin_path(
    const std::string& pack_path,
    const char* env_override = nullptr
) {
    if (env_override != nullptr && env_override[0] != '\0') {
        return std::string(env_override);
    }
    if (pack_path.empty()) return {};
    constexpr const char kSuffix[] = ".ds41";
    constexpr size_t kSuffixLen = sizeof(kSuffix) - 1u;
    if (pack_path.size() >= kSuffixLen &&
        pack_path.compare(pack_path.size() - kSuffixLen, kSuffixLen, kSuffix) == 0) {
        return pack_path.substr(0, pack_path.size() - kSuffixLen) + ".experts.bin";
    }
    return pack_path + ".experts.bin";
}

// Does the table of a pack list routed experts of the main layers? A pack of some layers may start at any of them, and
// the drafter's experts (`mtp.*`) are in every pack.
template <class Entries>
inline bool pack_has_routed_experts(const Entries& entries) noexcept {
    for (const auto& e : entries) {
        const std::string_view name(e.name, ::strnlen(e.name, sizeof(e.name)));
        if (name.rfind("layers.", 0) == 0 && name.find(".ffn.experts.") != std::string_view::npos) return true;
    }
    return false;
}

// Missing in-pack routed experts (`layers.{L}.ffn.experts.*`) are permitted ONLY on
// NVMe-offload worlds (`W <= 2`) when external `rank{r}.experts.bin` offload is active;
// W=3 and W=4 stay strictly fail-closed.
inline constexpr bool allow_missing_pack_routed_experts(
    int world_size,
    bool offload_active
) noexcept {
    return ds41::tp::uses_nvme_offload(world_size) && offload_active;
}

// Average cap when DS41_TP2_AVG_CAP is not set (130 at W=1, 267 at W=2). The launcher sets that variable.
inline constexpr uint32_t resolve_offload_default_avg_cap(int world_size) noexcept {
    const auto spec = ds41::tp::NvmeOffloadSpec::for_world(world_size);
    return spec.active ? spec.default_avg_cap : kDefaultAvgCap;
}

// NVMe offload (W <= 2) decodes eagerly unless `DS41_TP2_CUDA_GRAPH=1` is set; W=3 and W=4 keep `base_enabled`
// untouched. The `DS41_TP2_*` variables predate TP=1 and apply to both offload worlds.
inline bool effective_cuda_graph_enabled(
    bool base_enabled,
    bool nvme_offload_active,
    const char* tp2_graph_env = nullptr
) noexcept {
    if (!nvme_offload_active) return base_enabled;
    if (!base_enabled) return false;
    return (tp2_graph_env != nullptr && tp2_graph_env[0] != '\0' && std::atoi(tp2_graph_env) != 0);
}

inline uint32_t resolve_clamped_u32_env(
    const char* raw,
    uint32_t default_val,
    uint32_t min_val,
    uint32_t max_val
) noexcept {
    if (!raw || raw[0] == '\0') return std::clamp(default_val, min_val, max_val);
    char* end = nullptr;
    unsigned long long v = std::strtoull(raw, &end, 10);
    if (end == raw || (end && *end != '\0')) return std::clamp(default_val, min_val, max_val);
    if (v < static_cast<unsigned long long>(min_val)) return min_val;
    if (v > static_cast<unsigned long long>(max_val)) return max_val;
    return static_cast<uint32_t>(v);
}

// Resolves `DS41_TP2_POOL_MODE`:
//   - Default / "cuda_malloc" / "mode_a" / "hybrid": Mode A (`HybridCudaMallocHostNuma`, 234.5 GB/s hot tier)
//   - "host_numa" / "mode_b" / "direct_vmm" / "vmm": Mode B (`DirectHostNumaVmm`, clean fallback)
inline ds41::tp2::PoolBackingMode resolve_tp2_pool_mode(const char* env_pool_mode = nullptr) noexcept {
    if (!env_pool_mode || env_pool_mode[0] == '\0') {
        return ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma;
    }
    if (std::strcmp(env_pool_mode, "host_numa") == 0 ||
        std::strcmp(env_pool_mode, "HOST_NUMA") == 0 ||
        std::strcmp(env_pool_mode, "mode_b") == 0 ||
        std::strcmp(env_pool_mode, "MODE_B") == 0 ||
        std::strcmp(env_pool_mode, "modeb") == 0 ||
        std::strcmp(env_pool_mode, "vmm") == 0 ||
        std::strcmp(env_pool_mode, "direct_vmm") == 0 ||
        std::strcmp(env_pool_mode, "direct_host_numa_vmm") == 0 ||
        std::strcmp(env_pool_mode, "b") == 0 ||
        std::strcmp(env_pool_mode, "B") == 0 ||
        std::strcmp(env_pool_mode, "0") == 0) {
        return ds41::tp2::PoolBackingMode::DirectHostNumaVmm;
    }
    return ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma;
}

inline bool is_tp2_avg_cap_auto(const char* env_avg_cap) noexcept {
    if (!env_avg_cap || env_avg_cap[0] == '\0') return false;
    return std::strcmp(env_avg_cap, "auto") == 0 || std::strcmp(env_avg_cap, "AUTO") == 0;
}

inline uint32_t resolve_tp2_avg_cap(
    const char* env_avg_cap = nullptr,
    uint32_t default_avg_cap = kDefaultAvgCap
) noexcept {
    if (is_tp2_avg_cap_auto(env_avg_cap)) {
        return std::clamp(default_avg_cap, 1u, ds41::tp2::kNumExperts);
    }
    return resolve_clamped_u32_env(env_avg_cap, default_avg_cap, 1u, ds41::tp2::kNumExperts);
}

// The raw slot size behind a resident slot size: 18 MiB (W=1) or 9 MiB (W=2) for a compact slot, else the size itself.
inline constexpr uint64_t raw_slot_bytes_of(uint64_t resident_slot_bytes) noexcept {
    for (int w = 1; w <= 2; ++w) {
        const auto l = ds41::tp2::compact_slot_layout(ds41::tp::NvmeOffloadSpec::for_world(w).blob_offsets());
        if (resident_slot_bytes == l.stride_bytes) return l.raw.slot_bytes;
    }
    return resident_slot_bytes;
}

// DS41_TP2_AVG_CAP is a memory budget in raw slots per layer. This is the number of residents of `slot_bytes` that
// fit in it. So a setting that was checked for free RAM keeps its RAM, and compact slots hold more experts.
inline constexpr uint32_t residents_for_avg_cap(uint32_t avg_cap, uint64_t slot_bytes) noexcept {
    if (slot_bytes == 0ULL) return avg_cap;
    const uint64_t cap = avg_cap * raw_slot_bytes_of(slot_bytes) / slot_bytes;
    return cap < ds41::tp2::kNumExperts ? static_cast<uint32_t>(cap) : ds41::tp2::kNumExperts;
}
static_assert(residents_for_avg_cap(kDefaultAvgCap, ds41::tp2::kExpertSlotBytes) == kDefaultAvgCap);
static_assert(residents_for_avg_cap(kDefaultAvgCap, ds41::tp2::compact_slot_layout(1152).stride_bytes) == 278u);
static_assert(residents_for_avg_cap(252u, ds41::tp2::compact_slot_layout(1152).stride_bytes) == 262u);
static_assert(residents_for_avg_cap(130u, ds41::tp::NvmeOffloadSpec::for_world(1).slot_bytes) == 130u);
static_assert(residents_for_avg_cap(130u, ds41::tp2::compact_slot_layout(2304).stride_bytes) == 135u);

// DS41_TP2_AVG_CAP=auto: the number of resident slots, over all layers, that MemAvailable and the display
// carve-out pay for. An average cap is a multiple of 40 slots and leaves up to 39 of them unused.
inline uint32_t compute_auto_total_slots(
    uint64_t avail_mib,
    uint64_t min_free_ram_mib,
    uint64_t aux_bytes,
    uint64_t carveout_backed_bytes,
    uint64_t slot_bytes,
    uint64_t target_headroom_mib = kDefaultAutoHeadroomMiB,
    uint32_t fallback_avg_cap = kDefaultAvgCap
) noexcept {
    constexpr uint32_t kMaxTotal = ds41::tp2::kNumLayers * ds41::tp2::kNumExperts;
    if (avail_mib == 0ULL) {
        return std::clamp(fallback_avg_cap, 1u, ds41::tp2::kNumExperts) * ds41::tp2::kNumLayers;
    }
    const uint64_t eff_floor_mib = std::max<uint64_t>(
        kDefaultMinFreeRamFloorMiB, std::max<uint64_t>(min_free_ram_mib, target_headroom_mib));
    const uint64_t aux_mib = (aux_bytes + (1ULL << 20) - 1ULL) >> 20;
    const uint64_t linux_budget_mib = (avail_mib > eff_floor_mib + aux_mib)
        ? (avail_mib - eff_floor_mib - aux_mib)
        : 0ULL;
    const uint64_t total_budget_bytes = (linux_budget_mib << 20) + carveout_backed_bytes;
    return static_cast<uint32_t>(
        std::min<uint64_t>(total_budget_bytes / std::max<uint64_t>(slot_bytes, 1ULL), kMaxTotal));
}

// The same budget as a whole average cap.
inline uint32_t compute_auto_tp2_avg_cap(
    uint64_t avail_mib,
    uint64_t min_free_ram_mib,
    uint64_t aux_bytes,
    uint64_t carveout_backed_bytes,
    uint64_t slot_bytes,
    uint64_t target_headroom_mib = kDefaultAutoHeadroomMiB,
    uint32_t fallback_avg_cap = kDefaultAvgCap
) noexcept {
    return compute_auto_total_slots(avail_mib, min_free_ram_mib, aux_bytes, carveout_backed_bytes, slot_bytes,
                                    target_headroom_mib, fallback_avg_cap) / ds41::tp2::kNumLayers;
}

inline uint64_t plan_carveout_resident_bytes(
    const std::array<uint32_t, ds41::tp2::kNumLayers>& caps,
    uint64_t slot_bytes,
    uint64_t carveout_remaining_bytes,
    uint64_t alignment = ds41::gb10_carveout::kCarveoutDefaultSubAlign
) noexcept {
    if (carveout_remaining_bytes == 0ULL || slot_bytes == 0ULL) return 0ULL;
    if (alignment == 0ULL || (alignment & (alignment - 1ULL)) != 0ULL) return 0ULL;
    uint64_t cursor = 0ULL;
    uint64_t backed = 0ULL;
    for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
        const uint64_t layer_bytes = static_cast<uint64_t>(caps[l]) * slot_bytes;
        if (layer_bytes == 0ULL) continue;
        const uint64_t aligned = ds41::gb10_carveout::align_up_pow2(cursor, alignment);
        if (aligned < cursor || aligned > carveout_remaining_bytes) continue;
        if (layer_bytes <= carveout_remaining_bytes - aligned) {
            cursor = aligned + layer_bytes;
            backed += layer_bytes;
        }
    }
    return backed;
}

// Can this rank start with large_prefill_bank_slots()? All ranks have to say yes (tp2_ws::large_banks_agreed). A fixed
// DS41_TP2_AVG_CAP was chosen for the smaller banks, and up to 720 MiB more could stop its start. With less than 48 GiB free
// (a Spark has about 100 here) a layer keeps so few experts that they set the row limit, not the banks.
inline constexpr uint64_t kLargeBanksMinAvailMiB = 48ULL * 1024ULL;
inline constexpr bool large_banks_fit(int world_size, bool mode_a, bool auto_cap, uint64_t avail_mib) noexcept {
    return (world_size == 1 || world_size == 2) && mode_a && auto_cap && avail_mib >= kLargeBanksMinAvailMiB;
}

// A prefill bank is one registered slab, so it holds at most the slab split of its stride: 112 slots at 9 MiB, 56 at
// 18 MiB. The split of a compact stride is the same or larger by a slot or two.
inline uint32_t resolve_tp2_prefill_bank_slots(
    const char* env_slots = nullptr,
    uint32_t default_slots = kDefaultPrefillBankSlots,
    uint64_t slot_bytes = ds41::tp2::kExpertSlotBytes
) noexcept {
    const uint32_t max_slots = std::max(1u, ds41::tp2::expert_slab_layout(slot_bytes).split_slots);
    return resolve_clamped_u32_env(env_slots, default_slots, 1u, max_slots);
}

inline uint32_t resolve_tp2_staging_slots(
    const char* env_slots = nullptr,
    uint32_t default_slots = kDefaultStagingSlots
) noexcept {
    return resolve_clamped_u32_env(env_slots, default_slots, 1u, ds41::tp2::kMaxInlinePromotions);
}

inline uint32_t resolve_tp2_staging_slots_for_mode(
    ds41::tp2::PoolBackingMode mode,
    const char* env_slots = nullptr,
    int world_size = 2
) noexcept {
    const auto spec = ds41::tp::NvmeOffloadSpec::for_world(world_size);
    // The ring is one registered slab too, in both modes: at 18 MiB per slot the 1 GiB limit allows 56 slots.
    const uint32_t slab_slots = spec.active ? spec.slab_layout().split_slots : ds41::tp2::kNumExperts;
    if (mode == ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma) {
        const uint32_t def_slots = spec.active ? spec.default_staging_slots : kDefaultModeAStagingSlots;
        return resolve_clamped_u32_env(env_slots, def_slots, kMinModeAStagingSlots,
                                       std::min(kMaxModeAStagingSlots, slab_slots));
    }
    return resolve_clamped_u32_env(env_slots, kDefaultModeBStagingSlots, 1u,
                                   std::min(ds41::tp2::kMaxInlinePromotions, slab_slots));
}

// Layer caps for an exact number of resident slots (DS41_TP2_AVG_CAP=auto).
inline bool compute_stage_a_layer_caps_for_total(
    uint32_t total_slots,
    std::array<uint32_t, ds41::tp2::kNumLayers>& out_caps,
    uint32_t& out_min_cap,
    uint32_t& out_max_cap,
    uint32_t min_layer_cap = ds41::tp2_budget::kTp2MinLayerCap,
    ds41::tp2_budget::CapProfile profile = ds41::tp2_budget::CapProfile::Entropy
) noexcept {
    out_min_cap = 0u;
    out_max_cap = 0u;
    if (!ds41::tp2_budget::compute_layer_caps_for_total_slots(
            total_slots, ds41::tp2_budget::cap_profile_weights(profile), out_caps, min_layer_cap)) {
        return false;
    }
    uint32_t mn = ds41::tp2::kNumExperts;
    uint32_t mx = 0u;
    for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
        if (out_caps[l] < mn) mn = out_caps[l];
        if (out_caps[l] > mx) mx = out_caps[l];
    }
    out_min_cap = mn;
    out_max_cap = mx;
    return true;
}

inline bool compute_stage_a_layer_caps(
    uint32_t avg_cap,
    std::array<uint32_t, ds41::tp2::kNumLayers>& out_caps,
    uint32_t& out_min_cap,
    uint32_t& out_max_cap,
    uint32_t min_layer_cap = ds41::tp2_budget::kTp2MinLayerCap,
    ds41::tp2_budget::CapProfile profile = ds41::tp2_budget::CapProfile::Entropy
) noexcept {
    const uint32_t avg = (avg_cap <= ds41::tp2::kNumExperts) ? avg_cap : 0u; // 0 fails below
    return compute_stage_a_layer_caps_for_total(
        avg * ds41::tp2::kNumLayers, out_caps, out_min_cap, out_max_cap, min_layer_cap, profile);
}

inline uint64_t mib_up(uint64_t bytes) noexcept { return (bytes + (1ULL << 20) - 1ULL) >> 20; }

// The measured reserve includes the usual engine floor. Add only the increase, both for auto and for the advice.
inline constexpr uint64_t kAutoHeadroomFloorMiB = 3584ULL;
inline constexpr uint64_t headroom_for_floor(uint64_t measured_mib, uint64_t floor_mib) noexcept {
    return measured_mib + (floor_mib > kAutoHeadroomFloorMiB ? floor_mib - kAutoHeadroomFloorMiB : 0ULL);
}

// What one rank plans its resident slots with. Exchanged between the ranks as raw bytes, so without padding.
struct AutoSlotBudget {
    uint64_t avail_mib                = 0ULL;
    uint64_t min_free_ram_mib         = 0ULL;
    uint64_t aux_bytes                = 0ULL;
    uint64_t carveout_remaining_bytes = 0ULL;
    uint64_t slot_bytes               = 0ULL;
    uint64_t target_headroom_mib      = kDefaultAutoHeadroomMiB;
    uint32_t min_layer_cap            = 0u;
    uint32_t fallback_avg_cap         = 0u;

    void reserve_startup(uint64_t later_bytes, uint64_t hidden_mib) noexcept {
        // Use the engine floor before adding whole pages and Engram buffers. The measurement already includes them.
        target_headroom_mib = headroom_for_floor(target_headroom_mib, min_free_ram_mib);
        min_free_ram_mib += mib_up(later_bytes);
        // The final check sees MemAvailable alone.
        if (target_headroom_mib > min_free_ram_mib) avail_mib += std::min(hidden_mib, target_headroom_mib - min_free_ram_mib);
    }

    uint32_t max_total(uint64_t carveout_bytes) const noexcept {
        return compute_auto_total_slots(avail_mib, min_free_ram_mib, aux_bytes, carveout_bytes, slot_bytes,
                                        target_headroom_mib, fallback_avg_cap);
    }

    // The layers outside the display carve-out stay within the RAM budget. Which layers fit into the carve-out
    // depends on their caps, so each total is planned on its own: a smaller one can need more RAM.
    bool fits(uint32_t total, ds41::tp2_budget::CapProfile profile, uint32_t slots_outside = 0u) const noexcept {
        std::array<uint32_t, ds41::tp2::kNumLayers> caps{};
        uint32_t mn = 0u;
        uint32_t mx = 0u;
        if (!compute_stage_a_layer_caps_for_total(total, caps, mn, mx, min_layer_cap, profile)) return false;
        if (ds41::tp2::rotate_slots_fit(slots_outside, mn)) { // else the server runs without them
            for (uint32_t& c : caps) c -= slots_outside;
        }
        return total <= max_total(plan_carveout_resident_bytes(caps, slot_bytes, carveout_remaining_bytes));
    }
};
static_assert(sizeof(AutoSlotBudget) == 6u * sizeof(uint64_t) + 2u * sizeof(uint32_t));

// The largest total that fits on this rank.
inline uint32_t solve_auto_total_slots(
    uint64_t avail_mib,
    uint64_t min_free_ram_mib,
    uint64_t aux_bytes,
    uint64_t carveout_remaining_bytes,
    uint64_t slot_bytes,
    uint32_t min_layer_cap,
    uint32_t fallback_avg_cap,
    ds41::tp2_budget::CapProfile profile = ds41::tp2_budget::CapProfile::Entropy,
    uint64_t target_headroom_mib = kDefaultAutoHeadroomMiB,
    uint32_t slots_outside = 0u
) noexcept {
    const AutoSlotBudget b{avail_mib, min_free_ram_mib, aux_bytes, carveout_remaining_bytes, slot_bytes,
                           target_headroom_mib, min_layer_cap, fallback_avg_cap};
    const uint32_t ram_only = b.max_total(0ULL);
    if (avail_mib == 0ULL) return ram_only;
    for (uint32_t total = b.max_total(carveout_remaining_bytes); total > ram_only; --total) {
        if (b.fits(total, profile, slots_outside)) return total;
    }
    return ram_only;
}

// The largest total that fits on every rank. The smallest of the ranks' own totals need not fit on the others, so
// the search goes on down from there. Every rank runs it over the same budgets and gets the same total without
// another exchange. It ends at the latest at the smallest RAM-only total, which needs no carve-out.
inline uint32_t solve_common_auto_total_slots(
    const AutoSlotBudget* ranks,
    int world_size,
    ds41::tp2_budget::CapProfile profile = ds41::tp2_budget::CapProfile::Entropy,
    uint32_t slots_outside = 0u
) noexcept {
    // Rotation is local to one rank. Keep the two-rank budget message unchanged.
    if (world_size != 1) slots_outside = 0u;
    uint32_t total    = std::numeric_limits<uint32_t>::max();
    uint32_t ram_only = total;
    for (int r = 0; r < world_size; ++r) {
        const AutoSlotBudget& b = ranks[r];
        total = std::min(total, solve_auto_total_slots(
            b.avail_mib, b.min_free_ram_mib, b.aux_bytes, b.carveout_remaining_bytes, b.slot_bytes,
            b.min_layer_cap, b.fallback_avg_cap, profile, b.target_headroom_mib, slots_outside));
        ram_only = std::min(ram_only, b.max_total(0ULL));
    }
    while (total > ram_only && !std::all_of(ranks, ranks + world_size, [&](const AutoSlotBudget& b) noexcept {
               return b.fits(total, profile, slots_outside);
           })) {
        --total;
    }
    return total;
}

// `later_bytes`: what the start is known to take after the experts. `advice_headroom_mib`: reserve at the usual floor.
inline bool check_tp2_mem_budget(
    uint64_t avail_mib,
    uint64_t min_free_ram_mib,
    uint64_t resident_bytes,
    uint64_t aux_bytes,
    uint64_t slot_bytes,
    uint32_t requested_avg_cap,
    uint32_t* out_recommended_avg_cap = nullptr,
    std::string* err_out = nullptr,
    uint64_t carveout_backed_bytes = 0ULL,
    uint64_t later_bytes = 0ULL,
    uint64_t advice_headroom_mib = 0ULL
) {
    if (out_recommended_avg_cap) *out_recommended_avg_cap = requested_avg_cap;
    if (avail_mib == 0ULL) return true; // /proc/meminfo unavailable (e.g. non-Linux host tests)
    const uint64_t floor_mib = std::max<uint64_t>(min_free_ram_mib, kDefaultMinFreeRamFloorMiB);
    // Display carve-out resides in physical LPDDR5X outside Linux MemTotal; subtract it from Linux RAM pressure!
    const uint64_t linux_resident_bytes = (resident_bytes > carveout_backed_bytes)
        ? (resident_bytes - carveout_backed_bytes)
        : 0ULL;
    const uint64_t need_bytes = linux_resident_bytes + aux_bytes + later_bytes;
    const uint64_t need_mib = (need_bytes + (1ULL << 20) - 1ULL) >> 20;
    if (avail_mib >= floor_mib + need_mib) {
        return true;
    }
    const uint64_t aux_mib = (aux_bytes + (1ULL << 20) - 1ULL) >> 20;
    const uint64_t later_mib  = (later_bytes + (1ULL << 20) - 1ULL) >> 20;
    const uint64_t keep_mib   = std::max(floor_mib + later_mib, headroom_for_floor(advice_headroom_mib, floor_mib)) + aux_mib;
    const uint64_t per_avg_cap_bytes =
        static_cast<uint64_t>(ds41::tp2::kNumLayers) * std::max<uint64_t>(slot_bytes, 1ULL);
    // Display memory holds experts, but not what the start needs beside them.
    const uint64_t total_budget_res_bytes = avail_mib > keep_mib ? ((avail_mib - keep_mib) << 20) + carveout_backed_bytes : 0ULL;
    uint32_t rec = static_cast<uint32_t>(total_budget_res_bytes / per_avg_cap_bytes);
    if (rec > ds41::tp2::kNumExperts) rec = ds41::tp2::kNumExperts;
    if (out_recommended_avg_cap) *out_recommended_avg_cap = rec;
    if (err_out) {
        // The setting counts raw slots, so name one whose memory fits (residents_for_avg_cap never exceeds it).
        const uint64_t rec_setting = std::min<uint64_t>(
            total_budget_res_bytes / (static_cast<uint64_t>(ds41::tp2::kNumLayers) * raw_slot_bytes_of(slot_bytes)), ds41::tp2::kNumExperts);
        *err_out = "NVMe offload RAM budget exceeded: MemAvailable=" + std::to_string(avail_mib) +
                   " MiB < planned=" + std::to_string(need_mib) + " MiB + floor=" + std::to_string(floor_mib) +
                   " MiB (requested " + std::to_string(requested_avg_cap) + " residents per layer; " +
                   (rec_setting == 0ULL ? "this rank has too little free RAM for the offload)"
                                        : "this rank has room for DS41_TP2_AVG_CAP=" + std::to_string(rec_setting) +
                                          ", set the smallest number that any rank names on ALL ranks)");
    }
    return false;
}

// How much of `wanted_bytes` can be held while the experts get their memory without going below the RAM floor.
inline uint64_t hold_bytes_above_floor(
    uint64_t avail_mib,
    uint64_t min_free_ram_mib,
    uint64_t resident_bytes,
    uint64_t carveout_backed_bytes,
    uint64_t wanted_bytes
) noexcept {
    const uint64_t taken_mib = std::max(min_free_ram_mib, kDefaultMinFreeRamFloorMiB) +
                               ((resident_bytes - std::min(resident_bytes, carveout_backed_bytes)) >> 20) + 1ULL;
    return avail_mib > taken_mib ? std::min(wanted_bytes, (avail_mib - taken_mib) << 20) : 0ULL;
}

inline uint64_t compute_expb_boot_meta_digest(const ds41::tp2::Ds41ExpbIndex& idx) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix_bytes = [&](const uint8_t* p, size_t n) noexcept {
        for (size_t i = 0u; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
    };
    auto mix_u64 = [&](uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
    };
    mix_bytes(idx.hdr.checkpoint_sha256, 32u);
    mix_bytes(idx.hdr.order_sha256, 32u);
    mix_u64(idx.hdr.world_size);
    mix_u64(idx.hdr.num_layers);
    mix_u64(idx.hdr.experts_per_layer);
    mix_u64(idx.hdr.hidden_size);
    mix_u64(idx.hdr.inter_rank);
    mix_u64(idx.hdr.blob_stride_bytes);
    mix_u64(idx.hdr.payload_bytes);
    return h;
}

inline bool validate_expb_for_offload_runtime(
    const ds41::tp2::Ds41ExpbIndex& idx,
    int expected_world_size,
    int expected_rank,
    std::string* err_out = nullptr
) {
    if (!idx.valid()) {
        if (err_out) *err_out = "DS41EXPB index invalid";
        return false;
    }
    const auto spec = ds41::tp::NvmeOffloadSpec::for_world(expected_world_size);
    if (!spec.active) {
        if (err_out) *err_out = "DS41EXPB offload unsupported for world_size=" + std::to_string(expected_world_size);
        return false;
    }
    if (idx.hdr.world_size != static_cast<uint32_t>(expected_world_size)) {
        if (err_out) *err_out = "DS41EXPB world_size mismatch (expected " + std::to_string(expected_world_size) + ")";
        return false;
    }
    if (idx.hdr.rank != static_cast<uint32_t>(expected_rank)) {
        if (err_out) *err_out = "DS41EXPB rank mismatch";
        return false;
    }
    if (idx.hdr.num_layers != ds41::tp2::kNumLayers ||
        idx.hdr.experts_per_layer != ds41::tp2::kNumExperts ||
        idx.hdr.hidden_size != static_cast<uint32_t>(ds41::kHiddenSize) ||
        idx.hdr.inter_rank != static_cast<uint32_t>(spec.inter_per_rank)) {
        if (err_out) {
            *err_out = "DS41EXPB geometry mismatch (expected 40L x 384E x H=5120 x I=" +
                       std::to_string(spec.inter_per_rank) + ")";
        }
        return false;
    }
    const uint64_t compact_bytes = ds41::tp2::compact_slot_layout(spec.blob_offsets()).stride_bytes;
    if (idx.hdr.blob_stride_bytes != spec.slot_bytes && idx.hdr.blob_stride_bytes != compact_bytes) {
        if (err_out) {
            *err_out = "DS41EXPB blob_stride_bytes mismatch (expected " + std::to_string(spec.slot_bytes >> 20) +
                       ".000 MiB, or " + std::to_string(compact_bytes) + " B with packed scales)";
        }
        return false;
    }
    return true;
}

inline bool validate_expb_for_tp2_runtime(
    const ds41::tp2::Ds41ExpbIndex& idx,
    int expected_rank,
    std::string* err_out = nullptr
) {
    return validate_expb_for_offload_runtime(idx, 2, expected_rank, err_out);
}

struct Tp2EwmaTracker {
    // `missing` takes the steps with a decode pass, and one per layer at most. It does not look at the lookups: the drive
    // thread may count the hits of the last layers later, but never a miss, because the GPU waits for that one. So both
    // nodes take the same samples. `named` are those of them that the guess from past requests had named.
    static constexpr uint64_t kMostMissing = ds41::tp2::kNumLayers;

    float    ewma         = 0.0f; // share of the lookups that miss
    float    missing      = 0.0f; // experts per step that miss
    float    named        = 0.0f;
    bool     missing_known = false; // has seen a step with a decode pass
    bool     initialized  = false;
    uint64_t prev_lookups = 0ULL;
    uint64_t prev_misses  = 0ULL;
    uint64_t prev_named   = 0ULL;
    uint64_t last_step_id = 0ULL;

    void reset() noexcept {
        ewma         = 0.0f;
        missing      = 0.0f;
        named        = 0.0f;
        missing_known = false;
        initialized  = false;
        prev_lookups = 0ULL;
        prev_misses  = 0ULL;
        prev_named   = 0ULL;
        last_step_id = 0ULL;
    }

    void update(
        uint64_t step_id,
        uint64_t total_lookups,
        uint64_t total_misses,
        bool decoded = false,
        uint64_t total_named = 0ULL,
        float alpha = 0.2f
    ) noexcept {
        const uint64_t dl = (total_lookups >= prev_lookups) ? (total_lookups - prev_lookups) : 0ULL;
        const uint64_t dm = (total_misses >= prev_misses) ? (total_misses - prev_misses) : 0ULL;
        if (dl > 0ULL) {
            const float step_rate = std::clamp(
                static_cast<float>(dm) / static_cast<float>(dl), 0.0f, 1.0f);
            ewma = initialized ? ((1.0f - alpha) * ewma + alpha * step_rate) : step_rate;
            initialized = true;
        }
        if (decoded) {
            const uint64_t dn    = (total_named >= prev_named) ? (total_named - prev_named) : 0ULL;
            const float    now   = static_cast<float>(std::min(dm, kMostMissing));
            const float    known = dm > 0ULL ? now * (static_cast<float>(std::min(dn, dm)) / static_cast<float>(dm)) : 0.0f; // the limit keeps the share
            missing       = missing_known ? (1.0f - alpha) * missing + alpha * now : now;
            named         = missing_known ? (1.0f - alpha) * named + alpha * known : known;
            missing_known = true;
        }
        prev_lookups = total_lookups;
        prev_misses  = total_misses;
        prev_named   = total_named;
        last_step_id = step_id;
    }

    bool  is_initialized() const noexcept { return initialized; }
    float rate() const noexcept { return ewma; }
    float observed_rate_or_neg1() const noexcept { return initialized ? ewma : -1.0f; }
};

inline bool check_tp2_faulted(
    bool proxy_faulted,
    bool uring_faulted,
    bool prefill_uring_faulted,
    const ds41::tp2::Tp2DoorbellAbi* doorbell_host,
    const uint32_t* gpu_fault_host = nullptr
) noexcept {
    if (proxy_faulted || uring_faulted || prefill_uring_faulted) return true;
    if (doorbell_host != nullptr &&
        doorbell_host->load_fault_acquire() != ds41::tp2::kTp2FaultNone) {
        return true;
    }
    if (gpu_fault_host != nullptr &&
        __atomic_load_n(gpu_fault_host, __ATOMIC_ACQUIRE) != ds41::tp2::kTp2FaultNone) {
        return true;
    }
    return false;
}

// Builds the fixed-buffer registration list for Mode A (`HybridCudaMallocHostNuma`):
//   - [0]: demand staging ring (`HOST_NUMA`, <= 1 GiB)
//   - [1]: 4 KiB mod-8 dummy pad buffer
// Resident expert slabs live in `cudaMalloc` (or GB10 Display Carve-Out VMM) and are NOT
// registered with `io_uring_register_buffers`.
inline constexpr uint16_t kModeAStagingBufIdx = 0u;
inline constexpr uint16_t kModeAPadBufIdx     = 1u;

inline bool build_mode_a_registered_buffers(
    const ds41::tp2::Tp2HostNumaSlab& staging_slab,
    const ds41::tp2::Tp2HostNumaSlab& pad_slab,
    std::vector<ds41::tp2::RegisteredBufDesc>& out_bufs
) {
    out_bufs.clear();
    if (!staging_slab || !pad_slab) return false;
    out_bufs.reserve(2u);
    out_bufs.push_back(ds41::tp2::RegisteredBufDesc{
        const_cast<void*>(staging_slab.data()), staging_slab.requested_bytes()});
    out_bufs.push_back(ds41::tp2::RegisteredBufDesc{
        const_cast<void*>(pad_slab.data()), pad_slab.requested_bytes()});
    return ds41::tp2::validate_registered_buffers(out_bufs);
}

// Next-layer read-ahead has one source of guesses at a time: the router of the next layer on the GPU
// (`DS41_OFFLOAD_ROUTER_PRED=1`, the default on one node), else the requests the proxy has served
// (`DS41_TP2_LOOKAHEAD_MAX`, Mode A). The reads and their memory are the same for both. With `by_misses`, the default on
// two nodes, both are there and every decode pass has one of them (ds41::router_pred::GuessSwitch).
struct ReadAheadPlan {
    uint32_t max_guesses = 0u; // Experts per layer, 0 = off
    uint32_t history_max = 0u; // ... of a guess from past requests, 0 = the router guesses
    constexpr uint32_t slots() const noexcept { return ds41::tp2::probation_slots_for(max_guesses); }
};

inline ReadAheadPlan plan_read_ahead(const ds41::router_pred::Config& router, const char* env_lookahead_max,
                                     bool is_mode_a, int world_size) noexcept {
    if (router.enabled && !router.by_misses) return {router.max_candidates, 0u};
    const uint32_t n = ds41::tp2::resolve_lookahead_max(env_lookahead_max, is_mode_a, world_size);
    return {router.by_misses && n > 0u ? std::max(n, router.max_candidates) : n, n}; // DS41_TP2_LOOKAHEAD_MAX=0 turns off both
}

// Read-ahead memory: registers the slab with the decode ring and hands its slots to the proxy.
inline void attach_probation_slab(
    ds41::tp2::Tp2HostNumaSlab& slab,
    std::vector<ds41::tp2::RegisteredBufDesc>& bufs,
    ds41::tp2::Tp2PoolBacking& backing
) {
    backing.probation_base    = slab.bytes_ptr();
    backing.probation_slots   = static_cast<uint32_t>(slab.requested_bytes() / backing.slot_bytes);
    backing.probation_buf_idx = static_cast<uint16_t>(bufs.size());
    bufs.push_back(ds41::tp2::RegisteredBufDesc{backing.probation_base, slab.requested_bytes()});
}

// The staging capacities of `backing` become part of the cross-rank startup digest.
inline void set_staging_agreement(ds41::tp2::Tp2ExpertCacheConfig& cfg, const ds41::tp2::Tp2PoolBacking& backing) noexcept {
    cfg.staging_slots      = backing.demand_staging_slots;
    cfg.overflow_slots     = backing.overflow_staging_total_slots;
    cfg.prefill_bank_slots = backing.prefill_bank_slots;
}

// Compact resident slots need the vote of every rank. Without votes (no collective hook) several ranks use raw slots.
inline bool compact_slots_agreed(bool local_ok, int world_size, const uint64_t* votes) noexcept {
    if (world_size <= 1) return local_ok;
    if (!local_ok || votes == nullptr) return false;
    return std::all_of(votes, votes + world_size, [](uint64_t v) { return (v & 1ULL) != 0ULL; }); // tp2_ws::slot_vote
}

// Largest batch that decodes on the split hot/cold path; larger ones take the slower prefill bank path.
// In the worst case all six picks of a row miss. Mode A must be able to stage all of them at once.
inline constexpr uint32_t split_decode_row_limit(
    uint32_t min_layer_cap,
    uint32_t partials_max_m,
    bool mode_a,
    uint32_t stage_slots, // demand + overflow
    uint32_t fewest_residents = ds41::tp2::kNumExperts // Tp2ExpertCacheDir::fewest_residents
) noexcept {
    uint32_t rows = std::min(partials_max_m, min_layer_cap / ds41::tp2::kTopK);
    const uint32_t max_cold = ds41::tp2::kNumExperts - std::min({min_layer_cap, fewest_residents, ds41::tp2::kNumExperts});
    if (mode_a && max_cold > stage_slots) rows = std::min(rows, stage_slots / ds41::tp2::kTopK);
    return rows;
}
static_assert(split_decode_row_limit(234u, 64u, true, 64u + 2u * kDefaultModeBPrefillBankSlots) == 13u);
static_assert(split_decode_row_limit(234u, 64u, true, 64u + 2u * kTwoNodePrefillBankSlots) == 39u);
static_assert(split_decode_row_limit(120u, 64u, true, 32u + 2u * kOneNodePrefillBankSlots) == 12u); // one node: ring of 32

// Shared canonical preload helper for Mode A (staging -> H2D copy) and Mode B (direct VMM):
// reads initial resident experts (`disk_slot < cap[L]`) in deterministic lockstep order via
// `io_uring`, commits each slot in the layout of its resident reference (raw or compact), publishes `hot_slot_ptrs`, fences
// ARM64 C2C visibility, and computes the exact startup residency digest.
template <typename ReadDstFn, typename BufIdxFn, typename CommitSlotFn>
inline bool preload_residency_from_expb(
    const ds41::tp2::Ds41ExpbIndex& expb_idx,
    const std::array<uint32_t, ds41::tp2::kNumLayers>& layer_caps,
    uint32_t prefill_chunk_m,
    ds41::tp2::PoolBackingMode expected_mode,
    uint32_t max_batch,
    ds41::tp2::Tp2NvmeUringEngine& uring,
    const ds41::tp2::Tp2PoolBacking& backing,
    ds41::tp2::Tp2SplitSlotTable& split_table,
    ds41::tp2::Tp2ExpertCacheDir& cache_dir,
    uint64_t& out_residency_digest_u64,
    ReadDstFn&& read_dst_fn,
    BufIdxFn&& buf_idx_fn,
    CommitSlotFn&& commit_slot_fn,
    std::string* err_out = nullptr,
    ds41::tp2::EvictionPolicy eviction = ds41::tp2::EvictionPolicy::DecayingLfu
) {
    out_residency_digest_u64 = 0ULL;
    if (!expb_idx.valid() || backing.mode != expected_mode || max_batch == 0u ||
        backing.slot_bytes != expb_idx.hdr.blob_stride_bytes) {
        if (err_out) *err_out = "invalid NVMe residency preload arguments";
        return false;
    }

    ds41::tp2::Tp2ExpertCacheConfig ccfg{};
    ccfg.has_explicit_layer_caps = true;
    ccfg.explicit_layer_caps     = layer_caps;
    ccfg.nonuniform_caps         = true;
    ccfg.policy                  = eviction; // part of the cross-rank startup digest
    ccfg.backing_mode            = expected_mode;
    ccfg.prefill_chunk_m         = prefill_chunk_m;
    ccfg.world_size              = expb_idx.hdr.world_size;
    ccfg.expert_slot_bytes       = backing.resident_slot_stride(); // part of the cross-rank startup digest
    ccfg.writable_slots          = backing.writable_slots();
    set_staging_agreement(ccfg, backing);
    ccfg.boot_meta_digest        = compute_expb_boot_meta_digest(expb_idx);

    if (!cache_dir.init_from_expb(ccfg, expb_idx)) {
        if (err_out) *err_out = "Tp2ExpertCacheDir::init_from_expb failed";
        return false;
    }

    split_table.clear();
    std::vector<ds41::tp2::ExpertReadOp> ops(max_batch);
    const size_t slot_bytes = static_cast<size_t>(expb_idx.hdr.blob_stride_bytes);

    for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
        const uint32_t cap = cache_dir.layer_cap(l);
        for (uint32_t s = 0u; s < cap; ) {
            const uint32_t batch = std::min<uint32_t>(max_batch, cap - s);
            for (uint32_t i = 0u; i < batch; ++i) {
                const uint32_t slot = s + i;
                const uint16_t eid  = expb_idx.eid_of_disk_slot[l][ds41::tp2::boot_rank_of_slot(slot, cap, ccfg.writable_slots)];
                uint8_t* read_dst   = read_dst_fn(l, slot, i);
                uint8_t* res_dst    = backing.resident_slot_ptr(l, slot);
                if (!read_dst || !res_dst || eid >= ds41::tp2::kNumExperts) {
                    if (err_out) *err_out = "staging or resident slot pointer missing during preload";
                    return false;
                }
                ops[i].file_offset = expb_idx.byte_offset_of[l][eid];
                ops[i].dst         = ds41::tp2::slot_ref_address(read_dst);
                ops[i].byte_len    = static_cast<uint32_t>(slot_bytes);
                ops[i].buf_index   = buf_idx_fn(l, slot, i);
                ops[i].slot_tag    = slot;
            }
            if (!uring.read_experts_sync(ops.data(), batch, ds41::tp2::IoPriority::DemandMiss)) {
                if (err_out) *err_out = "initial NVMe expert preload read failed";
                return false;
            }
            for (uint32_t i = 0u; i < batch; ++i) {
                const uint32_t slot = s + i;
                const uint16_t eid  = expb_idx.eid_of_disk_slot[l][ds41::tp2::boot_rank_of_slot(slot, cap, ccfg.writable_slots)];
                uint8_t* res_dst    = backing.resident_slot_ptr(l, slot);
                if (!ds41::tp2::write_resident_slot(
                        res_dst, static_cast<const uint8_t*>(ops[i].dst), slot_bytes, commit_slot_fn)) {
                    if (err_out) *err_out = "preload slot commit/copy failed";
                    return false;
                }
                split_table.publish_hot(l, eid, res_dst, static_cast<int32_t>(slot));
            }
            s += batch;
        }
    }

    ds41::tp2::abi_host_to_gpu_dma_fence();
    // The loan slots of the layers count too: they join the directory only later, on both ranks at once.
    uint64_t digest = cache_dir.startup_digest_u64();
    if (digest != 0ULL && std::any_of(backing.loan_count.begin(), backing.loan_count.end(), [](uint32_t n) { return n != 0u; })) {
        for (const uint32_t n : backing.loan_count) digest = ds41::tp2::detail::fnv_mix_u32(digest, n);
        if (digest == 0ULL) digest = 1ULL; // 0 means "no digest"
    }
    out_residency_digest_u64 = digest;
    return out_residency_digest_u64 != 0ULL;
}

// Mode A (`HybridCudaMallocHostNuma`) preload: reads into demand staging, copies to cudaMalloc/carve-out.
template <typename CopyToResidentFn>
inline bool preload_mode_a_residency_from_expb(
    const ds41::tp2::Ds41ExpbIndex& expb_idx,
    const std::array<uint32_t, ds41::tp2::kNumLayers>& layer_caps,
    uint32_t prefill_chunk_m,
    ds41::tp2::Tp2NvmeUringEngine& uring,
    const ds41::tp2::Tp2PoolBacking& backing,
    ds41::tp2::Tp2SplitSlotTable& split_table,
    ds41::tp2::Tp2ExpertCacheDir& cache_dir,
    uint64_t& out_residency_digest_u64,
    CopyToResidentFn&& copy_to_resident,
    std::string* err_out = nullptr,
    ds41::tp2::EvictionPolicy eviction = ds41::tp2::EvictionPolicy::DecayingLfu
) {
    if (!backing.demand_staging_base || backing.demand_staging_slots == 0u) {
        out_residency_digest_u64 = 0ULL;
        if (err_out) *err_out = "invalid Mode A preload arguments";
        return false;
    }
    const uint32_t max_batch = std::min<uint32_t>(backing.demand_staging_slots, 16u);
    // DS41_TP1_ROTATE_SLOTS: a slot that the drive can write is read in place. If a ring does not know that memory, it is a slot as
    // the others, and `copy_to_resident` has to reach it, too.
    const uint32_t in_place = backing.cells != nullptr && backing.cells->may_swap() ? backing.writable_slots() : 0u;
    return preload_residency_from_expb(
        expb_idx, layer_caps, prefill_chunk_m,
        ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma, max_batch,
        uring, backing, split_table, cache_dir, out_residency_digest_u64,
        [&](uint32_t l, uint32_t slot, uint32_t i) noexcept {
            return slot < in_place ? backing.resident_slot_ptr(l, slot) : backing.demand_staging_ptr(i);
        },
        [&](uint32_t l, uint32_t slot, uint32_t i) noexcept {
            return slot < in_place ? backing.cells->home(l, slot).buf : backing.demand_staging_buf(i);
        },
        [&](uint8_t* res_dst, const uint8_t* stg_src, size_t bytes) {
            return res_dst == stg_src || copy_to_resident(res_dst, stg_src, bytes);
        },
        err_out, eviction);
}

// Builds the fixed-buffer registration list for Mode B (`DirectHostNumaVmm`), with S = slabs per layer of the slot
// stride (4 at 9 MiB, 7 at 18 MiB):
//   - [0 .. 40*S - 1]: resident sub-slabs `S * L + k` (or 4 KiB pad for unused sub-slabs)
//   - [40*S]:          demand staging ring       (160 at W=2, 280 at W=1)
//   - [40*S + 1]:      4 KiB mod-8 dummy pad buf (161 at W=2, 281 at W=1)
inline constexpr uint16_t mode_b_staging_buf_idx(uint64_t slot_bytes) noexcept {
    return static_cast<uint16_t>(
        ds41::tp2::kNumLayers * ds41::tp2::expert_slab_layout(slot_bytes).slabs_per_layer);
}
inline constexpr uint16_t mode_b_pad_buf_idx(uint64_t slot_bytes) noexcept {
    return static_cast<uint16_t>(mode_b_staging_buf_idx(slot_bytes) + 1u);
}
inline constexpr uint16_t kModeBStagingBufIdx = mode_b_staging_buf_idx(ds41::tp2::kExpertSlotBytes); // W=2: 160
inline constexpr uint16_t kModeBPadBufIdx     = mode_b_pad_buf_idx(ds41::tp2::kExpertSlotBytes);     // W=2: 161
static_assert(kModeBStagingBufIdx == 160u && kModeBPadBufIdx == 161u, "W=2 buffer indices must not move");

template <size_t N>
inline bool build_mode_b_registered_buffers(
    const std::array<std::array<ds41::tp2::Tp2HostNumaSlab, N>, ds41::tp2::kNumLayers>& resident_slabs,
    const ds41::tp2::Tp2HostNumaSlab& staging_slab,
    const ds41::tp2::Tp2HostNumaSlab& pad_slab,
    uint64_t slot_bytes,
    std::vector<ds41::tp2::RegisteredBufDesc>& out_bufs
) {
    out_bufs.clear();
    const ds41::tp2::ExpertSlabLayout layout = ds41::tp2::expert_slab_layout(slot_bytes);
    if (!staging_slab || !pad_slab || !layout.valid() || layout.slabs_per_layer > N) return false;
    out_bufs.reserve(static_cast<size_t>(mode_b_pad_buf_idx(slot_bytes)) + 1u);
    for (uint32_t l = 0u; l < ds41::tp2::kNumLayers; ++l) {
        for (uint32_t k = 0u; k < layout.slabs_per_layer; ++k) {
            ds41::tp2::RegisteredBufDesc rb{};
            if (resident_slabs[l][k]) {
                rb.base  = const_cast<void*>(resident_slabs[l][k].data());
                rb.bytes = resident_slabs[l][k].requested_bytes();
            } else {
                rb.base  = const_cast<void*>(pad_slab.data());
                rb.bytes = pad_slab.requested_bytes();
            }
            out_bufs.push_back(rb);
        }
    }
    out_bufs.push_back(ds41::tp2::RegisteredBufDesc{
        const_cast<void*>(staging_slab.data()), staging_slab.requested_bytes()});
    out_bufs.push_back(ds41::tp2::RegisteredBufDesc{
        const_cast<void*>(pad_slab.data()), pad_slab.requested_bytes()});
    return ds41::tp2::validate_registered_buffers(out_bufs);
}

// Mode B (`DirectHostNumaVmm`) preload: reads directly into registered resident VMM slabs.
inline bool preload_mode_b_residency_from_expb(
    const ds41::tp2::Ds41ExpbIndex& expb_idx,
    const std::array<uint32_t, ds41::tp2::kNumLayers>& layer_caps,
    uint32_t prefill_chunk_m,
    ds41::tp2::Tp2NvmeUringEngine& uring,
    const ds41::tp2::Tp2PoolBacking& backing,
    ds41::tp2::Tp2SplitSlotTable& split_table,
    ds41::tp2::Tp2ExpertCacheDir& cache_dir,
    uint64_t& out_residency_digest_u64,
    std::string* err_out = nullptr,
    ds41::tp2::EvictionPolicy eviction = ds41::tp2::EvictionPolicy::DecayingLfu
) {
    return preload_residency_from_expb(
        expb_idx, layer_caps, prefill_chunk_m,
        ds41::tp2::PoolBackingMode::DirectHostNumaVmm, /*max_batch=*/16u,
        uring, backing, split_table, cache_dir, out_residency_digest_u64,
        [&](uint32_t l, uint32_t slot, uint32_t) noexcept { return backing.resident_slot_ptr(l, slot); },
        [&](uint32_t l, uint32_t slot, uint32_t) noexcept {
            return backing.resident_buf_index(l, slot);
        },
        [](uint8_t*, const uint8_t*, size_t) noexcept { return true; },
        err_out, eviction);
}

} // namespace ds41::runtime::tp2_stage_a

#ifndef DS41_TP4_RUNTIME_HOST_TP2_ONLY

#include "ds41_block_verify.hpp"
#include "ds41_causal_refiner.cuh"
#include "ds41_config.h"
#include "ds41_csa2_cert_tracker.hpp"
#include "ds41_decode_m192_fast.hpp"
#include "ds41_glp.hpp"
#include "ds41_grammar_mask.hpp"
#include "ds41_prefill_slice.hpp"
#include "ds41_vision_inject.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_kv_vmm.hpp"
#include "ds41_prefix_image.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_pre_think_ckpt.hpp"
#include "ds41_dspark_diet.hpp"
#include "ds41_dspark_moe_m3_pdl.hpp"
#include "ds41_early_work.hpp"
#include "ds41_sync_opt.hpp"
#include "ds41_prefill_w2_cdfp16_plan.hpp"
#include "ds41_dspark_svd_head.cuh"
#include "ds41_res16_adapter.hpp"
#include "ds41_dspark_b2_adapter.hpp"
#include "ds41_dspark_expert_store.hpp"
#include "ds41_embed_nvme_cache.hpp"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_engram_uring.hpp"
#include "ds41_gumbel_top8_switch.hpp"
#include "ds41_hfd_fastweights.hpp"
#include "ds41_mhc_behind_ar.hpp"
#include "ds41_l2pf_windows.hpp"
#include "ds41_lmhead_g16_rt.hpp"
#include "ds41_dspark_head_g16.hpp"
#include "ds41_draft_vocab.hpp"
#include "ds41_mhc_sharded.hpp"
#include "ds41_multislot_sync.hpp"
#include "ds41_moe_tetris.hpp"
#include "ds41_moe_w2_geom.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_ot_fork_exact.hpp"
#include "ds41_pack.h"
#include "ds41_router_guard.cuh"
#include "ds41_router_l2_prefetch.hpp"
#include "ds41_oco_sam_hfd.hpp"
#include "ds41_pb_cert_bv.hpp"
#include "ds41_propcal.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_l20_ckpt.hpp"
#include "ds41_prefill_swa_boundary.hpp"
#include "ds41_prefill_pair_run.hpp"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_w2_dual_mb_plan.hpp"
#include "ds41_rdma.hpp"
#include "ds41_sampler.hpp"
#include "ds41_tp_layout.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_tp3_moe_2wave.hpp"
#include "ds41_tp3_rank2.hpp"
#include "ds41_tp_weight_check.hpp"
#include "ds41_vmm_loader.hpp"
#include "ds41_dense_one_copy.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ds41::tp2_wave_lm { struct LayerMajorGate; }
namespace ds41::tp2_split_moe { struct Tp2CombineState; struct Tp2CombineTx; struct PromoOrders; }
namespace ds41::hfd {
class HfdDeviceBank;
}

namespace ds41::z2b {
struct RuntimeBridge;
}

namespace ds41::comm {
enum class RingArSite : uint32_t; // ds41_gpu_direct_ring.hpp
}

#include "ds41_decode_attn_swa.hpp"
#include "ds41_decode_graph.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ds41::longctx {
struct PackedIndexQuery;
} // namespace ds41::longctx

namespace ds41::c1_pipe { struct Device; struct Plan; struct State; }

namespace ds41::runtime {

// ============================================================================
// Constants matching DeepSeek-V4.1-Flash-1214 config.json & golden_teacher_1214.py
// ============================================================================
using kv_layout::kKvPageTokens;
using kv_layout::kMaxSpecK;
using kv_layout::kMaxSpecSnapRing;
using kv_layout::kMaxSpecEvenSlots;
inline constexpr int   kMaxPrefillChunk        = 16384; // 16K Layer-Major MoE Superbatch ready! Most of DS41_PREFILL_CHUNK
inline constexpr int   kMaxPrefillBatch        = ds41::kLongChunkRows; // most rows of a pass (DS41_PREFILL_LONG_ROWS)
static_assert(kMaxPrefillBatch >= kMaxPrefillChunk);
inline constexpr int   kMaxDecodeBatch         = 64;
inline constexpr float kRopeThetaWin           = 10000.0f;
inline constexpr float kRopeThetaCompress      = 160000.0f;
inline constexpr float kRopeYarnFactor         = 16.0f;
inline constexpr float kRopeYarnBetaFast       = 32.0f;
inline constexpr float kRopeYarnBetaSlow       = 1.0f;
inline constexpr int   kRopeOrigMaxPos         = 65536;
inline constexpr int   kEngramRowsPerLayer     = 24;   // 3 n-gram orders x 8 heads
inline constexpr int   kEngramFlatDim          = kEngramRowsPerLayer * kEngramHeadDim; // 6144
inline constexpr int   kEngramKvOutDim         = (kHcMult + 1) * kHiddenSize;          // 25600

inline constexpr int compress_ratio_for_layer(int layer_id) noexcept {
    if (layer_id < 2) return 0;
    if (layer_id < 20) return 2;
    if (layer_id < 40) return 1;
    return 0;
}

inline constexpr int kv_source_index_for_layer(int layer_id) noexcept {
    if (layer_id < 2) return -1;
    if (layer_id < 8) return 0;   // L2..L7   -> source 0 (L2, ratio 2)
    if (layer_id < 14) return 1;  // L8..L13  -> source 1 (L8, ratio 2)
    if (layer_id < 20) return 2;  // L14..L19 -> source 2 (L14, ratio 2)
    if (layer_id < 40) return 3;  // L20..L39 -> source 3 (L20, ratio 1)
    return -1;
}

inline constexpr bool is_index_source_layer(int layer_id) noexcept {
    return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20 ||
           layer_id == 24 || layer_id == 28 || layer_id == 32 || layer_id == 36;
}

inline constexpr int index_source_for_layer(int layer_id) noexcept {
    if (layer_id < 2 || layer_id >= 40) return -1;
    if (layer_id < 8)  return 2;
    if (layer_id < 14) return 8;
    if (layer_id < 20) return 14;
    return 20 + ((layer_id - 20) & ~3); // 20, 24, 28, 32, 36
}

// Exact 0-ULP CED Prefill Trapezoid tail-keep horizon R(L) for layers 20..39:
// After Layer 20 writes compressed KV + index K for ALL M rows, layers 20..39 only use
// SWA-128 (+ global L20 CSA2 KV already written), so the exact backward causal cone for
// final-token output + last 127 ring entries of every layer 20..39 is 128 + 127*(39 - L),
// aligned up to the 5 index-source boundaries {20, 24, 28, 32, 36}!
inline constexpr int ced_keep_tail_for_layer(int layer_id) noexcept {
    if (layer_id < 20) return 0;    // L0..L19: keep all rows
    if (layer_id < 24) return 2560; // L20..L23 (exact need 2541)
    if (layer_id < 28) return 2048; // L24..L27 (exact need 2033)
    if (layer_id < 32) return 1536; // L28..L31 (exact need 1525)
    if (layer_id < 36) return 1024; // L32..L35 (exact need 1017)
    return 512;                     // L36..L39 (exact need  509)
}

// Strictly 0-ULP Exact Per-Layer CED Prefill Tail-Trim (`DS41_CED_EXACT_TRIM=1` default):
// After L20 writes compressed KV + index K for ALL M rows:
//   - W_in(L)  = 128 + 127 * (39 - L): input rows needed for L's SWA-128 window KV
//                (and official 128-token DSpark taps at L in {37, 38, 39}).
//   - Q_out(L) = W_in(L + 1) for L in [20..38], and 1 for L == 39:
//                rows whose L Attention + MoE output is needed by L+1 (or LM head at L=39).
inline constexpr int ced_exact_win_tail_for_layer(int layer_id) noexcept {
    if (layer_id < 20 || layer_id >= kNumLayers) return 0;
    return kSwaWindow + (kSwaWindow - 1) * (kNumLayers - 1 - layer_id);
}

inline constexpr int ced_exact_compute_tail_for_layer(int layer_id) noexcept {
    if (layer_id < 20 || layer_id >= kNumLayers) return 0;
    if (layer_id == kNumLayers - 1) return 1;
    return ced_exact_win_tail_for_layer(layer_id + 1);
}

// ============================================================================
// Typed GPU Tensor Views (zero-copy into PackVmmLoader unified memory slab)
// ============================================================================

struct DenseTensorView {
    const void* data   = nullptr;
    uint32_t    dtype  = ds41::pack::DTYPE_BF16; // DTYPE_BF16 or DTYPE_F32
    int         rows   = 0;
    int         cols   = 0;
    uint64_t    nbytes = 0;
    uint32_t    ndim   = 0;

    bool valid() const noexcept { return data != nullptr && rows > 0; }
};

struct Fp8WeightView {
    ds41::dense_one::WeightPtr weight = nullptr; // [rows, cols] F8_E4M3
    const uint8_t* scale  = nullptr; // [rows/32, cols/32] raw UE8M0 (decoded once if pack used SCALE_HYB)
    int            rows   = 0;
    int            cols   = 0;
    // Bind-time structural validation: E4M3 2D weight with exact [rows/32, cols/32] scale bounds.
    bool           fp8_block32_valid   = false;
    // Bind-time M3 validation: structural validity + 16B weight alignment.
    bool           m3_fp8_layout_valid = false;
    uint32_t       weight_dtype = 0u;
    uint64_t       weight_nbytes = 0u;
    int            scale_rows = 0;
    int            scale_cols = 0;
    uint64_t       scale_nbytes = 0u;
    // Some columns of a wider matrix. The kernels stay those of the whole matrix, which gives the same bits.
    bool           cut_cols = false;
    // DS41_DENSE_ONE_COPY: `weight` is null unless DenseRaw has unpacked the layer. The matrix is there all the time.
    bool           packed_only = false;

    bool valid() const noexcept {
        return (packed_only || ds41::dense_one::is_set(weight)) && scale != nullptr && rows > 0 && cols > 0;
    }
};

struct Mxfp4ExpertTable {
    // Device-accessible arrays of length kNumRoutedExperts (384) pointing directly
    // into PackVmmLoader unified-memory tensors (ZERO weight double-copy!).
    const uint8_t**  d_w1_ptrs     = nullptr; // each [I_rank, H/2]
    const uint8_t**  d_w3_ptrs     = nullptr; // each [I_rank, H/2]
    const uint8_t**  d_w2_ptrs     = nullptr; // each [H, I_rank/2]
    const uint8_t**  d_s1_ptrs     = nullptr; // raw UE8M0 or SCALE_HYB blob
    const uint8_t**  d_s3_ptrs     = nullptr;
    const uint8_t**  d_s2_ptrs     = nullptr;
    const uint32_t** d_s1_offs     = nullptr; // per-expert [I_rank] byte offsets (nullptr entry => raw UE8M0)
    const uint32_t** d_s3_offs     = nullptr;
    const uint32_t** d_s2_offs     = nullptr;
    int              num_experts   = 0;
    int              inter_per_rank = 0;      // 576 on TP4, 2304 on TP1
    bool             is_hybrid_s1  = false;
    bool             is_hybrid_s3  = false;
    bool             is_hybrid_s2  = false;
    bool             m3_raw_layout_valid = false; // Bind-time verified raw MXFP4/UE8M0 layout across all experts

    // Pre-encoded Blackwell sm_121a TMA 2D CUtensorMap descriptors (zero weight copy!).
    // Stored as opaque pointers/bytes so host-only .cpp translation units need no <cuda.h>.
    const void*      d_w1_tmaps    = nullptr; // CUtensorMap[num_experts], box=(64B, 96)
    const void*      d_w3_tmaps    = nullptr; // CUtensorMap[num_experts], box=(64B, 96)
    const void*      d_w2_tmaps    = nullptr; // CUtensorMap[num_experts], box=(64B, 256)
    const void*      d_w1_pipe_tmaps = nullptr; // CUtensorMap[num_experts], box=(32B, 96), only with DS41_PREFILL_W1W3_PIPE
    const void*      d_w3_pipe_tmaps = nullptr; // CUtensorMap[num_experts], box=(32B, 96)
    alignas(64) uint8_t w1_stack_tmap[128] = {};
    alignas(64) uint8_t w3_stack_tmap[128] = {};
    alignas(64) uint8_t w2_stack_tmap[128] = {};
    bool             tma_w1w3_valid   = false;
    bool             tma_w2_valid     = false;
    bool             w1w3_stack_valid = false;
    bool             w2_stack_valid   = false;

    bool valid() const noexcept {
        return d_w1_ptrs != nullptr && d_w3_ptrs != nullptr && d_w2_ptrs != nullptr &&
               num_experts > 0 && inter_per_rank > 0;
    }
};

struct EngramLayerWeights {
    DenseTensorView q_weight; // [4, 5120] or [5120]
    DenseTensorView k_weight; // [4, 5120] or [5120]
    Fp8WeightView   wkv;      // [25600, 6144] F8_E4M3 + [800, 192] UE8M0
    const float*    qk_prod = nullptr; // q_weight * k_weight, [4, 5120] or [5120]; null unless exact in FP32

    bool valid() const noexcept { return q_weight.valid() && k_weight.valid() && wkv.valid(); }
};

struct LayerWeights {
    int  layer_id = -1;
    bool bound    = false;

    // 1. mHC Hyper-Connections (4-stream)
    DenseTensorView hc_attn_fn;    // [24, 20480]
    DenseTensorView hc_attn_scale; // [3]
    DenseTensorView hc_attn_base;  // [24]
    DenseTensorView hc_ffn_fn;     // [24, 20480]
    DenseTensorView hc_ffn_scale;  // [3]
    DenseTensorView hc_ffn_base;   // [24]

    // 2. Sub-layer RMSNorms
    DenseTensorView attn_norm;     // [5120]
    DenseTensorView ffn_norm;      // [5120]

    // 3. CSA2 Attention
    Fp8WeightView   wq_a;          // [1280, 5120]
    DenseTensorView q_norm;        // [1280]
    Fp8WeightView   wq_b;          // [32768, 1280] (or [H_local*512, 1280] if pre-sharded)
    Fp8WeightView   wkv;           // [512, 5120]
    DenseTensorView kv_norm;       // [512]
    DenseTensorView attn_sink;     // [64] (or [H_local] if pre-sharded)
    Fp8WeightView   wo_a;          // [8192, 4096] (or [o_groups_local*1024, 4096])
    Fp8WeightView   wo_b;          // [5120, 8192] (or [5120, o_groups_local*1024])
    bool            attn_sharded_in_pack = false;

    // 3b. KV Compressor (L in {2, 8, 14, 20})
    DenseTensorView comp_wkv;      // [512, 5120]
    DenseTensorView comp_norm;     // [512]
    DenseTensorView comp_wgate;    // [1 or 512, 5120] (only for ratio == 2: L in {2, 8, 14})

    // 3c. Sparse Indexer (L in {2, 8, 14, 20, 24, 28, 32, 36})
    DenseTensorView idx_wk;        // [128, 512]  (only for KV sources {2, 8, 14, 20})
    DenseTensorView idx_k_norm;    // [128]       (only for KV sources {2, 8, 14, 20})
    Fp8WeightView   idx_wq_b;      // [4096, 1280]
    DenseTensorView idx_weights_proj; // [32, 5120]

    // 4. MoE FFN
    DenseTensorView  ffn_gate_weight; // [384, 5120]
    DenseTensorView  ffn_gate_bias;   // [384]
    DenseTensorView  ffn_gate_bias_vl; // [384] optional VL routing bias (1214 native VL)
    ds41::p20bd::CertInt8RouterView cert_router; // per-row INT8 + certified L2 residual bound
    Fp8WeightView    shared_w1;       // [I_shared, 5120]
    Fp8WeightView    shared_w3;       // [I_shared, 5120]
    Fp8WeightView    shared_w2;       // [5120, I_shared]
    bool             shared_replicated = false;
    Mxfp4ExpertTable experts;

    // 5. Engram projections (L in {1, 14})
    EngramLayerWeights engram;
};

// ============================================================================
// Stock 3-Layer DSpark (`mtp.0 / mtp.1 / mtp.2`) Drafter Weights
// Matches official DeepSeek-V4.1-Flash-1214 `inference/model.py` &
// `StockDSparkEvaluator1214` in `tools/tp4_teacher_extract_1214.py`!
// ============================================================================
struct DsparkLayerWeights {
    int  mtp_idx = -1;
    bool bound   = false;

    // 1. 4-stream mHC & Norms
    DenseTensorView hc_attn_fn;    // [24, 20480]
    DenseTensorView hc_attn_scale; // [3]
    DenseTensorView hc_attn_base;  // [24]
    DenseTensorView hc_ffn_fn;     // [24, 20480]
    DenseTensorView hc_ffn_scale;  // [3]
    DenseTensorView hc_ffn_base;   // [24]
    DenseTensorView attn_norm;     // [5120]
    DenseTensorView ffn_norm;      // [5120]

    // 2. DSparkAttention (bidirectional over [main_kv(1), draft_kv(blk)])
    Fp8WeightView   wq_a;          // [1280, 5120]
    DenseTensorView q_norm;        // [1280]
    Fp8WeightView   wq_b;          // [32768, 1280] (or pre-sharded [H_local*512, 1280])
    Fp8WeightView   wkv;           // [512, 5120]
    DenseTensorView kv_norm;       // [512]
    DenseTensorView attn_sink;     // [64] (or pre-sharded [H_local])
    Fp8WeightView   wo_a;          // [8192, 4096] (or pre-sharded)
    Fp8WeightView   wo_b;          // [5120, 8192] (or pre-sharded)
    bool            attn_sharded_in_pack = false;

    // 3. MoE FFN (128 MXFP4 routed experts top-3 + 1 FP8 shared expert)
    DenseTensorView  ffn_gate_weight; // [128, 5120]
    DenseTensorView  ffn_gate_bias;   // [128]
    Fp8WeightView    shared_w1;       // [I_shared, 5120]
    Fp8WeightView    shared_w3;       // [I_shared, 5120]
    Fp8WeightView    shared_w2;       // [5120, I_shared]
    bool             shared_replicated = false;
    Mxfp4ExpertTable experts;         // num_experts = 128 (read dynamically from gate_weight.rows)
};

struct Ds41DsparkWeights {
    bool bound              = false;
    int  num_layers         = 0;           // 3 in official 1214 (mtp.0..2)
    int  num_taps           = 0;           // main_proj.cols / kHiddenSize (3 in official 1214)
    int  num_routed_experts = 0;           // 128 in official 1214
    int  topk               = kDsparkTopK; // 3 in official 1214

    // mtp.0 target-tap fusion: [num_taps * 5120] -> [5120] + RMSNorm
    Fp8WeightView   main_proj; // [5120, num_taps * 5120]
    DenseTensorView main_norm; // [5120]

    // mtp.0 .. mtp.{num_layers - 1}
    std::array<DsparkLayerWeights, kDsparkLayers> layers{};

    // Final mtp.{num_layers - 1} norm + sequential Markov logit bias head
    DenseTensorView final_norm;      // mtp.{last}.norm.weight [5120]
    DenseTensorView markov_embed;    // mtp.{last}.markov_head.embed.weight [V, D_mk]
    DenseTensorView markov_head;     // mtp.{last}.markov_head.head.weight  [V, D_mk]
    DenseTensorView confidence_proj; // mtp.{last}.confidence_head.proj.weight [1, H + D_mk] (optional)

    bool valid() const noexcept {
        return bound && num_layers > 0 && num_taps > 0 && num_taps <= kDsparkLayers &&
               main_proj.valid() && main_norm.valid() && final_norm.valid();
    }
};

struct CertInt8HeadView {
    const int8_t* w_int8       = nullptr; // [vocab_local, hidden_size] (or [hi4 | lo4] when split_nibble=true)
    const float*  row_scale    = nullptr; // [vocab_local]
    const float*  row_wnorm    = nullptr; // [vocab_local] (or row_bound_hi4 when split_nibble=true — 0 B extra RAM!)
    const float*  row_bound    = nullptr; // [vocab_local]
    int           vocab_local  = 0;
    int           vocab_offset = 0;
    int           hidden_size  = 0;
    bool          split_nibble = false;   // Stage 2: in-place 2-plane [hi4 | lo4]

    bool valid() const noexcept {
        return w_int8 != nullptr && row_scale != nullptr && row_bound != nullptr &&
               vocab_local > 0 && hidden_size == kHiddenSize;
    }
    const uint8_t* hi4_plane() const noexcept {
        return reinterpret_cast<const uint8_t*>(w_int8);
    }
    const uint8_t* lo4_plane() const noexcept {
        return reinterpret_cast<const uint8_t*>(w_int8) +
               static_cast<size_t>(vocab_local) * static_cast<size_t>(hidden_size >> 1);
    }
    const float* row_bound_hi4() const noexcept {
        return row_wnorm;
    }
};

// Two 4-bit planes of the target LM head (DS41_LMHEAD_G16=1, codec in ds41_lmhead_g16.hpp).
struct LmHeadG16View {
    const uint8_t* coarse   = nullptr; // [vocab_local / 8] tiles of 23,040 B
    const uint8_t* residual = nullptr; // [vocab_local] rows of 2,880 B
    const float*   bound1   = nullptr; // [vocab_local] certified error of the coarse plane / |x|
    const float*   bound2   = nullptr; // [vocab_local] the same for both planes
    int            vocab_local  = 0;       // 32,320 on four ranks; 43,104, 43,104, 43,072 on three
    int            vocab_offset = 0;
    // DS41_DRAFT_VOCAB: row p of all four is row row_ids[p] of the shard, the rows of the smaller draft vocabulary come
    // first. nullptr: rows in their own order.
    const int32_t* row_ids    = nullptr;   // [vocab_local]
    int            draft_rows = 0;

    bool valid() const noexcept {
        return coarse != nullptr && residual != nullptr && bound1 != nullptr && bound2 != nullptr &&
               ds41::lmhead_g16::shard_supported(vocab_local);
    }
};

// ============================================================================
// L2-Resident EAGLE-3 Drafter Weights (`.ds41_eagle3`, 19.43-19.61 MB < 24 MB L2)
// ============================================================================
struct Eagle3Mxfp4View {
    const uint8_t* nibbles = nullptr; // [rows, cols / 2] (low=even, high=odd)
    const uint8_t* scales  = nullptr; // [rows, cols / 32] (UE8M0)
    int rows = 0;
    int cols = 0;
    bool valid() const noexcept { return nibbles != nullptr && scales != nullptr && rows > 0 && cols > 0; }
};

struct Eagle3Int8RowView {
    const int8_t* w_int8     = nullptr; // [rows, cols]
    const __half* row_scales = nullptr; // [rows]
    int rows = 0;
    int cols = 0;
    bool valid() const noexcept { return w_int8 != nullptr && row_scales != nullptr && rows > 0 && cols > 0; }
};

struct Eagle3Fp16View {
    const __half* data = nullptr;
    int rows = 0;
    int cols = 0;
    bool valid() const noexcept { return data != nullptr && rows > 0; }
};

struct Eagle3ModelWeights {
    bool     loaded = false;
    bool     has_folded_in_emb = false;
    uint32_t flags = 0;
    int      vocab_size = 0;
    int      vocab_rank = 0;
    int      hidden_size = 0;
    int      num_q_heads = 0;
    int      num_kv_heads = 0;
    int      head_dim = 0;
    int      ffn_intermediate = 0;
    int      tap_bottleneck = 0;
    int      tap_in_dim = 0;
    int      aux_features = 0;
    int      engram_tap_dim = 0;
    int      num_passes = 1;
    int      lora_rank = 0;
    size_t   payload_bytes = 0;

    // Single contiguous GPU slab (19.43-19.61 MB < 24 MB GB10 L2!)
    uint8_t* d_slab = nullptr;

    Eagle3Mxfp4View   q_proj{};
    Eagle3Mxfp4View   k_proj{};
    Eagle3Mxfp4View   v_proj{};
    Eagle3Mxfp4View   o_proj{};
    Eagle3Mxfp4View   gate_proj{};
    Eagle3Mxfp4View   up_proj{};
    Eagle3Mxfp4View   down_proj{};
    Eagle3Mxfp4View   vocab_dict{};
    Eagle3Mxfp4View   rec_proj{};
    Eagle3Int8RowView tap_down{};
    Eagle3Fp16View    tap_up{};
    Eagle3Fp16View    embed_up{};
    Eagle3Fp16View    lm_proj{};
    Eagle3Fp16View    attn_norm{};
    Eagle3Fp16View    ffn_norm{};
    Eagle3Fp16View    final_norm{};
    Eagle3Fp16View    vocab_bias{};
    Eagle3Fp16View    aux_head{};
    Eagle3Mxfp4View   engram_proj{};
    Eagle3Fp16View    engram_gate{};
    Eagle3Fp16View    session_lora_A{};
    Eagle3Fp16View    session_lora_B{};
};

// ============================================================================
// Ds41ModelWeights — Binds All 40 Layers Zero-Copy from PackVmmLoader
// ============================================================================
class Ds41ModelWeights {
public:
    Ds41ModelWeights() = default;
    ~Ds41ModelWeights();

    Ds41ModelWeights(const Ds41ModelWeights&) = delete;
    Ds41ModelWeights& operator=(const Ds41ModelWeights&) = delete;

    // Binds global tensors (`embed.weight`, `norm.weight`, `head.weight`) and all
    // present layers (up to 40; set `require_all_40 = false` for partial-layer packs).
    // Uses zero-copy unified memory pointers directly into `loader`; decodes ONLY
    // tiny dense FP8 hybrid scale tensors (<10 MB total) and builds compact uint32
    // row-offset indices for SCALE_HYB routed experts.
    bool bind_from_pack(
        const ds41::pack::PackVmmLoader& loader,
        int rank,
        int world_size,
        bool require_all_40 = true,
        std::string* err_out = nullptr,
        const std::string& experts_bin_path = "",
        ds41::dspark_expert_cache::DsparkExpertStore* draft_experts = nullptr,
        ds41::dense_one::HostStore* dense_store = nullptr
    );

    void set_tp2_experts_bin_path(const std::string& path) { tp2_experts_bin_path_ = path; }
    bool nvme_offload_active() const noexcept { return nvme_offload_active_; }
    const std::string& tp2_experts_bin_path() const noexcept { return tp2_experts_bin_path_; }
    bool has_checkpoint_sha256() const noexcept { return has_checkpoint_sha256_; }
    const uint8_t* checkpoint_sha256() const noexcept {
        return has_checkpoint_sha256_ ? checkpoint_sha256_.data() : nullptr;
    }

    // Direct manual binding helper for standalone unit / single-layer parity tests
    // (does not take ownership of caller's device pointers).
    void set_manual_global(
        int rank,
        int world_size,
        DenseTensorView embed_w,
        DenseTensorView final_norm_w,
        DenseTensorView head_w,
        int head_vocab_offset
    );
    void set_manual_layer(int layer_id, const LayerWeights& lw);
    // Build Blackwell sm_121a per-expert TMA 2D descriptors for manually constructed test weights
    // (ownership of descriptor tables is tracked in owned_gpu_allocs_).
    bool build_manual_expert_tma_tables(Mxfp4ExpertTable& table, int hidden_dim = kHiddenSize);
    void set_manual_dspark(const Ds41DsparkWeights& dw);

    // Load pre-exported Per-Row INT8 Certified LM Head (`ds41_cert_int8_head_rank{r}.bin`, 0-ULP exact!)
    // Returns false gracefully if file does not exist or fails header validation.
    bool load_cert_int8_head(const std::string& path, std::string* err_out = nullptr,
                             uint64_t min_free_ram_mib = 0ULL);
    // Build Per-Row INT8 Certified LM Head on GPU directly from bound BF16 `head.weight` (0-ULP exact!).
    bool build_cert_int8_head_from_bf16(std::string* err_out = nullptr,
                                        uint64_t min_free_ram_mib = 0ULL);
    // DS41_LMHEAD_G16=1: build both 4-bit planes on the GPU from the bound BF16 `head.weight`. Takes
    // the place of the INT8 table.
    bool build_lmhead_g16_from_bf16(std::string* err_out = nullptr);
    // Load pre-exported Rank-256 INT8 SVD Drafter Head (`ds41_dspark_svd256.bin`, DS41SVD2, 11 MB/rank L2-resident!)
    bool load_dspark_svd_head(const std::string& path, std::string* err_out = nullptr);

    void release();

    int rank() const noexcept { return rank_; }
    int world_size() const noexcept { return world_size_; }
    int num_bound_layers() const noexcept { return num_bound_layers_; }
    int head_vocab_offset() const noexcept { return head_vocab_offset_; }

    const DenseTensorView& embed_weight() const noexcept { return embed_w_; }

    // DS41_OFFLOAD_EMBED: the loader left embed.weight out of the slab. embed_weight() then has the tensor's
    // shape but no data, and the runtime stages the rows of each batch from this cache. Call it after
    // bind_from_pack(); the cache must outlive the weights.
    bool attach_embed_cache(ds41::embed_offload::EmbedNvmeCache* cache, std::string* err_out = nullptr);
    ds41::embed_offload::EmbedNvmeCache* embed_cache() const noexcept { return embed_cache_; }
    // DS41_TP1_DSPARK_EXPERT_CACHE: serves the routed experts of the draft model that the loader left out of the slab. It is
    // open before bind_from_pack() and outlives the weights.
    ds41::dspark_expert_cache::DsparkExpertStore* draft_expert_store() const noexcept { return draft_experts_; }
    // DS41_DENSE_ONE_COPY: the weights of the large dense matrices that the loader left out of the slab. Outlives the weights.
    ds41::dense_one::HostStore* dense_store() const noexcept { return dense_store_; }
    bool embed_bound() const noexcept { return embed_w_.valid() || embed_cache_ != nullptr; }
    const DenseTensorView& final_norm() const noexcept { return final_norm_w_; }
    const DenseTensorView& head_weight() const noexcept { return head_w_; }
    const LayerWeights& layer(int L) const noexcept { return layers_[L]; }
    bool has_layer(int L) const noexcept {
        return L >= 0 && L < kNumLayers && layers_[L].bound;
    }
    const Ds41DsparkWeights& dspark() const noexcept { return dspark_; }
    bool has_dspark() const noexcept { return dspark_.valid(); }
    const CertInt8HeadView& cert_int8_head() const noexcept { return cert_int8_head_; }
    bool has_cert_int8_head() const noexcept { return cert_int8_head_.valid(); }
    const LmHeadG16View& lmhead_g16() const noexcept { return lmhead_g16_; }
    bool has_lmhead_g16() const noexcept { return lmhead_g16_.valid(); }
    // The planes support the canonical BF16 head shard of W in {1, 2, 3, 4}.
    bool fits_lmhead_g16() const noexcept {
        return head_w_.valid() && head_w_.dtype == ds41::pack::DTYPE_BF16 &&
               head_w_.cols == ds41::lmhead_g16::kHidden && ds41::lmhead_g16::shard_fits(rank_, world_size_, head_w_.rows);
    }
    const dspark_svd::DsparkSvdHeadView& dspark_svd_head() const noexcept { return dspark_svd_head_; }
    bool has_dspark_svd_head() const noexcept { return dspark_svd_head_.valid(); }

    // Per-instance optional memory-optimization side state (12-bit packed BF16 views,
    // GB10 Display Carve-Out regions, lazy Vision NVMe offload flag) owned directly by
    // this Ds41ModelWeights instance (zero process-global mutable maps!).
    struct SideState {
        ds41::packed_bf16::PackedBf16DeviceView                 head_packed12{};
        ds41::packed_bf16::PackedBf16DeviceView                 embed_packed12{};
        std::vector<void*>                                      owned_packed12_dev_ptrs;
        std::vector<ds41::gb10_carveout::DisplayCarveoutRegion> carveout_regions;
        bool                                                    vision_offload_active = false;
    };
    const ds41::packed_bf16::PackedBf16DeviceView& head_packed12() const noexcept { return side_state_.head_packed12; }
    const ds41::packed_bf16::PackedBf16DeviceView& embed_packed12() const noexcept { return side_state_.embed_packed12; }
    bool vision_offload_active() const noexcept { return side_state_.vision_offload_active; }

private:
    bool decode_or_bind_fp8(
        const ds41::pack::PackVmmLoader& loader,
        const std::string& w_name,
        const std::string& s_name,
        Fp8WeightView& out,
        bool required,
        std::string* err_out
    );
    bool bind_dense(
        const ds41::pack::PackVmmLoader& loader,
        const std::string& name,
        DenseTensorView& out,
        bool required,
        std::string* err_out
    );
    bool bind_experts_with_prefix(
        const ds41::pack::PackVmmLoader& loader,
        const std::string& prefix,
        int num_experts,
        Mxfp4ExpertTable& out,
        std::string* err_out,
        int draft_layer = -1
    );
    // DS41_ENGRAM_GATE_FAST: fills w.qk_prod when every q * k is exact in FP32; leaves it null
    // (the gate then multiplies in FP64) when one is not or the 80 KB allocation fails.
    bool build_engram_weight_product(EngramLayerWeights& w, std::string* err_out);

    bool bind_layer_experts(
        const ds41::pack::PackVmmLoader& loader,
        int layer_id,
        Mxfp4ExpertTable& out,
        std::string* err_out
    );
    bool bind_dspark_from_pack(
        const ds41::pack::PackVmmLoader& loader,
        std::string* err_out
    );

    int rank_ = 0;
    int world_size_ = 1;
    int num_bound_layers_ = 0;
    int head_vocab_offset_ = 0;

    DenseTensorView embed_w_{};
    ds41::embed_offload::EmbedNvmeCache* embed_cache_ = nullptr;
    ds41::dspark_expert_cache::DsparkExpertStore* draft_experts_ = nullptr;
    ds41::dense_one::HostStore* dense_store_ = nullptr;
    DenseTensorView final_norm_w_{};
    DenseTensorView head_w_{};
    CertInt8HeadView cert_int8_head_{};
    LmHeadG16View lmhead_g16_{};
    dspark_svd::DsparkSvdHeadView dspark_svd_head_{};
    std::array<LayerWeights, kNumLayers> layers_{};
    Ds41DsparkWeights dspark_{};

    // Owned GPU buffers ONLY for decoded tiny dense FP8 scales and expert pointer/offset tables
    std::vector<void*> owned_gpu_allocs_;
    void* registered_host_slab_ = nullptr;
    bool nvme_offload_active_ = false;
    std::string tp2_experts_bin_path_;
    bool has_checkpoint_sha256_ = false;
    std::array<uint8_t, 32> checkpoint_sha256_{};
    SideState side_state_{};
};

// ============================================================================
// Ds41KvPool — Per-slot BF16 SWA ring and paged FP4 CSA2 cache
// ============================================================================
class Ds41KvPool {
public:
    Ds41KvPool();
    ~Ds41KvPool();

    Ds41KvPool(const Ds41KvPool&) = delete;
    Ds41KvPool& operator=(const Ds41KvPool&) = delete;

    // Allocates:
    //   - Sliding-window BF16 ring buffers: [max_slots, num_layers, 128, 512]
    //   - Packed pages for all 4 sources, with optional BF16 shadows for A/B.
    //   - Exact odd-token 2:1 compressor carry buffers for L in {2, 8, 14}:
    //       ckv_even [max_slots, 3, 512] FP32 + cscore_even [max_slots, 3, 512] FP32
    //   - Per-slot page tables mirrored on device for zero-sync GPU lookup.
    bool init(
        int max_slots,
        int kv_pool_tokens,
        int num_layers = kNumLayers,
        int max_model_len = kMaxCtx,
        cudaStream_t stream = nullptr
    );
    void destroy(bool force_preserve = false);

    // Slot lifecycle (0 <= slot_id < max_slots)
    bool reset_slot(int slot_id, cudaStream_t stream = nullptr);
    bool snapshot_slot_for_spec(int slot_id, int max_draft_k, cudaStream_t stream);
    bool snapshot_slots_for_spec_batch(const int32_t* slot_ids, const int32_t* max_draft_ks, int count, cudaStream_t stream);
    // Per-pass staged SWA-128 & 2:1 carry transaction for long-copy verify (K > 15, up to 191).
    bool ensure_staged_spec_buffers();
    bool begin_staged_spec_pass(
        const int32_t* batch_slot_ids,
        const int32_t* batch_positions,
        int M,
        const int32_t* snap_slot_ids,
        const int32_t* snap_ks,
        int B_snap,
        cudaStream_t stream
    );
    bool staged_spec_active() const noexcept { return staged_spec_active_; }
    size_t staged_allocated_bytes() const noexcept { return staged_allocated_bytes_; }
    uint64_t batched_snapshot_calls() const noexcept { return batched_snapshot_calls_; }
    uint64_t batched_snapshot_slots() const noexcept { return batched_snapshot_slots_; }
    uint64_t legacy_snapshot_calls() const noexcept { return legacy_snapshot_calls_; }
    bool truncate_slot(int slot_id, int new_len, cudaStream_t stream = nullptr, bool device_committed = false);
    bool queue_c1_rollback(const c1_pipe::Plan& plan, c1_pipe::Device* dev, cudaStream_t stream);
    bool ensure_compressed_capacity(int slot_id, int src_idx, int min_comp_len, cudaStream_t stream);
    int  slot_page_count(int slot_id, int src_idx) const noexcept;
    void rollback_compressed_capacity(int slot_id, int src_idx, int old_pages, int old_comp_len, cudaStream_t stream);
    bool ensure_compressed_capacity_all_sources(
        int slot_id, const int min_comp_len[kNumKvSources], cudaStream_t stream, bool update_comp_len = false);
    // Exact 0-ULP Copy-On-Write Multi-Branch (`F in 1..4`) Fork Slot Lifecycle (`B == 1`, `M <= 8`)
    static constexpr int kMaxForkBranches = kv_layout::kMaxForkBranches;
    bool prepare_fork_slot(int src_slot, int fork_slot, int base_pos, int j_star, cudaStream_t stream);
    bool finish_fork_slot(int src_slot, int fork_slot, bool took_sibling, int base_pos, int j_star, cudaStream_t stream);
    bool prepare_fork_slots(int src_slot, int num_forks, const int* fork_slots, int base_pos, const int* j_stars, cudaStream_t stream, const int* fork_lens = nullptr, bool solo_prep = false);
    bool finish_fork_slots(int src_slot, int winner_idx, cudaStream_t stream, int win_fork_kv_len = 1, bool device_committed = false);
    bool has_active_fork() const noexcept { return num_active_forks_ > 0; }
    // Rows from `pos` on are drafts that may be taken back.
    bool spec_armed(int slot, int pos) const noexcept {
        return slot_snap_valid_[static_cast<size_t>(slot)] != 0u && slot_snap_base_pos_[static_cast<size_t>(slot)] == pos;
    }
    int  num_active_forks() const noexcept { return num_active_forks_; }
    int  fork_src_slot(int idx = 0) const noexcept {
        return (idx >= 0 && idx < num_active_forks_) ? forks_[static_cast<size_t>(idx)].src_slot : -1;
    }
    int  fork_dst_slot(int idx = 0) const noexcept {
        return (idx >= 0 && idx < num_active_forks_) ? forks_[static_cast<size_t>(idx)].dst_slot : -1;
    }
    int  fork_base_pos(int idx = 0) const noexcept {
        return (idx >= 0 && idx < num_active_forks_) ? forks_[static_cast<size_t>(idx)].base_pos : -1;
    }
    int  fork_j_star(int idx = 0) const noexcept {
        return (idx >= 0 && idx < num_active_forks_) ? forks_[static_cast<size_t>(idx)].j_star : -1;
    }
    int  fork_len(int idx = 0) const noexcept {
        return (idx >= 0 && idx < num_active_forks_) ? forks_[static_cast<size_t>(idx)].fork_len : 0;
    }
    int  find_fork_index_by_dst(int dst_slot) const noexcept {
        for (int i = 0; i < num_active_forks_; ++i) {
            if (forks_[static_cast<size_t>(i)].dst_slot == dst_slot) return i;
        }
        return -1;
    }
    void set_slot_seq_len(int slot_id, int new_seq_len);
    int  slot_seq_len(int slot_id) const noexcept;
    int  slot_comp_len(int slot_id, int src_idx) const noexcept;
    void set_slot_comp_len(int slot_id, int src_idx, int new_comp_len);
    // Physical pages of a slot's compressed source (0 <= slot_id < max_slots, read only).
    const std::vector<int32_t>& slot_page_table(int slot_id, int src_idx) const noexcept {
        return host_page_tables_[static_cast<size_t>(slot_id)][static_cast<size_t>(src_idx)];
    }
    uint64_t slot_reset_epoch(int slot_id) const noexcept;
    // Which prefill indexer page certificates still match the index keys (DS41_PREFILL_INDEXER_Q8).
    csa2_prune::CertTracker& csa2_certs() noexcept { return csa2_certs_; }
    bool has_any_spec_snapshot() const noexcept { return active_spec_snapshots_ > 0; }

    // DS41_PREFIX_RESUME (include/ds41_prefix_resume.hpp).
    // share_prefix_pages: give the EMPTY slot `dst` read-only references to the first
    // `len / ratio` compressed entries (whole pages, len % 128 == 0) of every source of `src`.
    // Shared physical pages are reference counted: a page returns to the free list only when
    // its last holder releases it (reset/truncate of either slot), so the donor stays intact.
    bool share_prefix_pages(int dst_slot, int src_slot, int len);
    // DS41_PREFIX_SHARE (non-consuming checkpoint adoption): give the EMPTY slot `dst` the first
    // `comp_lens[src]` compressed entries of every source of `src` at sequence length `len`:
    // whole pages are shared (reference counted, read-only), the partially filled tail page is
    // copied into a fresh private page (kv_copy_page). The donor is not modified.
    // When `sync_stream` is false, page-table H2D and tail-page D2D remain queued asynchronously
    // on `stream_` (tracked via `slot_h2d_pending_`) for a caller that immediately synchronizes
    // the same stream (e.g. `restore_slot_state`).
    bool clone_prefix_pages(int dst_slot, int src_slot, int len, const int32_t* comp_lens, bool sync_stream = true);
    void note_stream_synced() noexcept { std::fill(slot_h2d_pending_.begin(), slot_h2d_pending_.end(), 0u); }
    // True if truncating `slot_id` to `len` would release or append into a page another slot
    // also holds (see ds41::prefix_resume::pages_shared_from). A consuming adoption at `len` is
    // then refused (rank 0 decides before any broadcast).
    bool pages_shared_from(int slot_id, int len) const noexcept {
        if (slot_id < 0 || slot_id >= max_slots_ || len < 0) return true;
        for (int src = 0; src < kNumKvSources; ++src) {
            if (ds41::prefix_resume::pages_shared_from(host_page_tables_[static_cast<size_t>(slot_id)][src],
                                                       len / kKvCompressRatios[src], page_shares_)) {
                return true;
            }
        }
        return false;
    }
    bool slots_share_pages(int a, int b) const noexcept {
        if (a < 0 || a >= max_slots_ || b < 0 || b >= max_slots_) return false;
        for (int src = 0; src < kNumKvSources; ++src) {
            if (ds41::prefix_resume::share_a_page(host_page_tables_[static_cast<size_t>(a)][src],
                                                  host_page_tables_[static_cast<size_t>(b)][src], page_shares_)) {
                return true;
            }
        }
        return false;
    }
    // Per-slot write redirect: while armed for `slot_id`, run_kv_source_write sets that slot's
    // page-table entries for [replay_start, keep_len) to the -1 sentinel around each write. Every
    // writer variant already skips entries whose physical page is < 0, so the stores are
    // suppressed (no shared sink page, no write races); the resident (shared) entries stay
    // readable and are never written. disarm_completed_resume_redirects() runs right after a
    // forward commits seq_len (eager and graph paths alike).
    bool arm_resume_redirect(int slot_id, int replay_start, int keep_len);
    bool apply_resume_redirect(int slot_id, int src_idx, bool suppress, cudaStream_t stream);
    void disarm_resume_redirect(int slot_id) noexcept;
    void disarm_completed_resume_redirects() noexcept;
    int  resume_redirects_armed() const noexcept { return rr_armed_; }
    bool resume_redirect_armed(int slot_id) const noexcept {
        return slot_id >= 0 && static_cast<size_t>(slot_id) < rr_.size() && rr_[static_cast<size_t>(slot_id)].armed;
    }
    int  resume_redirect_start(int slot_id) const noexcept { return rr_[static_cast<size_t>(slot_id)].start; }
    int  resume_redirect_keep(int slot_id) const noexcept { return rr_[static_cast<size_t>(slot_id)].keep; }
    int  shared_page_refs(int page) const noexcept { return page_shares_.refs(page); }

    int max_slots() const noexcept { return max_slots_; }
    int num_layers() const noexcept { return num_layers_; }
    int kv_pool_tokens() const noexcept { return kv_pool_tokens_; }
    int max_pages_per_slot() const noexcept { return max_pages_per_slot_; }
    int used_pages() const noexcept {
        return vmm_enabled_ ? vmm_state_.used_pages()
                            : (total_pages_ - static_cast<int>(free_pages_.size()));
    }
    int total_pages() const noexcept { return total_pages_; }
    int mapped_pages() const noexcept { return vmm_enabled_ ? vmm_state_.mapped_pages() : total_pages_; }
    int free_mapped_pages() const noexcept {
        return vmm_enabled_ ? vmm_state_.free_pages() : static_cast<int>(free_pages_.size());
    }
    int mapped_contiguous_prefix_pages() const noexcept {
        return vmm_enabled_ ? vmm_state_.mapped_contiguous_prefix_pages() : total_pages_;
    }
    size_t allocated_bytes() const noexcept {
        return vmm_enabled_ ? (fixed_bytes_ + vmm_state_.physical_mapped_bytes()) : allocated_bytes_;
    }
    size_t reserved_va_bytes() const noexcept {
        return vmm_enabled_ ? (fixed_bytes_ + vmm_state_.reserved_va_bytes()) : allocated_bytes_;
    }

    // DS41_KV_VMM: opt-in elastic CUDA VMM backing for page-indexed KV pools.
    bool vmm_enabled() const noexcept { return vmm_enabled_; }
    bool vmm_faulted() const noexcept { return vmm_faulted_; }
    bool gpu_sync_lost() const noexcept { return gpu_sync_lost_ || vmm_state_.gpu_sync_lost(); }
    void set_vmm_faulted() noexcept { vmm_faulted_ = true; }
    void set_vmm_gpu_sync_lost() noexcept;
    const ds41::kv_vmm::Config& vmm_config() const noexcept { return vmm_cfg_; }
    const ds41::kv_vmm::ElasticKvVmm& vmm_state() const noexcept { return vmm_state_; }
    const ds41::kv_vmm::MapDiag& vmm_last_map_diag() const noexcept { return vmm_last_map_diag_; }
    void set_vmm_auto_grow(bool on) noexcept { vmm_auto_grow_ = on; }
    void set_vmm_min_free_ram_mib(uint64_t mib) noexcept { vmm_min_free_ram_mib_ = mib; }
    ds41::kv_vmm::MapResult vmm_map_slabs(
        const std::vector<int32_t>& slabs,
        uint64_t floor_mib,
        cudaStream_t stream = nullptr,
        std::chrono::steady_clock::time_point until = std::chrono::steady_clock::time_point::max()
    );
    // Takes 2 MiB pages at the start, before the expert slabs take the last free ones, and returns the bytes it got.
    // Dropped, they stay in the driver, which serves the next requests from them. Without them the kernel compacts
    // memory for every 2 MiB, 0.14 to 0.8 s each on a full node.
    size_t vmm_hold_pages(size_t bytes) noexcept;
    bool vmm_drop_held_pages() noexcept;
    size_t vmm_held_pages() const noexcept;
    bool vmm_validate_shrink_slabs(const std::vector<int32_t>& slabs) const noexcept;
    bool vmm_unmap_slabs(const std::vector<int32_t>& slabs, cudaStream_t stream = nullptr);

    bool packed_only() const noexcept { return !d_comp_kv_pool_ && !d_idx_k_pool_; }

    // The two BF16 shadow accessors are nullable. Packed pools are always allocated.
    __nv_bfloat16* d_win_ring() const noexcept { return d_win_ring_; }       // [max_slots, num_layers, 128, 512]
    __nv_bfloat16* d_comp_kv_pool() const noexcept { return d_comp_kv_pool_; } // [total_pages, 64, 512]
    uint8_t*       d_comp_kv_fp4_pool() const noexcept { return d_comp_kv_fp4_pool_; } // [total_pages, 64, 288] exact FP4+FP8
    __nv_bfloat16* d_idx_k_pool() const noexcept { return d_idx_k_pool_; }   // [total_pages, 64, 128]
    ds41::longctx::PackedIndexPage* d_idx_k_packed_pool() const noexcept { return d_idx_k_packed_pool_; } // [total_pages] 68B/key SoA MXFP4
    int32_t*       d_page_tables() const noexcept { return d_page_tables_; } // [max_slots, 4, max_pages_per_slot]
    float*         d_carry_ckv() const noexcept { return d_carry_ckv_; }     // [max_slots, 3, 512]
    float*         d_carry_cscore() const noexcept { return d_carry_cscore_; } // [max_slots, 3, 512]
    int32_t*       d_carry_pos() const noexcept { return d_carry_pos_; }     // [max_slots, 3] (-1 = empty)
    int32_t*       d_slot_snap_base() const noexcept { return d_slot_snap_base_; } // [max_slots] (-1 = inactive)
    int32_t*       d_slot_swa_src() const noexcept { return d_slot_swa_src_; }     // [max_slots] SWA ring read-source slot mapping
    float*         d_spec_even_ckv() const noexcept { return d_spec_even_ckv_; }   // [max_slots, 3, kMaxSpecEvenSlots, 512]
    float*         d_spec_even_cscore() const noexcept { return d_spec_even_cscore_; } // [max_slots, 3, kMaxSpecEvenSlots, 512]
    int32_t*       d_spec_even_pos() const noexcept { return d_spec_even_pos_; }   // [max_slots, 3, kMaxSpecEvenSlots]
    __nv_bfloat16* d_staged_win() const noexcept { return d_staged_win_; }         // [num_layers, kMaxStagedRows, 512]
    float*         d_staged_even_ckv() const noexcept { return d_staged_even_ckv_; }       // [3, kMaxStagedRows, 512]
    float*         d_staged_even_cscore() const noexcept { return d_staged_even_cscore_; } // [3, kMaxStagedRows, 512]
    int32_t*       d_staged_even_pos() const noexcept { return d_staged_even_pos_; }       // [3, kMaxStagedRows]
    int32_t*       d_staged_even_slot() const noexcept { return d_staged_even_slot_; }     // [3, kMaxStagedRows]

private:
    int max_slots_          = 0;
    int num_layers_         = 0;
    int kv_pool_tokens_     = 0;
    int total_pages_        = 0;
    int max_pages_per_slot_ = 0;
    int active_spec_snapshots_ = 0;
    size_t allocated_bytes_ = 0;
    uint64_t batched_snapshot_calls_ = 0;
    uint64_t batched_snapshot_slots_ = 0;
    uint64_t legacy_snapshot_calls_ = 0;

    __nv_bfloat16* d_win_ring_     = nullptr;
    __nv_bfloat16* d_comp_kv_pool_ = nullptr;
    uint8_t*       d_comp_kv_fp4_pool_ = nullptr;
    __nv_bfloat16* d_idx_k_pool_   = nullptr;
    ds41::longctx::PackedIndexPage* d_idx_k_packed_pool_ = nullptr;
    int32_t*       d_page_tables_  = nullptr;
    int32_t*       h_page_tables_  = nullptr; // Pinned host mirror [max_slots, 4, max_pages_per_slot] for safe async H2D
    cudaStream_t   stream_         = nullptr;
    float*         d_carry_ckv_    = nullptr;
    float*         d_carry_cscore_ = nullptr;
    int32_t*       d_carry_pos_    = nullptr;

    // Speculative verify exact rollback snapshots (SWA ring + 2:1 odd-token carry)
    __nv_bfloat16* d_snap_win_ring_    = nullptr; // [max_slots, num_layers, kMaxSpecSnapRing, 512]
    float*         d_snap_carry_ckv_   = nullptr; // [max_slots, 3, 512]
    float*         d_snap_carry_cscore_= nullptr; // [max_slots, 3, 512]
    int32_t*       d_snap_carry_pos_   = nullptr; // [max_slots, 3]
    int32_t*       d_slot_snap_base_   = nullptr; // [max_slots] (-1 = inactive)
    int32_t*       d_slot_swa_src_     = nullptr; // [max_slots] SWA ring read-source slot (slot -> src_slot for active forks)
    int32_t*       h_slot_swa_src_     = nullptr; // pinned host mirror [max_slots] for zero-sync async H2D
    float*         d_spec_even_ckv_    = nullptr; // [max_slots, 3, kMaxSpecEvenSlots, 512]
    float*         d_spec_even_cscore_ = nullptr; // [max_slots, 3, kMaxSpecEvenSlots, 512]
    int32_t*       d_spec_even_pos_    = nullptr; // [max_slots, 3, kMaxSpecEvenSlots]

    // Lazy per-pass staged SWA-128 & 2:1 carry transaction buffers (0 B when unused; ~9.75 MiB at M=192, 40L)
    __nv_bfloat16* d_staged_win_         = nullptr; // [num_layers, kMaxStagedRows, 512]
    float*         d_staged_even_ckv_    = nullptr; // [3, kMaxStagedRows, 512]
    float*         d_staged_even_cscore_ = nullptr; // [3, kMaxStagedRows, 512]
    int32_t*       d_staged_even_pos_    = nullptr; // [3, kMaxStagedRows]
    int32_t*       d_staged_even_slot_   = nullptr; // [3, kMaxStagedRows]
    size_t         staged_allocated_bytes_ = 0;
    bool           staged_spec_active_   = false;
    int            active_staged_slots_  = 0;
    std::vector<uint8_t> slot_staged_active_;
    std::vector<ds41::staged_swa::StagedSlotSpan> slot_staged_span_;

    std::vector<int> slot_seq_len_;
    std::vector<uint64_t> slot_reset_epoch_;
    csa2_prune::CertTracker csa2_certs_;
    std::vector<std::array<int, kNumKvSources>> slot_comp_len_;
    std::vector<std::array<std::vector<int32_t>, kNumKvSources>> host_page_tables_;
    std::vector<int32_t> free_pages_;
    std::vector<uint8_t> slot_snap_valid_;
    std::vector<int> slot_snap_base_pos_;
    std::vector<int> slot_snap_k_;
    std::vector<uint8_t> slot_h2d_pending_;

    // DS41_PREFIX_RESUME state (outside allocated_bytes_ accounting).
    struct ResumeRedirect {
        bool armed = false;
        int start = 0;
        int keep = 0;
        std::array<int, kNumKvSources> pi0{};
        std::array<int, kNumKvSources> pi1{};
        int32_t* d_ids = nullptr;   // [kNumKvSources][2][cap_per_src]: orig ids, -1 sentinels
        int cap_per_src = 0;
    };
    std::vector<ResumeRedirect> rr_;
    int rr_armed_ = 0;
    ds41::prefix_resume::PageShareCounts page_shares_; // extra holders per page (lazy, empty until first share)
    void release_page_(int32_t page);
    // Copy-on-write of a slot's last (partially filled) page when another slot still holds it,
    // before the slot appends into it (after a truncation into shared pages).
    bool cow_shared_tail_pages_(int slot_id, cudaStream_t stream);

    // Active F <= 4 fork COW state (strictly released by finish_fork_slots / reset_slot / destroy)
    struct ForkSlotEntry {
        int src_slot = -1;
        int dst_slot = -1;
        int base_pos = -1;
        int j_star   = -1;
        int fork_len = 1;
        std::array<int, kNumKvSources> shared_pages{};
        std::array<int, kNumKvSources> cow_page_idx{};
    };
    int num_active_forks_ = 0;
    std::array<ForkSlotEntry, kMaxForkBranches> forks_{};

    // DS41_KV_VMM: opt-in elastic CUDA VMM state (opaque driver handles live in 21_kv_pool.cuh)
    struct CudaVmmState;
    bool vmm_enabled_ = false;
    bool vmm_faulted_ = false;
    bool gpu_sync_lost_ = false;
    bool vmm_auto_grow_ = true;
    uint64_t vmm_min_free_ram_mib_ = kHardMinFreeRamMiB;
    size_t fixed_bytes_ = 0;
    ds41::kv_vmm::Config vmm_cfg_{};
    ds41::kv_vmm::ElasticKvVmm vmm_state_{};
    ds41::kv_vmm::MapDiag vmm_last_map_diag_{};
    std::unique_ptr<CudaVmmState> vmm_cuda_;

    int free_mapped_pages_() const noexcept {
        return vmm_enabled_ ? vmm_state_.free_pages() : static_cast<int>(free_pages_.size());
    }
    int32_t pop_free_page_() noexcept {
        if (vmm_enabled_) {
            if (vmm_faulted_) return -1;
            return vmm_state_.alloc_page();
        }
        if (free_pages_.empty()) return -1;
        const int32_t pg = free_pages_.back();
        free_pages_.pop_back();
        return pg;
    }
    void push_free_page_(int32_t pg) noexcept {
        if (vmm_enabled_) {
            if (!vmm_state_.free_page(pg)) vmm_faulted_ = true;
        } else {
            free_pages_.push_back(pg);
        }
    }
    void reserve_page_table_exact_or_vmm_(std::vector<int32_t>& tbl, size_t need) const {
        if (need <= tbl.capacity()) return;
        if (!vmm_enabled_) {
            tbl.reserve(need);
            return;
        }
        size_t cap = std::max<size_t>(64u, tbl.capacity() * 2u);
        if (cap < need) cap = need;
        if (max_pages_per_slot_ > 0 && cap > static_cast<size_t>(max_pages_per_slot_)) {
            cap = static_cast<size_t>(max_pages_per_slot_);
        }
        tbl.reserve(cap);
    }
    void reserve_page_table_vmm_(std::vector<int32_t>& tbl, size_t need) const {
        if (!vmm_enabled_) return;
        reserve_page_table_exact_or_vmm_(tbl, need);
    }
    static void quarantine_vmm_state_(std::unique_ptr<CudaVmmState> st) noexcept;
    bool ensure_vmm_local_free_pages_(int need_free, cudaStream_t stream);
    bool vmm_destroy_(bool force_preserve = false) noexcept;
};

// ============================================================================
// Pluggable TP4 Collective & Engram Hooks
// ============================================================================

struct DistributedArgmaxCandidate {
    double  score    = -1e300;
    int32_t token_id = 0;
    int32_t pad      = 0;
};

struct Tp4CommHooks {
    // AllReduce FP32 buffer in-place on device (`d_buf[0..num_elems)`), synchronized on `stream`.
    // When nullptr and world_size == 1, AllReduce is a no-op.
    // When nullptr and world_size > 1, falls back to `peer_links` if provided.
    std::function<bool(float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq)> allreduce_f32;

    // Optional 0-ULP exact FP32-ReduceScatter + BF16-AllGather variant used ONLY at call sites
    // whose consumer immediately rounds the finished FP32 sum to BF16 (`__float2bfloat16_rn`).
    // When nullptr, `run_allreduce_f32(..., true)` falls back seamlessly to `allreduce_f32`.
    std::function<bool(float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq)> allreduce_f32_bf16ag;
    // The same for the attention output of a decode layer, which can have its own RSAG threshold
    // (DS41_DECODE_RSAG_MIN_BYTES_ATTN). When nullptr, `allreduce_f32_bf16ag` runs.
    std::function<bool(float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq)> allreduce_f32_bf16ag_attn;

    // Fused GPU-Direct Ring AllReduce + Blackwell PDL mHC Post-Update + Next Pre-Mix
    // + RMSNorm + Block-32 MXFP8 Quant for decode (`M <= 16`). Eliminates 80 `[M, 5120]`
    // `d_sub_out` DRAM round-trips + 80 kernel launches/step (0-ULP, CUDA-Graph safe!).
    // Sets `*out_executed = true` iff fused epilogue executed; if `*out_executed == false` and
    // returns true, caller falls back cleanly to separate AllReduce + mHC epilogue.
    std::function<bool(
        const float* d_self_f32,
        const __nv_bfloat16* d_h4_in,
        const float* d_hc_post,
        const float* d_hc_comb,
        const float* d_next_pre_mix,
        const __nv_bfloat16* d_next_norm_w,
        __nv_bfloat16* d_h4_out,
        float* d_out_rsqrt,
        __nv_bfloat16* d_x_out,
        uint8_t* d_act_fp8_out,
        uint8_t* d_act_sc_out,
        void* d_pdl_scratch,
        int M, int H, float eps,
        ds41::comm::RingArSite site,
        cudaStream_t stream,
        uint32_t seq,
        bool* out_executed
    )> allreduce_f32_fused_mhc_epilogue;

    // DSpark 3L Body Fused Ring AllReduce + mHC-Behind-AR + Post-Update/Norm/Quant Epilogue.
    // Supports ALL M_d = 1..128, Layer-0 DEDUP_IN (`B+1 -> B*blk`), and Layer-2 `d_o_local_` confidence tap.
    // Invokes `after_stage_cb(stream)` immediately after TX stage+signal (to launch mHC projection on s_aux_
    // behind RoCE wire latency) and `after_wait_cb(stream)` right after NIC wait (to wait ev_dspark_mhc_done_).
    struct DsparkFusedRingMhcParams {
        const float*         d_self_f32      = nullptr;
        const __nv_bfloat16* d_h4_in         = nullptr;
        const float*         d_hc_post       = nullptr;
        const float*         d_hc_comb       = nullptr;
        const float*         d_next_pre_mix  = nullptr;
        const void*          d_next_norm_w   = nullptr;
        uint32_t             next_norm_dtype = 0;
        __nv_bfloat16*       d_h4_out        = nullptr;
        float*               d_out_rsqrt     = nullptr;
        __nv_bfloat16*       d_x_out         = nullptr;
        uint8_t*             d_act_fp8_out   = nullptr;
        uint8_t*             d_act_sc_out    = nullptr;
        __nv_bfloat16*       d_x_pre_out     = nullptr;
        int                  M               = 0;
        int                  B               = 0;
        int                  blk             = 0;
        int                  H               = 0;
        float                eps             = 1e-6f;
        bool                 dedup_in        = false;
        bool                 write_fp8       = true;
        bool                 write_x_pre     = false;
        bool                 direct_mr_already_signaled = false; // wo_b/MoE W2 already wrote TX MR & signaled NIC
        bool                 direct_mr_use_rsag         = false;
        l2pf_windows::SpanPair l2pf{}; // DS41_DSPARK_WAIT_L2PF: weights to prefetch during this wait, or empty
        std::function<bool(cudaStream_t)> after_stage_cb;
        std::function<bool(cudaStream_t)> after_wait_cb;
    };
    std::function<bool(
        const DsparkFusedRingMhcParams& params,
        cudaStream_t stream,
        uint32_t seq,
        bool* out_executed
    )> allreduce_f32_dspark_fused_mhc;

    // Reduce distributed argmax candidates across all ranks (length `M` on host).
    // Returns global winner per row (max score; tie-break: smaller token_id).
    // `allreduce_argmax_vocab` additionally enforces each rank's canonical vocab shard bounds.
    std::function<bool(DistributedArgmaxCandidate* candidates, int M, uint32_t seq)> allreduce_argmax;
    std::function<bool(DistributedArgmaxCandidate* candidates, int M, uint32_t seq)> allreduce_argmax_vocab;

    // AllGather tiny per-rank host buffers (`local_in[0..bytes_per_rank)` ->
    // `out_all[0..world_size * bytes_per_rank)` in canonical rank order `0..world_size-1`).
    // Used by Distributed Exact Block Verification (~120-240 B/slot, ZERO full-vocab AllGather!).
    std::function<bool(const void* local_in, void* out_all, size_t bytes_per_rank, uint32_t seq)> allgather_host_small;
    // `work_queued`: see Ds41Tp4Runtime::vote_all_ranks.
    std::function<bool(bool local_ok, bool* all_ok, uint32_t seq, bool work_queued)> vote_bool;

    // Optional Sequence-Parallel Prefill collective hooks (0-ULP bit-exact, W=4):
    //   - reducescatter_f32_to_bf16: canonical ((r0+r1)+(r2+r3)) FP32 ReduceScatter -> RNE BF16
    //     delivering rank r's contiguous quarter [r*(total_elems/4), (r+1)*(total_elems/4)) into
    //     `d_out_bf16[0 .. total_elems/4)` (`0.75*S` wire, `d_in` is read-only).
    //   - allgather_bytes: 2-step Rabenseifner byte AllGather (`0.75*full` wire) assembling all 4
    //     ranks' `quarter_bytes` slices into `d_out_full[0 .. 4*quarter_bytes)` in natural rank order.
    std::function<bool(const float* d_in, uint16_t* d_out_bf16, size_t total_elems, cudaStream_t stream, uint32_t seq)> reducescatter_f32_to_bf16;
    std::function<bool(const void* d_in_quarter, void* d_out_full, size_t quarter_bytes, cudaStream_t stream, uint32_t seq)> allgather_bytes;
    bool allgather_skips_inplace_self = false; // local packed quarter remains read-only during AG
    // `allgather_bytes` that launches `on_wire` on `stream` while the first rounds are on the cable. Empty without the ring.
    std::function<bool(const void* d_in_quarter, void* d_out_full, size_t quarter_bytes, cudaStream_t stream,
                       const std::function<bool()>& on_wire)> allgather_bytes_behind;
    // DS41_RING4_SPARSE_SWA: `allgather_bytes` for SWA boundary rows only. Of `d_out_full` just the parts that
    // ring4_opt::swa_boundary_needed names are valid afterwards. Empty: use `allgather_bytes`.
    std::function<bool(const void* d_in_quarter, void* d_out_full, size_t quarter_bytes, cudaStream_t stream)> swa_boundary_exchange;

    // Sequence-Parallel Prefill 1-Hop Direct-MR All-to-All (`ALLTOALL_FP8_1HOP`, W=4):
    //   `d_in_4q` holds 4 contiguous destination quarters `[dst=0..3]` of `quarter_bytes` each;
    //   `d_out_4q` receives 4 contiguous source quarters `[src=0..3]` of `quarter_bytes` each.
    std::function<bool(const void* d_in_4q, void* d_out_4q, size_t quarter_bytes, cudaStream_t stream, uint32_t seq)> alltoall_bytes;

    // Zero-Copy Fused Direct-MR 1-Hop Strided Indexer A2A hooks (0 intermediate HBM pack/unpack,
    // 0 host bounce, full 48 SMs when compute stream waits!).
    bool   ring_direct_a2a_active          = false;
    size_t ring_direct_a2a_max_chunk_bytes = 0;
    std::function<bool(const void* d_iq_in, const float* d_iw_in, void* d_iq_out, float* d_iw_out, int m_sp, cudaStream_t stream)> alltoall_idx_q;
    std::function<bool(const int32_t* d_topk_in, const int32_t* d_topk_n_in, int32_t* d_topk_out, int32_t* d_topk_n_out, int m_sp, cudaStream_t stream)> alltoall_idx_topk;

    // One-shot Kimi-Fast wait-warp L2 prefetch hint (`DS41_RING_WAIT_L2PF=1`, default ON).
    // Consumed and cleared by the very next `allreduce_f32` / `allreduce_f32_bf16ag` call on this rank
    // (pure read-only hardware `prefetch.global.L2` hints, 0-ULP, CUDA-Graph-capturable).
    std::function<void(const void* ptr0, size_t bytes0, const void* ptr1, size_t bytes1)> set_next_l2_prefetch;
    // DS41_L2PF_W1_WQB_TAIL, DS41_TP3_WQB_FULL_L2PF, DS41_TP3_ROUTER_RANK2: after `set_next_l2_prefetch`, a third span behind those two. Only the
    // one-wave Direct-MR AllReduce finishes take it; the next `set_next_l2_prefetch` clears it.
    std::function<void(const ds41::early_work::PfSpan& span)> set_next_l2_prefetch_third;
    // DS41_L2PF_WINDOWS bit 16: after `set_next_l2_prefetch`, asks a 2-wave MoE AllReduce finish to go
    // on with those spans on a side stream for `budget_ns` after the arrival (cleared by the next
    // `set_next_l2_prefetch`). `join_l2_post` makes `stream` wait for an outstanding one.
    std::function<void(uint32_t budget_ns)> set_next_l2_post;
    std::function<void(cudaStream_t stream)> join_l2_post;

    // One-shot single-stream GPU compute callback (`DS41_MHC_BEHIND_AR=1`, default ON)
    // invoked AFTER GPU-Direct Ring `signal_ready` (or at the start of Wormhole finish when NIC TX
    // is already in flight) and BEFORE Ring `wait` + L2PF + reduce/fused mHC epilogue (0-ULP, Graph-safe!).
    std::function<void(std::function<bool(cudaStream_t)>)> set_next_ar_overlap_fn;
    bool ar_overlap_supported = false;
    // One-shot fused DSpark tap capture hook: arms L+1's 4-stream BF16 mean tap inside the
    // fused Ring-mHC epilogue writing L+1's input h4 (0-ULP, Graph-safe, fail-closed!).
    std::function<void(ds41::mhc_behind_ar::FusedMhcTapTarget)> set_next_fused_mhc_tap;

    // Optional TP4 Sharded Replicated Reads 1-Hop BF16 AllGather (0-ULP exact, W=4):
    //   Assembles rank r's `d_in_local[0 .. elems_per_rank)` BF16 into rank-major
    //   `d_out_all[0 .. 4 * elems_per_rank)` BF16 in natural rank order 0..3.
    //   100% async GPU-polled & CUDA-Graph-capturable when Direct-MR Ring is active!
    std::function<bool(const __nv_bfloat16* d_in_local, __nv_bfloat16* d_out_all, size_t elems_per_rank, cudaStream_t stream, uint32_t seq)> allgather_bf16;

    // Graph-capturable small decode byte AllGather (16B-4KiB/rank, W=4, 1-CTA GpuDirectRing).
    // Assembles rank r's `d_tx[0 .. bytes_per_rank)` into rank-major `d_rx[0 .. 4 * bytes_per_rank)` on `stream`.
    // Wired whenever GpuDirectRing (`DS41_RING_DIRECT=1`) is active (independent of SP prefill!).
    std::function<bool(const void* d_tx, void* d_rx, size_t bytes_per_rank, cudaStream_t stream)> allgather_decode_bytes;
    bool allgather_decode_bytes_graph_capturable = false;

    // Cluster-agreed DSpark Ring Graph enable (`kClusterCapDsparkRing`).
    // Default true for standalone unit tests; ClusterMesh overwrites with TCP-agreed value!
    bool dspark_ring_graph_enabled = true;

    // Optional built-in DualRailRoceLink peers (attach via `make_roce_comm_hooks`).
    std::array<ds41::comm::DualRailRoceLink*, kWorldSize> peer_links{};

    // True when `allreduce_f32` / `allreduce_f32_bf16ag` are 100% async GPU-polled
    // (`GpuDirectRingProxy` active, zero `cudaStreamSynchronize`) and safe inside CUDA Graphs!
    bool   is_graph_capturable       = false;
    size_t graph_max_allreduce_elems = 0;

    // P0-1: Cluster-agreed Sequence-Parallel prefill & 4-band W2 overlap enables.
    // Default true for standalone unit tests; ClusterMesh overwrites with TCP-agreed values!
    bool   sp_prefill_enabled        = true;
    bool   sp_w2_overlap_enabled     = true;

    // Cluster-agreed GPU-polled Direct-MR Ring decode AllGather enable.
    // Default true for standalone unit tests; ClusterMesh overwrites with TCP-agreed `kClusterCapRingDecodeAg`!
    bool   ring_decode_ag_enabled    = true;

    // Native 4-Wave Cut-Through Wormhole RoCE decode AllReduce hooks (0-ULP, CUDA-Graph safe!).
    // ClusterMesh populates these when `kClusterCapWormholeRoce` agrees across all 4 ranks.
    bool   wormhole_roce_enabled        = false;
    bool   wormhole_high_m_rsag_enabled = false;
    void*  wormhole_ring_ctrl_dev       = nullptr;
    void*  wormhole_ring_dev_state      = nullptr;
    std::function<bool(int M, bool high_m_rsag, bool use_pdl, cudaStream_t stream)> wormhole_begin_op;
    std::function<bool(float* d_out_f32, int M, bool high_m_rsag, cudaStream_t stream)> wormhole_finish_allreduce_f32;
    std::function<bool(
        const __nv_bfloat16* d_h4_in,
        const float* d_hc_post,
        const float* d_hc_comb,
        const float* d_next_pre_mix,
        const __nv_bfloat16* d_next_norm_w,
        __nv_bfloat16* d_h4_out,
        float* d_out_rsqrt,
        __nv_bfloat16* d_x_out,
        uint8_t* d_act_fp8_out,
        uint8_t* d_act_sc_out,
        void* d_pdl_scratch,
        int M, int H, float eps,
        bool high_m_rsag,
        cudaStream_t stream
    )> wormhole_finish_fused_mhc_epilogue;

    // Pass 17D-A/B/C: Direct-MR 1-Wave (`wo_b`, `LPT-1K`), 2-Wave LPT-1K Wormhole (`2560+2560` /
    // `4096+1024`), and Direct-MR QKV AllGather hooks (0-ULP, CUDA-Graph safe, 4-rank agreed!).
    bool     decode_direct_mr_enabled   = false;
    bool     lpt_wormhole_2wave_enabled = false;
    uint32_t direct_mr_ring_flags       = 0u;
    void*    direct_mr_ring_ctrl_dev    = nullptr;
    void*    direct_mr_ring_dev_state   = nullptr;
    // `site`: see RingArSite. The finish hooks take the site and the `use_rsag` that select_op returned for it.
    std::function<bool(size_t num_elems, bool bf16_ag_exact, ds41::comm::RingArSite site, uint32_t& out_op, uint32_t& out_flags)>
        direct_mr_select_op;
    std::function<bool(float* d_out_f32, size_t num_elems, bool use_rsag, ds41::comm::RingArSite site, cudaStream_t stream)>
        direct_mr_finish_allreduce_f32;
    std::function<bool(
        const __nv_bfloat16* d_h4_in,
        const float* d_hc_post,
        const float* d_hc_comb,
        const float* d_next_pre_mix,
        const __nv_bfloat16* d_next_norm_w,
        __nv_bfloat16* d_h4_out,
        float* d_out_rsqrt,
        __nv_bfloat16* d_x_out,
        uint8_t* d_act_fp8_out,
        uint8_t* d_act_sc_out,
        void* d_pdl_scratch,
        int M, int H, float eps,
        bool use_rsag,
        ds41::comm::RingArSite site,
        cudaStream_t stream
    )> direct_mr_finish_fused_mhc_epilogue;
    // DS41_TP3_MOE_2WAVE_AR: the two hooks below finish its all-reduce. Four ranks never set it.
    bool     mesh3_2wave_enabled = false;
    std::function<bool(float* d_out_f32, int M, cudaStream_t stream)> wormhole_2wave_finish_allreduce_f32;
    std::function<bool(
        const __nv_bfloat16* d_h4_in,
        const float* d_hc_post,
        const float* d_hc_comb,
        const float* d_next_pre_mix,
        const __nv_bfloat16* d_next_norm_w,
        __nv_bfloat16* d_h4_out,
        float* d_out_rsqrt,
        __nv_bfloat16* d_x_out,
        uint8_t* d_act_fp8_out,
        uint8_t* d_act_sc_out,
        void* d_pdl_scratch,
        int M, int H, float eps,
        cudaStream_t stream
    )> wormhole_2wave_finish_fused_mhc_epilogue;
    // DS41_L2PF_WINDOWS bit 1: optional (pf_ptr, pf_bytes) read-only L2 prefetch span issued by
    // the waiting kernel's spare warps until the gather lands (nullptr/0: today's 1-warp wait).
    std::function<bool(size_t elems_per_rank, cudaStream_t stream, const void* pf_ptr, size_t pf_bytes)>
        direct_mr_wait_allgather_bf16;
    std::function<bool(__nv_bfloat16* d_out_all, size_t elems_per_rank, cudaStream_t stream)> direct_mr_finish_allgather_bf16;

    // Producer-to-NIC Direct-MR W2 Slot-5 TX hooks (0-ULP, eliminates 503.3 MB/L stage copy!).
    // Enabled ONLY when GpuDirectRing Direct-MR is active & CDFP-16 is OFF.
    bool     w2_direct_mr_enabled            = false;
    uint32_t w2_direct_mr_ring_slots         = 3u;
    size_t   w2_direct_mr_max_q_bytes        = 0;
    size_t   w2_direct_mr_pairwise_min_bytes = ~static_cast<size_t>(0); // Fail-closed unless engine exports negotiated proxy threshold
    void*    w2_direct_mr_ring_ds            = nullptr;
    std::function<void()> poison_ring;
    // Non-blocking distributed transport abort (poisons ring AND shuts down/closes TCP control
    // sockets) invoked BEFORE failure-path CUDA stream drains so GPU ring waits unblock immediately.
    std::function<void()> abort_transport;
    // Coherent host/device pointers to GpuDirectRingControl::fault (nullptr when ring inactive).
    // Wired into TP=2 NVMe proxy & wait_cold watchdog so mid-layer asymmetric NVMe faults immediately
    // poison the ring control block and unblock peer collectives instead of hanging until timeout.
    uint32_t* ring_fault_host = nullptr;
    uint32_t* ring_fault_dev  = nullptr;
    std::function<bool(
        uint32_t desc_idx, size_t q_elems, size_t pad_zero_start, size_t pad_zero_count,
        float* d_local_q_f32, cudaStream_t stream, uint32_t pad_rank_mask
    )> w2_direct_mr_reserve_tx;
    // 1-band-ahead Direct-MR TX slot reservation (`seq_offset=2` on 3-slot ring).
    std::function<bool(
        uint32_t desc_idx, size_t q_elems, size_t pad_zero_start, size_t pad_zero_count,
        float* d_local_q_f32, cudaStream_t stream, uint32_t pad_rank_mask, uint64_t seq_offset
    )> w2_direct_mr_reserve_tx_ahead;
    std::function<bool(size_t q_elems, cudaStream_t stream, uint32_t desc_idx)> w2_direct_mr_signal_tx;
    std::function<bool(
        const float* d_local_q_f32, uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
        size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
        int split_ma_sp, cudaStream_t stream, uint64_t seq_lag
    )> w2_direct_mr_wait_reduce;
    // FlashOverlap Decoupled W2 TX hooks (stream_-side signal + comm_stream_-side per-band wait/reduce).
    std::function<bool(size_t q_elems, cudaStream_t stream, uint32_t desc_idx, uint32_t band_slot)>
        w2_direct_mr_signal_tx_decoupled;
    std::function<bool(
        const float* d_local_q_f32, uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
        size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
        int split_ma_sp, cudaStream_t stream, uint32_t band_slot
    )> w2_direct_mr_wait_reduce_band;
    // DS41_PREFILL_W2_GROUP: either of the two above, but the rows go where `rows` says. Four ranks give `d_out_bf16` = the first part.
    // `band_slot` < 0 is the first one, which reads `seq_lag`.
    std::function<bool(
        const float* d_local_q_f32, uint16_t* d_out_bf16, const ds41::w2_group::RowTable& rows,
        size_t q_elems, int dst_row_stride, int band_cols, int band_col_base,
        cudaStream_t stream, uint64_t seq_lag, int band_slot
    )> w2_direct_mr_wait_reduce_to_rows;

    // Fused Direct-MR Piggyback Certified 0-ULP CDFP-16 W2 Hooks (opt-in DS41_W2_DIRECT_MR_CDFP16=1).
    // Enabled ONLY when all 4 ranks agree on kClusterCapW2DirectMrCdfp16 & P16lDirectMrWorkspace is ready.
    bool   w2_direct_mr_cdfp16_enabled      = false;
    size_t w2_direct_mr_cdfp16_cap_q_elems  = 0;
    uint16_t* w2_direct_mr_cdfp16_res16[3]{nullptr, nullptr, nullptr};
    uint16_t* w2_direct_mr_cdfp16_extra16[3]{nullptr, nullptr, nullptr};
    std::function<bool(
        int band_idx, int num_bands, size_t q_elems, size_t max_slice_bytes, size_t r1_codes_bytes,
        size_t pad_zero_start, size_t pad_zero_count, float* d_local_q_f32, cudaStream_t stream
    )> w2_direct_mr_cdfp16_reserve_tx;
    std::function<bool(size_t max_slice_bytes, cudaStream_t stream, uint32_t desc_idx)> w2_direct_mr_cdfp16_signal_tx;
    std::function<bool(
        int band_idx, int num_bands, const float* d_local_q_cur, const float* d_local_q_old,
        uint16_t* d_out_bf16, uint16_t* d_out_bf16_b,
        size_t q_elems, size_t r1_codes_bytes, size_t bmap_bytes, size_t max_slice_bytes,
        int dst_row_stride, int band_cols, int split_ma_sp, cudaStream_t stream
    )> w2_direct_mr_cdfp16_wait_process;

    // Negotiated cluster capability flags exposed to Ds41Tp4Runtime (populated by ClusterMesh).
    bool cluster_active            = false;
    bool vision_roce_bcast_enabled = false;
    bool vision_roce_is_ring4      = false;

    // P0-4: Mandatory host-side comm/ring fault check invoked after EVERY forward
    // synchronization (including CUDA Graph replay and no-head execution) before accepting
    // outputs or issuing host collectives. Returns true if healthy, false on fault!
    std::function<bool()> check_fault;
    std::function<bool()> probe_fault;
    // A13: drains Direct-MR send CQEs and checks ring fault, skipping redundant stream syncs
    // for up to two streams already proven completed by a caller-side event join + sync.
    std::function<bool(cudaStream_t, cudaStream_t)> check_fault_joined;
    // Inspect the mapped fault word after a system-release publication without
    // draining later work already queued on the decode stream.
    std::function<bool()> check_queued_fault;
    // Lock-free fast-path wake for an idle/napping RDMA proxy before imminent GPU work.
    std::function<void()> wake_proxy;
    bool graph_fold_short = false;
    bool tp2_wave_reset = false;
};

// Header-only helper to bind `DualRailRoceLink` peers into `Tp4CommHooks`
// (only links `rdma_direct4.cpp` + `-libverbs` when explicitly called by multi-node server).
inline Tp4CommHooks make_roce_comm_hooks(
    int self_rank,
    int world_size,
    const std::array<ds41::comm::DualRailRoceLink*, kWorldSize>& peers
) {
    Tp4CommHooks hooks;
    hooks.peer_links = peers;
    if (world_size <= 1) return hooks;

    hooks.allreduce_f32 = [self_rank, world_size, peers](
        float* d_buf, size_t num_elems, cudaStream_t stream, uint32_t seq
    ) -> bool {
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        const size_t nbytes = num_elems * sizeof(float);
        std::vector<float> local(num_elems);
        if (cudaMemcpy(local.data(), d_buf, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;

        for (int p = 0; p < world_size; ++p) {
            if (p == self_rank) continue;
            auto* link = peers[p];
            if (!link || nbytes > link->direct_wire_capacity_bytes()) return false;
            std::memcpy(link->direct_wire_send_ptr(), local.data(), nbytes);
            if (!link->exchange_full_duplex(nbytes, seq)) return false;
        }
        // Canonical rank 0 -> 1 -> 2 -> 3 FP32 summation (0-ULP rank-invariant!)
        std::vector<float> accum(num_elems, 0.0f);
        for (int p = 0; p < world_size; ++p) {
            const float* src = (p == self_rank)
                ? local.data()
                : reinterpret_cast<const float*>(peers[p]->direct_wire_recv_ptr());
            for (size_t i = 0; i < num_elems; ++i) accum[i] += src[i];
        }
        return cudaMemcpyAsync(d_buf, accum.data(), nbytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
    };

    auto make_argmax_hook = [self_rank, world_size, peers](bool enforce_shards) {
        return [self_rank, world_size, peers, enforce_shards](
            DistributedArgmaxCandidate* cands, int M, uint32_t seq
        ) -> bool {
            const size_t nbytes = static_cast<size_t>(M) * sizeof(DistributedArgmaxCandidate);
            const auto bounds_for = [&](int r) noexcept -> ds41::tp::Range {
                return enforce_shards ? ds41::tp::vocab_range(r, world_size) : ds41::tp::Range{0, 0};
            };
            const ds41::tp::Range self_rng = bounds_for(self_rank);
            for (int m = 0; m < M; ++m) {
                cands[m] = numeric_guard::sanitize_argmax_cand(
                    cands[m], static_cast<int32_t>(self_rng.begin()), static_cast<int32_t>(self_rng.end()));
            }
            for (int p = 0; p < world_size; ++p) {
                if (p == self_rank) continue;
                auto* link = peers[p];
                if (!link || nbytes > link->direct_wire_capacity_bytes()) return false;
                std::memcpy(link->direct_wire_send_ptr(), cands, nbytes);
                if (!link->exchange_full_duplex(nbytes, seq)) return false;
            }
            for (int p = 0; p < world_size; ++p) {
                if (p == self_rank) continue;
                const ds41::tp::Range peer_rng = bounds_for(p);
                const int32_t lo = static_cast<int32_t>(peer_rng.begin());
                const int32_t hi = static_cast<int32_t>(peer_rng.end());
                const auto* rem = reinterpret_cast<const DistributedArgmaxCandidate*>(
                    peers[p]->direct_wire_recv_ptr());
                for (int m = 0; m < M; ++m) {
                    const auto cand = numeric_guard::sanitize_argmax_cand(rem[m], lo, hi);
                    cands[m] = numeric_guard::merge_argmax_cand(cands[m], cand);
                }
            }
            return true;
        };
    };
    hooks.allreduce_argmax = make_argmax_hook(/*enforce_shards=*/false);
    hooks.allreduce_argmax_vocab = make_argmax_hook(/*enforce_shards=*/true);

    hooks.allgather_host_small = [self_rank, world_size, peers](
        const void* local_in, void* out_all, size_t bytes_per_rank, uint32_t seq
    ) -> bool {
        auto* dst = static_cast<uint8_t*>(out_all);
        if (bytes_per_rank == 0) return true;
        std::memcpy(dst + static_cast<size_t>(self_rank) * bytes_per_rank, local_in, bytes_per_rank);
        for (int p = 0; p < world_size; ++p) {
            if (p == self_rank) continue;
            auto* link = peers[p];
            if (!link || bytes_per_rank > link->direct_wire_capacity_bytes()) return false;
            std::memcpy(link->direct_wire_send_ptr(), local_in, bytes_per_rank);
            if (!link->exchange_full_duplex(bytes_per_rank, seq)) return false;
            std::memcpy(dst + static_cast<size_t>(p) * bytes_per_rank,
                        link->direct_wire_recv_ptr(), bytes_per_rank);
        }
        return true;
    };
    return hooks;
}

struct EngramSeriesChunk {
    const int32_t* slot_ids;
    const int32_t* token_ids;
    const int32_t* positions;
    int            M;
    uint8_t*       d_raw; // M * tp1_lm::kEngramRawTokenBytes on the device, not used for the last chunk
};

struct EngramRuntimeProvider {
    // Optional callback to fetch Engram raw rows `[M, 24, 256]` BF16 on device for `layer_id` in {1, 14}.
    // P1-2 fail-closed contract:
    //   - EngramFetchStatus::READY  : rows written into `d_engram_rows_bf16`
    //   - EngramFetchStatus::ABSENT : external Engram intentionally absent for this layer (clean skip)
    //   - EngramFetchStatus::ERROR  : active-layer NVMe/RoCE/CUDA failure (MUST abort the step!)
    std::function<EngramFetchStatus(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int M,
        __nv_bfloat16* d_engram_rows_bf16,
        cudaStream_t stream
    )> fetch_rows;

    // Optional SP-ownership-aware overload passing chunk-global (caller_sp_row_off, caller_sp_rows)
    // (-1, -1 when SP is inactive) to enforce P1-2 fail-closed cross-check in ExternalEngramStore.
    std::function<EngramFetchStatus(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int M,
        __nv_bfloat16* d_engram_rows_bf16,
        cudaStream_t stream,
        int caller_sp_row_off,
        int caller_sp_rows
    )> fetch_rows_sp;

    // Optional t=0 async prefetch lifecycle hooks for prefill/decode batches (fired BEFORE L0 begins!).
    // `pingpong_ab_split == true` indicates A/B microbatch split at `ma_tokens` so sparse A2A partitions
    // each half independently across the 4 ranks.
    std::function<bool(
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int M,
        bool pingpong_ab_split,
        int ma_tokens
    )> start_prefetch;
    // The rows of one Engram layer alone, for a pass that runs this layer for several batches in a row.
    std::function<bool(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int M
    )> start_prefetch_layer;
    std::function<bool(
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int M_total,
        int pair_m1,
        int ma1_tokens,
        int ma2_tokens
    )> start_prefetch_paired;
    // The rows of both Engram layers for every chunk of such a pass, so that no layer waits for them. One rank only,
    // null when it is off. finish_prefetch ends it: before the memory behind d_raw goes to someone else.
    std::function<bool(const EngramSeriesChunk* chunks, int n)> start_prefetch_series;
    // Bytes that the store leaves out of its buffers at startup, for chunks of this many rows. The expert slots get them.
    std::function<size_t(int max_prefill_chunk)> startup_spare_bytes;
    // Bytes that it takes after the experts have their memory. auto_headroom_mib() was measured with them.
    std::function<size_t(int max_prefill_chunk)> startup_bytes;
    std::function<void()> finish_prefetch;
    std::function<bool(c1_pipe::State&, engram_dpf::DsparkStreamMailbox*)> start_c1_prefetch;

    // Arm or disarm two-phase async background prefill Engram sparse-A2A RoCE
    // AFTER all pre-layer `peer_links_` host collectives (`cluster_all_ranks_ok`, lazy CQSP-64)
    // have completed and BEFORE embed + L0 execute on the GPU.
    std::function<void(bool allow_async_roce, bool l1_needed, bool l14_needed)> arm_async_prefill_roce;

    // DS41_ENGRAM_STALL_LOG: called at the start of every forward pass. Null when the log is off.
    std::function<void(const int32_t* h_slot_ids, int M, bool prefill)> stall_pass;

    // Optional external NVMe io_uring readers for L1 (`readers[0]`) and L14 (`readers[1]`).
    std::array<ds41::engram::RawUringEngramReader*, kNumEngramLayers> uring_readers{};
};

// ============================================================================
// Forward Request / Output Descriptors
// ============================================================================

struct ForwardConfig {
    int decode_max_m = kMaxVerifyRows;
    bool csa2_shared_bigm = csa2_shared_bigm_enabled();
    int  max_slots       = kMaxActiveRequests;
    int  kv_pool_tokens  = 131072; // Aggregate tokens across slots, 890 B/token per rank plus slot state
    int  max_batch_tokens = 4096;  // supports prefill M = 1..4096 and decode M = 1..64
    int  max_model_len   = kMaxCtx;
    int  start_layer     = 0;      // default 0..39; configurable for single-layer parity tests!
    int  end_layer       = kNumLayers; // exclusive (default 40)
    bool run_embed       = true;
    bool run_lm_head     = true;
    uint64_t min_free_ram_mib = kHardMinFreeRamMiB; // wired from Ds41LoadConfig::min_free_ram_mib (clamped >= 3072)
    std::string tp2_experts_bin_path;               // optional override of rank{r}.experts.bin (W <= 2)
};

struct ForwardBatchMeta {
    // Full prompt length P across all prefill chunks for exact 0-ULP CED Prefill Trapezoid.
    // 0 disables CED cropping (decode / speculative verify / general batches).
    uint32_t prompt_total_len = 0;
};

struct TokenSampleOutput {
    int32_t token_id    = -1;
    double  best_score  = 0.0;

    // Numerical quarantine: this row has no exact target sample (see ds41_numeric_guard.hpp).
    bool faulted() const noexcept {
        return numeric_guard::score_faulted(best_score) ||
               !numeric_guard::token_id_in_range(token_id, 0, kVocabSize);
    }
};

// Exact per-slot checkpoint for 0-ULP parked-slot prefix reuse (Task D).
// Captures the complete 128-slot BF16 SWA ring (~5.24 MB for 40L), 2:1 carry
// state, DSpark/EAGLE-3 taps, and collapsed post-L39 hidden state.
struct SlotStateCheckpoint {
    int32_t seq_len    = 0;
    int32_t num_layers = 0;
    int32_t num_taps   = 0;
    std::array<int32_t, kNumKvSources> comp_len{};
    std::array<int32_t, 3> carry_pos{{-1, -1, -1}};
    std::vector<uint16_t> win_ring_bf16;    // [num_layers * kSwaWindow * kHeadDim]
    std::vector<float>    carry_ckv;        // [3 * kHeadDim]
    std::vector<float>    carry_cscore;     // [3 * kHeadDim]
    std::vector<uint16_t> taps_bf16;        // [num_taps * kHiddenSize]
    std::vector<uint16_t> last_hidden_bf16; // [kHiddenSize]
    int32_t dspark_num_layers      = 0;
    int32_t dspark_win_last_pos    = -1;
    int32_t dspark_win_valid_count = 0;
    std::vector<uint16_t> dspark_win_kv_bf16; // [dspark_num_layers * kSwaWindow * kHeadDim]
    // Zero-copy in-place resident finish (`ckpt 1`) metadata (0 D2H, 0 H2D, 0 sync!)
    bool     resident_in_place = false;
    ResidentSlotCheckpointMeta resident_meta{};
    // Compact continuation-only pre-<think> carry delta for `seq_len - 1` (DS41_PRE_THINK_CKPT=1).
    // 0 B when `seq_len` is odd; 12 KiB (FP32 carry_ckv + carry_cscore for L2/L8/L14) when even.
    ds41::pre_think_ckpt::PreThinkCarryDelta pre_think{};

    void invalidate() noexcept {
        seq_len = 0;
        num_layers = 0;
        num_taps = 0;
        comp_len.fill(0);
        carry_pos.fill(-1);
        dspark_num_layers = 0;
        dspark_win_last_pos = -1;
        dspark_win_valid_count = 0;
        resident_in_place = false;
        resident_meta.invalidate();
        pre_think.invalidate();
    }

    bool pre_think_valid_for(int32_t target_seq_len) const noexcept {
        return valid() && !resident_in_place && target_seq_len > 0 &&
               seq_len == target_seq_len + 1 && pre_think.valid_for(seq_len);
    }

    bool valid() const noexcept {
        if (seq_len <= 0 || num_layers <= 0) return false;
        if (resident_in_place) {
            return resident_meta.valid() &&
                   resident_meta.committed_len == seq_len &&
                   resident_meta.num_layers == num_layers;
        }
        return win_ring_bf16.size() ==
                   static_cast<size_t>(num_layers) * kSwaWindow * kHeadDim &&
               carry_ckv.size() == static_cast<size_t>(3 * kHeadDim) &&
               carry_cscore.size() == static_cast<size_t>(3 * kHeadDim) &&
               last_hidden_bf16.size() == static_cast<size_t>(kHiddenSize);
    }
};

struct ForwardOutput {
    // If true and run_lm_head == true, computes final norm + LM head + argmax ONLY on row `M - 1`
    // (populates `sampled[M - 1]`). Cuts prefill LM head from ~35 ms -> ~0.79 ms on final chunk!
    bool lm_head_last_row_only = false;
    // If true and run_lm_head == true (multi-slot batched prefill), computes final norm +
    // LM head + argmax ONLY on each contiguous slot slice's tail row (`m == M - 1 || slot[m+1] != slot[m]`),
    // scattering results back into `sampled[m]` (e.g., 16 rows instead of 1,292 on C16 -> -35 ms!).
    bool lm_head_slice_tails_only = false;
    // Rank-agreed engine guarantee that NO rank requests dense full-row diagnostic captures
    // (`h_streams4_bf16_out`, `h_final_hidden_bf16_out`, or dense `h_local_logits_out`), allowing
    // compact live-rows-only SP AllGather for taps and final H4. Must be identical on all ranks!
    bool allow_compact_sp_gather = false;
    // Rank-agreed flag requesting trailing <= 128 seed-tap rows in compact SP tap AllGather even
    // when no draft model is loaded (e.g. `keep_dspark_seed_rows()` test hook). Must match across ranks!
    bool capture_dspark_seed_rows = false;
    // Rank-agreed flag indicating the engine owns the post-forward packed multi-slot DSpark
    // seed schedule for `M > 128` (`kFwdFlagSeedPrefillDsparkWin`), suppressing cross-slot
    // trailing-128 auto-seed inside `forward_tokens()`. Standalone callers leave this false.
    bool engine_owns_packed_dspark_seed = false;
    // If true, skips LM head completely for this call (non-final prefill chunks -> 0.00 ms!).
    bool skip_lm_head = false;
    // If true, bypasses Cert-INT8 pruning so exact FP32 target logits remain
    // resident in `d_logits_local_[0..M, V_local)` for distributed block/token verify
    // (still captures/replays CUDA Graph & pre-stages Engram L1/L14 when M <= logits_buf_rows_!).
    bool keep_full_logits = false;
    // When `keep_full_logits == true` (e.g. `verify=block` / `verify=token`),
    // skips redundant FP64 target Gumbel-Max argmax kernel, D2H `d_arg_scores_/d_arg_ids_`,
    // and TP4 `comm_.allreduce_argmax` round-trip while leaving `d_logits_local_` ready on device!
    bool skip_target_sample = false;
    // If true, bypasses PB-Cert-BV Stage 1 and runs full BF16 LM head directly
    // (used for SAM bypass, Fork-Verify, or TokenVerify steps where full BF16 logits are needed).
    bool disable_pb_cert = false;
    // A decode step of the only request, the same on every rank (kFwdFlagLoneRequest). DS41_TP2_ENGRAM_IN_WAIT on two nodes.
    bool lone_request = false;
    // DS41_TP2_COLD_SHIELD, in and out: survival of the rows of a one-stream verify pass (`cold_shield::arm`). After the
    // forward `live` tells how many of them this rank kept valid. Samples and KV of the other rows are garbage.
    ds41::cold_shield::Rows cold_shield{};

    // Per-token sampled winners (length M; populated when `run_lm_head == true` and `!skip_lm_head`).
    std::vector<TokenSampleOutput> sampled;

    // Optional: if non-null, copies local rank's FP32 logits `[M_out, head_rows]` to host
    // (only for rows flagged by `logit_rows` or all M rows if `logit_rows == nullptr`).
    float* h_local_logits_out = nullptr;
    int    h_local_logits_rows = 0;
    // With lm_head_slice_tails_only: h_local_logits_out takes one row per slice, in batch order, and the
    // head keeps running on the tail rows only. Without it, h_local_logits_out runs the head on all rows.
    bool   h_local_logits_slice_tails = false;

    // Optional: if non-null, copies final hidden state `[M, 5120]` BF16 (after final collapse,
    // before final norm) or last-layer 4-stream state `[M, 4, 5120]` BF16 for single-layer parity!
    __nv_bfloat16* h_final_hidden_bf16_out = nullptr;
    __nv_bfloat16* h_streams4_bf16_out     = nullptr;
};

struct PrefillDiag {
    int pp_mode      = 0; // 0=SingleBatch, 1=Mode1, 2=Mode2, 4=Hybrid16K
    int m1_dmr_valid = 0; // 1 if Direct-MR W2 plan was valid
    int use_skip_h4b = 0; // 1 if use_skip_h4b was enabled
    int ma           = 0; // Ma (or M in SingleBatch)
    int mb           = 0; // Mb (0 in SingleBatch)
    int cdfp16_bands = 0; // Compressed W2 bands per layer, excluding the FP32 tail
    int pad_rows     = 0; // Rank-3 tail padding rows (0..3)
    int cqsp64_layers = 0;          // Encoder CQSP-64 layers executed in ping-pong
    int swa_boundary_ag_calls = 0;  // Wave-4 opt-in SWA boundary-only AG microbatch calls
    int cqsp64_halfregq_calls = 0;  // CQSP-64 HalfRegQ (P48Swa/Q4Csa2) microbatch calls
    int cqsp64_swa_bf16_calls = 0;  // CQSP-64 prepare_swa_bf16 microbatch calls
    int cublaslt_gemms = 0;         // Projections that ran in cuBLASLt (0 for chunks of <= 2,048 rows, BINV=1)
    int sp_layers = 0;              // Single-batch layers that ran sequence-parallel, Cyclic-4 included
    int c4_layers = 0;              // Of these, layers in Cyclic-4 SP (CED trapezoid)
    int block_decoder = 0, block_local_idx = 0;
    int block_p24b = 0, block_p24d = 0;

    void reset() noexcept { *this = PrefillDiag{}; }
};

struct RuntimeOpProfile {
    double host_meta_ms       = 0.0;
    double mhc_attn_ms        = 0.0;
    double mhc_ffn_ms         = 0.0;
    double attn_qkv_ms        = 0.0;
    double attn_comp_ms       = 0.0;
    double attn_idx_ms        = 0.0;
    double attn_flash_ms      = 0.0;
    double attn_wo_ms         = 0.0;
    double moe_router_csr_ms  = 0.0;
    double moe_shared_ms      = 0.0;
    double moe_routed_w1w3_ms = 0.0;
    double moe_routed_w2_ms   = 0.0;
    double moe_combine_ms     = 0.0;
    double lm_head_gemm_ms    = 0.0;
    double lm_head_argmax_ms  = 0.0;
    double sp_ag_ms           = 0.0;
    double sp_rs_ms           = 0.0;
    int    layers_profiled    = 0;
    int    calls_profiled     = 0;
    uint64_t active_experts_sum = 0;

    void reset() noexcept { *this = RuntimeOpProfile{}; }
};

// ============================================================================
// Ds41Tp4Runtime — Full 40-Layer Lossless DeepSeek-V4.1-Flash-1214 Runtime
// ============================================================================
class Ds41Tp4Runtime {
public:
    Ds41Tp4Runtime(); // in the library, where the types of all members are complete
    ~Ds41Tp4Runtime();

    Ds41Tp4Runtime(const Ds41Tp4Runtime&) = delete;
    Ds41Tp4Runtime& operator=(const Ds41Tp4Runtime&) = delete;

    bool init(
        const Ds41ModelWeights* weights,
        const ForwardConfig& cfg,
        const Tp4CommHooks& comm = Tp4CommHooks{},
        const EngramRuntimeProvider& engram = EngramRuntimeProvider{},
        std::string* err_out = nullptr
    );
    void destroy();
    bool teardown_quarantined() const noexcept { return teardown_quarantined_; }
    void mark_teardown_quarantined() noexcept {
        teardown_quarantined_ = true;
        kv_pool_.set_vmm_gpu_sync_lost();
    }
    bool sync_all_streams_for_vmm_unmap() noexcept;

    bool is_initialized() const noexcept { return initialized_; }
    bool has_dspark() const noexcept { return initialized_ && weights_ && weights_->has_dspark(); }
    // Can sample_rows_masked() repeat a draw? With both of these switches off the dense head adds in another order than the 4-bit
    // head, and a repeated draw could have another winner.
    bool masked_draws_ready() const noexcept {
        return d_masked_ && d_masked_logits_ && h_masked_ && cfg_.run_lm_head && (batch_invariant_exact_ > 0 || tc_decode_gemv_);
    }
    // Can gather_row_logits() bring all logits of a row to rank 0? Every rank needs exactly its own part of the head, and the
    // AllGather of the prefill over the GPU ring (allgather_bytes_behind is there only with it). DS41_RING_DIRECT=0,
    // DS41_RING_PREFILL_AG=0 and DS41_SP_PREFILL=0 turn it off. The way over the host can end on one rank before the ranks have voted.
    bool row_logits_ready() const noexcept {
        if (!masked_draws_ready() || !weights_) return false;
        const int W = weights_->world_size();
        return ds41::tp::head_shard_is_complete(weights_->head_weight().rows, weights_->head_vocab_offset(), weights_->rank(), W) &&
               (W == 1 || (comm_.allgather_bytes && comm_.allgather_bytes_behind));
    }
    bool has_canonical_vocab_shards() const noexcept {
        return weights_ != nullptr &&
               ds41::tp::head_shard_is_complete(
                   weights_->head_weight().rows, weights_->head_vocab_offset(),
                   weights_->rank(), weights_->world_size());
    }
    bool reduce_lm_head_argmax(DistributedArgmaxCandidate* cands, int M, uint32_t seq) {
        if (comm_.allreduce_argmax_vocab && has_canonical_vocab_shards()) {
            return comm_.allreduce_argmax_vocab(cands, M, seq);
        }
        if (!comm_.allreduce_argmax) return false;
        return comm_.allreduce_argmax(cands, M, seq);
    }
    // The best tokens of row `batch_row` of the last pass, if it was asked for them (ds41::token_list::kWanted). Rank 0 only.
    ds41::token_list::View token_lists(int batch_row) const noexcept {
        if (batch_row < 0 || batch_row >= std::min(dspark_last_batch_m_, ds41::token_list::kMaxRows) || !(lists_wanted_ >> batch_row & 1u)) return {};
        const int n = __builtin_popcountll(lists_wanted_), at = __builtin_popcountll(lists_wanted_ & ((uint64_t{1} << batch_row) - 1u));
        return {h_masked_->lists + at, n, weights_->world_size()};
    }
    bool hfd_enabled() const noexcept { return hfd_bank_ != nullptr && hfd_cfg_.enabled; }
    bool pb_cert_ready() const noexcept { return pb_cert_ready_; }
    bool pf_scratch_enabled() const noexcept { return pf_scratch_enabled_; }
    bool paired_32k_enabled() const noexcept { return paired_32k_enabled_; }
    bool c1_moe_pdl_redasync_enabled() const noexcept { return c1_moe_pdl_redasync_; }
    uint32_t c1_moe_pdl_redasync_control_flags() const noexcept { return c1_moe_pdl_redasync_ctrl_flags_; }
    bool dspark_fast_p17f_enabled() const noexcept { return dspark_cfg_.fast_p17f; }
    bool dspark_body_opt_enabled() const noexcept { return dspark_cfg_.body_opt; }
    int  cert_int8_max_m() const noexcept { return cert_int8_max_m_; }
    bool cert_int8_wide_fused() const noexcept { return cert_int8_wide_fused_; }
    bool dspark_m3_allow_m16() const noexcept { return dspark_m3_allow_m16_; }
    int  dspark_c16_blk() const noexcept { return dspark_c16_blk_; }
    // DS41_DRAFT_VOCAB: the rows of the next target pass, and the whole text of a slot after it changed without one.
    void follow_draft_vocab(int32_t slot, const std::vector<int32_t>& tokens) noexcept {
        if (draft_vocab_.rows > 0 && slot >= 0) draft_vocab_follow_.follow(slot, tokens.data(), tokens.size(), kv_pool_.slot_reset_epoch(slot));
    }
    void rewind_draft_vocab(int32_t slot, const std::vector<int32_t>& tokens) noexcept {
        if (draft_vocab_.rows > 0 && slot >= 0) draft_vocab_follow_.rewind(slot, tokens.data(), tokens.size(), kv_pool_.slot_reset_epoch(slot));
    }
    void note_draft_vocab(const int32_t* slot_ids, const int32_t* token_ids, const int32_t* positions, int count) noexcept {
        if (draft_vocab_.rows > 0) draft_vocab_follow_.note(slot_ids, token_ids, positions, count, [&](int slot) { return kv_pool_.slot_reset_epoch(slot); });
    }
    int  last_draft_vocab_rows() const noexcept { return last_draft_vocab_rows_; } // rows of this rank the last draft chose from
    int  last_dspark_body_blk() const noexcept { return last_dspark_body_blk_; }
    bool reset_hfd_slot(int32_t slot_id);
    bool prime_hfd_slot(int32_t slot_id, const int32_t* h_prompt_tokens, int32_t num_tokens);
    bool has_causal_refiner() const noexcept {
        return initialized_ && causal_refiner_w_.valid && (causal_refiner_scratch_.max_slots > 0);
    }
    bool causal_refiner_int8() const noexcept { return causal_refiner_w_.valid && causal_refiner_w_.use_int8; }
    uint64_t dspark_override_digest_u64() const noexcept { return dspark_override_digest_u64_; }
    bool dspark_moe_m3_pdl_requested() const noexcept {
        return dspark_cfg_.moe_m3_pdl;
    }
    bool dspark_moe_m3_pdl_pdl_enabled() const noexcept;
    uint32_t dspark_moe_m3_pdl_control_flags() const noexcept;
    uint32_t dspark_moe_m3_pdl_eligible_layer_mask() const noexcept;
    uint64_t dspark_moe_m3_pdl_layer_geometry_digest() const noexcept;
    const char* dspark_moe_m3_pdl_ineligible_reason() const noexcept;
    bool b2_adapter_active() const noexcept {
        return d_b2_weights_ && gumbel_top8_active() && !gumbel_top8_cfg_.hybrid_toprace;
    }
    bool res16_adapter_active() const noexcept { return res16_adapter_.valid(); }
    uint64_t res16_adapter_digest_u64() const noexcept { return res16_adapter_.digest_u64; }

    // Opt-in live trace collector helpers (strictly unused unless DS41_TRACE_DUMP_PATH is set!)
    struct TraceTop32Query {
        int32_t draft_row  = -1;
        int32_t target_row = -1;
        int32_t target_tok = -1;
    };
    int last_dspark_x_stride() const noexcept { return dspark_x_stride_; }
    bool capture_last_dspark_x_norm(int num_rows, std::vector<uint16_t>& out_bf16) const;
    bool extract_local_top32_logits(
        bool from_draft, int row_idx,
        int32_t out_ids[ds41::res16::kTraceTopK],
        float out_logits[ds41::res16::kTraceTopK]
    ) const;
    bool extract_global_top32_lse_distributed(
        const TraceTop32Query* queries,
        int num_queries,
        ds41::res16::TraceGlobalTop32Merged* out_merged,
        std::string* err_out = nullptr
    );
    int  logits_buf_rows() const noexcept { return logits_buf_rows_; }
    int  batch_tap_capacity() const noexcept { return dspark_max_tap_rows_; }
    Ds41KvPool& kv_pool() noexcept { return kv_pool_; }
    const Ds41KvPool& kv_pool() const noexcept { return kv_pool_; }
    cudaStream_t stream() const noexcept { return stream_; }
    const __nv_bfloat16* d_slot_last_hidden() const noexcept { return d_slot_last_hidden_; }
    const __nv_bfloat16* d_slot_taps() const noexcept { return d_slot_taps_; }
    const float* d_draft_logits_local() const noexcept { return d_draft_logits_local_; }
    void set_op_profiler(RuntimeOpProfile* prof) noexcept { op_prof_ = prof; }
    // DS41_PREFIX_DIGEST=1: the largest spread of the block scales inside one index query, in powers of two.
    void record_index_query_spread() noexcept { query_spread_ = 0; }
    int  index_query_spread() const noexcept { return query_spread_; }
    const PrefillDiag& last_prefill_diag() const noexcept { return last_prefill_diag_; }
    bool swa_boundary_ag_enabled() const noexcept { return swa_boundary_ag_enabled_; }
    uint64_t prefill_w2_startup_digest(uint64_t h) const noexcept;
    bool lmhead_pdl_enabled() const noexcept { return lmhead_pdl_enabled_; }
    bool lmhead_g16_enabled() const noexcept { return lmhead_g16_enabled_; }
    int  lmhead_g16_max_rows() const noexcept { return lmhead_g16_max_rows_; }
    unsigned decode_m192_mask() const noexcept { return decode_m192_mask_; }
    bool dspark_head_g16_enabled() const noexcept { return dspark_head_g16_; }
    bool prefill_superbatch_enabled() const noexcept { return prefill_superbatch_enabled_; }
    uint64_t cublaslt_startup_tag() const noexcept { return cublaslt_startup_tag_; }
    uint64_t prefill_transport_hw_digest() const noexcept;

    // NVMe expert offload of W <= 2: public contract for src/engine/
    bool is_nvme_offload() const noexcept { return nvme_offload_active_; }
    uint64_t tp2_residency_digest_u64() const noexcept { return tp2_residency_digest_u64_; }
    uint64_t tp2_prefill_seed_startup_tag() const noexcept { return tp2_prefill_seed_tag_; }
    uint64_t cold_shield_startup_tag() const noexcept { return cold_shield_cfg_.startup_tag(); }
    bool nvme_offload_is_faulted() const noexcept {
        return tp2_stage_a::check_tp2_faulted(
            tp2_proxy_.is_faulted(),
            tp2_uring_.is_faulted(),
            tp2_prefill_uring_.is_faulted() || tp2_pf_stream_.failed(),
            tp2_doorbell_host_,
            tp2_gpu_fault_host_) || !draft_experts_ok(nullptr);
    }
    // One line for the log after a fault, "" without experts on the SSD. After a lost GPU fence it has the fault words only.
    void nvme_fault_report(char* out, size_t bytes) const noexcept {
        if (bytes != 0u) out[0] = '\0';
        if (!nvme_offload_active_) return;
        const uint32_t gpu_word = tp2_gpu_fault_host_ ? __atomic_load_n(tp2_gpu_fault_host_, __ATOMIC_ACQUIRE) : 0u;
        tp2_proxy_.fault_report(gpu_word, !teardown_quarantined(), out, bytes);
    }
    // False after a missing expert of the draft model could not be read. Drafts made since then are worthless.
    bool draft_experts_ok(std::string* err_out) const noexcept {
        if (!draft_expert_wait_.active()) return true;
        const uint32_t f = weights_->draft_expert_store()->fault();
        if (f != 0u && err_out) *err_out = "an expert of the draft model could not be read (fault " + std::to_string(f) + ")";
        return f == 0u;
    }
    bool  tp2_ewma_initialized() const noexcept { return tp2_ewma_.is_initialized(); }
    float tp2_ewma_cold_miss_rate() const noexcept { return tp2_ewma_.observed_rate_or_neg1(); }
    // Without the loan slots: they are empty when they open, so a batch cannot count on them.
    uint32_t tp2_min_layer_cap() const noexcept {
        return nvme_offload_active_ ? tp2_cache_dir_.min_layer_base_cap() : 0u;
    }
    // Rows up to which a decode batch runs on the split path (tp2_decode_split_eligible); 0 without offload.
    uint32_t tp2_split_decode_row_limit() const noexcept { return tp2_split_rows_with(tp2_cache_dir_.fewest_residents()); }
    uint32_t tp2_split_rows_with(uint32_t fewest_residents) const noexcept {
        if (!nvme_offload_active_) return 0u;
        return tp2_stage_a::split_decode_row_limit(
            tp2_min_layer_cap(), static_cast<uint32_t>(std::max(0, tp2_partials_max_m_)),
            tp2_pool_backing_.mode == ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma,
            tp2_staging_slots_ + tp2_overflow_staging_slots_, fewest_residents);
    }
    // Stops the NVMe proxy and drops the pointers into the cluster's ring memory. Every path that closes the cluster
    // calls it first. `preserve_gpu_bufs`: the GPU state is unknown, so wake all waiters and do not wait for streams.
    void release_tp2_ring_borrows(bool preserve_gpu_bufs) noexcept;
    // DS41_TP2_IDLE_LOAD: call it while no request runs. `idle_ns`: when the last work ended, on the clock of
    // tp2::steady_now_ns(), nothing if there was none. `next_ms`: when to call it again, 0 if it is off. False is fatal.
    bool tp2_idle_load(std::optional<uint64_t> idle_ns, uint32_t* next_ms, std::string* err_out);
    void set_link_guard(bool enabled) noexcept { link_guard_ = enabled; }
    uint32_t tp2_resolved_avg_cap() const noexcept {
        return nvme_offload_active_ ? tp2_cache_dir_.residency_agreement().avg_cap : 0u;
    }
    // Before the prefill of every engine step: whether a single request is left, and which (DS41_TP2_NEW_CHAT).
    void tp2_set_lone_request(bool alone, uint64_t id) noexcept {
        tp2_alone_   = alone;
        tp2_lone_id_ = id;
        if (!alone) tp2_new_chat_.end();
    }
    // After the step: passes outside of one, such as the replay of a cached prompt, start no new conversation.
    void tp2_clear_lone_request() noexcept { tp2_alone_ = false; }
    // Whether the other rank has to hear with a decode step that its request is the only one.
    bool tp2_lone_decode() const noexcept { return tp2_alone_ && tp2_engram_in_wait_ != 0 && tp_policy_.sharded_engram; }
    void tp2_end_new_chat() noexcept { tp2_new_chat_.end(); }
    // The other rank has to know that this prompt runs alone.
    bool tp2_tell_lone_request() const noexcept { return tp2_alone_ && (tp2_early_w13_rows_ > 0 || tp2_few_guesses_rows_ > 0 || tp2_seed_beside_rows_ > 0); }
    void tp2_set_decode_active(bool active) noexcept {
        if (!nvme_offload_active_ || active == tp2_decode_active_flag_) return;
        tp2_decode_active_flag_ = active;
        if (active) tp2_arbiter_.enter_active_decode();
        else        tp2_arbiter_.exit_active_decode();
    }
    ds41::tp2::Tp2NvmeProxyStats nvme_offload_stats() const noexcept {
        return nvme_offload_active_ ? tp2_proxy_.stats() : ds41::tp2::Tp2NvmeProxyStats{};
    }
    void nvme_offload_on_step_complete(uint64_t step_id) noexcept {
        if (!nvme_offload_active_) return;
        const auto st = tp2_proxy_.stats();
        tp2_ewma_.update(step_id, st.total_lookups, st.total_cold_misses, std::exchange(tp2_step_decoded_, false), st.history_named);
        if (step_id >= tp2_step_id_) tp2_step_id_ = step_id + 1ULL;
    }
    ds41::tp2::NvmeArbiter* tp2_nvme_arbiter() noexcept {
        return nvme_offload_active_ ? &tp2_arbiter_ : nullptr;
    }
#ifdef DS41_TEST_HOOKS
    void set_swa_boundary_ag_enabled(bool en) noexcept { swa_boundary_ag_enabled_ = en; }
    // Last 128 rows of the last prefill for the draft model: [128, taps, 5120].
    const __nv_bfloat16* dspark_seed_rows() const noexcept { return d_dspark_seed_taps_; }
    // Weights without a draft model have no buffer for these rows. With one the prefill writes them, and nothing reads them.
    bool keep_dspark_seed_rows() noexcept {
        if (d_dspark_seed_taps_ != nullptr) return true;
        const size_t bytes = static_cast<size_t>(kSwaWindow) * static_cast<size_t>(dspark_num_taps_) * kHiddenSize * sizeof(__nv_bfloat16);
        return cudaMalloc(reinterpret_cast<void**>(&d_dspark_seed_taps_), bytes) == cudaSuccess &&
               cudaMemset(d_dspark_seed_taps_, 0, bytes) == cudaSuccess;
    }
    const uint8_t* l20_ckpt_data() const noexcept { return d_l20_ckpt_; }
    ds41::l20_ckpt::Store& l20_ckpt_store() noexcept { return l20_store_; }
#endif
    const ds41::paired_32k::Paired32kDiag& paired_32k_diag() const noexcept { return paired_32k_diag_; }
    void reset_paired_32k_diag() noexcept { paired_32k_diag_.reset(); }
    bool has_any_spec_snapshot() const noexcept { return kv_pool_.has_any_spec_snapshot(); }
    // Launches of the split W2 kernel since init: [0] with two fences per ticket release, [1] with one.
    const std::array<uint64_t, 2>& w2_fence_launches() const noexcept { return w2_fence_launches_; }

    // v0.7 Native Vision: opt-in gate (default OFF -> zero prefill scan / descriptor work!)
    void set_vision_enabled(bool en) noexcept {
        vision_enabled_ = en;
        if (!en) {
            pending_vision_inject_ = ds41::vision::VisionInjectDesc{};
            pending_vision_class_ = false;
            vis_chunk_active_ = false;
        }
    }
    bool vision_enabled() const noexcept { return vision_enabled_; }
    bool has_pending_vision_inject() const noexcept { return pending_vision_inject_.num_embeds > 0u; }

    // DS41_PREFIX_XMODAL: run the next forward_tokens() as a vision chunk even if it has no image
    // row (all-zero row mask): a replay chunk whose cold chunk holds an image that lies in the
    // reused prefix. One-shot, set on every rank (kFwdFlagVisionClass).
    void set_next_vision_class(bool on) noexcept { pending_vision_class_ = on && vision_enabled_; }

    // DS41_PREFIX_MICRO_CONT: run the next forward_tokens() (one slot, <= 1024 contiguous prompt
    // rows) with the prefill kernels of a cold chunk of > 1024 rows on every layer. One-shot, set on
    // every rank (kFwdFlagForcePrefillClass). forward_tokens fails if the chunk does not qualify.
    // Under BINV=1 forward_tokens picks the same kernels for every text prefill chunk of <= 1024 rows by
    // itself; this flag asks for them explicitly and adds the check.
    void set_next_force_prefill_class(bool on) noexcept { pending_force_prefill_class_ = on; }
    // Can a forced small chunk repeat the kernels of a large one in this configuration?
    bool micro_cont_runtime_ready() const noexcept;

    // Does an image row change the dispatch of the OTHER rows of its prefill chunk? Yes where
    // ping-pong may run (a vision chunk never does). No if a GLP vector blocks ping-pong in a layer
    // every ping-pong span contains: forward_tokens then runs every chunk single-batch. With
    // DS41_PP_GLP=1 (default) a steered text chunk takes ping-pong, so the answer is yes as without GLP.
    // Conservative: true when unsure.
    bool vision_chunk_changes_dispatch_for_glp(bool step_glp) const noexcept {
        int span_end = std::min(cfg_.end_layer, 20); // shortest pp_end_layer in forward_tokens
        if (dspark_num_taps_ > 0 && dspark_tap_layers_[0] > cfg_.start_layer) {
            span_end = std::min(span_end, dspark_tap_layers_[0]);
        }
        return ds41::prefix_image::vision_changes_dispatch(
            cfg_.start_layer, span_end, [this, step_glp](int L) {
                return ds41::glp::glp_layer_blocks_pingpong(
                    glp_layer_active_for(L, step_glp), glp_hook_point_, ds41::glp::glp_pingpong_switch_snapshot());
            });
    }
    bool vision_chunk_changes_dispatch() const noexcept {
        return vision_chunk_changes_dispatch_for_glp(glp_step_active_);
    }

    // Verify all bound MoE layers carry exact [384] BF16 or F32 `layers.{L}.ffn.gate.bias_vl`.
    bool has_all_bias_vl() const noexcept {
        if (!weights_) return false;
        bool any = false;
        for (int L = cfg_.start_layer; L < cfg_.end_layer; ++L) {
            if (!weights_->has_layer(L)) continue;
            any = true;
            const auto& bv = weights_->layer(L).ffn_gate_bias_vl;
            if (!bv.valid()) return false;
            if (bv.ndim != 1u || bv.rows != kNumRoutedExperts || bv.cols != 1) return false;
            const uint64_t expected_bytes =
                (bv.dtype == ds41::pack::DTYPE_BF16)
                    ? (static_cast<uint64_t>(kNumRoutedExperts) * 2u)
                : (bv.dtype == ds41::pack::DTYPE_F32)
                    ? (static_cast<uint64_t>(kNumRoutedExperts) * 4u)
                : 0u;
            if (expected_bytes == 0u || bv.nbytes != expected_bytes) return false;
        }
        return any;
    }

    // v0.7 Native Vision: arm a one-shot embedding injection descriptor for the next
    // `forward_tokens()` call (immediately consumed and cleared at entry; text-only calls
    // never set this and execute the exact 0-ULP unchanged path).
    void set_next_vision_inject(const ds41::vision::VisionInjectDesc* desc) noexcept {
        if (vision_enabled_ && desc && desc->num_embeds > 0u) {
            pending_vision_inject_ = *desc;
        } else {
            pending_vision_inject_ = ds41::vision::VisionInjectDesc{};
        }
    }

    // Full 40-layer forward pass for both prefill (M = 1..4096) and decode (M = 1..64).
    //
    // Parameters:
    //   slot_ids     : [M] slot IDs in [0, max_slots)
    //   token_ids    : [M] input token IDs in [0, vocab_size) (ignored if `d_init_streams4` provided)
    //   positions    : [M] 0-based sequence positions for each token
    //   M            : number of tokens in batch (1..max_batch_tokens)
    //   sample_params: optional [M] sampling parameters (nullptr => greedy argmax)
    //   out          : outputs (sampled winners, optional logits / hidden states)
    //   d_init_streams4: optional [M, 4, 5120] BF16 override (for single-layer parity tests)
    //   d_init_pre_mix : optional [M, 4] FP32 override (for single-layer parity tests)
    bool forward_tokens(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M,
        const ds41::SampleParams* sample_params,
        ForwardOutput* out,
        const __nv_bfloat16* d_init_streams4 = nullptr,
        const float* d_init_pre_mix = nullptr,
        std::string* err_out = nullptr,
        uint32_t prompt_total_len = 0
    );

    bool forward_tokens(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M,
        const ds41::SampleParams* sample_params,
        ForwardOutput* out,
        const ForwardBatchMeta& batch_meta,
        const __nv_bfloat16* d_init_streams4 = nullptr,
        const float* d_init_pre_mix = nullptr,
        std::string* err_out = nullptr
    ) {
        return forward_tokens(
            slot_ids, token_ids, positions, M, sample_params, out,
            d_init_streams4, d_init_pre_mix, err_out, batch_meta.prompt_total_len);
    }

    // Opt-in TP4 Paired 32K W1/W3 (DS41_PREFILL_PAIRED_32K_W1W3=1):
    // Cluster-agreed CQSP-64 startup prewarm & paired-32K scratch allocation (fail-closed back to stock 16K).
    bool prewarm_prefill_cluster_agreed(std::string* err_out = nullptr);
    bool init_paired_32k_cluster_agreed(std::string* err_out = nullptr, bool* fatal_out = nullptr);
    // True once every rank agreed at startup that pairs of 16K chunks can run: with the paired scratch, or on two
    // offloading ranks with the layer-major encoder, which needs no extra memory.
    bool paired_32k_scratch_ready() const noexcept { return p32k_scratch_ready_ || tp2_lm_ready_; }
    // The layer-major encoder reads Engram rows itself, one chunk after the other, so a paired prefetch is wasted.
    bool tp2_layer_major_ready() const noexcept { return tp2_lm_ready_; }
    bool forward_tokens_paired_32k(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M1,
        int M2,
        const ds41::SampleParams* sample_params,
        ForwardOutput* out,
        std::string* err_out = nullptr,
        uint32_t prompt_total_len = 0
    );

    // Several prefill chunks of one prompt with one pass over the encoder experts, on one or two offloading ranks
    // (ds41_tp1_layer_major.hpp). The bits are those of forward_tokens() chunk by chunk, and that is also what runs if a
    // gate of any rank says no. All ranks call it with the same group.
    // How many chunks of `chunk_rows` rows fit now, 0 = none.
    int tp1_layer_major_subchunks(int chunk_rows) const;
    bool forward_tokens_tp1_layer_major(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        const ds41::tp1_lm::Group& group,
        const ds41::SampleParams* sample_params,
        ForwardOutput* out,
        std::string* err_out = nullptr,
        uint32_t prompt_total_len = 0
    );

    // The next chunks of one or several prompts with one pass over the experts, on one or two offloading ranks
    // (ds41_shared_prefill.hpp, DS41_PREFILL_SHARED). The bits are those of forward_tokens() for one prompt after the
    // other, and that is also what runs if a gate says no. All ranks call it with the same parts.
    struct SharedPrefillPart { // the arguments of forward_tokens()
        const int32_t*            slot_ids         = nullptr;
        const int32_t*            token_ids        = nullptr;
        const int32_t*            positions        = nullptr;
        int                       M                = 0;
        const ds41::SampleParams* sample_params    = nullptr;
        ForwardOutput*            out              = nullptr;
        uint32_t                  prompt_total_len = 0;
    };
    int shared_prefill_max_parts() const noexcept { return share_max_parts_; } // 0 = off
    bool tp1_layer_major_tail() const noexcept { return tp1_lm_tail_; } // may a short last chunk join a group?
    // How many of the first chunks have room for their buffers now.
    int shared_prefill_fit(const std::vector<int>& rows) const;
    bool forward_tokens_shared(const std::vector<SharedPrefillPart>& parts, std::string* err_out = nullptr);

    // Executes a single transformer layer `L` in-place on device 4-stream state
    // `d_h4 [M, 4, 5120]` BF16 and `d_pre_mix [M, 4]` FP32 (exposed for modular testing).
    bool forward_single_layer_device(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int M,
        __nv_bfloat16* d_h4,
        float* d_pre_mix,
        std::string* err_out = nullptr
    );

    // Commits the saved target hidden taps `[num_taps, 5120]` + collapsed last-layer hidden `[5120]`
    // from `batch_row` of the most recent `forward_tokens` call into persistent per-slot state.
    bool commit_slot_tap_from_batch(
        int slot_id,
        int batch_row,
        std::string* err_out = nullptr
    );

    // Official 128-token DSpark SWA KV cache update from speculative verify batch rows.
    // Gathers `d_batch_taps_[batch_rows[i]]`, runs `main_proj` + `main_norm` ONCE on `count` rows,
    // then for each MTP layer `m in 0..num_layers-1` computes `act_quant(RoPE(kv_norm(wkv_m(main_x)), pos))`
    // and scatters into `d_dspark_win_kv_[m][slot_ids[i], positions[i] % 128]`.
    bool can_defer_dspark_window_commit(int count) const noexcept;
    bool commit_dspark_window_from_batch(
        const int32_t* slot_ids,
        const int32_t* batch_rows,
        const int32_t* positions,
        int count,
        std::string* err_out = nullptr,
        bool defer_to_draft_prologue = false
    );

    // Defer batched-prefill DSpark SWA window commit off the TTFT critical path
    // into decode step 1 (`flush_pending_dspark_seed`) while `d_batch_taps_` remains untouched!
    bool defer_dspark_window_from_batch(
        const int32_t* slot_ids,
        const int32_t* batch_rows,
        const int32_t* positions,
        int count,
        std::string* err_out = nullptr
    );
    bool defer_dspark_seed_enabled() const noexcept;
    bool has_pending_dspark_prefill_seed() const noexcept {
        return pending_dspark_seed_ || !pending_batch_seed_slots_.empty();
    }
    bool has_pending_dspark_batch_win_commit() const noexcept {
        return pending_batch_win_commit_;
    }
    bool has_pending_dspark_seed() const noexcept {
        return has_pending_dspark_prefill_seed() || pending_batch_win_commit_;
    }
    unsigned early_work_effective_mask() const noexcept { return early_mask_; }
    // Ends what a decode step may leave running for the next one (L2 prefetch, staged draft seed) and waits for
    // the main stream. Rank-local: no command, no exchange, and the staged results stay valid.
    bool join_early_work(std::string* err_out = nullptr);
    uint64_t tp3_rank2_startup_tag() const noexcept {
        return ds41::tp3_rank2::startup_tag(tp3_l14_balance_, tp3_mhc_balance_);
    }
    uint64_t tp3_router_rank2_startup_tag() const noexcept {
        return ds41::tp3_rank2::router_startup_tag(tp3_router_rank2_rows_);
    }
    uint64_t tp3_moe_2wave_startup_tag() const noexcept { return ds41::tp3_moe_2wave::startup_tag(tp3_moe_2wave_); }
    uint64_t tp3_qtail_startup_tag() const noexcept { return ds41::tp3_rank2::qtail_startup_tag(tp3_qtail_); }
    bool dspark_dense_fp4_ready() const noexcept { return dspark_dense_fp4_ready_; }
    bool dspark_prologue_commit_fix_enabled() const noexcept { return a1_prologue_commit_fix_; }
    bool kv_batch_snapshot_enabled() const noexcept { return a3_kv_batch_snapshot_; }
    bool decode_blocking_sync_enabled() const noexcept { return decode_blocking_sync_; }
    bool sync_decode_output_stream(const char* tag, std::string* err_out) const;
    bool dspark_shard_main_proj_enabled() const noexcept { return dspark_shard_main_proj_; }
    bool dspark_mtp2_demand_prune_enabled() const noexcept { return dspark_mtp2_demand_prune_; }
    bool graph_ring_argmax_enabled() const noexcept { return graph_ring_argmax_; }
    bool dspark_mk_int8_ready() const noexcept { return dspark_mk_int8_ready_; }
    bool dspark_mk_shortlist_1ag_ready() const noexcept { return dspark_mk_shortlist_1ag_ready_; }
    bool effective_dspark_fast_p17f() const noexcept;
    bool effective_dspark_ring_graph() const noexcept;
    bool effective_dspark_graph() const noexcept;
    bool effective_tc_decode_gemv() const noexcept;
    bool effective_decode_fused() const noexcept;
    bool effective_dspark_body_opt() const noexcept;
    int  effective_batch_invariant_exact() const noexcept;
    bool freeze_tc_decode_gemv() const noexcept {
        return a1_prologue_commit_fix_ || (weights_ != nullptr && weights_->world_size() > 1);
    }
    bool effective_dspark_win_kv() const noexcept;
    bool effective_dspark_dense_fp4_want() const noexcept;
    bool effective_dspark_direct_mr() const noexcept;
    int  effective_dspark_mk_int8_tristate() const noexcept;
    int  effective_dspark_c16_blk() const noexcept;
    bool dspark_k7_protect_mask_enabled() const noexcept { return dspark_cfg_.k7_protect_mask; }
    bool has_inflight_dspark_win_slots() const noexcept;
    bool flush_and_sync_pending_dspark_window(
        std::string* err_out = nullptr,
        bool defer_fault_poison = false
    );
    ds41::multislot_sync::MultislotSyncStats multislot_sync_stats() const noexcept {
        ds41::multislot_sync::MultislotSyncStats s = multislot_sync_stats_;
        s.a3_batched_snapshot_calls = kv_pool_.batched_snapshot_calls();
        s.a3_batched_snapshot_slots = kv_pool_.batched_snapshot_slots();
        s.a3_legacy_snapshot_calls = kv_pool_.legacy_snapshot_calls();
        return s;
    }

    void reset_dspark_window_slot(int slot_id) noexcept;
    void truncate_dspark_window_slot(int slot_id, int new_len) noexcept;

    c1_pipe::State* c1_pipeline() noexcept { return h_c1_; }

    // Rank zero only. A miss leaves the draft untouched for CMD_DRAFT_DSPARK.
    bool try_reuse_c1_draft(int slot, int token, int anchor, int k, const SampleParams& sp,
                            double coupling, int32_t* tokens, float* conf, bool& reused,
                            std::string* err_out);

    // Target 1: Incremental draft-depth Engram L1 GPU->CPU mailbox
    const ds41::engram_dpf::DsparkStreamMailbox* dspark_stream_mailbox() const noexcept {
        return h_dspark_stream_mb_;
    }
    // The mailbox for a draft of B streams, or null if this draft publishes nothing in it: one that runs in several chunks
    // (dspark_draft_chunk) has the tokens of a depth only at the end.
    const ds41::engram_dpf::DsparkStreamMailbox* prepare_dspark_stream_mailbox(int B, int K) noexcept {
        dspark_stream_mb_armed_ = h_dspark_stream_mb_ && B > 0 && B <= ds41::engram_dpf::kMaxDraftBatch &&
                                  K > 0 && K <= ds41::engram_dpf::kMaxDraftDepth &&
                                  B <= dspark_draft_chunk(has_causal_refiner() ? kDsparkBlockSize : K);
        if (!dspark_stream_mb_armed_) return nullptr;
        h_dspark_stream_mb_->arm_host(++dspark_stream_gen_, B, K);
        return h_dspark_stream_mb_;
    }
    // Streams that one pass of the draft head takes, with `rows` head rows each.
    int dspark_draft_chunk(int rows) const noexcept;
    // Two ranks with another chunk size run another number of exchanges per draft. 0 without DS41_DSPARK_HEAD_BF16_REFINE.
    uint64_t dspark_draft_chunk_startup_tag() const noexcept { return dspark_head_bf16_refine_ ? 0x4452414654433536ULL : 0ULL; }

    // Pass 16J/17H.5: Flush any deferred post-prefill DSpark SWA window seed (single or batched)
    // before draft_dspark_block, next forward_tokens, or checkpoint_slot_state (0-ULP bit-exact!).
    bool flush_pending_dspark_seed(std::string* err_out = nullptr);

    // Inspection & unit-test helpers for DSpark 128-token SWA KV cache
    const __nv_bfloat16* d_dspark_win_kv(int mtp_idx) const noexcept {
        return (mtp_idx >= 0 && mtp_idx < kDsparkLayers) ? d_dspark_win_kv_[static_cast<size_t>(mtp_idx)] : nullptr;
    }
    int32_t dspark_win_last_pos(int slot_id) const noexcept {
        int32_t cur_last = (slot_id >= 0 && static_cast<size_t>(slot_id) < dspark_win_last_pos_.size())
                               ? dspark_win_last_pos_[static_cast<size_t>(slot_id)]
                               : -1;
        if (pending_dspark_seed_ && pending_dspark_seed_count_ > 0) {
            for (int i = 0; i < pending_dspark_seed_count_; ++i) {
                if (pending_dspark_seed_slots_[static_cast<size_t>(i)] == slot_id) {
                    cur_last = pending_dspark_seed_pos_[static_cast<size_t>(i)];
                }
            }
        }
        for (size_t i = 0; i < pending_batch_seed_slots_.size(); ++i) {
            if (pending_batch_seed_slots_[i] == slot_id) {
                cur_last = pending_batch_seed_pos_[i];
            }
        }
        return cur_last;
    }
    int32_t dspark_win_valid_count(int slot_id) const noexcept {
        int32_t cur_last = (slot_id >= 0 && static_cast<size_t>(slot_id) < dspark_win_last_pos_.size())
                               ? dspark_win_last_pos_[static_cast<size_t>(slot_id)]
                               : -1;
        int32_t cur_cnt = (slot_id >= 0 && static_cast<size_t>(slot_id) < dspark_win_valid_count_.size())
                              ? dspark_win_valid_count_[static_cast<size_t>(slot_id)]
                              : 0;
        auto advance_pos = [&](int32_t p) noexcept {
            if (cur_last < 0) { cur_last = p; cur_cnt = 1; }
            else if (p == cur_last + 1) { cur_last = p; cur_cnt = (cur_cnt < kSwaWindow) ? (cur_cnt + 1) : kSwaWindow; }
            else if (p < cur_last - cur_cnt + 1 || p > cur_last) { cur_last = p; cur_cnt = 1; }
        };
        if (pending_dspark_seed_ && pending_dspark_seed_count_ > 0) {
            for (int i = 0; i < pending_dspark_seed_count_; ++i) {
                if (pending_dspark_seed_slots_[static_cast<size_t>(i)] == slot_id) {
                    advance_pos(pending_dspark_seed_pos_[static_cast<size_t>(i)]);
                }
            }
        }
        for (size_t i = 0; i < pending_batch_seed_slots_.size(); ++i) {
            if (pending_batch_seed_slots_[i] == slot_id) {
                advance_pos(pending_batch_seed_pos_[i]);
            }
        }
        return cur_cnt;
    }
    bool debug_run_dspark_bidir_attn(
        const __nv_bfloat16* d_q_local,
        const __nv_bfloat16* d_win_kv_pool,
        const int32_t* h_slot_ids,
        const int32_t* h_win_start,
        const int32_t* h_win_count,
        const __nv_bfloat16* d_draft_kv,
        const void* d_attn_sink,
        uint32_t sink_dtype,
        __nv_bfloat16* d_o_local,
        float softmax_scale,
        int B, int blk, int H_local, int head_base_global,
        std::string* err_out = nullptr
    );

    // Stock 3-Layer `DSpark` (`mtp.0/1/2`) Parallel-Block Drafter.
    // Runs ONE parallel forward pass of `B * blk` tokens (`blk = max(K, kDsparkBlockSize)`)
    // across all `mtp.0..2` layers (4-stream mHC, bidirectional DSparkAttention over
    // `[main_kv, draft_kv]`, 128-expert MXFP4 top-3 MoE + shared FP8, TP4 AllReduce),
    // then projects through row-sharded `head.weight` and runs `K` sequential Markov-head
    // + distributed Philox4x32 Gumbel-Max steps to emit `out_draft_tokens[B * K]`.
    bool draft_dspark_block(
        const int32_t* slot_ids,
        const int32_t* input_tokens,
        const int32_t* anchor_positions,
        int B,
        int K,
        const ds41::SampleParams* sample_params,
        double gcouple,
        int32_t* out_draft_tokens,
        std::string* err_out = nullptr,
        float* out_conf = nullptr,
        bool save_draft_logits = false,
        bool capture_trace_draft_logits = false,
        const int32_t* exact_slot_k = nullptr,
        bool wide_step = false // DS41_DSPARK_BLK_BY_CHATS: 8 chats or more in the step, B of them draft
    );

    // Tests only: run with a subset of the DS41_EARLY_WORK bits this runtime was initialised with.
    void debug_set_early_work(unsigned m) noexcept { early_mask_ = m & early_init_mask_; staged_seed_.clear(); }
    void debug_invalidate_dspark_graphs() noexcept { invalidate_dspark_full_graphs(); }
    const ds41::early_work::Stats& early_work_stats() const noexcept { return early_stats_; }

    // Zero-extra-layer Multi-Token Y-Tree Fork Continuation (`L_cont in 1..2`, `B == 1`).
    // Reuses the ALREADY-COMPUTED `d_logits_local_` (`base_logits[fork_depth + 1 .. fork_depth + num_cont]`)
    // from the immediately preceding `draft_dspark_block` call (ZERO extra `mtp.0..2` layers, ZERO extra
    // LM-head GEMM, ZERO extra CUDA graph variants!). Must be called in lockstep across all TP4 ranks!
    bool can_draft_dspark_fork_continuation() const noexcept {
        return last_dspark_cont_ctx_.valid;
    }
    int ingraph_ycount(int alt) const noexcept {
        const auto& ctx = last_dspark_cont_ctx_;
        return ctx.valid && alt >= 0 && alt == ctx.graph_y.root ? ctx.graph_y.count : 0;
    }
    bool get_ingraph_ycont(int depth, int alt, int n, int32_t* tokens, double* probs) const noexcept {
        return last_dspark_cont_ctx_.valid &&
               last_dspark_cont_ctx_.graph_y.get(depth, alt, n, tokens, probs);
    }
    bool draft_dspark_fork_continuation(
        int32_t fork_depth,
        int32_t alt_tok,
        int32_t num_cont,
        int32_t base_pos,
        const ds41::SampleParams& sample_params,
        double gcouple,
        int32_t* out_cont_toks,
        double* out_cont_probs,
        std::string* err_out = nullptr
    );

    // (audit P1-4): Stage calibrated `(base_scale, mk_scale)` into the 8-byte device POD
    // (`d_proposal_scales_`), skipping H2D when unchanged and using 0 extra CUDA graph variants!
    bool set_proposal_scales(
        float base_scale,
        float mk_scale,
        bool dynamic_device,
        std::string* err_out = nullptr
    );

    // Stage per-slot 5x4 natural `(c_B, c_M)[j][H]` tables + optional
    // request-local GPU suffix tables for causal multi-depth `q_mix` (`j = 0..K-1`).
    // Uses 0 extra CUDA graph variants as table entries adapt online!
    bool set_p19c_draft_state(
        const ds41::propcal_p19c::DevicePropCalTable5x4* tables,
        const ds41::propcal_p19c::DeviceSlotSuffixTable* suffix_tables,
        int B,
        bool enable_5x4,
        bool enable_online_moments,
        bool enable_qmix_all_depths,
        std::string* err_out = nullptr
    );

    // Retrieve per-depth `(d_j, sam_kind, sam_tok, sam_alpha, r_sam, h_bucket)`
    // from the most recent `draft_dspark_block` call (slot-major `[B * K]`).
    bool get_last_p19c_step_out(
        int B,
        int K,
        ds41::propcal_p19c::DsparkP19cStepOut* out_steps
    ) const noexcept;

    // Stage strictly per-request (`BINV=1`) OCO logit inverse temperatures,
    // continuous `SAM/TAGE` soft-prior tables, and per-slot `HfdThinkGuard` masks
    // for the upcoming `draft_dspark_block` call (0 extra RoCE hops, 0 extra graph variants!).
    bool set_p25b_draft_state(
        const float* oco_inv_tau,                                // optional [B], nullptr => unit 1.0f
        const ds41::p25b::DeviceSamSoftPriorTable* sp_tables,    // optional [B], nullptr => off
        const int32_t* hfd_masked_slot_ids,                      // optional [B] (-1 => bypassed), nullptr => unmasked
        int B,
        bool enable_oco_scales,
        bool enable_sam_soft_prior,
        bool enable_hfd_gate,
        bool hfd_any_allowed,
        bool hfd_all_allowed,
        std::string* err_out = nullptr
    );

    // Configure Exact Shared-Gumbel Top-8 Draft Switcher (`DS41_GSAMPLE_TOP8`).
    // Hard-guarded: `gumbel_top8_active()` is strictly false unless `verify_mode == SpecVerifyMode::Gumbel`.
    void set_gumbel_top8_config(
        const ds41::gumbel_top8::Top8SwitchConfig& cfg,
        ds41::bverify::SpecVerifyMode verify_mode
    ) noexcept {
        gumbel_top8_cfg_  = cfg;
        spec_verify_mode_ = verify_mode;
    }
    const ds41::gumbel_top8::Top8SwitchConfig& gumbel_top8_config() const noexcept {
        return gumbel_top8_cfg_;
    }
    ds41::bverify::SpecVerifyMode spec_verify_mode() const noexcept {
        return spec_verify_mode_;
    }
    bool gumbel_1ag_ready() const noexcept { return gumbel_1ag_ready_; }
    bool gumbel_top8_active() const noexcept {
        return (spec_verify_mode_ == ds41::bverify::SpecVerifyMode::Gumbel) && gumbel_top8_cfg_.enabled;
    }

    // Zero-extra-hop Fork metadata (up to #2 & #3 candidates) from the most recent
    // `draft_dspark_block` call when `gumbel_top8_active()` was used (slot 0, bit-identical across all 4 TP ranks).
    // Wave 1 / 16G / 16N: Under T > 0, `out_p1`/`out_p2`/`out_p3` carry calibrated posteriors
    // `(pi_primary, pi_alt, pi_alt2)` and `*out_is_gumbel_posterior` is set to true; under T <= 0, exact full-129K probs.
    bool get_last_draft_top8_fork(
        int K,
        int32_t* out_primary_tok,
        int32_t* out_sibling_tok,
        double* out_p1,
        double* out_p2,
        bool* out_is_gumbel_posterior = nullptr,
        int32_t* out_sibling2_tok = nullptr,
        double* out_p3 = nullptr
    ) const noexcept;

    // Wave 1: Per-slot Gumbel-realized `pi_primary(b, 0..K-1)` for Clairvoyant C2..C16 PB-B18!
    bool get_last_draft_top16_pi1(
        int b,
        int K,
        float* out_pi1,
        bool* out_is_gumbel_pi = nullptr
    ) const noexcept;

    // Zero-extra-sync Top-16/32 sparse support per depth from the most recent
    // `draft_dspark_block` call (`B == 1`, `save_draft_logits == true`, BlockVerify mode).
    // Replaces slow `extract_dspark_top2_for_fork` host syncs completely!
    struct DraftSparseSupportRow {
        int32_t num_cands = 0;
        int32_t tok_id[ds41::ot_fork::kSparseMaxL]{};
        float   logit[ds41::ot_fork::kSparseMaxL]{};
        double  p_top1    = 0.0;
        double  p_top2    = 0.0;
        double  p_top3    = 0.0;
        double  entropy_q = 0.0; // clean draft entropy H(q) in nats
    };
    bool get_last_draft_sparse_support(
        int K,
        DraftSparseSupportRow* out_rows
    ) const noexcept;

    // Exact distributed FP64 DSpark probability query r_j(tok) from saved `d_draft_logits_local_`
    // (0-ULP batch-invariant across W=1..4; fixes hardcoded q_dspark_s=0.0 in optimal_alpha!).
    bool eval_dspark_token_probs_distributed(
        const int32_t* draft_rows,
        const int32_t* tok_ids,
        const double* draft_temps,
        int N,
        double* out_probs,
        std::string* err_out = nullptr
    );

    // True iff all 40 layers, Engram L1/L14 weights + provider, full embedding, final norm,
    // and complete disjoint vocab shards with valid BF16/F32 storage and exact dimensions are bound.
    bool has_full_model_for_exact_logprobs() const noexcept {
        if (!initialized_ || !weights_) return false;
        if (cfg_.start_layer != 0 || cfg_.end_layer != kNumLayers) return false;
        if (weights_->num_bound_layers() != kNumLayers) return false;
        if (!static_cast<bool>(engram_.fetch_rows)) return false;
        auto dense_ok = [](const DenseTensorView& t, int exp_rows, int exp_cols) noexcept -> bool {
            if (!t.valid() || t.rows != exp_rows || t.cols != exp_cols) return false;
            uint64_t elem_bytes = 0u;
            if (t.dtype == ds41::pack::DTYPE_BF16) {
                elem_bytes = 2u;
            } else if (t.dtype == ds41::pack::DTYPE_F32) {
                elem_bytes = 4u;
            } else {
                return false;
            }
            const uint64_t need =
                static_cast<uint64_t>(exp_rows) * static_cast<uint64_t>(exp_cols) * elem_bytes;
            return t.nbytes >= need;
        };
        auto engram_qk_ok = [&](const DenseTensorView& t) noexcept -> bool {
            return dense_ok(t, kHcMult, kHiddenSize) ||
                   dense_ok(t, kHcMult * kHiddenSize, 1) ||
                   dense_ok(t, kHiddenSize, 1);
        };
        auto fp8_ok = [](const Fp8WeightView& f, int exp_rows, int exp_cols) noexcept -> bool {
            if (!f.valid() || f.rows != exp_rows || f.cols != exp_cols) return false;
            if (f.weight_dtype != ds41::pack::DTYPE_F8_E4M3) return false;
            const uint64_t need_w =
                static_cast<uint64_t>(exp_rows) * static_cast<uint64_t>(exp_cols);
            if (f.weight_nbytes < need_w) return false;
            const int exp_sr = (exp_rows + 31) / 32;
            const int exp_sc = (exp_cols + 31) / 32;
            if (f.scale_rows != exp_sr || f.scale_cols != exp_sc) return false;
            const uint64_t need_s =
                static_cast<uint64_t>(exp_sr) * static_cast<uint64_t>(exp_sc);
            return f.scale_nbytes >= need_s;
        };
        const int W = weights_->world_size();
        const auto& ew = weights_->embed_weight();
        const auto& fnw = weights_->final_norm();
        const auto& hw = weights_->head_weight();
        if (W <= 0 ||
            !(weights_->embed_cache() || dense_ok(ew, kVocabSize, kHiddenSize)) ||
            !dense_ok(fnw, kHiddenSize, 1) ||
            !ds41::tp::head_shard_is_complete(hw.rows, weights_->head_vocab_offset(), weights_->rank(), W) ||
            !dense_ok(hw, hw.rows, kHiddenSize)) {
            return false;
        }
        for (int L = 0; L < kNumLayers; ++L) {
            if (!weights_->has_layer(L)) return false;
            const auto& lw = weights_->layer(L);
            if (!dense_ok(lw.attn_norm, kHiddenSize, 1) ||
                !dense_ok(lw.ffn_norm, kHiddenSize, 1) ||
                !dense_ok(lw.hc_attn_fn, 24, kHcMult * kHiddenSize) ||
                !dense_ok(lw.hc_attn_scale, 3, 1) ||
                !dense_ok(lw.hc_attn_base, 24, 1) ||
                !dense_ok(lw.hc_ffn_fn, 24, kHcMult * kHiddenSize) ||
                !dense_ok(lw.hc_ffn_scale, 3, 1) ||
                !dense_ok(lw.hc_ffn_base, 24, 1)) {
                return false;
            }
        }
        for (int lid : kEngramLayers) {
            const auto& eg = weights_->layer(lid).engram;
            if (!eg.valid() ||
                !engram_qk_ok(eg.q_weight) ||
                !engram_qk_ok(eg.k_weight) ||
                !fp8_ok(eg.wkv, kEngramKvOutDim, kEngramFlatDim)) {
                return false;
            }
        }
        return true;
    }

    // Exact distributed FP64 prompt log-probabilities over rows [0..M) of the most recent
    // non-CED forward_tokens(..., skip_lm_head=true, prompt_total_len=0) call.
    // For each row m in [0..M), computes log P(target_ids[m] | h_m) using chunked exact BF16 LM head
    // and FP64 distributed log-softmax across all TP ranks (no decode hot-path overhead).
    // Performs rank-wide readiness and numerical-fault voting across all TP ranks; when any rank
    // detects a non-finite hidden state, non-finite logit, non-finite float logprob on any scored
    // row (m < M - 1, or m == M - 1 when `score_last_row || sample_last`), or faulted slot state,
    // sets `*out_numerical_fault = true` while preserving collective lockstep.
    // When `sample_last` is true, computes greedy argmax on row M-1 into `*out_last_token_id` and
    // sets `out_logprobs[M-1]` (and `*out_last_logprob`) to log P(last_token | h_{M-1}).
    bool compute_chunk_prompt_logprobs(
        int32_t slot_id,
        const int32_t* target_ids,
        int M,
        float* out_logprobs,
        bool sample_last,
        bool score_last_row,
        int32_t* out_last_token_id = nullptr,
        float* out_last_logprob = nullptr,
        bool* out_numerical_fault = nullptr,
        std::string* err_out = nullptr
    );

    // Zero-sync pinned host readout of representative MoE layer router top-6 expert IDs
    // from the most recent decode `forward_tokens` call on Rank 0 (`M <= kMaxTetrisM`, 3 KiB piggyback D2H).
    bool get_last_tetris_row_eids(
        int row_idx,
        uint16_t out_eids[ds41::moe_tetris::kNumTapLayers][ds41::moe_tetris::kTopK],
        uint8_t* out_tap_mask = nullptr
    ) const noexcept {
        if (out_tap_mask) *out_tap_mask = 0u;
        if (!moe_tetris_capture_enabled_ || !h_tetris_eids_ || tetris_last_tap_mask_ == 0u ||
            row_idx < 0 || row_idx >= tetris_last_m_ || row_idx >= ds41::moe_tetris::kMaxTetrisM) {
            return false;
        }
        for (int t = 0; t < ds41::moe_tetris::kNumTapLayers; ++t) {
            if ((tetris_last_tap_mask_ & static_cast<uint8_t>(1u << t)) != 0u) {
                const uint16_t* src = h_tetris_eids_ +
                    static_cast<size_t>(t) * ds41::moe_tetris::kTetrisTapStrideElems +
                    static_cast<size_t>(row_idx) * ds41::moe_tetris::kTopK;
                for (int k = 0; k < ds41::moe_tetris::kTopK; ++k) {
                    out_eids[t][k] = src[k];
                }
            } else {
                for (int k = 0; k < ds41::moe_tetris::kTopK; ++k) {
                    out_eids[t][k] = ds41::moe_tetris::kInvalidEid;
                }
            }
        }
        if (out_tap_mask) *out_tap_mask = tetris_last_tap_mask_;
        return true;
    }

    // Zero-overhead PB-Cert-BV per-step telemetry (sampled by engine when DS41_PROFILE_STEP=1)
    struct PbCertStepTelemetry {
        uint64_t pb_cert_rows     = 0u;
        uint64_t pb_fallback_rows = 0u;
        uint32_t pb_skip_reason   = 0u; // ds41::pb_cert::PbCertSkipReason
    };
    const PbCertStepTelemetry& last_pb_cert_telemetry() const noexcept { return last_pb_cert_tel_; }
    void clear_last_pb_cert_telemetry() noexcept { last_pb_cert_tel_ = PbCertStepTelemetry{}; }

    // Extract exact distributed global Top-2 (primary + without-replacement Plackett-Luce
    // sibling + strictly causal p_top1/p_top2) from saved `d_draft_logits_local_[0..K-1]` for B == 1!
    bool extract_dspark_top2_for_fork(
        int K,
        uint64_t base_pos,
        const ds41::SampleParams& sp,
        double gcouple,
        int32_t* out_primary_tok,
        int32_t* out_sibling_tok,
        double* out_p1,
        double* out_p2,
        std::string* err_out = nullptr
    );

    // Copy target `[0..K+1, V]` and draft `[0..K-1, V]` logits to host for exact FP64
    // `verify_selective_fork_exact_fp64` (used on W == 1 stochastic T > 0 fork verification).
    bool copy_fork_logits_to_host_w1(
        int K,
        int extra_rows,
        std::vector<float>& out_target_logits,
        std::vector<float>& out_draft_logits,
        int32_t& out_vocab_size,
        std::string* err_out = nullptr
    );

    // Distributed Exact Token/Block Verification (Sun et al. 2024 / Leviathan et al. 2023)
    // Uses saved sharded `d_draft_logits_local_` + target `d_logits_local_` with ZERO full-vocab AllGather!
    struct BlockVerifySlotReq {
        int32_t  slot_id           = -1;   // slot ID for zero-sync HFD-1214 online KD update (-1 when HFD bypassed)
        int32_t  kv_slot_id        = -1;   // Physical slot ID for KV fault attribution (preserved even when HFD bypassed)
        int32_t  draft_row_offset  = 0;    // base row in `d_draft_logits_local_`
        int32_t  verify_row_offset = 0;    // base row in `d_logits_local_`
        int32_t  k_slot            = 0;    // drafted tokens in [1..kMaxSpecK]
        int32_t  fork_sib_row      = -1;   // optional sibling 0 target row in `d_logits_local_` (<0 => none)
        int32_t  fork_sib_row2     = -1;   // optional sibling 1 target row for conditional F=2 (<0 => none)
        int32_t  fork_sib_slot     = -1;   // Physical fork slot ID for sibling 0 KV fault attribution (<0 => none)
        int32_t  fork_sib_slot2    = -1;   // Physical fork slot ID for sibling 1 KV fault attribution (<0 => none)
        int32_t  fork_depth        = -1;   // optional fork depth j* in [0..k_slot-1] (<0 => none)
        int32_t  fork_alt_tok      = -1;   // optional sibling 0 token ID at j* (<0 => none)
        uint64_t seed              = 0;    // per-step independent Philox seed
        uint64_t base_pos          = 0;    // sequence position of first drafted token X_0
        float    target_temp       = 1.0f; // target temperature T > 0
        double   draft_temp        = 1.0;  // effective draft temperature T * gcouple > 0 (audit P0-5 FP64 exact)
        int32_t  draft_tokens[kMaxSpecK]{};
        // Per-depth Stochastic SAM proposal spec (100% lossless TVD = 0):
        //   sam_kind[j]: 0 = PureNeural, 1 = Mixture ((1-alpha)*q_DSpark + alpha*1[v==sam_tok]), 2 = PointMass (1[v==sam_tok])
        uint8_t  sam_kind[kMaxSpecK]{};
        int32_t  sam_tok[kMaxSpecK]{};
        double   sam_alpha[kMaxSpecK]{};
        uint8_t  ignore_eos        = 0u;   // 1 => EOS token is not terminal for consumed-row / sibling fault attribution
    };
    struct BlockVerifySlotOut {
        int32_t accepted_drafts     = 0;  // a in [0..k_slot]
        int32_t final_token         = -1; // exact Y_a (residual if a < k_slot, bonus if a == k_slot, or sparse-OT emitted token)
        int32_t fork_sib_bonus_tok  = -1; // exact target bonus token for Row `fork_sib_row` (<0 if unused)
        int32_t fork_sib_bonus_tok2 = -1; // exact target bonus token for Row `fork_sib_row2` (<0 if unused)
        int32_t fork_took_sib_idx   = -1; // Pass 19D: -1 none, 0 sib1 accepted, 1 sib2 accepted (ZERO Round-3!)
        double  w[kMaxSpecK + 1]{};       // exact Sun et al. w[0..k_slot] (Block mode)
        double  residual_mass[kMaxSpecK]{}; // exact S[0..k_slot-1] (Block mode)
        // Exact 10-scalar analytical moments piggybacked on Round-2 (0 extra RoCE hops!)
        ds41::propcal_p19c::PropCalMomentsShard propcal_moments[kMaxSpecK]{};
        double  sam_target_prob[kMaxSpecK]{};
        uint8_t has_propcal_moments[kMaxSpecK]{};
        // Any value but kNone: the tokens above must not be published.
        numeric_guard::Fault fault = numeric_guard::Fault::kNone;
    };
    bool verify_dspark_block_distributed(
        ds41::bverify::SpecVerifyMode mode,
        const BlockVerifySlotReq* slots,
        int num_slots,
        BlockVerifySlotOut* out_slots,
        std::string* err_out = nullptr,
        const ds41::ot_fork::SparseForkSupport* sparse_fork = nullptr
    );

    // Ensure per-row symmetric INT8 LM head is ready for DSpark proposal drafting.
    // Reuses `weights_->cert_int8_head()` with ZERO extra VRAM when already attached;
    // otherwise builds an owned compact INT8 copy from BF16 `head.weight` once on GPU. If the drafter has dropped the
    // raw table since, this brings back the same bytes, from Packed7 or from `head.weight`.
    bool ensure_cert_int8_head(std::string* err_out = nullptr);
    // Target LM head. All of it only depends on settings that the startup agreement covers and on the
    // row count, except whether the INT8 table is resident, which no other rank needs to know.
    const CertInt8HeadView* target_int8_head() const noexcept;
    ds41::lmhead_g16::HeadCaps lm_head_caps() const noexcept;
    ds41::lmhead_g16::HeadPath lm_head_path(int rows, bool needs_all_logits) const noexcept;
    // DS41_LMHEAD_G16=1 and more rows than it takes: brings the INT8 table back. Call before a capture.
    void prepare_lm_head(int rows, bool needs_all_logits);
    // d_x_norm_[0..M) -> d_arg_scores_ / d_arg_ids_, in parts above DS41_LMHEAD_G16_MAX_M rows. exchange:
    // thresholds of all four ranks, once per part, only where the ranks run the ring argmax for the same rows.
    bool run_lmhead_g16(int M, bool exchange, std::string* err_out);
    template <class Pass> void bind_lmhead_g16(Pass& p, int m0, int rows) const;
    bool queue_token_lists(const ds41::SampleParams* sample_params, int M, std::string* err_out);
    const CertInt8HeadView* active_dspark_int8_head() const noexcept;
    // Build per-group-32 symmetric INT4 DSpark proposal head (~88 MB) from INT8 head (all M >= 1!).
    bool ensure_dspark_int4_head(std::string* err_out = nullptr);
    // Ensure tiny scratch buffers for L2-resident Rank-256 INT8 SVD drafter head.
    bool ensure_dspark_svd_scratch(int min_rows, int rank_svd, int rescore_k, std::string* err_out = nullptr);
    // DSpark Diet — L2-resident INT8 Markov-256 head, 1-AllGather shortlist scratch,
    // and on-load Blackwell MXFP4 quantization of DSpark's own 3-layer body dense weights + main_proj.
    bool ensure_dspark_mk_int8_head(const DenseTensorView& eff_mk_head, int V_local, int vocab_off,
                                    std::string* err_out = nullptr);
    bool ensure_dspark_shortlist_scratch(int min_k, std::string* err_out = nullptr);
    bool ensure_dspark_dense_fp4(std::string* err_out = nullptr);
    void release_dspark_dense_fp4() noexcept;

    // L2-Resident EAGLE-3 Drafter (`.ds41_eagle3`, 19.43-19.61 MB < 24 MB GB10 L2!).
    // Runs 100% locally with ZERO RoCE AllReduces (`0.00 ms` comm!) and ZERO host syncs
    // across all `K` draft steps!
    bool load_eagle3(const std::string& path, std::string* err_out = nullptr);
    void unload_eagle3();
    bool has_eagle3() const noexcept { return eagle3_.loaded; }
    const Eagle3ModelWeights& eagle3_weights() const noexcept { return eagle3_; }

    bool draft_eagle3_block(
        const int32_t* slot_ids,
        const int32_t* input_tokens,
        const int32_t* anchor_positions,
        int B,
        int K,
        const ds41::SampleParams* sample_params,
        double gcouple,
        int32_t* out_draft_tokens,
        std::string* err_out = nullptr,
        float* out_conf = nullptr
    );

    // Mutable accessor for persistent slot taps (useful for standalone EAGLE-3 tests)
    __nv_bfloat16* d_slot_taps_mut() noexcept { return d_slot_taps_; }

    // Task D / Exact 0-ULP Parked-Slot Prefix Reuse helpers
    // When `resident_in_place == true`, records `(slot_id, reset_epoch, seq_len, comp_len)`
    // metadata ONLY (0 bytes D2H, 0 cudaStreamSynchronize!) after flushing pending seeds.
    bool checkpoint_slot_state(
        int slot_id,
        SlotStateCheckpoint& out_snap,
        std::string* err_out = nullptr,
        bool resident_in_place = false,
        bool defer_fault_poison = false
    );
    bool begin_async_checkpoint_slot_state(
        int slot_id,
        SlotStateCheckpoint& out_snap,
        std::function<void()> on_complete = nullptr,
        std::string* err_out = nullptr
    );
    bool ensure_ckpt_host_stage(size_t total_bytes) noexcept;
    bool ensure_async_ckpt_stage(const ds41::sync_opt::AsyncCkptLayout& lay, std::string* err_out = nullptr);
    bool finish_pending_async_checkpoint(std::string* err_out = nullptr);
    bool cancel_pending_async_checkpoint(int slot_id) noexcept;
    bool has_pending_async_checkpoint() const noexcept { return async_ckpt_fsm_.active; }
    bool a7_async_ckpt_enabled() const noexcept { return a7_async_ckpt_enabled_; }
    bool a6_overlap_autoseed_enabled() const noexcept { return a6_overlap_autoseed_enabled_; }
    bool async_ckpt_faulted() const noexcept { return async_ckpt_faulted_; }
    bool restore_slot_state(
        int slot_id,
        const SlotStateCheckpoint& snap,
        std::string* err_out = nullptr,
        int32_t pre_think_seq_len = 0
    );
    bool pre_think_ckpt_enabled() const noexcept { return pre_think_ckpt_enabled_; }
    void set_pre_think_ckpt_enabled(bool enabled) noexcept { pre_think_ckpt_enabled_ = enabled; }
    // DS41_FOLLOWUP_SHARED: in a pass split over the ranks, each chat runs the search over its cached keys that it runs alone.
    void set_followup_shared(bool on) noexcept { followup_shared_ = on; }
    uint64_t pre_think_ckpt_startup_tag() const noexcept {
        return ds41::pre_think_ckpt::startup_tag(pre_think_ckpt_enabled_);
    }
    // DS41_PREFIX_RESUME: keep compressed KV [0, keep_len), zero the SWA rings and
    // 2:1 carries, set seq_len = replay_start and arm the [replay_start, keep_len)
    // write redirect for the first replay chunk (see include/ds41_prefix_resume.hpp).
    bool arm_prefix_resume(
        int slot_id,
        int replay_start,
        int keep_len,
        std::string* err_out = nullptr
    );
    // DS41_L20_CKPT (include/ds41_l20_ckpt.hpp). The slot holds [0, boundary) of the donor's pages
    // (share_prefix_pages). prepare_l20_resume() is rank-local and may fail on one rank: vote, then either
    // call rollback_l20_resume() and reset the slot everywhere, or call run_l20_resume() everywhere. That one
    // uses the ring; like a forward, its failure is fatal. Afterwards prefill [boundary, prompt_len) as from a
    // checkpoint.
    bool prepare_l20_resume(int slot_id, int donor_slot, int boundary, int prompt_len, std::string* err_out = nullptr);
    void rollback_l20_resume() noexcept { ds41::l20_ckpt::rollback(l20_store_, l20_resume_); }
    bool run_l20_resume(int slot_id, std::string* err_out = nullptr);
    ds41::l20_ckpt::Meta l20_ckpt_meta(int slot_id) const;
    // `child_slot` was given the first hit_len tokens of `donor_slot` by other means.
    void l20_ckpt_inherit(int child_slot, int donor_slot, int hit_len);
    bool l20_ckpt_active() const noexcept { return l20_store_.ready(); }
    // Parts of DS41_SHORT_PREFILL that all ranks agreed on.
    int short_prefill_parts() const noexcept { return short_prefill_mask_; }
    uint64_t l20_ckpt_startup_tag() const noexcept;
    const ds41::l20_ckpt::Store& l20_ckpt_store() const noexcept { return l20_store_; }
    // One host collective: every rank contributes local_ok. Returns false only if the transport
    // failed; *all_ok tells whether every rank reported success.
    // `work_queued`: the caller has already read the results it votes on, and later work (the DSpark seed, a queued
    // draft) may still run on the GPU and the ring. The vote then does not wait for that work. Its faults are found
    // by the check behind it.
    bool vote_all_ranks(bool local_ok, bool* all_ok, bool work_queued = false);
    // DS41_TP2_COLD_SHIELD: this rank may cut draft rows off a verify pass.
    bool cold_shield_enabled() const noexcept { return cold_shield_cfg_.enabled; }
    // After an armed pass: `live` becomes the smallest one of all ranks. Each rank cuts by its own cold experts, and a
    // row is valid only if every rank added its share. Every rank must call it. False if the transport failed.
    bool agree_cold_shield(ds41::cold_shield::Rows& shield);
    // Numerical quarantine: this rank saw NaN/Inf in a KV latent it stored for the slot. Rank-local,
    // valid after a stream sync, holds until the slot is reset.
    int fault_slot_cap() const noexcept {
        return router_guard::fault_slot_cap(h_fault_sink_ext_);
    }
    uint32_t* fault_slot_arr() const noexcept {
        return router_guard::fault_slot_arr(h_fault_sink_, h_fault_sink_ext_);
    }
    uint32_t* fault_slot_pos_arr() const noexcept {
        return router_guard::fault_slot_pos_arr(h_fault_sink_, h_fault_sink_ext_);
    }
    uint32_t* fault_slot_cleared_arr() const noexcept {
        return router_guard::fault_slot_cleared_arr(h_fault_sink_, h_fault_sink_ext_);
    }
    uint32_t* slot_cleared_seq_ptr() noexcept {
        return h_fault_sink_ext_ ? slot_cleared_seq_ext_.data() : slot_cleared_seq_;
    }
    const uint32_t* slot_cleared_seq_ptr() const noexcept {
        return h_fault_sink_ext_ ? slot_cleared_seq_ext_.data() : slot_cleared_seq_;
    }
    uint32_t* slot_logged_seq_ptr() noexcept {
        return h_fault_sink_ext_ ? slot_logged_seq_ext_.data() : slot_logged_seq_;
    }
    uint32_t slot_cleared_seq_at(int slot_id) const noexcept {
        if (slot_id < 0 || slot_id >= fault_slot_cap()) return 0u;
        return __atomic_load_n(slot_cleared_seq_ptr() + slot_id, __ATOMIC_ACQUIRE);
    }
    void record_host_slot_fault(int slot_id) noexcept {
        router_guard::record_host_slot_fault(h_fault_sink_, h_fault_sink_ext_, fault_seq_, slot_id);
    }
    bool slot_state_faulted(int slot_id) const noexcept {
        return router_guard::slot_faulted(h_fault_sink_, h_fault_sink_ext_, slot_cleared_seq_ptr(), slot_id);
    }
    bool slot_state_faulted_at(int slot_id, int32_t pos) const noexcept {
        return router_guard::slot_faulted_at(h_fault_sink_, h_fault_sink_ext_, slot_cleared_seq_ptr(), slot_id, pos);
    }
    bool last_row_faulted(int row) const noexcept {
        return h_row_fault_ != nullptr && row >= 0 && row < cfg_.max_batch_tokens &&
               h_row_fault_[row] != 0u;
    }
    // Clear a speculative KV fault only if its earliest bad position was rolled back (>= new_len);
    // sticky faults at committed positions (< new_len) are preserved.
    void clear_rolled_back_slot_fault(int slot_id, int32_t new_len) noexcept {
        if (new_len < 0 || !slot_state_faulted(slot_id)) return;
        const uint32_t* const pos_arr = fault_slot_pos_arr();
        const uint32_t fpos = __atomic_load_n(pos_arr + slot_id, __ATOMIC_ACQUIRE);
        if (fpos >= static_cast<uint32_t>(new_len)) {
            clear_slot_state_fault(slot_id);
        }
    }
#ifdef DS41_TEST_POISON
    // Test builds only (tests/test_quarantine_poison_gpu.cu). on: before each forward, and before each
    // KV source write, every buffer a fault check reads is NaN, so a check of an unwritten row fires.
    // layer >= 0: the KV source write of that layer gets a NaN input row at (slot, pos).
    struct TestPoison {
        bool on = false;
        int layer = -1, slot = -1, pos = -1, hits = 0;
        int head_reports = 0, router_reports = 0;
    } test_poison;
    void poison_checked_buffers(bool latents_only) noexcept;
#endif
    // Forget the faults of the slot, including those of kernels that are still in flight.
    void clear_slot_state_fault(int slot_id) noexcept;
    void log_new_faults() noexcept;
    // Chunk-size dispatch thresholds used by the level-2 planner (rank-consistent).
    ds41::prefix_resume::DispatchThresholds prefix_resume_dispatch_thresholds_for_glp(bool step_glp) const noexcept;
    ds41::prefix_resume::DispatchThresholds prefix_resume_dispatch_thresholds() const noexcept {
        return prefix_resume_dispatch_thresholds_for_glp(glp_step_active_);
    }
    bool sample_from_slot_last_hidden(
        int slot_id,
        int32_t position,
        const ds41::SampleParams* sample_params,
        TokenSampleOutput* out_tok,
        std::string* err_out = nullptr
    );
    bool sample_from_slots_last_hidden_batch(
        const int32_t* slot_ids,
        const int32_t* positions,
        const ds41::SampleParams* sample_params,
        int count,
        TokenSampleOutput* out_toks,
        std::string* err_out = nullptr
    );
    // Draws rows of the last pass, or the last token of a slot, again under a grammar mask. Every rank calls it with the same
    // rows. Norm, dense head, noise and tie rule are those of a masked draw inside the pass, so the token and its score are too.
    // Changes no state of the slots, the drafter or the pass. `masks`: vocab_words(kVocabSize) words per row.
    bool sample_rows_masked(
        const ds41::grammar::MaskedRow* rows,
        int n,
        const uint32_t* masks,
        TokenSampleOutput* out,
        std::string* err_out = nullptr,
        bool* fault_witness = nullptr
    );
    // The same logits of such rows, for a draw on the CPU (grammar::FilteredRedraw). Every rank calls it with the same rows.
    // `out` on rank 0: [n, kVocabSize], valid until the next call.
    bool gather_row_logits(const ds41::grammar::MaskedRow* rows, int n, const float** out, std::string* err_out = nullptr);

    // Opt-in Weightless GLP (GGUF Layer Projection) runtime steering (OFF by default, 0 extra VRAM when OFF or alpha == 0).
    // Invalidates cached decode graphs on change; supports both `residual_stream_post_layer` (v1/v2/v3)
    // and DeepSeek-V4.1-Flash mHC `hc_fold_pre_engram` (v3) hook points across prefill, decode & CUDA graphs.
    bool set_glp(const ds41::GlpFile& glp, std::string* err_out = nullptr);
    void clear_glp() noexcept;
    bool has_glp() const noexcept { return glp_enabled_; }
    // Boot-time capability: true when a GLP vector with alpha > 0 and >=1 steered layer is loaded.
    bool glp_loaded_active() const noexcept { return glp_enabled_ && glp_alpha_ != 0.0f && glp_steered_count_ > 0; }
    // Effective per-step active state (false on unsteered stock requests in dual-model mode -> 0-ULP stock).
    bool glp_active() const noexcept { return glp_step_active_ && glp_loaded_active(); }
    bool step_glp_active() const noexcept { return glp_active(); }
    void set_step_glp_active(bool on) noexcept { glp_step_active_ = on; }
    struct StepGlpGuard {
        Ds41Tp4Runtime* rt = nullptr;
        bool prev = true;
        StepGlpGuard(Ds41Tp4Runtime* r, bool on) noexcept
            : rt(r), prev(r ? r->glp_step_active_ : true) {
            if (rt) rt->glp_step_active_ = on;
        }
        ~StepGlpGuard() noexcept {
            if (rt) rt->glp_step_active_ = prev;
        }
        StepGlpGuard(const StepGlpGuard&) = delete;
        StepGlpGuard& operator=(const StepGlpGuard&) = delete;
    };
    // True when GLP steers any layer in `[start_layer, end_layer)` under `step_glp`.
    bool glp_steers_range_for(int start_layer, int end_layer, bool step_glp) const noexcept {
        if (!step_glp || !glp_loaded_active()) return false;
        const int lo = std::max(0, start_layer);
        const int hi = std::min(kNumLayers, end_layer);
        for (int L = lo; L < hi; ++L) {
            if (glp_layer_active_for(L, step_glp)) return true;
        }
        return false;
    }
    bool glp_steers_range(int start_layer, int end_layer) const noexcept {
        return glp_steers_range_for(start_layer, end_layer, glp_step_active_);
    }
    bool glp_blocks_pingpong_for_range_glp(int start_layer, int end_layer, bool step_glp) const noexcept {
        return ds41::glp::glp_layer_blocks_pingpong(
            glp_steers_range_for(start_layer, end_layer, step_glp), glp_hook_point_,
            ds41::glp::glp_pingpong_switch_snapshot());
    }
    bool glp_blocks_pingpong_for_range(int start_layer, int end_layer) const noexcept {
        return glp_blocks_pingpong_for_range_glp(start_layer, end_layer, glp_step_active_);
    }
    int32_t pingpong_min_rows_for_range_glp(int start_layer, int end_layer, bool step_glp) const noexcept {
        if (glp_blocks_pingpong_for_range_glp(start_layer, end_layer, step_glp)) {
            return std::numeric_limits<int32_t>::max();
        }
        return ds41::pingpong::effective_min_rows(glp_steers_range_for(start_layer, end_layer, step_glp));
    }
    int32_t pingpong_min_rows_for_range(int start_layer, int end_layer) const noexcept {
        return pingpong_min_rows_for_range_glp(start_layer, end_layer, glp_step_active_);
    }
    int noced_pingpong_end_layer() const noexcept {
        const int end = std::min(cfg_.end_layer,
                                 (dspark_num_taps_ > 0 && dspark_tap_layers_[0] > cfg_.start_layer)
                                     ? dspark_tap_layers_[0]
                                     : cfg_.end_layer);
        // Three ranks run ping-pong under CQSP-64 only, which the decoder layers do not have there.
        return sp_ranks() == kWorldSize ? end : std::min(end, kNumEncoderLayers);
    }
    // Ping-pong threshold for non-CED forwards (e.g. prompt_logprobs with prompt_total_len == 0),
    // covering the full extended ping-pong range `[start_layer, noced_pingpong_end_layer())`.
    int32_t pingpong_min_rows_noced_for_glp(bool step_glp) const noexcept {
        return pingpong_min_rows_for_range_glp(cfg_.start_layer, noced_pingpong_end_layer(), step_glp);
    }
    int32_t pingpong_min_rows_noced() const noexcept {
        return pingpong_min_rows_noced_for_glp(glp_step_active_);
    }
    // True when GLP steers a layer of the ping-pong range (the range ends at 20 with CED).
    bool glp_steers_pingpong_range_for(bool step_glp) const noexcept {
        if (!step_glp || !glp_loaded_active()) return false;
        const char* e = std::getenv("DS41_CED_PREFILL");
        const bool ced_on = (!e || e[0] == '\0') ? true : (std::atoi(e) != 0);
        const bool ced_active = ced_on && (cfg_.start_layer <= 20) && (cfg_.end_layer == kNumLayers);
        const int pp_end = ced_active ? std::min(cfg_.end_layer, 20) : noced_pingpong_end_layer();
        return glp_steers_range_for(cfg_.start_layer, pp_end, step_glp);
    }
    bool glp_steers_pingpong_range() const noexcept {
        return glp_steers_pingpong_range_for(glp_step_active_);
    }
    // Every steered layer has the same hook, so one steered layer decides for the whole range.
    bool glp_blocks_pingpong_for(bool step_glp) const noexcept {
        return ds41::glp::glp_layer_blocks_pingpong(
            glp_steers_pingpong_range_for(step_glp), glp_hook_point_, ds41::glp::glp_pingpong_switch_snapshot());
    }
    bool glp_blocks_pingpong() const noexcept {
        return glp_blocks_pingpong_for(glp_step_active_);
    }
    // Chunks below this row count use single-batch prefill. INT32_MAX: GLP blocks ping-pong altogether.
    int32_t pingpong_min_rows_for_glp(bool step_glp) const noexcept {
        if (glp_blocks_pingpong_for(step_glp)) return std::numeric_limits<int32_t>::max();
        return ds41::pingpong::effective_min_rows(glp_steers_pingpong_range_for(step_glp));
    }
    int32_t pingpong_min_rows() const noexcept {
        return pingpong_min_rows_for_glp(glp_step_active_);
    }
    float glp_alpha() const noexcept { return glp_alpha_; }
    ds41::GlpHookPoint glp_hook_point() const noexcept { return glp_hook_point_; }
    uint64_t glp_cache_namespace_id() const noexcept { return glp_cache_namespace_id_; }
    size_t glp_device_bytes() const noexcept { return glp_device_bytes_; }

    // Single-Graph / 3-Segment Overlapped Engram Decode Capture controls
    // DS41_PREFILL_SLICE: while a hook is set, the next prefill forward calls `yield(L)` before every
    // encoder layer L whose bit is set in `*cuts`. At that point all streams are drained and the live
    // scratch is parked, so `yield` may run decode, draft and slot commands for OTHER slots on this
    // runtime. It returns false to abandon the chunk (shutdown or fault): the forward then returns
    // false without entering another collective. `cuts` is re-read after every yield.
    bool ced_prefill_enabled() const noexcept {
        const char* e = std::getenv("DS41_CED_PREFILL");
        const bool ced_on = (!e || e[0] == '\0') ? true : (std::atoi(e) != 0);
        return ced_on && (cfg_.start_layer <= 20) && (cfg_.end_layer == kNumLayers);
    }
    bool ced_exact_trim_enabled() const noexcept {
        const char* e = std::getenv("DS41_CED_EXACT_TRIM");
        return (!e || e[0] == '\0') ? true : (std::atoi(e) != 0);
    }
    bool prefill_slice_supported(int rows) const noexcept;
    bool sp_prefill_eligible_for_rows(int rows) const noexcept;
    bool pp_transport_eligible() const noexcept;
    // True when ping-pong, paired 32K chunks and the 16K split W2 have code for this cluster. Always with
    // four ranks. Three ranks also need CQSP-64 on every encoder layer and MoE tile kernels for their
    // expert width.
    bool split_prefill_ok() const noexcept;
    // Sets tile_moe_ready_ after the weights and the scratch are in place.
    void init_tile_moe() noexcept;
    ds41::prefill_slice::ExecCapabilities prefill_slice_exec_caps() const noexcept;
    void set_prefill_slice(const uint32_t* cuts, std::function<bool(int)> yield) {
        prefill_slice_cuts_ = cuts;
        prefill_slice_yield_ = std::move(yield);
        if (cuts != nullptr) {
            prefill_save_ms_ = 0.0;
            prefill_resume_ms_ = 0.0;
            prefill_restore_timing_pending_ = false;
        }
    }
    void set_prefill_slice_abandoning(bool abandoning) noexcept {
        prefill_slice_abandoning_ = abandoning;
    }
    double prefill_park_ms() const noexcept { return prefill_save_ms_ + prefill_resume_ms_; }
    double consume_prefill_save_ms() noexcept { return std::exchange(prefill_save_ms_, 0.0); }
    double consume_prefill_resume_ms() noexcept;
    // Physical-placement independent checksum of everything a prefill leaves behind for `slot`:
    // full compressed KV and index pages, SWA ring, last hidden state. Diagnostic (synchronous).
    // `final_chunk` adds the decoder rings and the hidden state, which earlier chunks do not write.
    bool slot_state_digest(int slot, bool final_chunk, uint64_t out[3], std::string* err_out = nullptr);

    void invalidate_decode_graphs() noexcept;
    bool cuda_graph_enabled() const noexcept { return cuda_graph_enabled_; }
    std::vector<ds41::SmallSwitch> small_switches() const; // those of the runtime, as the ranks agreed on them
    bool graph_engram_split_enabled() const noexcept { return graph_engram_split_enabled_; }
    void set_graph_engram_split_enabled(bool enabled) noexcept { graph_engram_split_enabled_ = enabled; }
    DecodeGraphCacheStats decode_graph_stats() const noexcept;
    const DsparkStepProfile& last_dspark_profile() const noexcept { return dspark_profile_; }

private:
    // DS41_OFFLOAD_EMBED (src/runtime/22b_embed_stage.cuh). All of it is a plain pass-through while embed.weight
    // is resident.
    struct EmbedSource {
        const int32_t* ids   = nullptr;
        const void*    data  = nullptr;
        uint32_t       dtype = 0u;
        int            rows  = 0;
    };
    bool init_embed_stage(std::string* err_out);
    int  stage_embed_batch(const int32_t* token_ids, int M, std::string* err_out);
    bool stage_embed_rows(const int32_t* token_ids, int M, std::string* err_out);
    bool embed_source(const int32_t* d_token_ids, int M, EmbedSource& out, std::string* err_out) const;
    bool launch_embed_mhc_init(const int32_t* token_ids, const int32_t* d_token_ids, __nv_bfloat16* d_h4,
                               float* d_pre_mix, int M, int32_t* d_topk_n, int32_t* d_cand_n, std::string* err_out);
    bool dspark_body_dedups_embed(int B, int blk) const noexcept;

    bool prewarm_prefill_cublaslt(std::string* err_out);
    bool run_decode_graph_segment(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M,
        uint8_t segment,
        bool do_head,
        std::string* err_out,
        bool keep_full_logits = false,
        bool skip_target_sample = false,
        bool use_pb_cert_stage1 = false,
        bool use_ring_argmax = false
    );
    bool run_decode_graph_body(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M,
        bool do_head,
        std::string* err_out,
        bool keep_full_logits = false,
        bool skip_target_sample = false,
        bool use_pb_cert_stage1 = false
    );
    bool run_allreduce_f32(float* d_buf, size_t num_elems, std::string* err_out, bool bf16_ag_exact,
                           ds41::comm::RingArSite site);
    bool run_sp_reducescatter_f32_to_bf16(
        const float* d_in,
        __nv_bfloat16* d_out_bf16,
        size_t total_elems,
        cudaStream_t stream,
        std::string* err_out
    );
    bool run_sp_block_moe_reducescatter(float* d_moe_out, __nv_bfloat16* d_out_bf16, int M, std::string* err_out);
    // `on_wire`: launches on `stream` that may run while the bytes are on the cable, see allgather_bytes_behind.
    bool run_sp_allgather_bytes(
        const void* d_in_quarter,
        void* d_out_full,
        size_t quarter_bytes,
        cudaStream_t stream,
        std::string* err_out,
        const std::function<bool()>& on_wire = {}
    );
    // The compact all-gather of a valid prefill_swa_boundary::MicrobatchPlan. Its only reader is
    // launch_swa_boundary_scatter_mxfp8.
    bool run_sp_swa_boundary_exchange(
        const void* d_in_quarter,
        void* d_out_full,
        size_t quarter_bytes,
        cudaStream_t stream,
        std::string* err_out
    );
    bool run_sp_alltoall_bytes(
        const void* d_in_4q,
        void* d_out_4q,
        size_t quarter_bytes,
        cudaStream_t stream,
        std::string* err_out
    );
    bool run_sp_strided_idx_q_a2a(
        const void* d_iq_in,
        const float* d_iw_in,
        void* d_iq_out,
        float* d_iw_out,
        uint8_t* scr_base,
        int m_sp,
        cudaStream_t compute_stream,
        cudaStream_t comm_stream,
        std::string* err_out
    );
    bool run_sp_strided_idx_topk_a2a(
        const int32_t* d_topk_in,
        const int32_t* d_topk_n_in,
        int32_t* d_topk_out,
        int32_t* d_topk_n_out,
        uint8_t* scr_base,
        int m_sp,
        cudaStream_t compute_stream,
        cudaStream_t comm_stream,
        std::string* err_out
    );
    void launch_prefill_mxf4_full_indexer(
        const void* d_iq_packed,
        const float* d_iw,
        const int32_t* d_slot_ids,
        const int32_t* d_positions,
        int32_t* d_topk,
        int32_t* d_topk_n,
        int32_t* d_cblk,
        int32_t* d_ccnt,
        int m_q,
        int slot_id,
        int max_c_len,
        int max_ctx_tokens,
        int layer_id,
        int src_idx,
        int ratio,
        cudaStream_t stream,
        bool small_class = false
    );
    bool run_allgather_bf16(
        const __nv_bfloat16* d_in_local,
        __nv_bfloat16* d_out_all,
        size_t elems_per_rank,
        cudaStream_t stream,
        std::string* err_out
    );
    bool run_engram_wkv_proj(
        const __nv_bfloat16* d_rows_src,
        const Fp8WeightView& wkv,
        int M,
        bool sp_active,
        std::string* err_out,
        const int32_t* d_unique_src = nullptr
    );
    bool run_engram_layer(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int M,
        __nv_bfloat16* d_h4,
        std::string* err_out,
        bool sp_active = false,
        int sp_row_off = 0,
        int sp_rows = 0,
        int sp_batch_row_off = 0
    );
    bool forward_single_layer_impl(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_token_ids,
        const int32_t* h_positions,
        int M,
        __nv_bfloat16* d_h4,
        float* d_pre_mix,
        ds41::mhc_behind_ar::MhcLayerCarryState attn_carry,
        const LayerWeights* next_lw_for_fusion,
        ds41::mhc_behind_ar::MhcLayerCarryState* next_attn_carry_out,
        std::string* err_out,
        bool kv_source_already_written = false,
        bool sp_active = false,
        int M_q = -1,
        bool force_prefill_kernels = false,
        bool sp_cyclic4 = false,
        int c4_trim_off = 0,
        bool last_moe_only = false, uint64_t* moe_stamps = nullptr, bool short_prompt_lpt = false,
        bool glp_pre_applied = false,
        bool glp_attn_x_ready = false,
        const LayerWeights* glp_fuse_next_lw = nullptr,
        bool* glp_fused_next_out = nullptr,
        ds41::ced_tail::Rows tail_rows = {}
    );
    // The rows of this rank in the buffers between the experts of one layer and the attention of the next.
    struct FfnToNextRows {
        const __nv_bfloat16* h4_b;
        const float*         post;
        const float*         comb;
        const float*         pre_mix;
        __nv_bfloat16*       h4_out;
        float*               mixes;
        __nv_bfloat16*       x_norm;
        float*               rsqrt;
        uint8_t*             act_fp8;
        uint8_t*             act_scale;
        int                  rows;
        int                  class_rows; // picks the kernel, the same number on every rank
        // One rank: the mHC coefficients of that attention, null to leave them to it. With them h4_out may be null.
        float*               next_pre  = nullptr;
        float*               next_post = nullptr;
        float*               next_comb = nullptr;
    };
    // True if the coefficients are done.
    template <class Sub>
    bool launch_ffn_to_next(int layer_id, const LayerWeights& next_lw, const Sub* d_sub, const FfnToNextRows& v);
    // P21B: the split mHC weights of one sublayer, null if there are none, and room for the pre-mix of `grid` CTAs.
    const uint4* p21b_hilo(const DenseTensorView& hc_fn, const __nv_bfloat16* packed) const;
    __nv_bfloat16* p21b_x_scratch(int grid) const;
    // kMhcW1AttnBf16: run_attention_sublayer() may leave [M, H] BF16 in its output, and whether it did.
    bool attn_out_bf16_ok_ = false;
    bool attn_out_bf16_    = false;
    // DS41_PREFILL_MHC_W1: `mode` for `rows` rows of a prefill chunk that all stay on this rank.
    bool mhc_w1(int mode, int rows) const noexcept;
    bool run_kv_source_write(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_positions,
        int M,
        const __nv_bfloat16* d_x_in,
        std::string* err_out,
        bool sp_active = false,
        cudaStream_t comm_s = nullptr,
        cudaStream_t exec_s = nullptr
    );
    bool run_kv_source_write_impl(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_positions,
        int M,
        const __nv_bfloat16* d_x_in,
        std::string* err_out,
        bool sp_active,
        cudaStream_t comm_s,
        cudaStream_t exec_s = nullptr
    );
    // `base` and `row_bytes` describe the buffer a region lies in. row_bytes = 0: prefill-only buffer.
    struct PrefillLiveRegion { void* ptr; size_t bytes; const void* base; size_t row_bytes; };
    bool prefill_slice_due(int layer) const noexcept {
        return prefill_slice_cuts_ != nullptr && prefill_slice_yield_ &&
               ds41::prefill_slice::cut_before(*prefill_slice_cuts_, layer);
    }
    bool prefill_slice_point(int layer, int M, const std::vector<PrefillLiveRegion>& live, std::string* err_out);
    void append_prefill_common_live(int M, std::vector<PrefillLiveRegion>& live) const;
    bool poison_prefill_dead_scratch(int M, std::string* err_out) noexcept;
    bool prefill_slice_events_ready() const noexcept;
    bool ensure_prefill_slice_events(std::string* err_out);
    void destroy_prefill_slice_events(bool preserve_gpu_bufs = false) noexcept;
    bool prefill_join_streams_to_main(std::string* err_out);
    bool prefill_drain_streams(std::string* err_out);
    // A suspended chunk leaves live rows in place past kForeignRows.
    bool prefill_slice_rows_ok(int rows, std::string* err_out) const {
        if (!prefill_parked_ || rows <= ds41::prefill_slice::kForeignRows) return true;
        if (err_out) *err_out = "batch too wide while a prefill chunk is suspended";
        return false;
    }
    uint64_t cluster_min_host_mem_available_mib(bool* transport_ok_out = nullptr) noexcept;
    void cluster_min_free_and_pp_scratch(uint64_t& out_min_free_mib, int32_t& out_min_pp_mb) noexcept;
    ds41::paired_32k::ClusterVoteResult cluster_vote_ranks(bool local_ok, uint64_t agreement) noexcept;
    bool cluster_all_ranks_ok(bool local_ok, uint64_t agreement) noexcept;
    ds41::prefill_swa_boundary::ClusterAgreementResult cluster_agree_pingpong(
        bool local_ok, uint64_t base_wire, bool want_swa_boundary_a, bool want_swa_boundary_b) noexcept;
    ds41::prefill_swa_boundary::ClusterAgreementResult cluster_agree_prefill_transport(
        bool local_pp_ok, uint64_t pp_base_wire, uint64_t sb_wire,
        bool want_swa_boundary_a, bool want_swa_boundary_b) noexcept;
    bool ensure_cqsp64_phys_cache(int need_m_sp, std::string* err_out, bool startup = false);
    bool ensure_pingpong_scratch(int need_mb, std::string* err_out, uint64_t agreed_min_free_mib = 0ULL);
    bool ensure_paired_32k_scratch(uint64_t agreed_min_free_mib, std::string* err_out);
    void release_paired_32k_scratch(bool preserve_gpu_bufs = false) noexcept;
    bool forward_prefill_pingpong_range(
        int start_layer,
        int end_layer,
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M,
        ds41::pingpong::PingPongMode mode,
        const ds41::pingpong::MicrobatchSplit& split,
        const ds41::prefill_dual_mb::Plan& reuse,
        const ds41::prefill_p16l::W2DirectMrCdfp16Plan& cdf,
        bool glp_fold_at_exit, // apply direction[end_layer - 1] (GLP hc_fold) while closing the last layer
        std::string* err_out,
        const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_a = {},
        const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_b = {},
        bool scoring_forward = false
    );
    bool rejoin_aux_stream_checked(std::string* err_out, const char* ctx) noexcept; // joins s_promo_ too
    bool join_tp2_promo(std::string* err_out) noexcept;
    bool forward_prefill_pingpong_paired_32k_range(
        int start_layer,
        int end_layer,
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M1,
        int M2,
        const ds41::pingpong::MicrobatchSplit& split1,
        const ds41::pingpong::MicrobatchSplit& split2,
        const ds41::prefill_dual_mb::Plan& reuse1,
        const ds41::prefill_dual_mb::Plan& reuse2,
        bool glp_fold_at_exit,
        std::string* err_out,
        const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_a1 = {},
        const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_b1 = {},
        const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_a2 = {},
        const ds41::prefill_swa_boundary::MicrobatchPlan& swa_bnd_plan_b2 = {},
        const ds41::paired_32k::Paired32kChunkTransportPlan& c0_transport_plan = {},
        const ds41::paired_32k::Paired32kChunkTransportPlan& c1_transport_plan = {}
    );
    void note_index_queries(int rows);
    bool run_attention_sublayer(
        int layer_id,
        const int32_t* h_slot_ids,
        const int32_t* h_positions,
        int M,
        const __nv_bfloat16* d_x_in,
        float* d_attn_out,
        std::string* err_out,
        bool x_act_fp8_ready = false,
        bool kv_source_already_written = false,
        bool sp_active = false,
        int M_q = -1,
        bool force_prefill_kernels = false,
        bool skip_allreduce = false,
        bool sp_cyclic4 = false,
        int c4_trim_off = 0,
        bool* wormhole_armed_out = nullptr,
        bool* wormhole_high_m_out = nullptr,
        const std::function<bool(cudaStream_t)>* ar_overlap_fn = nullptr,
        bool* direct_mr_armed_out = nullptr,
        bool* direct_mr_use_rsag_out = nullptr
    );
    // DS41_L2PF_WINDOWS: true iff `run_attention_sublayer(layer_id, M)` (decode, M_q == M, no SP)
    // will take the Direct-MR post-norm q AllGather and attach the bit-1 wq_b prefetch (W2).
    // Mirrors that branch's predicate; used by W1 (bit 8) to keep the wq_b span otherwise.
    bool l2pf_w2_will_fire(int layer_id, const LayerWeights& lw, int M) const;
    // DS41_L2PF_W1_WQB_TAIL, all empty when there is nothing to hint: this rank's whole wq_b slice in
    // the form the next layer reads it (whole `unit`s), the Engram wkv shard of `lw`, and the head of
    // the plane that `run_decode_graph_segment` streams first for these rows.
    l2pf_windows::Span wq_b_slice_span(int layer_id, const LayerWeights& lw, int M, size_t& unit) const;
    // DS41_TP3_QTAIL_HEADS: what rank 2 reads of `wq_b` after the slice in wq_b_slice_span. Empty elsewhere.
    l2pf_windows::Span qtail_rest_span(const LayerWeights& lw, int M) const;
    l2pf_windows::Span engram_wkv_head_span(const LayerWeights& lw, int M) const;
    // The matrix that the router of this layer reads first on this rank. `rank2_routes`: ds41::tp3_rank2::router_pass().
    l2pf_windows::Span router_gate_span(const LayerWeights& lw, int M, bool rank2_routes) const;
    // `behind`: an event on stream_ to start behind, or null for the end of stream_ now. `unless`: a count in device memory,
    // the kernel loads nothing if it is not 0 then.
    bool launch_gap_l2pf(unsigned bit, int layer_id, int M, std::string* err_out, cudaEvent_t behind = nullptr,
                         const int32_t* unless = nullptr);
    l2pf_windows::Span lm_head_first_span(int M, bool needs_all_logits) const;
    bool run_moe_sublayer(
        int layer_id,
        int M,
        const __nv_bfloat16* d_x_in,
        float* d_moe_out,
        std::string* err_out,
        bool x_act_fp8_ready = false,
        bool sp_active = false,
        bool force_prefill_kernels = false,
        bool skip_allreduce = false,
        bool sp_cyclic4 = false,
        int c4_trim_off = 0,
        bool* wormhole_armed_out = nullptr,
        bool* wormhole_high_m_out = nullptr,
        bool direct_moe_ag_ready = false,
        __nv_bfloat16* sp_sub_out_bf16_dst = nullptr,
        const std::function<bool(cudaStream_t)>* ar_overlap_fn = nullptr,
        bool* direct_mr_armed_out = nullptr,
        bool* direct_mr_use_rsag_out = nullptr,
        bool* wormhole_2wave_armed_out = nullptr,
        int activation_row = 0, bool short_prompt_lpt = false, bool router_ready = false,
        ds41::ced_tail::Rows tail_rows = {}
    );
    bool run_w2_direct_mr_cdfp16_bands(
        const LayerWeights& lw,
        int M, int H, int I_shared,
        int a4_m_tile,
        bool band_sh_inline,
        const float* sh_ptr,
        bool force_prefill_kernels,
        bool use_discard,
        int sm_count,
        int overlap_sm_count,
        float* d_local_q_base,
        uint16_t* d_out_bf16_a,
        uint16_t* d_out_bf16_b,
        const ds41::prefill_p16l::W2DirectMrCdfp16Plan& plan,
        std::string* err_out
    );
    void sync_dspark_slot_state(int slot_id) noexcept;
    void record_dspark_win_pos(int slot_id, int32_t pos) noexcept;
    bool commit_dspark_window_from_batch_impl(
        const int32_t* slot_ids,
        const int32_t* batch_rows,
        const int32_t* positions,
        int count,
        std::string* err_out,
        bool defer_to_draft_prologue,
        bool force_local_main_proj
    );
    bool seed_dspark_window_from_taps_dev(
        const __nv_bfloat16* d_taps,
        const int32_t* h_slot_ids,
        const int32_t* h_positions,
        int count,
        std::string* err_out,
        bool force_local_main_proj = false
    );
    bool seed_dspark_window_prologue_graphed(int C_pad, std::string* err_out);
    bool should_shard_dspark_main_proj(int count) const noexcept;
    bool should_shard_dspark_qkv(int count) const noexcept;
    // DS41_DSPARK_WAIT_L2PF: the plane that the draft head scans first, or empty.
    l2pf_windows::Span dspark_draft_head_span() const noexcept;
    void invalidate_dspark_win_slots(const int32_t* slots, int count) noexcept;
    void mark_inflight_dspark_win_slots(const int32_t* slots, int count) noexcept;
    void clear_inflight_dspark_win_slot(int slot_id) noexcept;
    bool has_inflight_dspark_win_slot(int slot_id) const noexcept;
    void clear_inflight_dspark_win_slots() noexcept;
    void invalidate_inflight_dspark_win_slots() noexcept;
    struct InflightDsparkWinGuard {
        Ds41Tp4Runtime* rt = nullptr;
        bool active = true;
        void retire_synced() noexcept {
            if (active && rt) rt->clear_inflight_dspark_win_slots();
            active = false;
        }
        void disarm() noexcept { active = false; }
        ~InflightDsparkWinGuard() {
            if (active && rt) rt->invalidate_inflight_dspark_win_slots();
        }
    };
    bool dspark_seed_fp4_main() const noexcept;
    bool project_dspark_seed_main(
        const __nv_bfloat16* d_taps,
        int count,
        std::string* err_out,
        bool force_local_main_proj = false
    );
    void launch_dspark_seed_wkv(int m, int count, __nv_bfloat16* d_kv_out);
    // DS41_EARLY_WORK (src/runtime/37_early_work.cuh)
    bool init_early_work(std::string* err_out);
    bool init_tp3_router_rank2(std::string* err_out);
    bool init_tp3_moe_2wave(std::string* err_out);
    bool init_tp3_qtail(std::string* err_out);
    void destroy_early_work() noexcept;
    void clear_seed_graphs() noexcept;
    bool start_early_prefetch(const ds41::early_work::PfSpan (&s)[3], std::string* err_out);
    void stop_early_prefetch() noexcept;
    bool start_l1_gap_prefetch(std::string* err_out);
    bool start_seam_prefetch(std::string* err_out);
    bool early_l14_active(int M, bool split_graph) const noexcept;
    bool run_engram_l14_early(int M, bool in_wait, uint32_t before, std::string* err_out);
    bool run_engram_l1_early(int M, std::string* err_out);
    template <class F> int wait_for_opened_layer(uint32_t after_seq, F starts) const noexcept;
    bool run_seed_stage_body(int M, std::string* err_out);
    bool stage_dspark_seed(const int32_t* positions, int M, std::string* err_out);
    bool commit_staged_seed(const int32_t* slots, const int32_t* rows, const int32_t* positions, int count,
                            std::string* err_out);
    bool flush_pending_dspark_seed_with_reason(
        std::string* err_out,
        ds41::multislot_sync::BatchWinFlushReason reason,
        bool force_local_main_proj = false
    );
    bool flush_pending_batch_win_commit(
        std::string* err_out,
        ds41::multislot_sync::BatchWinFlushReason reason = ds41::multislot_sync::BatchWinFlushReason::OutsideDraft
    );
    void stamp_dspark_body(int layer, DsparkStepProfile::BodyMark mark);
    bool run_dspark_attention_sublayer(
        int mtp_idx,
        int B,
        int blk,
        const __nv_bfloat16* d_x_in,
        float* d_attn_out,
        std::string* err_out
    );
    bool run_dspark_moe_sublayer(
        int mtp_idx,
        int M_d,
        const __nv_bfloat16* d_x_in,
        float* d_moe_out,
        std::string* err_out
    );
    bool run_dspark_body_eager(
        int B,
        int blk,
        bool has_conf,
        std::string* err_out
    );
    void invalidate_dspark_body_graphs() noexcept;
    void invalidate_dspark_full_graphs() noexcept;

    // Encoder-only (L0..L19) CQSP-64 full-64-head weight replication & gating
    struct EncCqsp64LayerWeights {
        Fp8WeightView   wq_b{};      // [32768, 1280]
        Fp8WeightView   wo_a{};      // [8192, 4096]
        DenseTensorView attn_sink{}; // [64]
        bool            ready = false;
    };
    bool init_enc_cqsp64_weights(std::string* err_out);
    bool ensure_enc_cqsp64_sharded_gathered(std::string* err_out, bool* fatal_out = nullptr);
    bool ensure_dec_cqsp64_sharded_gathered(std::string* err_out, bool* fatal_out = nullptr);
    void release_enc_cqsp64_weights() noexcept;
    bool enc_cqsp64_layer_ready(int layer_id) const noexcept {
        return enc_cqsp64_enabled_ && layer_id >= 0 && layer_id < kNumEncoderLayers &&
               enc_cqsp64_layers_[static_cast<size_t>(layer_id)].ready;
    }
    bool dec_cqsp64_layer_ready(int layer_id) const noexcept {
        return dec_cqsp64_enabled_ &&
               layer_id >= kNumEncoderLayers && layer_id < kNumLayers &&
               enc_cqsp64_layers_[static_cast<size_t>(layer_id)].ready;
    }
    // CQSP-64 with the switches that the layer-major encoder depends on.
    bool tp2_lm_cqsp64_on() const noexcept;
    bool tp2_lm_layers_ready() const noexcept;
    ds41::tp2_wave_lm::LayerMajorGate tp2_layer_major_gate() const noexcept;
    bool enc_cqsp64_index_group_ready(int index_source_layer) const noexcept {
        if (!enc_cqsp64_enabled_) return false;
        int end_l = -1;
        if (index_source_layer == 2)       end_l = 7;
        else if (index_source_layer == 8)  end_l = 13;
        else if (index_source_layer == 14) end_l = 19;
        else return false;
        for (int cl = index_source_layer; cl <= end_l; ++cl) {
            if (!enc_cqsp64_layer_ready(cl)) return false;
        }
        return true;
    }

    const uint32_t*           prefill_slice_cuts_ = nullptr;
    std::function<bool(int)>  prefill_slice_yield_;
    bool                      prefill_parked_ = false;
    bool                      prefill_slice_abandoning_ = false;
    bool                      prefill_restore_timing_pending_ = false;
    double                    prefill_save_ms_ = 0.0;   // save overhead of the cut that just yielded
    double                    prefill_resume_ms_ = 0.0; // resume drain overhead of the cut that resumed
    int                       prefill_slice_test_ = 0; // ds41::prefill_slice::TestBits
    unsigned long long*       d_slice_sum_ = nullptr;  // [1] test checksums only

    // Sequence-parallel row split of this cluster. World sizes 1 and 2 never run it and use the
    // four-rank numbers for buffer sizes only.
    int  sp_ranks() const noexcept {
        return ds41::tp::sp_layout_world(weights_ ? weights_->world_size() : kWorldSize);
    }
    int  sp_stride(int rows) const noexcept { return static_cast<int>(ds41::tp::sp_stride(rows, sp_ranks())); }
    int  sp_pad(int rows) const noexcept { return static_cast<int>(ds41::tp::sp_pad_rows(rows, sp_ranks())); }
    bool sp_world_ok() const noexcept { return weights_ && tp_policy_.sp_prefill; }
    // Rows of this rank in a block-split chunk, and the first of them.
    int  sp_first(int rows) const noexcept { return (weights_ ? weights_->rank() : 0) * sp_stride(rows); }
    int  sp_count(int rows) const noexcept { return std::max(0, std::min(sp_stride(rows), rows - sp_first(rows))); }
    // The Cyclic-4 decoder tail owns rows by `m & 3`: four ranks only. Three ranks crop in blocks.
    bool ced_cyclic4_on() const noexcept;
    // Whether encoder layer L of a ping-pong chunk (A of ma rows, B of mb rows) runs CQSP-64.
    bool pp_layer_uses_cqsp64(int L, int ma, int mb) const noexcept;
    // Bytes per row of d_act_fp8_; d_act_scale_ holds 1/32 of it.
    size_t act_row_bytes() const noexcept {
        return static_cast<size_t>(std::max(8192, ds41::tp::max_heads(weights_ ? weights_->world_size() : kWorldSize) * kHeadDim));
    }

    const Ds41ModelWeights* weights_ = nullptr;
    ds41::tp::TpFeaturePolicy tp_policy_{}; // what exists at this world size, set by init()
    // Geometry and defaults of the expert offload at this world size. Inactive with three or four ranks.
    ds41::tp::NvmeOffloadSpec nvme_spec() const noexcept { return ds41::tp::NvmeOffloadSpec::for_world(weights_->world_size()); }
    ForwardConfig           cfg_{};
    Tp4CommHooks            comm_{};
    uint64_t                graph_folds_ = 0;     // decode steps below position 32 with the graphs of long positions
    uint64_t                tp2_wave_resets_ = 0; // expert waves whose counters the tile splitter cleared
    EngramRuntimeProvider   engram_{};
    Ds41KvPool              kv_pool_;
    cudaStream_t            stream_ = nullptr;
    cudaStream_t            s_aux_ = nullptr;
    cudaEvent_t             ev_moe_in_ready_ = nullptr;
    cudaEvent_t             ev_dspark_mhc_start_ = nullptr; // mHC-behind-AR start sync
    cudaEvent_t             ev_dspark_mhc_done_  = nullptr; // mHC-behind-AR completion sync
    cudaEvent_t             ev_shared_done_ = nullptr;
    cudaEvent_t             ev_l2pf_trigger_ = nullptr;
    cudaEvent_t             ev_gap_l2pf_     = nullptr; // DS41_GAP_L2PF: the end of the resident experts
    unsigned                gap_l2pf_        = 0u;      // its parts that are on
    cudaEvent_t             ev_aux_idle_ = nullptr;
    // Lazily allocated on first prefill_slice_point() so C=1 and disabled slicing create 0 events.
    cudaEvent_t             ev_slice_join_comm_    = nullptr; // A13: pre-park event join for comm_stream_
    cudaEvent_t             ev_slice_join_mhc_     = nullptr; // A13: pre-park event join for s_mhc_
    cudaEvent_t             ev_slice_park_start_   = nullptr; // A13: GPU timing around parking D2D copies
    cudaEvent_t             ev_slice_park_end_     = nullptr;
    cudaEvent_t             ev_slice_restore_start_ = nullptr; // A13: GPU timing around restore D2D copies
    cudaEvent_t             ev_slice_restore_end_   = nullptr;
    // DS41_MHC_SIDE_STREAM: dedicated stream for the deferred mHC projection
    // (not s_aux_, which carries the L2PF kernels). Created only when enabled.
    cudaStream_t            s_mhc_ = nullptr;
    cudaEvent_t             ev_mhc_fork_ = nullptr;
    cudaEvent_t             ev_mhc_join_attn_ = nullptr;
    cudaEvent_t             ev_mhc_join_ffn_ = nullptr;
    cudaEvent_t             ev_mhc_shard_tx_done_ = nullptr; // DS41_MHC_SHARDED: attention shard TX done
    bool                    graph_node_prio_ = false;        // DS41_GRAPH_NODE_PRIO=1 (UseNodePriority)
    unsigned long long      graph_instantiate_flags() const noexcept {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)
        return graph_node_prio_ ? static_cast<unsigned long long>(cudaGraphInstantiateFlagUseNodePriority) : 0ull;
#else
        return 0ull;
#endif
    }
    // DS41_C1_MOE_PDL_REDASYNC: dedicated W2 overlap stream and per-layer
    // CSR/programmatic/join events for C1 decode W1/W3 -> W2 overlap (default off).
    struct DsparkDispatchCfg {
        bool moe_m3_pdl        = false;
        bool tp1_fast_moe      = false; // DS41_TP1_DSPARK_FAST_MOE
        int  mk_l2_keep_mib    = 0;     // DS41_DSPARK_MK_L2_KEEP_MIB
        bool decode_pdl        = false;
        bool mtp2_demand_prune = false;
        bool direct_mr         = false;
        bool dense_fp4         = false;
        bool body_opt          = false;
        bool decode_direct_mr  = false;
        bool fast_p17f         = false;
        int  c16_blk           = 0;
        bool tc_decode_gemv    = false;
        bool decode_fused      = false;
        bool prefill_attn_opt  = false;
        bool binv_exact        = false;
        int  binv_exact_val    = 0;
        bool k7_protect_mask   = true;  // DS41_DSPARK_K7_PROTECT_MASK (default 1 since v0.13.0)
    };
    bool dspark_pdl_for_m(int M) const noexcept {
        return dspark_cfg_.decode_pdl && M > 0 && M <= 16;
    }
    bool                                c1_moe_pdl_redasync_ = false;
    bool                                c1_moe_pdl_redasync_fatal_ = false;
    uint32_t                            c1_moe_pdl_redasync_ctrl_flags_ = 0u;
    bool                                wide_sh_enabled_ = true;
    DsparkDispatchCfg                   dspark_cfg_{};
    bool                                paired_32k_enabled_ = false;
    bool                                paired_32k_unblocked_c1_ = false;
    bool                                paired_32k_w2_decoupled_tx_allowed_ = true;
    int                                 aux_stream_prio_ = 0;
    cudaStream_t                        s_w2_ = nullptr;
    std::array<cudaEvent_t, kNumLayers> ev_csr_ready_{};
    std::array<cudaEvent_t, kNumLayers> ev_w1w3_pdl_{};
    std::array<cudaEvent_t, kNumLayers> ev_w2_done_{};
    // DS41_EARLY_WORK: its own stream, so nothing queues behind the aux or mHC work.
    unsigned                early_mask_ = 0u;
    bool                    tp3_l14_balance_ = false; // DS41_TP3_RANK2_BALANCE: what of it runs
    bool                    tp3_mhc_balance_ = false;
    int                     tp3_router_rank2_rows_ = 0;   // DS41_TP3_ROUTER_RANK2 after the checks of init: up to how many rows
    bool                    tp3_moe_2wave_ = false;       // DS41_TP3_MOE_2WAVE_AR after the checks of init
    uint8_t*                d_router_r2_tx_ = nullptr;    // [rows x 48 B], this rank's packet
    uint8_t*                d_router_r2_rx_ = nullptr;    // [3 x rows x 48 B]
    ds41::tp3_rank2::QtailPolicy tp3_qtail_{};        // DS41_TP3_QTAIL_HEADS, all zero unless it runs
    __nv_bfloat16*          d_qtail_stage_ = nullptr; // the heads of ranks 0 and 1 on their way to the send slot
    unsigned                early_init_mask_ = 0u;
    cudaStream_t            s_early_ = nullptr;
    cudaEvent_t             ev_early_fork_ = nullptr;
    cudaEvent_t             ev_early_join_ = nullptr;
    cudaEvent_t             ev_early_out_ = nullptr;
    cudaEvent_t             ev_fwd_out_ = nullptr;      // verify outputs are on the host (the seed runs on)
    uint8_t*                d_early_act_fp8_ = nullptr; // [16, 6144]
    uint8_t*                d_early_act_sc_ = nullptr;  // [16, 192]
    __nv_bfloat16*          d_engram_kv_l14_ = nullptr; // [16, 25600]
    __nv_bfloat16*          d_engram_kv_l1_ = nullptr;  // the same for layer 1, only with DS41_TP2_ENGRAM_IN_WAIT=2
    __nv_bfloat16*          d_seed_stage_ = nullptr;    // [3, 64, 512]
    __nv_bfloat16*          h_early_tx_ = nullptr;      // pinned [16, 6400]
    __nv_bfloat16*          h_early_rx_ = nullptr;      // pinned [4, 16, 6400]
    uint32_t*               h_early_stop_ = nullptr;    // pinned: prefetch generation to stop
    uint32_t                early_gen_ = 0u;
    ds41::early_work::StagedSeed staged_seed_{};
    ds41::early_work::Stats early_stats_{};
    std::array<cudaGraphExec_t, ds41::early_work::kSeedMaxRows + 1> seed_graphs_{};
    const int32_t*          seed_graph_pos_ = nullptr;
    bool                    seed_graph_failed_ = false;
    // A6 (DS41_SYNC_OVERLAP_AUTOSEED): overlap K=0 auto_seed_dspark_win behind ev_auto_seed_out_
    bool                    a6_overlap_autoseed_enabled_ = false;
    bool                    decode_blocking_sync_ = false; // immutable snapshot of DS41_DECODE_BLOCKING_SYNC
    cudaEvent_t             ev_decode_out_blocking_ = nullptr; // allocated only when decode_blocking_sync_ == true
    cudaEvent_t             ev_auto_seed_out_ = nullptr;
    cudaEvent_t             ev_dspark_seed_h2d_done_ = nullptr;
    int32_t*                h_dspark_seed_slot_ = nullptr; // pinned [kSwaWindow]
    int32_t*                h_dspark_seed_pos_ = nullptr;  // pinned [kSwaWindow]
    bool                    dspark_seed_h2d_pending_ = false;
    bool                    a6_seed_h2d_faulted_ = false;
    bool                    auto_seed_overlapped_pending_ = false;
    // A7 (DS41_SYNC_ASYNC_CKPT): dedicated s_ckpt_ stream (never s_aux_) for deferred prompt-end ckpt 0
    bool                    a7_async_ckpt_enabled_ = false;
    bool                    async_ckpt_faulted_ = false;
    cudaStream_t            s_ckpt_ = nullptr;
    cudaEvent_t             ev_ckpt_ready_ = nullptr;
    cudaEvent_t             ev_ckpt_done_ = nullptr;
    uint8_t*                h_ckpt_stage_ = nullptr;
    size_t                  h_ckpt_stage_cap_ = 0u;
    __nv_bfloat16*          d_ckpt_dspark_stage_ = nullptr;
    size_t                  d_ckpt_dspark_stage_elems_ = 0u;
    ds41::sync_opt::AsyncCkptFsm    async_ckpt_fsm_{};
    ds41::sync_opt::AsyncCkptLayout async_ckpt_layout_{};
    SlotStateCheckpoint*    async_ckpt_dst_ = nullptr;
    SlotStateCheckpoint     async_ckpt_meta_{};
    std::function<void()>   async_ckpt_on_complete_;
    bool                    aux_stream_used_ = false;
    bool                    aux_stream_drain_failed_ = false;
    bool                    initialized_ = false;
    bool                    teardown_quarantined_ = false;
    bool                    owns_resources_       = false; // set by init(), cleared by a complete destroy()
    uint32_t                comm_seq_ = 1;

    // Precomputed RoPE base frequencies [2][32] on device:
    //   [0]: sliding-window layers (L=0,1; theta=10000, no YaRN)
    //   [1]: CSA2 compressed layers (L=2..39; theta=160000, YaRN)
    float* d_rope_freqs_ = nullptr;

    // Device batch metadata
    int32_t* d_slot_ids_       = nullptr; // [max_M]
    int32_t* d_token_ids_      = nullptr; // [max_M]
    // DS41_OFFLOAD_EMBED only: the rows of the batch that is embedded next, and the row number of each token.
    __nv_bfloat16* d_embed_staged_  = nullptr; // [kStageRows, H]
    int32_t*       d_embed_row_idx_ = nullptr; // [kStageTokens]
    struct EmbedStageSegment {
        uint16_t*   h_rows    = nullptr; // pinned source of d_embed_staged_
        int32_t*    h_row_idx = nullptr; // pinned source of d_embed_row_idx_
        cudaEvent_t uploaded  = nullptr;
    };
    EmbedStageSegment embed_stage_segs_[2];
    int               embed_stage_next_    = 0;
    int               embed_staged_tokens_ = 0; // tokens that the staged rows stand for
    int32_t* d_positions_      = nullptr; // [max_M]
    int32_t* d_batch_win_prev_ = nullptr; // [max_M * 128] maps (m, w) -> batch idx >= 0, or -1 if in ring
    int32_t* d_slot_base_pos_  = nullptr; // [max_slots] starting pos before this batch

    // Core activation & mHC buffers
    __nv_bfloat16* d_h4_a_      = nullptr; // [max_M, 4, 5120]
    __nv_bfloat16* d_h4_b_      = nullptr; // [max_M, 4, 5120]
    float*         d_pre_mix_a_ = nullptr; // [max_M, 4]
    float*         d_pre_mix_b_ = nullptr; // [max_M, 4]
    float*         d_hc_mixes_  = nullptr; // [max_M, 24]
    float*         d_hc_post_   = nullptr; // [max_M, 4]
    float*         d_hc_comb_   = nullptr; // [max_M, 16]
    float*         d_mhc_rsqrt_ = nullptr; // [max_M] rsqrt(h4_a)
    float*         d_mhc_rsqrt_b_ = nullptr; // [max_M] independent rsqrt(h4_b)
    float*         d_mhc_split_scratch_ = nullptr; // 512 KiB dedicated [128, 24, 40] FP32 split scratch
    uint32_t*      d_mhc_arrive_ctr_ = nullptr; // 128 B cache-line-aligned self-resetting arrive counter
    bool           mhc_onthefly_fp32_ = true; // DS41_MHC_ONTHEFLY_FP32 (default 1)
    bool           mhc_behind_ar_     = true; // DS41_MHC_BEHIND_AR (default 1)
    int            prefill_mhc_rows_  = 0;    // DS41_PREFILL_MHC_ROWS, agreed at prewarm
    // DS41_MHC_SIDE_STREAM (default 1). `mhc_core_fork_task_` is the attention
    // task waiting for its fork at the attention core (modes 1, 2); it only ever
    // points at a task on the stack of the running `forward_single_layer_impl`.
    ds41::mhc_behind_ar::MhcSideStreamMode mhc_side_mode_ = ds41::mhc_behind_ar::MhcSideStreamMode::kOff;
    ds41::mhc_behind_ar::DeferredMhcTask<cudaStream_t>* mhc_core_fork_task_ = nullptr;
    bool           mhc_side_decode_scope_ = false; // inside run_decode_graph_segment's layer loop
    bool           mhc_one_node_side_     = false; // DS41_TP1_MHC_SIDE=1 on one node (startup snapshot)
    l2pf_windows::Span l2pf_head_span_{}; // DS41_L2PF_W1_WQB_TAIL: LM head behind the running segment, or empty
    bool           mhc_side_prefill_      = false; // DS41_MHC_SIDE_STREAM_PREFILL=1 (diagnostic)
    bool           forward_is_prefill_    = false; // true while forward_tokens runs a prefill batch
    unsigned       decode_m192_mask_      = 0u;    // DS41_DECODE_M192_FAST (default 94, startup snapshot)
    // One bit of it for this pass. False for every prefill chunk, whatever its size, and for sharded prefill.
    bool m192_on(unsigned bit, int M, bool force_prefill_kernels = false, bool sp_active = false) const noexcept;
    // DS41_MHC_SHARDED (default 1, attention-only; 0 = off): 30-CTA quarter-sharded
    // attention mHC with 288 B/row 3-group wire partials riding the Direct-MR QKV AG.
    bool           mhc_shard_attn_      = false;
    uint64_t*      d_mhc_shard_seq_     = nullptr; // 8 B: published QKV+mHC Direct-MR seq
    uint32_t*      d_mhc_shard_grp_ctr_ = nullptr; // 128 B: 9 self-resetting group arrive counters
    struct PrefillAgreedW2Plan {
        bool active = false;
        ds41::pingpong::PingPongMode mode = ds41::pingpong::PingPongMode::kSingleBatch;
        ds41::prefill_p16b::Mode1DirectPlan m1_direct{};
        ds41::prefill_p16b::W2DirectMrBandPlan wire_a{};
        ds41::prefill_p16b::W2DirectMrBandPlan wire_b{};
        bool decoupled_tx = false;
        int decoupled_mode = 0;
        uint32_t ring_slots = 0u;
        bool joint_staged = false;
        int m1_staged_bands = 0;
        bool m2_use_p13c_a = false;
        bool m2_use_p13c_b = false;
    };
    PrefillAgreedW2Plan pp_agreed_w2_plan_{};
    bool           mhc_attn_tx_forked_  = false;   // ev_mhc_shard_tx_done_ pending join on stream_
    bool           mhc_recovery_fatal_  = false;   // sticky fault when mHC side-stream / 86-CTA wave recovery fails
    cudaError_t    mhc_side_err_        = cudaSuccess; // first CUDA error from mHC side-stream ops/RX launch
    const char*    mhc_side_err_what_   = nullptr;
    struct MhcShardReq {
        bool                 armed = false;
        bool                 taken = false;
        int                  layer = -1;
        int                  rows  = 0;
        const __nv_bfloat16* h4    = nullptr;
        const float*         hc_fn = nullptr;
        ds41::mhc_behind_ar::DeferredMhcTask<cudaStream_t>* task = nullptr;
    } mhc_shard_req_{};
    bool           swa_boundary_ag_enabled_ = false; // DS41_PREFILL_SWA_BOUNDARY_AG=1 (startup snapshot)
    bool           lmhead_pdl_enabled_         = true;  // DS41_LMHEAD_PDL (default 1 since v0.11.0, startup snapshot)
    bool           lmhead_g16_enabled_         = false; // DS41_LMHEAD_G16=1 and both planes built (startup snapshot)
    int            lmhead_g16_warps_           = 16;    // DS41_LMHEAD_G16_WARPS (startup snapshot)
    int            lmhead_g16_max_rows_        = ds41::lmhead_g16::kMaxRows; // DS41_LMHEAD_G16_MAX_M (startup snapshot)
    bool           dspark_head_g16_            = false; // DS41_DSPARK_HEAD_G16=1 and usable on this rank (startup snapshot)
    bool           dspark_head_bf16_refine_    = false; // DS41_DSPARK_HEAD_BF16_REFINE: it refines from head.weight, no Packed7 (startup snapshot)
    bool           lmhead_int8_refused_        = false; // no memory for the INT8 table behind g16: dense head above its rows
    bool           prefill_superbatch_enabled_ = true;  // DS41_PREFILL_SUPERBATCH (startup snapshot)
    uint64_t       cublaslt_startup_tag_    = 0ULL;  // Frozen cuBLASLt availability/version/row-split tag
    double*        d_mhc_sq_part_ = nullptr; // [16 * 8] 4-CTA per-token sum_sq partials
    float*         d_mhc_inv_rms_ = nullptr; // [16] 4-CTA broadcast inv_rms
    uint32_t*      d_mhc_barrier_ = nullptr; // [32] [0..15]=arrive_ctr, [16..31]=epoch
    __nv_bfloat16* d_mhc_x_raw_tmp_ = nullptr; // [8, 5120] 48-CTA 2-phase mHC L2-hot scratch
    double*        d_mhc_sq_h4_8_   = nullptr; // [8, 8]    48-CTA 2-phase mHC sum_sq_h4 partials
    double*        d_mhc_sq_x_8_    = nullptr; // [8, 8]    48-CTA 2-phase mHC sum_sq_x partials
    void*          d_pdl_epilogue_scratch_ = nullptr; // 31,872 B self-resetting PdlEpilogueScratch (multi-CTA kernels, M <= 28)
    __nv_bfloat16* d_x_norm_    = nullptr; // [max_M, 5120]
    float*         d_sub_out_   = nullptr; // [max_M, 5120]

    // Sequence-Parallel Residual Prefill & Overlapped N-Band (4/5/10) C4 W2-RS resources
    static constexpr int kMaxSpW2Bands = 20;
    __nv_bfloat16* d_sub_out_bf16_      = nullptr; // [max_M_sp, 5120] BF16 RS output for rank's quarter
    __nv_bfloat16* d_sub_out_band_bf16_ = nullptr; // [num_bands, max_M_sp, band_cols] BF16 overlapped RS output
    cudaStream_t   comm_stream_         = nullptr; // high-priority non-blocking stream for N-band W2-RS overlap
    std::array<cudaEvent_t, kMaxSpW2Bands> sp_w2_ev_{};
    std::array<cudaEvent_t, kMaxSpW2Bands> sp_w2_tx_ev_{}; // Direct-MR TX slot reservation events
    cudaEvent_t    sp_moe_ag_done_ev_ = nullptr;
    cudaEvent_t    sp_comm_done_ev_     = nullptr;

    // Cyclic-4 SP CED per-rank extracted metadata scratch + inline win_prev state
    int32_t*       d_c4_slot_sp_        = nullptr; // [(max_M + 3) / 4]
    int32_t*       d_c4_pos_sp_         = nullptr; // [(max_M + 3) / 4]
    int32_t*       d_c4_cblk_sp_        = nullptr; // [min(max_M, 2560)/4 + 1, kCandidateTopKBlocks]
    int32_t*       d_c4_ccnt_sp_        = nullptr; // [min(max_M, 2560)/4 + 1]
    int            c4_cand_sp_cap_      = 0;
    int            inline_win_p0_       = -1;      // >= 0 => FlashAttn uses inline (win_start + w) - inline_win_p0_

    // Lazily allocated zero-alias staging buffers & events for Dual-Microbatch A/B Prefill Ping-Pong
    // (0 bytes allocated when DS41_PREFILL_PINGPONG=0 or M < min_pingpong_tokens; honors 8192 MiB RAM floor!)
    std::array<uint8_t*, 2> d_pp_qkv_ag_{};
    std::array<uint8_t*, 2> d_pp_wo_a2a_tx_{};
    std::array<uint8_t*, 2> d_pp_wo_a2a_rx_{};
    std::array<uint8_t*, 2> d_pp_moe_ag_{};
    int32_t*       d_pp_win_prev_b_     = nullptr;
    int*           d_pp_dense_ctr_      = nullptr; // tile counters of the persistent prefill projections (stream_ only)
    int            pp_scratch_max_mb_   = 0;
    uint64_t       min_free_ram_mib_    = kHardMinFreeRamMiB;
    cudaEvent_t    pp_ev_a_ready_       = nullptr;
    cudaEvent_t    pp_ev_b_ready_       = nullptr;
    cudaEvent_t    pp_ev_a_comm_        = nullptr;
    cudaEvent_t    pp_ev_b_comm_        = nullptr;
    cudaEvent_t    pp_ev_a_w2_rs_       = nullptr;
    cudaEvent_t    pp_ev_b_w2_rs_       = nullptr;
    cudaEvent_t    pp_ev_kv_ready_      = nullptr;
    cudaEvent_t    pp_ev_kv_done_       = nullptr;

    // Opt-in TP4 Paired 32K W1/W3 (DS41_PREFILL_PAIRED_32K_W1W3=1):
    // 0 bytes allocated when flag is OFF or cluster boot vote declines.
    bool           p32k_scratch_ready_      = false;
    bool           tp2_lm_ready_            = false; // two offloading ranks: the startup vote on tp2_layer_major_gate()
    bool           p32k_w2_smem_ready_      = false;
    int            p32k_inter_rank_         = 0;
    bool           w1w3_pipe_ready_         = false; // DS41_PREFILL_W1W3_PIPE=1 and its kernel is configured (startup snapshot)
    bool           w1w3_pipe_single_        = false; // the same kernel for single chunks: DS41_PREFILL_W1W3_PIPE_SINGLE (default 1)
    int            p32k_shared_inter_max_   = 0;
    ds41::paired_32k::Paired32kDiag paired_32k_diag_{};
    bool pair_times_ = ds41::prefill_run::pair_times_from_env(); // DS41_PREFILL_PAIR_TIMES
    ds41::prefill_run::PairClock pair_clock_{};
    uint8_t*       d_p32k_moe_ag_           = nullptr; // [max_m_pad4, 5376] Chunk 1 A2+B2 packed MoE AG
    uint8_t*       d_p32k_shared_act_fp8_   = nullptr; // [max_M, I_shared_max]
    uint8_t*       d_p32k_shared_act_sc_    = nullptr; // [max_M, I_shared_max / 32]
    float*         d_p32k_pre_mix_a_        = nullptr; // [max_m_pad4, 4]
    float*         d_p32k_pre_mix_b_        = nullptr; // [max_M, 4]
    float*         d_p32k_hc_post_          = nullptr; // [max_M, 4]
    float*         d_p32k_hc_comb_          = nullptr; // [max_M, 16]
    int32_t*       d_p32k_comp_topk_        = nullptr; // [max_m_sp, 512] rank-local quarter topk
    int32_t*       d_p32k_comp_topk_n_      = nullptr; // [max_m_sp]
    int32_t*       d_p32k_cqsp64_topk_phys_ = nullptr; // [max_m_sp, 512] rank-local physical page cache
    int32_t*       d_p32k_slot_ids_         = nullptr; // [max_M]
    int32_t*       d_p32k_token_ids_        = nullptr; // [max_M]
    int32_t*       d_p32k_positions_        = nullptr; // [max_M]
    int32_t*       d_p32k_expert_b1_        = nullptr; // [385] 4-way CSR boundary: start of B1
    int32_t*       d_p32k_expert_a2_        = nullptr; // [385] 4-way CSR boundary: start of A2 / end of Chunk 0
    int32_t*       d_p32k_expert_b2_        = nullptr; // [385] 4-way CSR boundary: start of B2
    cudaEvent_t    p32k_ev_a2_ready_        = nullptr;
    cudaEvent_t    p32k_ev_b2_ready_        = nullptr;
    cudaEvent_t    p32k_ev_a2_comm_         = nullptr;
    cudaEvent_t    p32k_ev_b2_comm_         = nullptr;
    cudaEvent_t    p32k_ev_a2_w2_rs_        = nullptr;
    cudaEvent_t    p32k_ev_b2_w2_rs_        = nullptr;
    bool           p32k_handoff_l20_active_ = false;
    ds41::pingpong::ModeSelectionResult p32k_handoff_pp_sel_{};
    bool           p32k_handoff_glp_folded_ = false;

    // DS41_L20_CKPT: one buffer per rank, carved up by l20_store_.
    struct L20Capture {
        std::shared_ptr<ds41::l20_ckpt::Piece> piece;
        int      slot = -1;
        uint64_t epoch = 0;
        std::array<uint32_t, ds41::l20_ckpt::kMaxBoundaries> layers{}; // encoder layers copied, one bit each
        bool     frontier = false;
        bool     copy_failed = false;
    };
    // Every forward has its own capture; a decode step inside a suspended chunk has none.
    struct L20CaptureScope {
        Ds41Tp4Runtime* rt;
        L20Capture*     outer;
        L20Capture      own{};
        L20CaptureScope(Ds41Tp4Runtime* r, bool keep_outer) noexcept : rt(r), outer(r->l20_cap_) {
            if (!keep_outer) rt->l20_cap_ = nullptr;
        }
        ~L20CaptureScope() { rt->l20_cap_ = outer; }
    };
    bool init_l20_ckpt(std::string* err_out);
    void l20_begin_capture(L20Capture& cap, int slot, const ds41::l20_ckpt::ChunkShape& shape, uint32_t prompt_total_len);
    void l20_tap_window(int layer, const int32_t* slot_ids, const int32_t* positions, int m,
                        const uint8_t* mxfp8, const __nv_bfloat16* bf16);
    bool l20_capture_frontier(std::string* err_out);
    void l20_publish_capture();
    ds41::l20_ckpt::Store l20_store_;
    uint8_t*       d_l20_ckpt_ = nullptr;
    L20Capture*    l20_cap_ = nullptr;
    ds41::l20_ckpt::Resume l20_resume_{};
    bool           l20_frontier_active_ = false; // one-shot: d_h4_a_ holds the rows on entry to layer 20
    bool           l20_incomplete_logged_ = false;

    // Encoder (L0..L19) + Decoder Cyclic-4 (L20..L36) CQSP-64 full-64-head views
    // (0 extra bytes when rank*.ds41 is unsharded; lazy AllGather + independent fail-closed RAM check if sharded!)
    std::array<EncCqsp64LayerWeights, kNumLayers> enc_cqsp64_layers_{};
    std::vector<void*> enc_cqsp64_owned_allocs_;
    bool               enc_cqsp64_enabled_ = false;
    bool               enc_cqsp64_needs_lazy_gather_ = false;
    int                enc_cqsp64_num_sharded_ = 0;
    bool               dec_cqsp64_enabled_ = false;
    bool               dec_cqsp64_needs_lazy_gather_ = false;
    int                dec_cqsp64_num_sharded_ = 0;
    // Cyclic-4 Decoder CQSP-64 rank-local topk / cand_blocks / phys-cache tracking
    int32_t*           c4_local_topk_ptr_          = nullptr;
    int32_t*           c4_local_topk_n_ptr_        = nullptr;
    int32_t*           d_c4_local_topk_            = nullptr; // [c4_sp_cap, kIndexTopK] persistent when DS41_PF_SCRATCH=1
    int32_t*           d_c4_local_topk_n_          = nullptr; // [c4_sp_cap] persistent when DS41_PF_SCRATCH=1
    int                c4_local_topk_l0_           = 0;
    int                c4_local_topk_m_sp_         = 0;
    int                c4_local_topk_src_layer_    = -1;
    int32_t*           c4_local_cand_blk_ptr_      = nullptr;
    int32_t*           c4_local_cand_cnt_ptr_      = nullptr;
    int                c4_local_cand_l0_           = 0;
    int                c4_local_cand_m_sp_         = 0;
    bool               c4_local_cand_valid_        = false;
    int                c4_phys_l0_                 = 0;
    int                c4_phys_m_sp_               = 0;
    int                c4_phys_src_layer_          = -1;
    uint64_t           c4_dec_cqsp64_local_idx_mask_ = 0u;
    bool               c4_dec_cqsp64_local_cand_ok_  = false;

    // Split-K scratch for small-M FlashDecoding & Sparse Indexer
    float*         d_flash_split_o_  = nullptr; // [16, H_local, 16, 512]
    float*         d_flash_split_ml_ = nullptr; // [16, H_local, 16, 2]
    float*         d_idx_split_val_  = nullptr; // [48, 48, 512] -> bounded for ANY ctx!
    int32_t*       d_idx_split_idx_  = nullptr; // [48, 48, 512]
    int32_t*       d_idx_split_cnt_  = nullptr; // [48, 48]

    // Shared FP8 activation quant scratch (reused across attention, MoE, Engram)
    uint8_t* d_act_fp8_   = nullptr; // [max_M, 8192] (covers 5120, 6144, 8192)
    uint8_t* d_act_scale_ = nullptr; // [max_M, 256]

    // Attention scratch buffers
    __nv_bfloat16* d_qr_          = nullptr; // [max_M, 1280]
    __nv_bfloat16* d_q_local_     = nullptr; // [max_M, H_local, 512]
    __nv_bfloat16* d_kv_win_cur_  = nullptr; // [max_M, 512]
    __nv_bfloat16* d_o_local_     = nullptr; // [scratch_arena::o_local_rows(), H_local, 512]
    size_t         o_local_bytes_ = 0u;      // what it really has. Check this, not max_batch_tokens
    __nv_bfloat16* d_o_mid_local_ = nullptr; // [max_M, o_groups_local * 1024]
    float*         d_comp_ckv_    = nullptr; // [max_M, 512]
    float*         d_comp_cscore_ = nullptr; // [max_M, 512]
    __nv_bfloat16* d_comp_latent_ = nullptr; // [max_M, 512]
    __nv_bfloat16* d_iq_          = nullptr; // [max_M, 32, 128]
    ds41::longctx::PackedIndexQuery* d_iq_packed_ = nullptr; // [max_M] 2176B packed MXFP4 index queries
    int            query_spread_  = -1;      // see note_index_queries, -1 = off
    float*         d_iw_          = nullptr; // [max_M, 32]
    int32_t*       d_comp_topk_   = nullptr; // [max_M, 512] persistent across non-index-source layers!
    int32_t*       d_comp_topk_n_ = nullptr; // [max_M]
    int32_t*       d_topk_phys_   = nullptr; // [topk_phys_cap_, 512] pre-resolved (phys_pg<<6)|(c&63)
    int            topk_phys_cap_ = 0;
    int            topk_phys_resolved_src_ = -1;
    // Shared physical CSA2 page-table cache (reused across 4-layer/6-layer index groups!)
    int32_t*       d_cqsp64_topk_phys_     = nullptr;
    int            cqsp64_topk_phys_cap_   = 0;
    int            cqsp64_phys_resolved_src_  = -1;
    int            cqsp64_phys_resolved_m_sp_ = 0;
    const int32_t* p15k_phys_topk_ptr_        = nullptr;
    int            p15k_phys_topk_rows_       = 0;
    int            p15k_phys_resolved_src_    = -1;
    int32_t*       d_cand_blocks_ = nullptr; // [max_M, 2048] L20 candidate blocks for L24/28/32/36
    int32_t*       d_cand_count_  = nullptr; // [max_M] (0 => no candidate mask active)

    // Long-Context Radix Decode/Prefill Indexer Workspace & TP4 4-way gather scratch (<= 24 MiB)
    uint32_t*      d_lctx_ord_scores_    = nullptr; // [lctx_ws_max_m_, lctx_ws_max_c_len_]
    uint32_t*      d_lctx_hist0_         = nullptr; // [lctx_ws_max_m_, 2048] (self-resetting)
    uint32_t*      d_lctx_hist1_         = nullptr; // [lctx_ws_max_m_, 2048] (self-resetting)
    uint32_t*      d_lctx_piv_ord_       = nullptr; // [lctx_ws_max_m_, 4096]
    int32_t*       d_lctx_piv_idx_       = nullptr; // [lctx_ws_max_m_, 4096]
    int32_t*       d_lctx_out_cnt_       = nullptr; // [lctx_ws_max_m_] (self-resetting)
    int32_t*       d_lctx_piv_cnt_       = nullptr; // [lctx_ws_max_m_] (self-resetting)
    uint32_t*      d_lctx_blk_max_       = nullptr; // [lctx_ws_max_m_, lctx_ws_max_c_len_ / 8]
    int            lctx_ws_max_m_        = 0;
    int            lctx_ws_max_c_len_    = 0;
    // Compact [M_sp, 32] float2 inv-RoPE table cache for CQSP64 FlashAttention
    float2*        d_cqsp64_inv_rope_tab_ = nullptr; // [n_slots, slot_cap, 32] compact inv-RoPE table cache
    ds41::cold_prefill::InvRopeTableCache cqsp64_inv_rope_cache_{};
    const float2* get_or_build_cqsp64_inv_rope_tab(const int32_t* pos_dev, int m_sp, const float* freqs32);
    // Higham-Certified Prefill CSA2 Sub-Page Pruner Workspace (~2.4 MiB @ 1M ctx with 4-way LRU)
    void*          d_csa2_super_c_       = nullptr; // [(ways*n_src*csa2_cert_max_pages_/64)] PackedIndexPage
    float*         d_csa2_r_lo_          = nullptr; // [ways*n_src*csa2_cert_max_pages_]
    float*         d_csa2_r_hi_          = nullptr; // [ways*n_src*csa2_cert_max_pages_]
    int            csa2_cert_max_pages_  = 0;       // per (way, KV source)
    bool           prefill_indexer_q8_   = false;   // DS41_PREFILL_INDEXER_Q8; the workspace then holds all KV sources & LRU ways
    uint8_t        kv_search_mode_       = 0u;      // DS41_KV_SEARCH_ASIDE, fixed before graph capture
    float*         d_tp4_idx_local_val_  = nullptr; // [tp4_idx_max_m_, 512]
    int32_t*       d_tp4_idx_local_idx_  = nullptr; // [tp4_idx_max_m_, 512]
    float*         d_tp4_idx_gather_val_ = nullptr; // [4, tp4_idx_max_m_, 512]
    int32_t*       d_tp4_idx_gather_idx_ = nullptr; // [4, tp4_idx_max_m_, 512]
    int            tp4_idx_max_m_        = 0;

    // MoE scratch buffers
    float*         d_router_raw_    = nullptr; // [max_M, 384]
    int32_t*       d_router_eids_   = nullptr; // [max_M, 6]
    float*         d_router_rw_     = nullptr; // [max_M, 6]
    // MoE-TETRIS zero-sync 4-layer router top-6 capture (3 KiB device + 3 KiB pinned host)
    uint16_t*      d_tetris_eids_   = nullptr; // [4, 64, 6]
    uint16_t*      h_tetris_eids_   = nullptr; // pinned [4, 64, 6]
    int            tetris_last_m_   = 0;
    uint8_t        tetris_last_tap_mask_ = 0u;
    bool           moe_tetris_capture_enabled_ = true;
    // Certified INT8 Router scratch (~3.1 KB total, CUDA-Graph safe)
    uint32_t*      d_cert_router_surv_mask_ = nullptr; // [32, 12]
    int32_t*       d_cert_router_cand_eids_ = nullptr; // [384]
    int32_t*       d_cert_router_cand_cnt_  = nullptr; // [1]
    uint32_t*      d_cert_router_arrive_    = nullptr; // [2] (self-resetting)
    int32_t*       d_active_exp_    = nullptr; // [384]
    int32_t*       d_expert_offs_   = nullptr; // [385]
    int32_t*       d_expert_mid_    = nullptr; // [385] Half-A/B split offset per expert
    int32_t*       d_expert_rows_   = nullptr; // [max_M * 6]
    float*         d_pair_rw_       = nullptr; // [max_M * 6]
    int32_t*       d_tok_to_pairs_  = nullptr; // [max_M * 6]
    uint8_t*       d_pair_slot_     = nullptr; // [max_M * 6] canonical slot 0..5 for C4 ticket W2
    int32_t*       d_num_active_    = nullptr; // [1]
    void stamp_decode(int index);
    uint64_t*      d_stage_stamps_ = nullptr;
    uint64_t*      h_stage_stamps_ = nullptr;
    bool           draft_profile_pending_ = false;
    bool           profile_experts_ = false; // optional int32_t[40] after both Tetris buffers
    uint8_t*       d_moe_act_fp8_   = nullptr; // [max_M * 6, I_rank]
    uint8_t*       d_moe_act_sc_    = nullptr; // [max_M * 6, I_rank / 32]
    float*         d_moe_pair_out_  = nullptr; // [moe_pair_out_rows_, 5120] exact FP32 (decode path)
    size_t         moe_pair_out_rows_ = 0;     // ds41::moe_w2::pair_out_rows()
    float*         d_moe_out_band_  = nullptr; // [max_M, 1024] L2-resident FP32 band for C4 prefill W2 (<=16.8 MB)
    uint32_t*      d_moe_ticket_    = nullptr; // [ds41::moe_w2::ticket_words()] self-resetting canonical ticket array
    uint32_t*      d_moe_work_ctr_  = nullptr; // [64] two sets of 32 persistent work counters
    int32_t*       d_wide_csr_tile_counts_ = nullptr; // DS41_WIDE_CSR=1 only: [8, 384] = 12,288 B
    uint32_t*      d_moe_lpt_state_ = nullptr; // self-resetting persistent LPT MoE state (3.1 KiB)
    int32_t*       d_moe_tile_ei_   = nullptr; // [4096] flat (ei, m_off) work queue for parallel hot-expert A4/C4
    int32_t*       d_moe_tile_moff_ = nullptr; // [4096]
    int32_t*       d_moe_num_tiles_ = nullptr; // [1]
    void*          d_p16a_work_items_ = nullptr; // [p16a_work_cap_] expert-local N-major W1W3 work table
    int32_t*       d_p16a_num_work_   = nullptr; // [1]
    int            p16a_work_cap_     = 0;
    // Expert width 768 only: single-batch prefill may run the tiled MoE kernels (ds41::moe_w2::tiled_pass).
    // One answer for all layers of the rank, because cluster_agree_prefill_transport() compares it.
    bool           p24d_smem_ok_      = false;
    bool           idx_q8_smem_ok_    = false;
    bool           p24a_smem_ok_      = false;
    bool           tile_moe_ready_    = false;
    // Expert-Adaptive Hybrid W1W3 scratch (m_cnt <= 16 -> p13c<16>, m_cnt > 16 -> a4_opt<128>)
    int32_t*       d_moe_sparse_ei_        = nullptr; // [384]
    int32_t*       d_moe_num_sparse_       = nullptr; // [1]
    int32_t*       d_moe_dense_tile_ei_    = nullptr; // [4096]
    int32_t*       d_moe_dense_tile_moff_  = nullptr; // [4096]
    int32_t*       d_moe_num_dense_tiles_  = nullptr; // [1]
    float*         d_shared_gate_   = nullptr; // [max_M, I_shared_max]
    float*         d_shared_up_     = nullptr; // [max_M, I_shared_max]
    __nv_bfloat16* d_shared_act_    = nullptr; // [max_M, I_shared_max]
    uint8_t*       d_shared_act_fp8_= nullptr; // [max_M, I_shared_max] zero-alias WIDE_SH scratch
    uint8_t*       d_shared_act_sc_ = nullptr; // [max_M, I_shared_max / 32]
    float*         d_sh_p12_scratch_= nullptr; // [2 * 16, I_shared_max] 144-CTA W1+W3 decode scratch
    uint32_t*      d_sh_p12_ctr_    = nullptr; // [I_shared_max / 32]    self-resetting arrive counters
    __nv_bfloat16* d_sh_pair_buf_   = nullptr; // [128, I_shared_max] narrow prefill W1+W3: values of both block halves
    uint32_t*      d_sh_pair_ctr_   = nullptr; // [I_shared_max / 32] narrow prefill W1+W3: self-resetting arrivals
    float*         d_shared_out_    = nullptr; // [max_M, 5120]

    // Engram scratch buffers (allocated lazily on demand if any layer has Engram weights)
    __nv_bfloat16* d_engram_rows_      = nullptr; // [max_M, 6144]
    __nv_bfloat16* d_engram_kv_        = nullptr; // [max_M, 25600]
    int32_t*       d_engram_dedup_src_ = nullptr; // [2048] exact 4-gram unique source row indices
    int32_t*       d_engram_dedup_map_ = nullptr; // [2048] orig row -> unique row map

    // Opt-in 4-phase prefill scratch arena (`DS41_PF_SCRATCH=1`, default 0).
    // When non-null, owns the single backing allocation for all 24 disjoint-phase scratch pointers.
    uint8_t*       d_pf_scratch_arena_      = nullptr;
    size_t         pf_scratch_arena_bytes_  = 0u;
    size_t         pf_scratch_saved_bytes_  = 0u;
    bool           pf_scratch_enabled_      = false;

    // TP4 Sharded Replicated Reads BF16 AllGather scratch (fixed GPU pointers, graph-capturable)
    __nv_bfloat16* d_sharded_ag_tx_  = nullptr; // [sharded_max_m_, 6400]
    __nv_bfloat16* d_sharded_ag_buf_ = nullptr; // [4, sharded_max_m_, 6400]
    int            sharded_max_m_    = 0;

    // Tells the router kernels of the next forward whose rows they process. `sharded`: kernel rows
    // are not batch rows (sequence-parallel prefill).
    // Block/token verification without the numerical quarantine check of the public wrapper.
    bool verify_dspark_block_impl(
        ds41::bverify::SpecVerifyMode mode,
        const BlockVerifySlotReq* slots,
        int num_slots,
        BlockVerifySlotOut* out_slots,
        std::string* err_out,
        const ds41::ot_fork::SparseForkSupport* sparse_fork
    );
    // LM Head & Distributed Argmax scratch
    float*         d_logits_local_  = nullptr; // [max_logits_rows, head_rows]
    double*        d_arg_scores_    = nullptr; // [max_M]
    int32_t*       d_arg_ids_       = nullptr; // [max_M]
    DistributedArgmaxCandidate* d_lm_arg_local_  = nullptr; // [kDecodeGraphMaxM] packed local argmax
    DistributedArgmaxCandidate* d_lm_arg_gather_ = nullptr; // [4 * kDecodeGraphMaxM] ring-gathered argmax
    DistributedArgmaxCandidate* h_lm_arg_out_    = nullptr; // pinned [max_M] zero-alloc D2H argmax
    uint32_t*      h_row_fault_     = nullptr; // pinned [max_M] rt_row_fault_kernel output (block/token verify only)
    router_guard::FaultSink*    h_fault_sink_     = nullptr; // pinned 784 B; frozen for <= 64 slots
    router_guard::FaultSinkExt* h_fault_sink_ext_ = nullptr; // pinned 1536 B; allocated ONLY when max_slots > 64
    uint32_t       fault_seq_ = 1u;                          // number of the current forward
    uint32_t       slot_cleared_seq_[kMaxActiveRequests] = {}; // forward at the slot's last reset (<= 64)
    uint32_t       slot_logged_seq_[kMaxActiveRequests]  = {};
    std::vector<uint32_t> slot_cleared_seq_ext_;             // empty when cfg_.max_slots <= 64
    std::vector<uint32_t> slot_logged_seq_ext_;              // empty when cfg_.max_slots <= 64
    int32_t*       h_fwd_slot_ids_  = nullptr; // pinned [max_M] zero-sync metadata H2D
    int32_t*       h_fwd_token_ids_ = nullptr; // pinned [max_M]
    int32_t*       h_fwd_positions_ = nullptr; // pinned [max_M]
    int32_t*       h_fwd_tap_dst_   = nullptr; // pinned [max_M]
    int32_t*       h_fwd_pair_even_ = nullptr; // pinned [kDecodeGraphMaxM]
    int32_t*       h_fwd_save_even_ = nullptr; // pinned [kDecodeGraphMaxM]
    int32_t*       h_fwd_win_prev_  = nullptr; // pinned [kDecodeGraphMaxM * kSwaWindow]
    uint64_t*      h_fwd_seeds_     = nullptr; // pinned [max_M]
    uint64_t*      h_fwd_spos_      = nullptr; // pinned [max_M]
    float*         h_fwd_temps_     = nullptr; // pinned [max_M]
    ds41::p17g::DecodeMetaSlab* d_dec_meta_slab_ = nullptr; // fixed-address contiguous decode metadata slab (M <= 96)
    ds41::p17g::DecodeMetaSlab* h_dec_meta_slab_ = nullptr; // pinned host mirror for 1-DMA batched H2D
    // DS41_CSA2_SHARED_BIGM: row groups of the running decode step in d_dec_meta_slab_, one entry per
    // indexer tile. Null outside such a step: the indexers then use their uniform query groups.
    const LctxQueryGroups* d_csa2_groups_ = nullptr;
    // Points into the decode slab during a pass that may be cut (DS41_TP2_COLD_SHIELD), else null.
    ds41::cold_shield::Rows* d_cold_shield_ = nullptr;
    const uint64_t* d_run_key_ = nullptr; // into the decode slab as well, null without one
    uint64_t*      d_sample_seeds_  = nullptr; // [max_M]
    uint64_t*      d_sample_pos_    = nullptr; // [max_M]
    float*         d_sample_temps_  = nullptr; // [max_M]
    float*         d_sample_top_ps_ = nullptr; // [max_M] per-slot top_p for pick_top8
    int            logits_buf_rows_ = 0;

    // Certified INT8 LM Head scratch (M <= 64 default, M <= 96 under DS41_CONC_UNIFY=1, 0-ULP exact!)
    float*              d_cert_x_norms_       = nullptr; // [96]
    double*             d_cert_coarse_        = nullptr; // [96, head_rows] FP64 or [2, 96, head_rows] FP32
    unsigned long long* d_cert_best_lb_       = nullptr; // [96] ordered-u64 FP64 atomicMax
    unsigned long long* d_cert_seed_v_        = nullptr; // [96] packed (ordered_f32_lb, v_idx) for 1-row exact seed!
    int32_t*            d_cert_surv_ids_      = nullptr; // [16, head_rows] ([0..V) ids, [V_al..5V) u64/u128 masks for M<=96!)
    int32_t*            d_cert_n_surv_        = nullptr; // [96] ([0] = union survivor count)
    float*              d_g16_thresholds_     = nullptr; // [1 + 4, lmhead_g16_max_rows_] DS41_LMHEAD_G16=1: own thresholds, then those of all ranks
    int32_t*            d_dspark_g16_cand_    = nullptr; // [56, 256] DS41_DSPARK_HEAD_G16: refined tokens per draft row
    int                 cert_head_rows_       = 0;
    int                 cert_int8_max_m_      = 64;
    bool                cert_int8_wide_fused_ = false;
    bool                dspark_m3_allow_m16_  = false;
    int                 dspark_c16_blk_       = 0;
    int                 last_dspark_body_blk_ = 0;

    // Stock 3-Layer DSpark (`mtp.0/1/2`) tap capture & draft scratch
    int            dspark_num_taps_      = kDsparkLayers;
    int            dspark_tap_layers_[kDsparkLayers] = {37, 38, 39};
    int            dspark_max_tap_rows_  = 0;
    int            dspark_last_batch_m_  = 0;
    __nv_bfloat16* d_slot_taps_          = nullptr; // [max_slots, dspark_num_taps_, 5120]
    __nv_bfloat16* d_batch_taps_         = nullptr; // [dspark_max_tap_rows_, dspark_num_taps_, 5120]
    __nv_bfloat16* d_slot_last_hidden_   = nullptr; // [max_slots, 5120]
    __nv_bfloat16* d_batch_last_hidden_  = nullptr; // [dspark_max_tap_rows_, 5120]
    // DS41_PRE_THINK_CKPT=1: per-slot raw FP32 carry staging for row (P - 2)
    // across L2/L8/L14 (768 KiB for 64 slots) + 16 KiB 4-rank SP AllGather staging buffer.
    bool                 pre_think_ckpt_enabled_  = false;
    float*               d_pre_think_carry_ckv_   = nullptr; // [max_slots, 3, 512]
    float*               d_pre_think_carry_cscore_= nullptr; // [max_slots, 3, 512]
    bool                 followup_shared_ = false;
    float*               d_pre_think_ag_buf_      = nullptr; // [kWorldSize, 2 * 512]
    std::vector<int32_t>  pre_think_prompt_seq_len_;
    std::vector<uint64_t> pre_think_prompt_epoch_;
    std::vector<int32_t>  pre_think_arm_seq_len_;
    std::vector<uint64_t> pre_think_arm_epoch_;
    std::vector<int32_t>  pre_think_carry_seq_len_;
    std::vector<uint64_t> pre_think_carry_epoch_;
    std::vector<uint8_t>  pre_think_carry_mask_;
    std::vector<ds41::pre_think_ckpt::CaptureTarget> pre_think_targets_scratch_;

    void clear_pre_think_slot_state(int slot_id) noexcept {
        if (slot_id < 0 || static_cast<size_t>(slot_id) >= pre_think_prompt_seq_len_.size()) return;
        const size_t si = static_cast<size_t>(slot_id);
        pre_think_prompt_seq_len_[si] = 0;
        pre_think_prompt_epoch_[si]   = 0u;
        pre_think_arm_seq_len_[si]    = 0;
        pre_think_arm_epoch_[si]      = 0u;
        pre_think_carry_seq_len_[si]  = 0;
        pre_think_carry_epoch_[si]    = 0u;
        pre_think_carry_mask_[si]     = 0u;
    }

    void arm_pre_think_capture(
        const int32_t* slot_ids,
        const int32_t* token_ids,
        const int32_t* positions,
        int M,
        uint32_t prompt_total_len,
        const ForwardOutput* out
    ) {
        if (!pre_think_ckpt_enabled_ || pre_think_prompt_seq_len_.empty()) return;
        const bool last_only   = out != nullptr && out->lm_head_last_row_only;
        const bool slice_tails = out != nullptr && out->lm_head_slice_tails_only;
        const bool skip_head   = out != nullptr && out->skip_lm_head;
        ds41::pre_think_ckpt::find_capture_targets(
            slot_ids, token_ids, positions, M, prompt_total_len,
            last_only, slice_tails, skip_head, cfg_.max_slots, pre_think_targets_scratch_);
        for (const auto& t : pre_think_targets_scratch_) {
            const size_t si = static_cast<size_t>(t.slot_id);
            const uint64_t ep = kv_pool_.slot_reset_epoch(t.slot_id);
            if (t.is_think_end) {
                pre_think_prompt_seq_len_[si] = t.prompt_seq_len;
                pre_think_prompt_epoch_[si]   = ep;
                if (t.needs_carry) {
                    pre_think_arm_seq_len_[si]   = t.prompt_seq_len;
                    pre_think_arm_epoch_[si]     = ep;
                    pre_think_carry_seq_len_[si] = t.prompt_seq_len;
                    pre_think_carry_epoch_[si]   = ep;
                    pre_think_carry_mask_[si]    = 0u;
                } else {
                    pre_think_arm_seq_len_[si]   = 0;
                    pre_think_arm_epoch_[si]     = 0u;
                    pre_think_carry_seq_len_[si] = 0;
                    pre_think_carry_epoch_[si]   = 0u;
                    pre_think_carry_mask_[si]    = 0u;
                }
            } else {
                clear_pre_think_slot_state(t.slot_id);
            }
        }
    }

    bool pre_think_arm_matches(int slot_id, int32_t pos) const noexcept {
        if (!pre_think_ckpt_enabled_ || slot_id < 0 ||
            static_cast<size_t>(slot_id) >= pre_think_arm_seq_len_.size()) {
            return false;
        }
        const size_t si = static_cast<size_t>(slot_id);
        const int32_t armed_p = pre_think_arm_seq_len_[si];
        return armed_p >= 2 && pos == armed_p - 1 &&
               pre_think_arm_epoch_[si] == kv_pool_.slot_reset_epoch(slot_id);
    }

    bool pre_think_ready_for_ckpt(int slot_id, int32_t seq_len, bool* out_needs_carry) const noexcept {
        if (out_needs_carry) *out_needs_carry = false;
        if (!pre_think_ckpt_enabled_ || seq_len < 2 || slot_id < 0 ||
            static_cast<size_t>(slot_id) >= pre_think_prompt_seq_len_.size()) {
            return false;
        }
        const size_t si = static_cast<size_t>(slot_id);
        const uint64_t ep = kv_pool_.slot_reset_epoch(slot_id);
        if (pre_think_prompt_seq_len_[si] != seq_len || pre_think_prompt_epoch_[si] != ep) return false;
        const bool need_carry = ds41::pre_think_ckpt::needs_carry_capture(seq_len);
        if (need_carry) {
            if (!d_pre_think_carry_ckv_ || !d_pre_think_carry_cscore_) return false;
            if (pre_think_carry_seq_len_[si] != seq_len || pre_think_carry_epoch_[si] != ep ||
                pre_think_carry_mask_[si] != ds41::pre_think_ckpt::kAllSourcesMask) {
                return false;
            }
        }
        if (out_needs_carry) *out_needs_carry = need_carry;
        return true;
    }
    int32_t*       d_tap_slot_dst_       = nullptr; // [max_M] (>=0 => also write to d_slot_taps_[dst])
    __nv_bfloat16* d_dspark_main_in_     = nullptr; // [max_slots, dspark_num_taps_ * 5120]
    __nv_bfloat16* d_dspark_main_x_      = nullptr; // [max_slots, 5120]
    __nv_bfloat16* d_dspark_main_kv_     = nullptr; // [max_slots, 512]
    int32_t*       d_dspark_main_pos_    = nullptr; // [max_slots]
    int32_t*       d_dspark_slot_ids_    = nullptr; // [max_slots]
    uint8_t*       d_dspark_act_fp8_     = nullptr; // [max_slots, kDsparkLayers * 5120]
    uint8_t*       d_dspark_act_scale_   = nullptr; // [max_slots, kDsparkLayers * 160]
    __nv_bfloat16* d_dspark_head_x_      = nullptr; // [logits_buf_rows_, 5120]
    int32_t*       d_dspark_prev_toks_   = nullptr; // [max_slots]
    float*         d_dspark_conf_        = nullptr; // [max_slots] confidence_proj probs

    bool glp_layer_active_for(int layer_id, bool step_glp) const noexcept {
        return step_glp && glp_enabled_ && glp_alpha_ != 0.0f && d_glp_dirs_ != nullptr &&
               layer_id >= 0 && layer_id < kNumLayers && glp_layer_mask_[layer_id] != 0u;
    }
    bool glp_layer_active(int layer_id) const noexcept {
        return glp_layer_active_for(layer_id, glp_step_active_);
    }
    bool glp_post_layer_active(int layer_id) const noexcept {
        return glp_layer_active(layer_id) && glp_hook_point_ == ds41::GlpHookPoint::PostLayerResidual;
    }
    bool glp_hc_fold_layer_active(int layer_id) const noexcept {
        return glp_layer_active(layer_id) && glp_hook_point_ == ds41::GlpHookPoint::HcFoldPreEngram;
    }
    const float* glp_layer_dir(int layer_id) const noexcept {
        return d_glp_dirs_ + static_cast<size_t>(layer_id) * static_cast<size_t>(kHiddenSize);
    }

    // Opt-in Weightless GLP device state (d_glp_dirs_ == nullptr when OFF or alpha == 0 -> 0 extra VRAM)
    bool glp_enabled_ = false;
    bool glp_step_active_ = true; // Per-step toggle (false on unsteered stock requests in dual-model mode)
    float glp_alpha_ = 0.0f;
    ds41::GlpHookPoint glp_hook_point_ = ds41::GlpHookPoint::PostLayerResidual;
    uint64_t glp_cache_namespace_id_ = ds41::glp::kStockCacheNamespaceId;
    int glp_steered_count_ = 0;
    std::array<uint8_t, kNumLayers> glp_layer_mask_{};
    float* d_glp_dirs_ = nullptr; // [kNumLayers, kHiddenSize] FP32 unit directions when active
    double* d_glp_rsqrt_part_ = nullptr; // DS41_GLP_FUSED only: [kMhcSplitScratchMaxM, 8] FP64 partials inside d_glp_dirs_
    size_t glp_device_bytes_ = 0u;

    // Official 128-token DSpark SWA KV cache (`window_kv_cache[m][slot, 128, 512]` BF16) + seeding scratch
    std::array<__nv_bfloat16*, kDsparkLayers> d_dspark_win_kv_{}; // [max_slots, 128, 512] BF16 per MTP layer
    __nv_bfloat16* d_dspark_seed_taps_   = nullptr; // [128, dspark_num_taps_ * 5120] BF16
    __nv_bfloat16* d_dspark_seed_x_      = nullptr; // [128, 5120] BF16
    __nv_bfloat16* d_dspark_seed_kv_     = nullptr; // [128, 512] BF16
    int32_t*       d_dspark_seed_pos_    = nullptr; // [kMaxVerifyRows]
    int32_t*       d_dspark_seed_slot_   = nullptr; // [128]
    int32_t*       d_dspark_seed_row_    = nullptr; // [128]
    uint8_t*       d_dspark_seed_act_fp8_= nullptr; // [128, dspark_num_taps_ * 5120]
    uint8_t*       d_dspark_seed_act_sc_ = nullptr; // [128, dspark_num_taps_ * 160]
    int32_t*       d_dspark_win_start_   = nullptr; // [max_slots]
    int32_t*       d_dspark_win_count_   = nullptr; // [max_slots]
    double*        d_dspark_part_s_      = nullptr; // [max_slots * 64] fused Markov+Argmax partials
    int32_t*       d_dspark_part_id_     = nullptr; // [max_slots * 64]
    void*          d_dspark_part_top2_   = nullptr; // [max_slots * 64 * 48] RankTop4LseCand partials
    void*          d_dspark_top8_out_    = nullptr; // [max_slots * kMaxSpecK * 32] DsparkTop8Out
    std::vector<int32_t>  dspark_win_last_pos_;
    std::vector<int32_t>  dspark_win_valid_count_;
    std::vector<uint64_t> dspark_win_slot_epoch_;

    // DSpark INT8 + INT4 proposal head, INT8 Markov-256 head, MXFP4 dense cache,
    // persistent pinned host staging buffers, packed step D2H, & body graphs
    CertInt8HeadView owned_dspark_int8_head_{};
    bool             dspark_int8_head_missing_ = false; // its allocation failed, and the log says so
    uint8_t*         d_dspark_int4_w_       = nullptr; // [V_local, H/2] packed symmetric INT4 (q+8)
    uint8_t*         d_dspark_int4_amax_    = nullptr; // [V_local, H/32] exact uint8_t per-group amax
    const float*     d_dspark_int4_rscale_  = nullptr; // aliased from active_dspark_int8_head()->row_scale
    int              dspark_int4_v_local_   = 0;
    int              dspark_int4_hidden_    = 0;
    // DS41_DRAFT_VOCAB: the drafter leaves out the tokens of scripts that the text does not use.
    bool init_draft_vocab(std::string* err_out);
    bool init_draft_vocab_packed(ds41::draft_vocab::Mode mode, std::string* err_out);
    // `token`: the last one of the text, at position `anchor`. It may not have been fed yet.
    bool draft_vocab_fits(int slot, int token, int anchor) const noexcept {
        return draft_vocab_.rows > 0 && ds41::draft_vocab::kept(token) &&
               draft_vocab_follow_.small_ok(slot, anchor, kv_pool_.slot_reset_epoch(slot));
    }
    bool draft_vocab_small(const int32_t* slot_ids, const int32_t* tokens, const int32_t* anchor_positions,
                           const ds41::SampleParams* sample_params, int B) const noexcept;
    void count_draft_vocab(bool small) noexcept;
    int  last_draft_vocab_rows_ = 0;
    const int32_t* draft_vocab_row_ids() const noexcept {
        return draft_vocab_packed_.row_ids != nullptr ? draft_vocab_packed_.row_ids : weights_->lmhead_g16().row_ids;
    }
    ds41::draft_vocab::Tables       draft_vocab_{};
    ds41::draft_vocab::PackedTables draft_vocab_packed_{}; // three and four nodes: copies of the kept rows of the draft head
    ds41::draft_vocab::Follow     draft_vocab_follow_;
    ds41::draft_vocab::Mode       draft_vocab_mode_ = ds41::draft_vocab::Mode::Off;
    struct { uint64_t drafts = 0, small = 0, choices = 0; } draft_vocab_count_;
    // Cached immutable per-layer LPT W2 scale-descriptor views resolved once at init
    // (avoids per-layer driver pointer queries, mutex lock, and vector scan on host submission).
    struct CachedLptW2Rows {
        const uint32_t* const* table = nullptr;
        bool descriptors = false;
    };
    CachedLptW2Rows lpt_w2_rows_cache_[kNumLayers]{};
    // Armed transiently around layer L's forward when L+1 is a DSpark tap layer.
    ds41::mhc_behind_ar::FusedMhcTapTarget next_layer_tap_target_{};
    // Opt 1: L2-resident per-row symmetric INT8 Markov-256 head (~8.4 MB/rank)
    int8_t*          d_dspark_mk_i8_w_      = nullptr; // [V_local, D_mk]
    float*           d_dspark_mk_i8_sc_     = nullptr; // [V_local]
    const void*      dspark_mk_i8_src_      = nullptr;
    int              dspark_mk_i8_v_local_  = 0;
    int              dspark_mk_i8_d_mk_     = 0;
    int              dspark_mk_i8_head_off_ = 0;
    // Opt 1: 1-AllGather Top-128 shortlist buffers (`B = 1, GCOUPLE = 0`)
    void*            d_dspark_sl_local_     = nullptr; // [cap_k * 128] ShortlistCandI8
    void*            d_dspark_sl_gather_    = nullptr; // [kWorldSize * cap_k * 128] ShortlistCandI8
    bool             gumbel_1ag_ready_      = false;
    bool             dspark_mk_int8_ready_  = false;
    bool             dspark_mk_shortlist_1ag_ready_ = false;
    int              dspark_sl_cap_k_       = 0;
    // Opt 2: On-load Blackwell MXFP4 dense weights for DSpark 3L body + main_proj (~107 MB/rank)
    struct DsparkLayerFp4Cache {
        ds41::dspark_diet_p20a::DsparkMxfp4WeightView wq_a;
        ds41::dspark_diet_p20a::DsparkMxfp4WeightView wkv;
        ds41::dspark_diet_p20a::DsparkMxfp4WeightView wq_b;
        ds41::dspark_diet_p20a::DsparkMxfp4WeightView wo_a;
        ds41::dspark_diet_p20a::DsparkMxfp4WeightView wo_b;
        ds41::dspark_diet_p20a::DsparkMxfp4WeightView shared_w1;
        ds41::dspark_diet_p20a::DsparkMxfp4WeightView shared_w3;
        ds41::dspark_diet_p20a::DsparkMxfp4WeightView shared_w2;
    };
    ds41::dspark_diet_p20a::DsparkMxfp4WeightView dspark_main_proj_fp4_{};
    std::array<DsparkLayerFp4Cache, kDsparkLayers> dspark_layers_fp4_{};
    std::vector<void*>                             dspark_dense_fp4_allocs_;
    const void*                                    dspark_dense_fp4_src_ = nullptr;
    bool                                           dspark_dense_fp4_ready_ = false;
    dspark_svd::DsparkSvdHeadScratch dspark_svd_scratch_{};
    void*            d_dspark_step_pack_    = nullptr; // [max_slots * max(kMaxSpecK*16, 48)] DsparkStepOut / RankTop4LseCand
    void*            d_dspark_gather_pack_  = nullptr; // [4 * max_slots * 48] rank-major DsparkStepOut / RankTop4LseCand
    void*            d_dspark_out_all_      = nullptr; // [max_slots * kMaxSpecK * 16] global winning DsparkStepOut
    int32_t*         h_dspark_slot_ids_     = nullptr; // pinned [max_slots]
    int32_t*         h_dspark_win_start_    = nullptr; // pinned [max_slots]
    int32_t*         h_dspark_win_count_    = nullptr; // pinned [max_slots]
    int32_t*         h_dspark_draft_ids_    = nullptr; // pinned [max_M]
    int32_t*         h_dspark_draft_pos_    = nullptr; // pinned [max_M]
    int32_t*         h_dspark_prev_         = nullptr; // pinned [max_slots]
    uint64_t*        h_dspark_seeds_        = nullptr; // pinned [max_slots]
    uint64_t*        h_dspark_spos_         = nullptr; // pinned [max_slots]
    float*           h_dspark_temps_        = nullptr; // pinned [max_slots]
    float*           h_dspark_top_ps_       = nullptr; // pinned [max_slots]
    float*           h_dspark_conf_         = nullptr; // pinned [max_slots] host-sync fallback
    void*            h_dspark_step_pack_    = nullptr; // pinned [max_slots * kMaxSpecK * 16]
    void*            h_dspark_top8_out_     = nullptr; // pinned [max_slots * kMaxSpecK * 32]
    // Zero-extra-sync Top-16/32 sparse support buffers for BlockVerify (`B == 1`, `<= 4.5 KB`)
    void*            d_dspark_sparse_local_  = nullptr; // [kMaxSpecK] RankTop12LseCand
    void*            d_dspark_sparse_gather_ = nullptr; // [kWorldSize * kMaxSpecK] RankTop12LseCand
    void*            h_dspark_sparse_gather_ = nullptr; // pinned [kWorldSize * kMaxSpecK] RankTop12LseCand
    bool             last_draft_sparse_valid_ = false;
    int              last_draft_sparse_K_     = 0;
    DraftSparseSupportRow last_draft_sparse_rows_[kMaxSpecK]{};
    void unpack_top8_draft(const gumbel_top8::DsparkTop8Out* proposals, int B, int K,
                           int32_t* tokens, float* conf);
    c1_pipe::State* h_c1_ = nullptr;
    c1_pipe::State* d_c1_ = nullptr;
    ds41::engram_dpf::DsparkStreamMailbox* h_dspark_stream_mb_ = nullptr; // mapped host mailbox
    ds41::engram_dpf::DsparkStreamMailbox* d_dspark_stream_mb_ = nullptr; // device alias of mailbox
    uint64_t         dspark_stream_gen_     = 0ULL;
    bool             dspark_stream_mb_armed_= false;
    bool             pending_dspark_seed_   = false; // Pass 16J/17H.5: deferred prefill DSpark SWA seed
    int              pending_dspark_seed_count_ = 0;
    std::array<int32_t, kSwaWindow> pending_dspark_seed_slots_{};
    std::array<int32_t, kSwaWindow> pending_dspark_seed_pos_{};
    // Deferred batched-prefill DSpark SWA window commit queue (reads from d_batch_taps_)
    std::vector<int32_t> h_compact_tap_rows_;
    std::vector<int32_t> h_compact_h4_rows_;
    ds41::packed_sp::BatchRowValidity batch_row_validity_{};
    void invalidate_batch_row_state() noexcept {
        dspark_last_batch_m_ = 0;
        batch_row_validity_.reset_invalid();
    }
    void publish_batch_row_state(int batch_m, const ds41::packed_sp::BatchRowValidity& validity) {
        dspark_last_batch_m_ = std::max(0, batch_m);
        batch_row_validity_  = validity;
    }
    std::vector<int32_t> pending_batch_seed_slots_;
    std::vector<int32_t> pending_batch_seed_rows_;
    std::vector<int32_t> pending_batch_seed_pos_;
    // Reusable flat slot-indexed scratch for M > 96 h_win_prev construction
    SwaWinPrevScratch h_win_prev_scratch_{};
    // Deferred speculative verify DSpark SWA commit (captured as DSpark full graph prologue!)
    // + single pinned/device coalesced metadata slab (replaces 11-14 tiny H2D cudaMemcpyAsync calls).
    bool             pending_batch_win_commit_       = false;
    int              pending_batch_win_commit_count_ = 0;
    bool             a1_prologue_commit_fix_         = false; // immutable startup snapshot of A1 toggle
    bool             a3_kv_batch_snapshot_           = true;  // immutable startup snapshot of A3 toggle (default 1 since v0.11.0)
    bool             dspark_shard_main_proj_         = false; // immutable startup snapshot of DS41_SHARD_MAIN_PROJ
    bool             defer_dspark_seed_              = true;  // immutable startup snapshot of DS41_DEFER_DSPARK_SEED
    bool             dspark_mtp2_demand_prune_       = true;  // immutable startup snapshot of DS41_DSPARK_MTP2_DEMAND_PRUNE
    bool             graph_ring_argmax_              = true;  // immutable startup snapshot of DS41_GRAPH_RING_ARGMAX
    bool             dspark_fast_p17f_               = true;  // immutable startup snapshot of DS41_DSPARK_FAST_P17F
    bool             dspark_ring_graph_              = true;  // immutable startup snapshot of DS41_DSPARK_RING_GRAPH
    bool             dspark_graph_                   = true;  // immutable startup snapshot of DS41_DSPARK_GRAPH
    bool             tc_decode_gemv_                 = true;  // immutable startup snapshot of DS41_TC_DECODE_GEMV
    bool             decode_fused_                   = true;  // immutable startup snapshot of DS41_DECODE_FUSED
    bool             dspark_body_opt_                = true;  // immutable startup snapshot of DS41_DSPARK_BODY_OPT
    int              batch_invariant_exact_          = 1;     // immutable startup snapshot of DS41_BATCH_INVARIANT_EXACT
    bool             dspark_win_kv_                  = true;  // immutable startup snapshot of DS41_DSPARK_WIN_KV
    bool             dspark_dense_fp4_want_          = false; // immutable startup snapshot of DS41_DSPARK_DENSE_FP4
    bool             dspark_direct_mr_               = true;  // immutable startup snapshot of DS41_DSPARK_DIRECT_MR
    int              dspark_mk_int8_tristate_        = -1;    // immutable startup tristate of DS41_DSPARK_MK_INT8 (-1/0/1)
    bool             dspark_shard_qkv_               = false; // immutable startup snapshot of DS41_SHARD_QKV
    int              dspark_shard_qkv_max_m_         = 128;   // immutable startup snapshot of DS41_SHARD_QKV_MAX_M
    bool             dspark_wait_l2pf_               = false; // immutable startup snapshot of DS41_DSPARK_WAIT_L2PF
    std::array<uint64_t, 2> inflight_dspark_win_slots_{};     // slots with un-synced async d_dspark_win_kv_ writes
    std::array<int32_t, kSwaWindow> pending_batch_win_slots_{};
    std::array<int32_t, kSwaWindow> pending_batch_win_rows_{};
    std::array<int32_t, kSwaWindow> pending_batch_win_pos_{};
    ds41::multislot_sync::MultislotSyncStats multislot_sync_stats_{};
    void*            h_dspark_meta_slab_ = nullptr; // pinned DsparkCoalescedMetaSlab
    void*            d_dspark_meta_slab_ = nullptr; // device DsparkCoalescedMetaSlab
    ds41::dspark_expert_cache::DsparkExpertWait draft_expert_wait_{}; // empty: all draft experts are in memory
    std::vector<int32_t> h_dspark_miss_slots_;
    std::vector<int32_t> h_dspark_miss_pos_;
    std::vector<DistributedArgmaxCandidate> h_dspark_cands_;
    std::vector<ds41::gumbel_top8::RankTop12LseCand> h_dspark_top4_all_;
    ds41::gumbel_top8::Top8SwitchConfig gumbel_top8_cfg_{};
    ds41::bverify::SpecVerifyMode spec_verify_mode_ = ds41::bverify::SpecVerifyMode::Gumbel;
    bool             last_draft_top8_valid_ = false;
    bool             last_draft_top8_is_pi_ = false;
    int              last_draft_top8_K_     = 0;
    int              last_draft_top8_B_     = 0;
    int32_t          last_draft_top8_prim_[kMaxSpecK]{};
    int32_t          last_draft_top8_alt_[kMaxSpecK]{};
    int32_t          last_draft_top8_alt2_[kMaxSpecK]{};
    double           last_draft_top8_p1_[kMaxSpecK]{};
    double           last_draft_top8_p2_[kMaxSpecK]{};
    double           last_draft_top8_p3_[kMaxSpecK]{};
    std::vector<float>   last_draft_top16_pi1_;   // Wave 1: [B * K] pi_primary for Clairvoyant B18
    std::vector<uint8_t> last_draft_top16_is_pi_; // Wave 1: [B] 1 iff Gumbel-realized posterior
    int dspark_x_stride_ = 0;
    DsparkStepProfile dspark_profile_{};
    uint64_t* h_dspark_stamps_ = nullptr;
    uint64_t* d_dspark_stamps_ = nullptr;
    using DraftBodyCache = DsparkFullGraphCacheT<uint64_t, std::hash<uint64_t>, cudaGraphExec_t, CudaGraphExecDestroyer>;
    using DraftFullCache = DsparkFullGraphCacheT<DsparkFullGraphKey, DsparkFullGraphKeyHash, cudaGraphExec_t, CudaGraphExecDestroyer>;
    DraftBodyCache dspark_body_graphs_{{}, 32u, DraftBodyCache::kCompactBatchLimit};
    DraftFullCache dspark_full_graphs_{{}, DraftFullCache::kCompactCapacity, DraftFullCache::kCompactBatchLimit};
    uint64_t         dspark_scratch_gen_    = 1u;
    // DSpark 3L Body Opt (Noise-Row Dedup + Split-8 mHC + Fused Shared/MoE) scratch
    float*           d_dspark_mhc_split_    = nullptr; // [kMaxVerifyRows, 24, 8] FP32
    uint32_t*        d_dspark_mhc_arrive_   = nullptr; // [kMaxVerifyRows] zero-init, self-resetting
    int32_t*         d_dspark_dedup_ids_    = nullptr; // [max_slots + 1]
    int32_t*         h_dspark_dedup_ids_    = nullptr; // pinned [max_slots + 1]
    __nv_bfloat16*   dspark_conf_x_pre_ptr_ = nullptr; // alias to d_o_local_ (P15D) or d_h4_b_ (legacy)
    // (audit P1-4): 8-byte device POD for online proposal scale calibration (0 extra graphs!)
    void*            d_proposal_scales_     = nullptr; // DeviceProposalScales (8 bytes)
    bool             proposal_scales_dynamic_ = false;
    float            proposal_base_scale_   = 1.0f;
    float            proposal_mk_scale_     = 1.0f;
    uint64_t         proposal_scales_staged_u64_ = 0ULL;
    bool             proposal_scales_staged_once_ = false;
    // Device fork metadata for CUDA graph KV prefix sync
    void*            d_fork_meta_ = nullptr;
    // Cached state from immediately preceding `B == 1` `draft_dspark_block` for zero-extra-layer
    // Markov fork continuation (invalidated at start of every `draft_dspark_block` and `forward_tokens`!).
    struct DsparkForkContCtx {
        gumbel_top8::GraphYContinuation graph_y{};
        bool          valid               = false;
        int           K                   = 0;
        int           blk                 = 0;
        int           n_base              = 0;
        int           n_ctas              = 1;
        int           asym_k_local        = 1;
        int           hybrid_k_race       = 0;
        bool          has_conf            = false;
        bool          use_tp4_ring_graph  = false;
        bool          p17f_on             = false;
        bool          p25b_oco_scale_eff  = false;
        bool          res16_fuse_in_markov = false;
        bool          res16_v2_scales     = false;
        bool          use_r16_u           = false;
        float         dspark_base_scale   = 1.0f;
        float         dspark_mk_scale     = 1.0f;
        const int8_t* mk_i8_w             = nullptr;
        const float*  mk_i8_sc            = nullptr;
        bool          small_vocab         = false; // DS41_DRAFT_VOCAB: the base logits and mk_i8_* have its rows
    };
    DsparkForkContCtx last_dspark_cont_ctx_{};

    // 5x4 Natural `(c_B, c_M)[j][H]` + Causal Multi-Depth `q_mix` + R2 Moments
    bool ensure_p19c_draft_scratch(int need_slots, int need_draft_rows, int V_local, bool need_bm_snap, std::string* err_out);
    bool ensure_p19c_r2_scratch(int need_items, std::string* err_out);
    bool                                         p19c_5x4_active_         = false;
    bool                                         p19c_online_moments_     = false;
    bool                                         p19c_qmix_all_depths_    = false;
    bool                                         p19c_last_step_valid_    = false;
    int                                          p19c_last_B_             = 0;
    int                                          p19c_last_K_             = 0;
    int                                          p19c_slots_cap_          = 0;
    int                                          p19c_bm_rows_cap_        = 0;
    int                                          p19c_bm_v_local_         = 0;
    int                                          p19c_r2_items_cap_       = 0;
    ds41::propcal_p19c::DevicePropCalTable5x4*   d_p19c_tables_           = nullptr;
    ds41::propcal_p19c::DeviceSlotSuffixTable*   d_p19c_suffix_tbls_      = nullptr;
    int32_t*                                     d_p19c_ctx_              = nullptr;
    int32_t*                                     d_p19c_ctx_len_          = nullptr;
    int32_t*                                     d_p19c_sam_tok_          = nullptr;
    float*                                       d_p19c_sam_phat_         = nullptr;
    int32_t*                                     d_p19c_sam_order_        = nullptr;
    ds41::propcal_p19c::ShardEntropyStats*       d_p19c_ent_local_        = nullptr;
    ds41::propcal_p19c::ShardEntropyStats*       d_p19c_ent_all_          = nullptr;
    uint8_t*                                     d_p19c_h_buckets_        = nullptr;
    float*                                       d_p19c_row_cB_           = nullptr;
    float*                                       d_p19c_row_cM_           = nullptr;
    ds41::propcal_p19c::DsparkP19cStepOut*       d_p19c_step_out_         = nullptr;
    ds41::propcal_p19c::DsparkP19cStepOut*       h_p19c_step_out_         = nullptr;
    uint8_t*                                     h_p19c_h_buckets_        = nullptr;
    __nv_bfloat16*                               d_p19c_base_b_           = nullptr;
    __nv_bfloat16*                               d_p19c_mk_m_             = nullptr;
    ds41::propcal_p19c::PropCalMomentsShard*     d_p19c_mom_part_         = nullptr;
    double*                                      d_p19c_psam_part_        = nullptr;
    ds41::propcal_p19c::R2PiggybackPacket*       d_p19c_r2_piggy_out_     = nullptr;
    ds41::propcal_p19c::R2PiggybackPacket*       d_p19c_r2_piggy_all_     = nullptr;
    ds41::propcal_p19c::PropCalMomentsShard*     d_p19c_merged_mom_       = nullptr;
    double*                                      d_p19c_merged_psam_      = nullptr;
    ds41::propcal_p19c::PropCalMomentsShard*     h_p19c_merged_mom_       = nullptr;
    double*                                      h_p19c_merged_psam_      = nullptr;

    // Per-request OCO inv_tau scales, causal SAM/TAGE soft-prior tables, and HFD think-guard mask
    bool ensure_p25b_draft_scratch(int need_slots, std::string* err_out);
    bool                                         p25b_oco_scale_active_   = false;
    bool                                         p25b_sp_active_          = false;
    bool                                         p25b_hfd_gate_active_    = false;
    bool                                         p25b_hfd_any_allowed_    = true;
    bool                                         p25b_hfd_all_allowed_    = true;
    int                                          p25b_slots_cap_          = 0;
    float*                                       d_p25b_oco_inv_tau_      = nullptr; // [cap]
    float*                                       d_p25b_eff_cB_           = nullptr; // [cap]
    float*                                       d_p25b_eff_cM_           = nullptr; // [cap]
    ds41::p25b::DeviceSamSoftPriorTable*         d_p25b_sp_tbls_          = nullptr; // [cap]
    int32_t*                                     d_p25b_sp_ctx_           = nullptr; // [cap * kSoftPriorCtxLen]
    int32_t*                                     d_p25b_sp_ctx_len_       = nullptr; // [cap]
    int32_t*                                     d_p25b_hfd_slot_ids_     = nullptr; // [cap] (-1 => HFD bypassed)

    // L2-Resident EAGLE-3 Drafter weights & scratch (100% GPU-resident, zero RoCE!)
    Eagle3ModelWeights eagle3_{};
    int            eag3_alloc_slots_  = 0;
    float*         d_eag3_tap_bn_     = nullptr; // [max_slots, tap_bottleneck]
    float*         d_eag3_state_      = nullptr; // [max_slots, H_eag]
    float*         d_eag3_x_          = nullptr; // [max_slots, H_eag]
    float*         d_eag3_norm_       = nullptr; // [max_slots, H_eag]
    float*         d_eag3_q_          = nullptr; // [max_slots, H_eag]
    float*         d_eag3_k_          = nullptr; // [max_slots, n_kv * hd]
    float*         d_eag3_v_          = nullptr; // [max_slots, n_kv * hd]
    float*         d_eag3_attn_out_   = nullptr; // [max_slots, H_eag]
    float*         d_eag3_ffn_act_    = nullptr; // [max_slots, ffn_inter]
    float*         d_eag3_z_          = nullptr; // [max_slots, vocab_rank]
    float*         d_eag3_lora_tmp_   = nullptr; // [max_slots, lora_rank]
    float*         d_eag3_k_cache_    = nullptr; // [max_slots, num_passes, kMaxSpecK, n_kv * hd]
    float*         d_eag3_v_cache_    = nullptr; // [max_slots, num_passes, kMaxSpecK, n_kv * hd]
    int32_t*       d_eag3_slot_ids_   = nullptr; // [max_slots]
    int32_t*       d_eag3_tok_cur_    = nullptr; // [max_slots]
    int32_t*       d_eag3_draft_out_  = nullptr; // [max_slots * kMaxSpecK]
    double*        d_eag3_part_score_ = nullptr; // [max_slots * 192]
    int32_t*       d_eag3_part_id_    = nullptr; // [max_slots * 192]
    __half*        d_eag3_in_emb_fp16_ = nullptr; // optional [V, vocab_rank] FP16 folded input embed sidecar (<path>.inemb.bin)
    float*         d_eag3_conf_out_   = nullptr; // [max_slots * kMaxSpecK] aux confidence probs

    // Host staging buffer for RDMA fallback AllReduce when world_size > 1
    std::vector<float> h_allreduce_tmp_;

    // Pre-split & XOR-swizzled exact 2-term BF16 (hi, lo) mHC projection weights [H/64, 4, 2, 24, 64]
    // Eliminates 125.8M inline FP32->BF16 splits/sublayer and enables contiguous 24KB cp.async.cg!
    std::array<__nv_bfloat16*, kNumLayers> d_hc_attn_hilo_{};
    std::array<__nv_bfloat16*, kNumLayers> d_hc_ffn_hilo_{};
    // Single reusable 2.81 MiB L2-hot pre-split 3xBF16 hc_fn scratch (shared across all layers!)
    __nv_bfloat16* d_hc_fn_hilo_scratch_ = nullptr;

    // Optional zero-overhead per-operator profiler (nullptr in production)
    RuntimeOpProfile* op_prof_ = nullptr;
    PrefillDiag last_prefill_diag_{};
    std::array<uint64_t, 2> w2_fence_launches_{};
    cudaEvent_t       prof_ev0_ = nullptr;
    cudaEvent_t       prof_ev1_ = nullptr;

    // Single-Graph 40-Layer TP4 Decode Capture state (cleanly isolated)
    bool           resw2_ready_           = false;
    int            sm_count_              = 48;
    int32_t*       d_comp_pair_even_      = nullptr; // [max_M] pre-uploaded once/step for L2/L8/L14 2:1 carry
    int32_t*       d_comp_save_even_      = nullptr; // [max_M] pre-uploaded once/step for L2/L8/L14 2:1 carry
    __nv_bfloat16* d_engram_rows_l14_     = nullptr; // [min(max_M, kDecodeGraphMaxM), 6144] pre-staged Engram L14 rows
    bool           cuda_graph_enabled_         = true;
    bool           graph_engram_split_enabled_ = true;
    bool           comp_pair_preloaded_        = false;
    bool           kv_cap_prechecked_     = false;
    uint8_t        prestaged_engram_mask_ = 0u;
    DecodeGraphCache decode_graphs_{};

    // Lazily allocated device scratch for Distributed Exact Block Verification
    // (0 bytes allocated when default DS41_SPEC_VERIFY_MODE=gumbel is active!).
    bool ensure_block_verify_scratch(int need_draft_rows, int need_items, int V_local, std::string* err_out, int need_slots = 0);
    float*                             d_draft_logits_local_ = nullptr; // [bv_draft_rows_cap_, V_local]
    int                                bv_draft_rows_cap_    = 0;
    int                                bv_draft_v_local_     = 0;
    int                                bv_items_cap_         = 0;
    int                                bv_slots_cap_         = 0;
    int32_t*                           d_bv_t_row_           = nullptr; // [bv_items_cap_]
    int32_t*                           d_bv_d_row_           = nullptr; // [bv_items_cap_]
    int32_t*                           d_bv_tok_ids_         = nullptr; // [bv_items_cap_]
    uint8_t*                           d_bv_sam_kind_        = nullptr; // [bv_items_cap_] R1 SAM proposal kind
    int32_t*                           d_bv_sam_tok_         = nullptr; // [bv_items_cap_] R1 SAM token ID
    double*                            d_bv_sam_alpha_       = nullptr; // [bv_items_cap_] R1 SAM mixture alpha
    double*                            d_bv_inv_tp_          = nullptr; // [bv_items_cap_]
    double*                            d_bv_inv_tq_          = nullptr; // [bv_items_cap_]
    int32_t*                           d_bv_r2_t_row_        = nullptr; // [bv_items_cap_] GPU-resident R2 target rows
    int32_t*                           d_bv_r2_d_row_        = nullptr; // [bv_items_cap_] GPU-resident R2 draft rows
    uint8_t*                           d_bv_r2_sam_kind_     = nullptr; // [bv_items_cap_] R2 SAM proposal kind
    int32_t*                           d_bv_r2_sam_tok_      = nullptr; // [bv_items_cap_] R2 SAM token ID
    double*                            d_bv_r2_sam_alpha_    = nullptr; // [bv_items_cap_] R2 SAM mixture alpha
    double*                            d_bv_r2_inv_tp_       = nullptr; // [bv_items_cap_] GPU-resident R2 inv_tp
    double*                            d_bv_r2_inv_tq_       = nullptr; // [bv_items_cap_] GPU-resident R2 inv_tq
    double*                            d_bv_log_w_           = nullptr; // [bv_items_cap_]
    double*                            d_bv_logz_p_          = nullptr; // [bv_items_cap_]
    double*                            d_bv_logz_q_          = nullptr; // [bv_items_cap_]
    uint64_t*                          d_bv_seeds_           = nullptr; // [bv_items_cap_]
    uint64_t*                          d_bv_pos_             = nullptr; // [bv_items_cap_]
    ds41::bverify::ShardLogSumExpTok*  d_bv_lse_part_        = nullptr; // [bv_items_cap_ * kBvSplitParts]
    ds41::bverify::ShardLogSumExpTok*  d_bv_lse_out_         = nullptr; // [bv_items_cap_]
    ds41::bverify::ShardLogSumExpTok*  d_bv_all_lse_         = nullptr; // [kWorldSize * bv_items_cap_]
    ds41::bverify::ShardResidualCand*  d_bv_res_part_        = nullptr; // [bv_items_cap_ * kBvSplitParts]
    ds41::bverify::ShardResidualCand*  d_bv_res_out_         = nullptr; // [bv_items_cap_]
    ds41::bverify::ShardResidualCand*  d_bv_all_res_         = nullptr; // [kWorldSize * bv_items_cap_]
    uint64_t*                          d_bv_slot_seeds_      = nullptr; // [bv_slots_cap_]
    uint64_t*                          d_bv_slot_base_pos_   = nullptr; // [bv_slots_cap_]
    int32_t*                           d_bv_slot_k_          = nullptr; // [bv_slots_cap_]
    int32_t*                           d_bv_slot_draft_off_  = nullptr; // [bv_slots_cap_]
    int32_t*                           d_bv_slot_item_off_   = nullptr; // [bv_slots_cap_]
    int32_t*                           d_bv_slot_fork_item_idx_ = nullptr; // [bv_slots_cap_] fork R2 item idx
    ds41::bverify::DeviceBlockVerifyR1Slot* d_bv_r1_slots_   = nullptr; // [bv_slots_cap_]
    ds41::bverify::DeviceBlockVerifyResult* d_bv_results_    = nullptr; // [bv_slots_cap_]
    ds41::bverify::DeviceBlockVerifyResult* h_bv_results_    = nullptr; // pinned [bv_slots_cap_]
    // Zero-Round-3 Sparse-Support Sequential OT-ForkVerify GPU scratch
    uint32_t*                                 d_bv_r2_bonus_dom_ = nullptr; // [bv_items_cap_] per-item bonus Philox domain
    ds41::ot_fork::SparseForkSupport*         d_bv_sparse_sup_   = nullptr; // [1]
    ds41::ot_fork::ShardSparseForkR2Payload*  d_bv_sparse_part_  = nullptr; // [kBvSplitParts]
    ds41::ot_fork::SparseOtForkDecision*      d_bv_sparse_dec_   = nullptr; // [1]
    ds41::ot_fork::SparseOtForkDecision*      h_bv_sparse_dec_   = nullptr; // pinned [1]

    // Non-invasive runtime DSpark confidence/Markov/CausalRefiner override packs
    // (`DS41_DSPARK_OVERRIDE_PACK`, `DS41_DSPARK_MARKOV_OVERRIDE`, `DS41_DSPARK_CONF_OVERRIDE`) — never touches production `rank*.ds41`!
    bool load_dspark_overrides_from_env(std::string* err_out);
    void*           d_override_conf_proj_       = nullptr;
    void*           d_override_markov_embed_    = nullptr;
    void*           d_override_markov_head_     = nullptr;
    DenseTensorView override_conf_proj_{};
    DenseTensorView override_markov_embed_{};
    DenseTensorView override_markov_head_{};
    ds41::causal_refiner::DeviceRefinerWeights causal_refiner_w_{};
    ds41::causal_refiner::DeviceRefinerScratch causal_refiner_scratch_{};
    ds41::b2::Adapter b2_adapter_{};
    uint16_t* d_b2_weights_ = nullptr;
    float* d_b2_ctx_ = nullptr;
    float* h_b2_ctx_ = nullptr;
    ds41::res16::Res16DeviceAdapter            res16_adapter_{};
    ds41::res16::Res16DeviceScratch            res16_scratch_{};
    uint64_t        dspark_override_digest_u64_ = 0ULL;
    // Optional 0-ULP Z2B-MXFP8 decode bridge (owned, fail-closed fallback to raw FP8)
    ds41::z2b::RuntimeBridge* z2b_bridge_ = nullptr;
    // DS41_DENSE_ONE_COPY: raw weights of the large dense matrices for prefill, src/runtime/21b_dense_one_copy.cuh.
    struct DenseOneCopy;
    struct DenseRaw;
    std::unique_ptr<DenseOneCopy> dense_one_;
    bool        init_dense_one_copy(std::string* err_out);
    bool        dense_complete(std::string* err_out) const;
    uint64_t    dense_free_mib(uint64_t avail_mib) const noexcept;
    bool        dense_ahead(int layer, int rows, std::string* err_out);
    void        dense_graph_ran() noexcept;
    uintptr_t   dense_address(const Fp8WeightView& w, int kind) const noexcept;
    // v0.7 Native Vision: opt-in gate + one-shot embedding injection descriptor & lazy device staging buffers
    // (0 bytes allocated and 0 kernels launched on text-only servers!)
    bool                           vision_enabled_ = false;
    ds41::vision::VisionInjectDesc pending_vision_inject_{};
    bool                           pending_vision_class_ = false;
    bool                           pending_force_prefill_class_ = false; // one-shot for the next forward
    // True inside such a forward and inside a BINV=1 prefill chunk of up to 2,048 rows
    // (forward_tokens: `class_chunk`).
    bool                           force_prefill_class_active_  = false;
    int                            short_prefill_mask_          = 0;
    int                            short_prefill_               = 0;
    int                            short_prefill_said_          = 0;
    uint32_t* d_vis_chunk_rows_ = nullptr;
    uint32_t* d_vis_embed_idx_  = nullptr;
    uint8_t*  d_vis_row_mask_   = nullptr;
    uint32_t* h_vis_chunk_rows_ = nullptr; // pinned staging when DS41_VISION_ROCE_BCAST=1
    uint32_t* h_vis_embed_idx_  = nullptr;
    uint8_t*  h_vis_row_mask_   = nullptr;
    int       vis_buf_cap_      = 0;
    bool      vis_chunk_active_ = false;

    // GPU-HBM self-resetting / monotonic wave sync for Wormhole 4-Wave RoCE (`wo_b`, `shared_w2`, `W2`).
    void*           d_wormhole_wave_sync_       = nullptr;

    // Cached GB10 18 MiB Hardware Persisting L2 capabilities + active limit tracker
    // (cleanly reset after prefill so decode is 100% untouched!).
    void ensure_w2_l2_pin_limit(size_t pin_bytes) noexcept;
    void reset_w2_l2_pin_limit() noexcept;
    size_t          l2_persist_max_bytes_       = 0;
    size_t          l2_policy_max_win_bytes_    = 0;
    size_t          l2_persist_cur_bytes_       = 0;

    // HFD-1214 L2-Resident Sharded Hippocampal Fast-Weights (`DS41_HFD_FASTWEIGHTS=1`)
    ds41::hfd::HfdDeviceBank* hfd_bank_         = nullptr;
    ds41::hfd::HfdConfig      hfd_cfg_{};
    float*                    d_hfd_keys_       = nullptr; // [hfd_keys_rows_cap_, rank] matching d_draft_logits_local_
    float*                    d_hfd_keys_step_  = nullptr; // [max_slots, rank] scratch for step j
    int                       hfd_keys_rows_cap_ = 0;
    int32_t*                  d_hfd_bv_slot_ids_ = nullptr; // [max_slots]
    int32_t*                  d_hfd_bv_v_off_    = nullptr; // [max_slots]
    int32_t*                  d_hfd_bv_d_off_    = nullptr; // [max_slots]
    int32_t*                  d_hfd_bv_k_neural_ = nullptr; // [max_slots] leading neural prefix cap
    double*                   d_hfd_bv_inv_tp_   = nullptr; // [max_slots]
    double*                   d_hfd_bv_inv_tq_   = nullptr; // [max_slots]
    cudaEvent_t               ev_hfd_bv_ready_   = nullptr;
    cudaEvent_t               ev_hfd_upd_done_   = nullptr;
    bool                      hfd_upd_pending_   = false;

    // PB-Cert-BV 0-ULP Progressive-Bitplane Certified BlockVerify LM Head (`DS41_PB_CERT_BV=1`)
    bool init_pb_cert_head(std::string* err_out);
    void destroy_pb_cert_head() noexcept;
    bool                                 pb_cert_ready_         = false;
    bool                                 pb_cert_zhat_active_   = false;
    int                                  pb_cert_zhat_M_        = 0;
    ds41::pb_cert::PbCertHeadDeviceView  pb_cert_head_{};
    int32_t*                             d_pbc_outlier_idx_     = nullptr;
    int32_t*                             d_pbc_rem_idx_         = nullptr;
    uint16_t*                            d_pbc_w_out_bf16_      = nullptr;
    int8_t*                              d_pbc_w_int8_          = nullptr;
    uint8_t*                             d_pbc_blk_scale_u8_    = nullptr;
    float*                               d_pbc_row_scale_       = nullptr;
    float*                               d_pbc_err_norm_        = nullptr;
    float*                               d_pbc_w_norm_          = nullptr;
    __nv_bfloat16*                       d_pbc_x_out_           = nullptr; // [64, 64]
    __nv_bfloat16*                       d_pbc_x_rem_           = nullptr; // [64, 5056]
    float*                               d_pbc_x_rem_norm_      = nullptr; // [64]
    float*                               d_pbc_x_full_norm_     = nullptr; // [64]
    int*                                 d_pbc_max_ub_ord_      = nullptr; // [64]
    int32_t*                             d_pbc_n_active_        = nullptr; // [1]
    int32_t*                             d_pbc_row_tie_taken_   = nullptr; // [64]
    uint32_t*                            d_pbc_exact_bitmap_    = nullptr; // [64, (V_local+31)/32]
    float*                               d_pbc_row_cut_hi_      = nullptr; // [64]
    float*                               d_pbc_row_cut_tie_     = nullptr; // [64]
    int32_t*                             d_pbc_row_tie_budget_  = nullptr; // [64]
    int32_t*                             d_pbc_active_ids_      = nullptr; // [V_local]
    uint64_t*                            d_pbc_active_masks_    = nullptr; // [V_local]
    double*                              d_pbc_row_inv_tp_      = nullptr; // [64]
    int32_t*                             d_pbc_row_draft_tok_   = nullptr; // [64]
    int32_t*                             d_pbc_row_sam_tok_     = nullptr; // [64] SAM mixture tok exact rescore
    int32_t*                             d_pbc_slot_fork_depth_ = nullptr; // [64] fork depth per slot
    int32_t*                             d_pbc_slot_fork_alt_tok_ = nullptr; // [64] fork alt_tok per slot
    ds41::pb_cert::ShardIntervalLseTok*  d_pbc_lse_part_        = nullptr; // [64 * 16]
    ds41::pb_cert::ShardIntervalLseTok*  d_pbc_lse_out_         = nullptr; // [64]
    ds41::pb_cert::ShardIntervalLseTok*  d_pbc_all_lse_         = nullptr; // [4 * 64]
    ds41::pb_cert::ShardIntervalCand*    d_pbc_cand_part_       = nullptr; // [80 * 16]
    ds41::pb_cert::ShardIntervalCand*    d_pbc_cand_out_        = nullptr; // [80]
    ds41::pb_cert::ShardIntervalCand*    d_pbc_all_cands_       = nullptr; // [4 * 80]
    ds41::pb_cert::DevicePbCertR1Slot*   d_pbc_r1_slots_        = nullptr; // [64]
    ds41::pb_cert::DevicePbCertR1Slot*   h_pbc_r1_slots_        = nullptr; // pinned [64]
    ds41::pb_cert::DevicePbCertBvResult* d_pbc_results_         = nullptr; // [64]
    ds41::pb_cert::DevicePbCertBvResult* h_pbc_results_         = nullptr; // pinned [64]
    double*                              d_pbc_r2_log_w_lo_     = nullptr; // [80]
    double*                              d_pbc_r2_log_w_hi_     = nullptr; // [80]
    double*                              d_pbc_r2_logz_p_lo_    = nullptr; // [80]
    double*                              d_pbc_r2_logz_p_hi_    = nullptr; // [80]
    uint8_t*                             d_pbc_uncert_row_mask_ = nullptr; // [64]
    int32_t*                             d_pbc_any_uncert_      = nullptr; // [1]
    int32_t*                             h_pbc_any_uncert_      = nullptr; // pinned [1]
    PbCertStepTelemetry                  last_pb_cert_tel_{};

    bool stored_rows_ready(const ds41::grammar::MaskedRow* rows, int n, std::string* err_out);
    template <class Check>
    bool queue_stored_rows(const ds41::grammar::MaskedRow* rows, int n, size_t mask_words, float* d_logits, const Check& check);
    template <class Queue>
    bool run_stored_rows(const Queue& queue, bool gather, std::string* err_out);
    // Scratch of sample_rows_masked() and gather_row_logits(), apart from everything a pass or a drafter uses: their logits stay
    // readable after a redraw. 4.5 MiB on the GPU, and 4 MiB of host memory on rank 0.
    struct MaskedDrawInput {
        static constexpr int kRows = ds41::grammar::kMaxMaskedRows;
        uint64_t seeds[kRows];
        uint64_t pos[kRows];
        float    temps[kRows];
        float    pre_mix[kRows][kHcMult];
        uint8_t  active[kRows];
        uint32_t masks[kRows * ds41::grammar::vocab_words(kVocabSize)];
    };
    struct MaskedDrawDevice {
        MaskedDrawInput in;
        alignas(256) __nv_bfloat16 h4[MaskedDrawInput::kRows][kHcMult][kHiddenSize]; // only stream 0 is ever written
        alignas(256) __nv_bfloat16 x_norm[MaskedDrawInput::kRows][kHiddenSize];
        double  scores[MaskedDrawInput::kRows];
        int32_t ids[MaskedDrawInput::kRows];
        alignas(256) ds41::token_list::List lists[(1 + kWorldSize) * ds41::token_list::kMaxRows]; // own ones, then those of all ranks
    };
    struct MaskedDrawHost {
        MaskedDrawInput            in;
        DistributedArgmaxCandidate best[MaskedDrawInput::kRows];
        ds41::token_list::List     lists[kWorldSize * ds41::token_list::kMaxRows]; // rank 0 only
    };
    uint64_t lists_wanted_ = 0u; // rows of the last pass that have lists, one bit each
    MaskedDrawDevice* d_masked_        = nullptr;
    float*            d_masked_logits_ = nullptr; // [kRows, head_rows], or that for every rank
    MaskedDrawHost*   h_masked_        = nullptr; // pinned
    float*            h_row_logits_    = nullptr; // pinned [kRows, kVocabSize], rank 0 only

    // NVMe Expert Offload of W <= 2 (Mode A Hybrid cudaMalloc+HOST_NUMA default; Mode B Direct-VMM fallback)
    bool init_nvme_offload(std::string* err_out);
    bool start_draft_experts(std::string* err_out);
    void stop_draft_experts(bool preserve_gpu_bufs) noexcept;
    ds41::dspark_expert_cache::DsparkExpertWait draft_expert_wait(int mtp_idx) const noexcept {
        auto w = draft_expert_wait_;
        w.layer = mtp_idx;
        return w;
    }
    bool resolve_tp2_compact_slots(bool is_mode_a, bool& out_compact, uint32_t& out_loan, bool& out_large_banks, std::string* err_out);
    bool alloc_writable_slabs(uint32_t slots_per_layer, uint64_t slot_bytes);
    void destroy_nvme_offload(bool preserve_gpu_bufs) noexcept;
    bool init_tp2_display_carveout(int cuda_device) noexcept;
    // Latches an NVMe fault for the GPU and stops the transport, so that the peer rank fails too instead of waiting.
    void poison_nvme_offload() noexcept;
    // DS41_TP2_PREFILL_SEED, see src/runtime/26b_tp2_prefill_waves.cuh.
    bool tp2_seeds_from(int rows) const noexcept;
    void tp2_begin_seed_chunk(const int32_t* slot_ids, const int32_t* positions, int rows, bool final_chunk = false) noexcept;
    bool tp2_admit_seed(const ds41::tp2::PrefillAdmitEntry& seed, const uint8_t* src, uint32_t* d_pool_used, cudaStream_t to,
                         std::string* err_out);
    struct GuessInput { const __nv_bfloat16 *first, *second; };
    bool guesses_layer(int target, int M, const __nv_bfloat16* x) const;
    bool fork_guess(cudaStream_t& on, std::string* err_out);
    bool run_nvme_offload_moe_routed(
        int layer_id,
        int M,
        int H,
        int I_rank,
        const uint8_t* d_act_fp8,
        const uint8_t* d_act_scale,
        const int32_t* d_routed_eids,
        const float* d_routed_rw,
        const int32_t* d_num_active,
        bool run_shared,
        bool sp_active,
        bool force_prefill_kernels,
        const std::function<bool()>& start_shared,  // DS41_OFFLOAD_DOORBELL_FIRST, else it does nothing
        const std::function<bool()>& finish_shared, // starts it as well if nobody has
        bool shared_beside,                         // it runs on s_aux_, not on stream_ in finish_shared()
        GuessInput input,
        float* d_moe_out,
        const ds41::tp2_split_moe::Tp2CombineTx& moe_tx, // on(): the decode split sends its sum itself, d_moe_out stays as it is
        bool one_w2,
        std::string* err_out
    );
    // Launches the guess of the cold experts of `layer_id + 1` on `s_aux_`, behind the request that `stream_` has just
    // posted. `launched` = false when this layer or pass does not predict. The caller joins `s_aux_` before the inputs
    // or the request number change.
    bool launch_offload_router_pred(
        int layer_id, int M, GuessInput input, bool& launched, std::string* err_out);

    // One prefill chunk of a layer for the TP=2 wave sweep (src/runtime/26b_tp2_prefill_waves.cuh).
    struct Tp2PrefillChunk {
        const uint8_t* act_fp8   = nullptr; // [M, H]
        const uint8_t* act_scale = nullptr; // [M, H / 32]
        const float*   shared    = nullptr; // [M, H], null without a shared expert, may equal `out`
        float*         out       = nullptr; // [M, H]
        int            M         = 0;
        int            first_row = 0;       // rows of the chunks before it, set by the sweep
        int            n_act     = 0;
        std::array<int32_t, kNumRoutedExperts>     active_exp{};  // ascending expert IDs
        std::array<int32_t, kNumRoutedExperts + 1> expert_offs{}; // first pair of each active expert
        const ds41::tp2_prefill_tma::JoinedRows* joined = nullptr; // the rows of several chunks, see tp2_join_chunks()
        const ds41::w2_group::Tables* grouped = nullptr; // DS41_PREFILL_W2_GROUP: the pairs of an expert in another order
    };
    // The layer-major encoder has two chunks of one prompt at W=2 and up to eight at W=1, a shared pass one chunk of up
    // to eight prompts.
    static constexpr int kTp2MaxPrefillChunks = std::max(ds41::shared_prefill::kMaxParts, ds41::tp1_lm::kMaxSubchunks);
    static constexpr int kTp2MaxWaveLaunches  = std::max(kTp2MaxPrefillChunks, ds41::tp2_prefill_tma::kJoinMaxLaunches);
    static_assert(kTp2MaxPrefillChunks <= ds41::tp2_prefill_tma::kJoinMaxChunks);

    bool drain_tp2_pf_prestream(std::string* err_out = nullptr) noexcept;
    bool finish_tp2_prefill_reads(std::string* err_out) noexcept;
    bool tp2_bulk_cold(int layer, int rows) const noexcept;
    int  tp2_prestream_after(int layer, int rows) const noexcept;
    bool tp2_start_bank_read(int layer, std::vector<uint16_t> eids, int bank,
                             ds41::tp2::PrefillBankHandle& handle, std::string* err_out);
    bool tp2_start_prestream(int layer, int bank, std::string* err_out);
    // DS41_PREFILL_STREAM: the cold experts of a prefill as one stream, idle without the switch.
    bool init_tp2_prefill_stream(const ds41::tp2::PrefillBankConfig& banks);
    static uint64_t tp2_guess_bytes() noexcept;
    // Rows that still wait for their norm (P43B) come with its weight and factors, others with null. With `d_fp8` the rows
    // come as the experts read them, instead of `d_x`, and `d_decoded` takes them as BF16.
    bool launch_tp2_stream_guess(int layer, const __nv_bfloat16* d_x, int rows, const __nv_bfloat16* d_norm,
                                 const float* d_inv_rms, std::string* err_out,
                                 const uint8_t* d_fp8 = nullptr, const uint8_t* d_scale = nullptr,
                                 __nv_bfloat16* d_decoded = nullptr);
    void tp2_stream_guess(int layer);
    ds41::tp2::PrefillStream tp2_pf_stream_;
    int      tp2_guess_layer_ = -1; // whose experts h_tp2_guess_blk_ counts once `stream_` is idle
    int      tp2_guess_chunks_ = 0; // blocks of counts in it, one per chunk
    int32_t* d_tp2_guess_eids_ = nullptr;
    float*   d_tp2_guess_rw_   = nullptr;
    int32_t* d_tp2_guess_blk_  = nullptr;
    int32_t* h_tp2_guess_blk_  = nullptr;
    std::array<bool, kNumRoutedExperts> tp2_resident_mask(int layer) const noexcept;
    bool tp2_read_chunk_csr(const int32_t* d_num_active, Tp2PrefillChunk& chunk, std::string* err_out);
    bool tp2_wave_tma_ok(const Tp2PrefillChunk& chunk, int rows = 0) const noexcept;
    int  tp2_wave_pair_cap() const noexcept { return cfg_.max_batch_tokens * kTopK; } // rows of d_moe_act_fp8_
    bool tp2_can_join(const Tp2PrefillChunk* chunks, int n_chunks, int rows) const noexcept;
    bool tp2_join_chunks(const Tp2PrefillChunk* chunks, int n_chunks, int rows, const std::function<bool(int)>& bind_csr,
                         std::string* err_out);
    bool tp2_bind_wave(const uint8_t* const* slot_bases, int bank, bool tma, bool scalar, std::string* err_out);
    bool tp2_copy_cold(const std::vector<uint16_t>& cold_eids, int bank, std::array<const uint8_t*, kNumRoutedExperts>& cold,
                       std::string* err_out);
    bool tp2_launch_wave(const Tp2PrefillChunk& chunk, int s, int ei_begin, int ei_count, int bank,
                         bool cold, bool only, bool with_w2, std::string* err_out,
                         const int32_t* w13_map = nullptr, int w13_count = 0);
    // `one_w2`: the waves run W1/W3 only and leave the weights of W2 in d_tp2_pf_slot_ptrs_, for one chunk.
    bool run_tp2_prefill_wave_sweep(int layer, int prestream_layer, bool bulk_cold,
                                    Tp2PrefillChunk* chunks, int n_chunks,
                                    const std::function<bool(int)>& bind_csr, std::string* err_out, bool one_w2 = false);
    // DS41_TP2_PREFILL_ONE_W2 (include/ds41_tp2_one_w2.hpp). Both ranks take the same path for a chunk: it depends on
    // its rows and on what they agreed on before the first one.
    bool agree_tp2_one_w2(std::string* err_out);
    bool tp2_one_w2_for(int rows) const noexcept;
    ds41::tp2_one_w2::Stash tp2_w2_stash(int rows) const noexcept;
    bool tp2_w2_has_room(int layer, const Tp2PrefillChunk& chunk);
    bool tp2_w2_from_rows(const float* d_out, int rows, std::string* err_out);
    bool tp2_keep_w2(int layer, int rows, const std::vector<uint16_t>& eids, std::string* err_out);
    bool finish_tp2_one_w2(int layer, int rows, std::string* err_out);
    enum class OneW2 : uint8_t { Unknown, Off, On };
    OneW2 tp2_one_w2_ = OneW2::Unknown;
    int   tp2_one_w2_min_m_ = 0; // the switch as init() found it
    int   tp2_min_residents_ = 0; // of the layer with the fewest resident slots
    struct {                      // of the running layer, between its first wave and finish_tp2_one_w2()
        std::array<bool, kNumRoutedExperts>       hold{}; // cold experts that keep their slot
        std::vector<uint16_t>                     held;   // the same as a list
        std::vector<ds41::tp2::PrefillAdmitEntry> seeds;
        int                                       copies = 0;
        bool                                      cold = false; // the stream has read something for this layer
        bool                                      in_rows = false; // the waves ran W2 too, the output is in d_shared_out_
    } tp2_w2_layer_;
    bool  tp2_w2_short_ = false;  // a layer had no room, which the log tells once
    // DS41_PREFILL_W2_GROUP (include/ds41_prefill_w2_group.hpp), for the single W2 pass only.
    bool init_tp2_groups();
    void release_tp2_groups(bool preserve_gpu_bufs) noexcept;
    bool tp2_groups_for(int rows) const noexcept; // may a chunk of the single W2 pass sort its rows? Every rank finds the same
    // The same in the paired 32K layer of four ranks.
    void init_p32k_groups();
    void release_p32k_groups(bool preserve_gpu_bufs) noexcept;
    ds41::w2_group::Layout p32k_groups_for(const ds41::paired_32k::Paired32kChunkTransportPlan& c0,
                                           const ds41::paired_32k::Paired32kChunkTransportPlan& c1,
                                           const std::array<int, 4>& rows, bool disjoint_local_q) const noexcept;
    bool                   p32k_group_ready_   = false;
    void*                  d_p32k_group_mem_   = nullptr;
    int32_t*               h_p32k_group_saved_ = nullptr; // pinned [encoder layers], only for DS41_PROFILE_PREFILL
    ds41::w2_group::Tables p32k_group_tab_{};
    ds41::w2_group::Layout p32k_group_{}; // of the running pair
    bool tp2_launch_groups(int rows, const int32_t* d_num_active, std::string* err_out);
    void tp2_take_groups(int layer, Tp2PrefillChunk& chunk) noexcept; // or not, if the counts promise nothing
    bool     tp2_group_ready_ = false;
    void*    d_tp2_group_mem_ = nullptr;
    int32_t* h_tp2_group_bounds_ = nullptr; // pinned [3 * experts]
    ds41::w2_group::Tables tp2_group_tab_{};
    struct {                                // of the running layer
        bool                    on = false;
        bool                    counted = false; // the guard has the counts of the map
        ds41::w2_group::Halves  halves{};
    } tp2_group_;
    bool init_tp2_prefill_tma(const std::array<uint32_t, ds41::tp2::kNumLayers>& caps);
    bool init_tp2_join();
    // W2 tickets for the rows of one sweep. The chunks lie one after the other.
    int tp2_sweep_max_rows() const noexcept {
        return std::max({2, tp1_lm_subs_, share_max_parts_}) * cfg_.max_batch_tokens +
               (tp1_lm_tail_ ? ds41::tp1_lm::kDecoderTailRows : 0);
    }
    size_t tp2_ticket_words(int rows) const noexcept {
        return static_cast<size_t>(rows) * ds41::tp2_prefill_tma::kW2Bands;
    }

    bool tp2_decode_split_eligible(int M) const noexcept {
        return M > 0 && static_cast<uint32_t>(M) <= tp2_split_decode_row_limit();
    }

    // Waits until the proxy has answered the last decode step, so that the banks and slots are free for a prefill.
    bool tp2_drain_idle(std::string* err_out);
    bool tp2_finish_broken_pass(std::string* err_out);
    bool tp2_quiesce_decode(std::string* err_out);
    // Launches the promotions that an earlier layer has held back. `pass_ends`: whatever the layer at hand misses.
    bool tp2_promote_held(bool pass_ends, std::string* err_out);

    // Layer-major encoder, src/runtime/28c_tp1_layer_major.cuh.
    struct Tp1LmFrame { // what one chunk keeps while the others run
        __nv_bfloat16* h4_b      = nullptr;
        float*         moe_out   = nullptr;
        uint8_t*       engram    = nullptr; // rows of the chunk before this one, see tp1_lm::kEngramRaw
        uint8_t*       act_fp8   = nullptr;
        uint8_t*       act_scale = nullptr;
        int32_t*       topk      = nullptr;
        int32_t*       topk_n    = nullptr;
        int32_t*       eids      = nullptr;
        float*         rw        = nullptr;
        float*         hc_post   = nullptr;
        float*         hc_comb   = nullptr;
        float*         pre_mix   = nullptr;
        int32_t*       slot_ids  = nullptr;
        int32_t*       positions = nullptr;
    };
    struct Tp1LmBind;
    struct Tp1LmOps;
    std::array<uint32_t, kNumLayers> tp1_lm_lendable(int first_lender = ds41::tp1_lm::kLowestLender) const noexcept;
    const char* tp1_lm_reject_reason(const int32_t* slot_ids, const int32_t* positions, const ds41::tp1_lm::Group& group,
                                     const ForwardOutput* out, uint32_t prompt_total_len) const;
    bool tp1_lm_keep_expert_input(const uint8_t* d_act_fp8, const uint8_t* d_act_scale, int M, bool run_shared,
                                  std::string* err_out);
    // Frame of the chunk whose attention runs. forward_single_layer_impl() then stops in front of the routed experts.
    const Tp1LmFrame* tp1_lm_frame_ = nullptr;
    int      tp1_lm_layer_     = 0;    // its layer
    // The attention of `layer` starts from h4_b, moe_out, hc_post and hc_comb of the frame instead of d_h4_a_.
    bool     tp1_lm_one_pass(int layer, int rows) const noexcept;
    bool     tp1_lm_one_pass_  = false; // for the call that runs
    bool     tp1_lm_has_shared(int layer) const noexcept;
    int      tp1_lm_subs_      = 0;    // most chunks of one sweep, 0 = off
    bool     tp1_lm_tail_      = false; // DS41_TP1_LAYER_MAJOR_TAIL
    bool     tp1_lm_split() const noexcept { return weights_->world_size() > 1; } // the ranks share the rows of a chunk
    uint64_t tp1_lm_fallbacks_ = 0ULL;
    bool     tp1_lm_logged_    = false;

    // DS41_TP2_WS_LOAN: expert slots behind the heads of the scratch buffers, src/runtime/26c_tp2_ws_loan.cuh.
    bool plan_tp2_ws_loan(const std::array<uint32_t, kNumLayers>& caps, uint32_t total_slots, uint32_t loan,
                          ds41::tp2_budget::CapProfile profile, uint64_t stride, std::string* err_out);
    bool tp2_ws_claim(int rows, std::string* err_out);
    bool tp2_ws_take_back(uint64_t t0);
    bool tp2_ws_check();
    bool tp2_ws_sums(uint32_t n);
    uint64_t tp2_ws_sum(size_t i) const noexcept { return reinterpret_cast<uint64_t>(h_tp2_ws_ptrs_[2u * tp2_ws_slots_.size() + i]); }
    struct Tp2WsPass { // a pass with many rows: the workspace stays with it, also while a decode step runs inside
        ds41::tp2_ws::Owner& owner;
        const bool           large;
        Tp2WsPass(Ds41Tp4Runtime& rt, int rows) noexcept : owner(rt.tp2_ws_owner_), large(rows > owner.head_rows) { owner.large += large; }
        ~Tp2WsPass() { owner.large -= large; }
        Tp2WsPass(const Tp2WsPass&)            = delete;
        Tp2WsPass& operator=(const Tp2WsPass&) = delete;
    };
    ds41::tp2_ws::Mode                         tp2_ws_mode_ = ds41::tp2_ws::Mode::Off;
    ds41::tp2_ws::Owner                        tp2_ws_owner_{};
    std::vector<ds41::tp2_ws::Span>            tp2_ws_tails_;     // the scratch memory behind the heads, addresses
    std::vector<ds41::tp2_ws::Region>          tp2_ws_regions_;   // the slots in it
    std::vector<uint8_t*>                      tp2_ws_slots_;     // tp2_pool_backing_.loan_slots points into it
    std::vector<std::pair<uint16_t, uint64_t>> tp2_ws_seen_;      // expert and sum per slot, for Mode::Check
    uint8_t**                                  h_tp2_ws_ptrs_ = nullptr; // slots for the kernels, then their sums
    uint64_t                                   tp2_ws_returns_ = 0ULL;
    uint64_t                                   tp2_ws_checks_  = 0ULL;

    // Several prompts in one pass, src/runtime/28d_shared_prefill.cuh.
    struct ShareState;
    struct SharePart;
    struct ShareOps;
    const char* share_reject_reason(const std::vector<SharedPrefillPart>& parts) const;
    // Chunks of several prompts, or a DS41_TP1_LAYER_MAJOR group with its short last chunk.
    int share_most_parts() const noexcept {
        return std::max(share_max_parts_, tp1_lm_tail_ ? std::min(tp1_lm_subs_ + 1, ds41::shared_prefill::kMaxParts) : 0);
    }
    // Rows of d_h4_b_ to keep for a chunk of `rows` rows while its experts run. The sharded prefill does not use them.
    bool share_owns_h4b(int rows) const noexcept { return !sp_prefill_eligible_for_rows(rows); }
    // Called in front of the routed experts of `layer`. Returns when they are in `out`.
    bool share_wait_for_experts(int layer, const uint8_t* act_fp8, const uint8_t* act_scale, bool run_shared,
                                float* out, int M, std::string* err_out);
    // Whether run_nvme_offload_moe_routed() takes the decode path, which computes the routed experts at once.
    bool nvme_offload_takes_decode_split(int M, bool sp_active, bool force_prefill_kernels) const noexcept {
        return !sp_active && !force_prefill_kernels && tp2_decode_split_eligible(M);
    }
    SharePart* share_part_       = nullptr; // whose forward_tokens() runs now
    int        share_h4b_rows_   = 0;       // rows of d_h4_b_ that the current layer reads behind its experts, -1 = a shard
    int        share_max_parts_  = 0;       // most prompts of one pass, 0 = off
    uint64_t   share_passes_     = 0ULL;
    uint64_t   share_fallbacks_  = 0ULL;

    bool     nvme_offload_active_         = false;
    bool     tp2_decode_active_flag_     = false;
    bool     tp2_lm_handoff_l20_active_  = false;
    bool     tp2_pf_prestream_valid_     = false;
    int      tp2_pf_prestream_layer_     = -1;
    int      tp2_pf_prestream_bank_      = 0;
    ds41::tp2::PrefillBankHandle tp2_pf_prestream_handle_{};
    int      tp2_pf_end_layer_           = kNumLayers; // first layer the running prefill does not compute
    struct Tp2WaveTrace; // DS41_PREFILL_WAVE_TRACE, measurement only
    std::shared_ptr<Tp2WaveTrace> tp2_wave_trace_;
    void tp2_trace(char kind, int layer, int wave, int bank, int count, bool gpu) noexcept;
    enum class PfStage : int { Engram, MhcAttn, QkvA, QkvPath, Index, Flash, WoA, WoExchange, WoB, MhcFfn, Router, MoeExchange,
                               Unpack, Csr, Guess, SharedW1W3, SharedW2, Discard, ReduceScatter, MhcNext, WqB };
    // The end of a stage of an offload prefill layer, a mark 'm' of the wave trace.
    void tp2_trace_stage(PfStage stage, int layer) noexcept {
        if (nvme_offload_active_ && forward_is_prefill_) tp2_trace('m', layer, static_cast<int>(stage), 0, 0, true);
    }
    void tp2_trace_flush() noexcept;
    void tp2_trace_forget_events() noexcept;
    uint32_t tp2_overflow_staging_slots_ = 0u;
    uint64_t tp2_early_w13_used_         = 0;    // layers
    int      tp2_early_w13_rows_         = 0;    // DS41_PREFILL_EARLY_W13, scalar waves only
    bool     tp2_early_w13_chunk_        = false;
    int      tp2_few_guesses_rows_       = 0;    // DS41_PREFILL_FEW_GUESSES
    bool     tp2_few_guesses_chunk_      = false;
    int      tp2_seed_beside_rows_       = 0;    // DS41_PREFILL_SEED_BESIDE
    bool     tp2_seed_beside_chunk_      = false;
    uint32_t tp2_prefill_seed_max_       = 0u;   // experts per layer and sweep, 0 = off
    int      tp2_prefill_seed_rows_      = 128;  // from this many prompt rows on, set with the line above
    ds41::tp2_idle::IdleLoad tp2_idle_{};        // DS41_TP2_IDLE_LOAD, src/runtime/26d_tp2_idle_load.cuh
    uint64_t tp2_idle_loaded_            = 0ULL;
    uint64_t tp2_idle_pauses_            = 0ULL;
    uint32_t tp2_idle_bad_               = 0u;   // the GPU found a bad expert in the last piece
    uint64_t tp2_prefill_seed_tag_       = 0ULL;
    ds41::tp2::PrefillRoutingHistogram tp2_prefill_hist_{};
    ds41::tp2::NewChatRule tp2_new_chat_{}; // DS41_TP2_NEW_CHAT
    bool     tp2_alone_                  = false; // no other request, and the admission serial of this one
    uint64_t tp2_lone_id_                = 0ULL;
    int      tp2_experts_fd_          = -1;
    uint64_t tp2_residency_digest_u64_ = 0ULL;
    uint64_t tp2_step_id_             = 1ULL;
    int      tp2_partials_max_m_      = 0;
    uint32_t tp2_prefill_bank_slots_  = tp2_stage_a::kDefaultModeBPrefillBankSlots; // one bank of a wave sweep
    uint32_t tp2_prefill_own_slots_   = tp2_stage_a::kDefaultModeBPrefillBankSlots; // the part in tp2_prefill_bank_slabs_
    uint32_t tp2_staging_slots_       = tp2_stage_a::kDefaultModeAStagingSlots;
    ds41::tp2::PoolBackingMode                   tp2_pool_mode_ = ds41::tp2::PoolBackingMode::HybridCudaMallocHostNuma;
    std::array<uint8_t*, kNumLayers>             tp2_resident_cuda_ptrs_{};
    std::array<bool, kNumLayers>                 tp2_resident_from_carveout_{};
    ds41::gb10_carveout::Gb10DisplayCarveoutPool tp2_display_carveout_{};
    bool                                         tp2_carveout_probed_         = false;
    uint64_t                                     tp2_carveout_resident_bytes_ = 0ULL;
    std::vector<const void*>                     tp2_carveout_ptrs_;
    tp2_stage_a::Tp2EwmaTracker tp2_ewma_{};

    ds41::tp2::Ds41ExpbIndex tp2_expb_index_{};
    std::vector<uint64_t>    tp2_expb_byte_offsets_;
    std::vector<uint32_t>    tp2_expb_disk_slots_;
    std::array<std::array<ds41::tp2::Tp2HostNumaSlab, ds41::tp2::kMaxSlabsPerLayer>, kNumLayers> tp2_resident_slabs_{};
    ds41::tp2::Tp2HostNumaSlab tp2_staging_slab_{};
    std::array<ds41::tp2::Tp2HostNumaSlab, ds41::tp2::kPrefillScratchBanks> tp2_prefill_bank_slabs_{};
    ds41::tp2::Tp2HostNumaSlab tp2_pad_slab_{};
    ds41::router_pred::Config  tp2_router_pred_{};    // DS41_OFFLOAD_ROUTER_PRED*
    ds41::router_pred::RunKey  tp2_run_key_{};
    ds41::router_pred::GuessSwitch tp2_guess_switch_{};  // only with `by_misses`
    bool                       tp2_router_guesses_ = true; // in this decode pass
    bool                       tp2_step_decoded_   = false; // this step had a pass whose experts the directory looks up
    bool                       offload_doorbell_first_ = false; // DS41_OFFLOAD_DOORBELL_FIRST
    bool                       offload_doorbell_first_ran_ = false; // a pass has taken it, and the log says so
    ds41::cold_shield::Config  cold_shield_cfg_{};    // DS41_TP2_COLD_SHIELD*, off without the offload
    ds41::tp2::Tp2HostNumaSlab tp2_probation_slab_{}; // W13 bytes read ahead for the next layer
    std::vector<ds41::tp2::Tp2HostNumaSlab> tp2_writable_slabs_; // DS41_TP1_ROTATE_SLOTS
    ds41::tp2::DriveCells      tp2_drive_cells_{};
    ds41::tp2::Tp2ExpertCacheDir         tp2_cache_dir_{};
    ds41::tp2::NvmeArbiter               tp2_arbiter_{};
    ds41::tp2::Tp2NvmeUringEngine        tp2_uring_{};
    ds41::tp2::Tp2NvmeUringEngine        tp2_prefill_uring_{};
    ds41::tp2::Tp2NvmeProxy              tp2_proxy_{};
    uint32_t                             tp2_decode_doorbell_flags_ = ds41::tp2::kTp2DoorbellFlagNone;
    ds41::tp2::PrefillColdBankController tp2_prefill_ctrl_{};
    ds41::tp2::Tp2PoolBacking            tp2_pool_backing_{};

    // Mapped coherent GPU<->CPU doorbell, split slot pointer tables, and GPU watchdog fault latch (`cudaHostAllocMapped`)
    ds41::tp2::Tp2DoorbellAbi*     tp2_doorbell_host_   = nullptr;
    ds41::tp2::Tp2DoorbellAbi*     tp2_doorbell_dev_    = nullptr;
    ds41::tp2::Tp2SplitSlotTable*  tp2_slot_table_host_ = nullptr;
    ds41::tp2::Tp2SplitSlotTable*  tp2_slot_table_dev_  = nullptr;
    uint32_t*                      tp2_gpu_fault_host_  = nullptr; // [1]
    uint32_t*                      tp2_gpu_fault_dev_   = nullptr; // [1]

    // Device scratch buffers for TP=2 Split-MoE (decode + prefill cold bank)
    uint32_t*      d_tp2_work_ctrs_     = nullptr; // [12]: [0..3] hot/dec, [4..7] pf bank 0, [8..11] pf bank 1
    ds41::tp2_split_moe::Tp2CombineState* d_tp2_combine_ = nullptr; // [1]
    uint32_t*      d_tp2_strip_ctrs_    = nullptr; // [split_strips::kCounterWords], null without DS41_TP2_DECODE_STREAM
    uint64_t*      d_tp2_req_seq_       = nullptr; // [1]
    uint32_t*      d_tp2_wait_req_      = nullptr; // [1]
    uint32_t*      d_tp2_promo_barrier_ = nullptr; // [kTp2PromoCtrWords]
    ds41::tp2_split_moe::PromoOrders* d_tp2_promo_orders_ = nullptr; // [1]
    int32_t*       d_tp2_hot_ei_map_    = nullptr; // [384]
    int32_t*       d_tp2_cold_ei_map_   = nullptr; // [384]
    int32_t*       d_tp2_cold_eids_     = nullptr; // [384]
    int32_t*       d_tp2_num_hot_         = nullptr; // [1]
    int32_t*       d_tp2_num_cold_        = nullptr; // [1]
    int32_t*       d_tp2_num_misses_      = nullptr; // [kNumLayers] only the split writes it, DS41_GAP_L2PF reads it on s_aux_
    const uint8_t** d_tp2_hot_active_ptrs_  = nullptr; // [384] cudaMalloc device-resident active hot slot ptrs
    const uint8_t** d_tp2_cold_active_ptrs_ = nullptr; // [384] cudaMalloc device-resident active cold slot ptrs
    uint64_t*      d_tp2_step_id_dev_     = nullptr; // [1] cudaMalloc monotonic step_id (CUDA Graph safe!)
    uint8_t*       d_tp2_tok_cold_mask_   = nullptr; // [aligned(max_M, 4)]
    float*         d_tp2_partials_        = nullptr; // [tp2_partials_max_m_ * 6 * kHiddenSize]
    float*         d_tp2_pred_raw_        = nullptr; // [router_pred::raw_bytes()] next layer's router scores
    uint8_t*       d_tp2_pred_gate4_      = nullptr; // [guess_gate::kLayerBytes] per guessed layer, in order (DS41_OFFLOAD_ROUTER_PRED_GATE4)
    ds41::router_pred::Correction* d_tp2_pred_correction_ = nullptr; // DS41_OFFLOAD_ROUTER_PRED_LEARN
    int32_t*       h_tp2_pf_num_active_   = nullptr; // pinned [1]
    int32_t*       h_tp2_pf_active_exp_   = nullptr; // pinned [384]
    int32_t*       h_tp2_pf_expert_offs_  = nullptr; // pinned [385]
    int32_t*       h_tp2_pf_ei_map_       = nullptr; // pinned [3 * 384] ([0]=b0, [1]=b1, [2]=hot)
    int32_t*       h_tp2_pf_num_sub_      = nullptr; // pinned [2 * kTp2MaxWaveLaunches]: sweep [bank][launch]; sliced path [0]=b0, [1]=b1, [2]=hot_even, [3]=hot_odd
    int32_t*       d_tp2_pf_ei_map_     = nullptr; // [2 * 384]
    int32_t*       d_tp2_pf_num_sub_    = nullptr; // [2]
    const uint8_t** h_tp2_pf_slot_ptrs_ = nullptr; // pinned [2 * 384]
    const uint8_t** d_tp2_pf_slot_ptrs_ = nullptr; // [2 * 384]
    cudaEvent_t    tp2_pf_bank_ev_[2]   = {nullptr, nullptr}; // last use of a bank and of its tables
    cudaEvent_t    tp2_promo_ev_[4]     = {nullptr, nullptr, nullptr, nullptr}; // fork and join of s_aux_ in decode, join of s_promo_, fork of the cold experts; captured by graphs, so never a bank event
    cudaStream_t   s_promo_             = nullptr; // for the two switches below
    bool           tp2_promo_late_      = false;   // DS41_TP2_PROMO_STREAM: s_promo_ has the promotions of a layer, up to the split of the next one
    bool           tp2_cold_beside_     = false;   // DS41_TP2_COLD_BESIDE: s_promo_ has the cold experts of a layer, up to its combine
    bool           tp2_promo_open_      = false;   // stream_ has not waited for the last work on s_promo_ yet
    int            tp2_promo_in_wait_   = 0;       // DS41_TP2_PROMO_IN_WAIT
    bool           tp2_rotate_idle_     = false;
    bool           tp2_pass_open_       = false;   // ... and a decode pass has begun and not reached its end
    bool           link_guard_          = false;
    int            tp2_engram_in_wait_  = 0;       // DS41_TP2_ENGRAM_IN_WAIT
    bool           tp2_combine_tx_      = false;   // DS41_TP2_COMBINE_TX

    // DS41_TP2_PREFILL_TMA: the tensor maps of every expert slot and the tables of the two banks
    bool                                               tp2_pf_tma_ready_ = false;
    ds41::tp2_prefill_tma::SlotIndex                   tp2_pf_slot_index_{};
    std::vector<ds41::tp2_prefill_tma::TensorMapBytes> tp2_pf_slot_maps_;           // W1 and W3 of slot i at 2i, 2i + 1
    std::vector<ds41::tp2_prefill_tma::TensorMapBytes> tp2_pf_pipe_maps_;           // the same for DS41_TP2_PREFILL_PIPE, empty = off
    bool                                               tp2_pf_pipe_ = false;        // this sweep uses them
    ds41::tp2_prefill_tma::WaveTable*                  h_tp2_pf_tma_     = nullptr; // pinned [2]
    ds41::tp2_prefill_tma::WaveTable*                  d_tp2_pf_tma_     = nullptr; // [2]
    bool                                               tp2_w2_one_fence_ = false;   // DS41_W2_ONE_FENCE
    bool                                               tp2_w2_hints_     = false;   // DS41_TP2_PREFILL_W2_HINTS
    uint32_t*      d_tp2_pf_ticket_     = nullptr; // [tp2_ticket_words(tp2_sweep_max_rows())]

    // DS41_PREFILL_JOIN_CHUNKS: one CSR over all chunks of a sweep
    bool             tp2_join_on_       = false;
    bool             tp1_block_w2_      = false;
    Tp2PrefillChunk  tp2_join_{};                 // its tables
    ds41::tp2_prefill_tma::JoinedRows tp2_join_rows_{};
    int32_t*         h_tp2_join_tab_    = nullptr; // pinned: active experts, offsets, then JoinFirst
    int32_t*         d_tp2_join_tab_    = nullptr;
    int32_t*         d_tp2_join_expert_rows_ = nullptr; // [tp2_sweep_max_rows() * 6]
    float*           d_tp2_join_pair_rw_     = nullptr;
    uint8_t*         d_tp2_join_pair_slot_   = nullptr;

    // DS41_PREFILL_COPY_COLD: slots borrowed with the layer-major frames, or from scratch for one shared sweep.
    ds41::tp2_ws::Span    tp2_shared_copy_range_{};
    uint64_t              tp2_shared_copy_slots_ = 0; // 0: DS41_PREFILL_SHARED_COPY has no effect
    uint64_t              tp2_shared_copies_     = 0; // experts copied there
    int                   tp2_sp_scratch_        = 0; // DS41_TP2_SP_SCRATCH as agreed; 1 if 2 finds no slot
    int                   tp2_copy_slots_ = 0;
    std::vector<uint8_t*> tp2_copy_refs_;
};

// Lightweight debug/unit-test wrappers around the runtime's exact MXFP8 linear kernels
// (used by `tests/test_sharded_reads.cu` for real-pack 0-ULP parity & microbenchmarks).
void debug_act_quant_mxfp8(
    const __nv_bfloat16* d_x_bf16,
    uint8_t* d_act_fp8,
    uint8_t* d_act_scale,
    int M, int K,
    cudaStream_t stream
);
cudaError_t debug_linear_fp8_prequant(
    const uint8_t* d_act_fp8,
    const uint8_t* d_act_scale,
    const Fp8WeightView& w,
    void* d_out,
    bool out_bf16,
    int M, int N, int K,
    int w_row_off, int w_col_off,
    cudaStream_t stream
);

// Wave 1: Direct 0-ULP GPU verification hooks for cert_int8 M <= 64 and fused router M <= 8
bool debug_verify_cert_int8_wide_parity_gpu(
    int M,
    int V_local,
    float temperature,
    double* out_cert_ms = nullptr,
    double* out_bf16_ms = nullptr,
    std::string* err_out = nullptr
);

// Exhaustive 0-ULP GPU verification + cold-L2 GB10 benchmark hook
//   mode: 0 = Legacy Baseline (scalar uint2 + unpruned FP64 Gumbel)
//         1 = Stage 17C-1 (TC-INT8 + Integer-Philox LUT)
//         2 = Stage 17C-2A (Split-Nibble hi4 82.7 MB -> Direct BF16)
//         3 = Stage 17C-2B (Split-Nibble hi4 82.7 MB -> lo4 refine -> BF16)
//   dist_kind: 0 = sharp (code-like), 1 = realistic prose, 2 = flat, 3 = exact_tie
struct P17cCertBenchStats {
    double p50_ms       = 0.0;
    double p95_ms       = 0.0;
    double bf16_p50_ms  = 0.0;
    int    n_surv_stage1 = 0;
    int    n_surv_stage2 = 0;
    int    pass1_variant = 0; // 0=legacy/gemv, 1=m16_fused, 2=m32_fused, 3=wide48, 4=wide64, 5=wide96, 6=split_hi4, 7=two_pass
    bool   graph_ok     = false;
};
bool debug_verify_p17c_cert_head_gpu(
    int M,
    int V_local,
    float temperature,
    int mode,
    int dist_kind,
    int surv_cap_override,
    bool run_bench_cold_l2,
    bool test_cuda_graph,
    P17cCertBenchStats* out_stats = nullptr,
    std::string* err_out = nullptr
);
bool debug_verify_fused_router_m8_parity_gpu(
    int M,
    std::string* err_out = nullptr
);

extern thread_local bool (*prewarm_prefill_resources)(Ds41Tp4Runtime&, std::string*);

} // namespace ds41::runtime

#endif // DS41_TP4_RUNTIME_HOST_TP2_ONLY
