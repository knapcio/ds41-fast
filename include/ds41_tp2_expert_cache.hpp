#pragma once

// ============================================================================
// ds41_tp2_expert_cache.hpp — Deterministic Lockstep TP=2 Expert Cache Directory,
//                             Hybrid Pool Layout & Elastic KV-Loan Manager
//
// Design invariants:
//   - Zero cross-rank RDMA traffic: both TP=2 ranks receive identical canonical
//     top-6 router IDs and run identical integer/deterministic directory updates.
//   - Supports non-uniform per-layer capacities cap[0..39] (up to 384/384),
//     configurable pin floor (0..384, supporting both pin=0 and pin~30%), and
//     selectable LRU vs fixed-point Decaying-LFU (hl=32, pure integer Q24.8).
//   - Supports both GB10 memory backing modes:
//       * Mode A (HybridCudaMallocHostNuma, recommended): hot resident slabs in
//         cudaMalloc (full GPU L2 bandwidth) + cold demand staging ring, prefill
//         scratch banks, and doorbell in HOST_NUMA VMM (direct O_DIRECT
//         io_uring READ_FIXED + async D2D promotion).
//       * Mode B (DirectHostNumaVmm, A/B mode): HOST_NUMA VMM sub-slabs of at
//         most 1,008 MiB (504 x 2 MiB hugepages, strictly below Linux's 1 GiB
//         IORING_REGISTER_BUFFERS limit): 4 x 112 slots/layer at 9 MiB (W=2),
//         7 x 56 slots/layer at 18 MiB (W=1).
//   - Prefill classification is const and never changes the decode directory. The
//     one change a prefill makes is the residency seed (DS41_TP2_PREFILL_SEED): the
//     cold experts that the prompt uses most replace residents that it uses less.
//   - Full uncompressed startup residency agreement & 64-bit FNV-1a digest.
//   - Batch capacity guard (M * 6 <= min_layer_cap) signaling scratch sub-pass
//     fallback for wide batches (M > min_layer_cap / 6).
//   - Atomic all-layer Elastic Idle-KV Loan expand_layer_caps() /
//     reclaim_loaned_slots() with zero dangling pointers.
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp2_experts_format.hpp"
#include "ds41_tp2_memory_budget.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

namespace ds41::tp2 {

// Outer-shareable DMA coherence fence ensuring host writes (NVMe DMA or slot_table
// invalidations/publications) into HOST_NUMA unified memory are globally visible to
// GPU consumers across Grace-Blackwell C2C before atomic publish or VMM unmap.
inline void host_to_gpu_dma_fence() noexcept {
#if defined(__aarch64__)
    asm volatile("dmb osh" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

// ============================================================================
// Exact TP=2 DeepSeek-V4.1-Flash-1214 Geometry & 9.000 MiB Aligned Expert Blob
// (Single source of truth imported from ds41_tp2_experts_format.hpp!)
// ============================================================================

inline constexpr uint32_t kNumLayers        = kExpbMaxLayers;                                 // 40
inline constexpr uint32_t kNumExperts       = kExpbMaxExperts;                                // 384
inline constexpr uint32_t kTopK             = static_cast<uint32_t>(ds41::kTopK);             // 6
inline constexpr uint32_t kBitmapWords      = (kNumExperts + 63u) / 64u;                      // 6 (6*64=384 exact)
inline constexpr uint32_t kWorldSizeTp2     = 2u;
inline constexpr uint32_t kHiddenSize       = kExpbTp2HiddenSize;                             // 5120
inline constexpr uint32_t kInterRank        = kExpbTp2InterRank;                              // 1152

static_assert(kNumLayers == 40u, "TP=2 cache expects 40 MoE layers");
static_assert(kNumExperts == 384u, "TP=2 cache expects 384 routed experts per layer");
static_assert(kBitmapWords * 64u == kNumExperts, "Bitmap words must cover kNumExperts exactly");
static_assert(kInterRank == 1152u, "TP=2 I_rank must be 1152");

// Contiguous single-base-pointer TP=2 Role-Major W13/W2 routed expert blob (from ds41_tp2_experts_format.hpp):
//   W13 (6.000 MiB = 48 x 128 KiB): [w1.weight, w3.weight, w1.scale, w3.scale, 24 KiB zero pad]
//   W2  (3.000 MiB = 24 x 128 KiB): [w2.weight, w2.scale, 12 KiB zero tail pad]
// Padded to 9.000 MiB = 9,437,184 B = 72 x 128 KiB = 9 x 8 mod-8 exact!
inline constexpr uint64_t kExpertW1Bytes    = kExpbTp2W1Bytes;         // 2,949,120 B
inline constexpr uint64_t kExpertW3Bytes    = kExpbTp2W3Bytes;         // 2,949,120 B
inline constexpr uint64_t kExpertW2Bytes    = kExpbTp2W2Bytes;         // 2,949,120 B
inline constexpr uint64_t kExpertS1Bytes    = kExpbTp2S1Bytes;         //   184,320 B
inline constexpr uint64_t kExpertS3Bytes    = kExpbTp2S3Bytes;         //   184,320 B
inline constexpr uint64_t kExpertS2Bytes    = kExpbTp2S2Bytes;         //   184,320 B

inline constexpr uint64_t kOffW1Weight      = kExpbTp2OffW1Weight;
inline constexpr uint64_t kOffW3Weight      = kExpbTp2OffW3Weight;
inline constexpr uint64_t kOffW2Weight      = kExpbTp2OffW2Weight;
inline constexpr uint64_t kOffW1Scale       = kExpbTp2OffW1Scale;
inline constexpr uint64_t kOffW3Scale       = kExpbTp2OffW3Scale;
inline constexpr uint64_t kOffW2Scale       = kExpbTp2OffW2Scale;
inline constexpr uint64_t kExpertRawBytes   = kExpbTp2PayloadBytes;    // 9,424,896 B (Role-Major payload)
inline constexpr uint64_t kExpertSlotBytes  = kExpbTp2BlobStrideBytes; // 9,437,184 B (9.000 MiB)
inline constexpr uint64_t kExpertPadBytes   = kExpbTp2TailPadBytes;    //    12,288 B

inline constexpr uint32_t kPageBytes        = kExpbPageBytes;
inline constexpr uint32_t kTmaAlignBytes    = kExpbTmaAlignBytes;
inline constexpr uint32_t kMdtsBytes        = kExpbMdtsBytes;          // 128 KiB GB10 hardware max_hw_sectors_kb
inline constexpr uint32_t kIrqModulus       = kExpbIrqModulus;         // Gen4 NVMe mod-8 IRQ coalescing alignment
inline constexpr uint32_t kExpertMdtsChunks = static_cast<uint32_t>(kExpertSlotBytes / kMdtsBytes); // 72

static_assert(kExpertRawBytes == 9424896ULL, "TP=2 Role-Major expert payload byte size mismatch");
static_assert(kExpertPadBytes == 12288ULL, "TP=2 Role-Major expert tail pad byte size mismatch");
static_assert(kOffW1Weight % kTmaAlignBytes == 0ULL &&
              kOffW3Weight % kTmaAlignBytes == 0ULL &&
              kOffW2Weight % kTmaAlignBytes == 0ULL,
              "All MXFP4 weight matrices must be 64 KiB TMA aligned");
static_assert(kOffW1Scale % kPageBytes == 0ULL &&
              kOffW3Scale % kPageBytes == 0ULL &&
              kOffW2Scale % kPageBytes == 0ULL,
              "All scale tables must be 4 KiB aligned");
static_assert(kExpertSlotBytes % kMdtsBytes == 0ULL,
              "Expert slot size must be an exact 128 KiB MDTS multiple");
static_assert(kExpertMdtsChunks == 72u && (kExpertMdtsChunks % kIrqModulus) == 0u,
              "9.000 MiB expert must split into 72 x 128 KiB = 9 x 8 mod-8 SQEs");

// Linux IORING_REGISTER_BUFFERS 1 GiB per-iovec cap -> 1,008 MiB slabs. The split follows from the slot stride
// (ds41::tp::expert_slab_layout); the constants below are the TP=2 (9 MiB) case.
using ds41::tp::ExpertSlabLayout;
using ds41::tp::expert_slab_layout;
inline constexpr uint32_t kMaxSlabsPerLayer      = ds41::tp::kOffloadMaxSlabsPerLayer; // 7: storage bound for every stride
inline constexpr uint64_t kMaxRegisteredBufBytes = 1ULL << 30; // 1 GiB
inline constexpr uint64_t kVmmHugepageBytes      = 2ULL << 20; // 2 MiB
inline constexpr uint32_t kSlabSplitSlots        = expert_slab_layout(kExpertSlotBytes).split_slots;     // 112 * 9 MiB = 1,008 MiB
inline constexpr uint32_t kSlabsPerLayer         = expert_slab_layout(kExpertSlotBytes).slabs_per_layer; // 4 * 112 = 448 >= 384
inline constexpr uint32_t kLayerSlabBufCount     = kNumLayers * kSlabsPerLayer; // 160

static_assert(kSlabSplitSlots == 112u && kSlabsPerLayer == 4u, "TP=2 slab split must stay 4 x 112 slots");
static_assert(uint64_t(kSlabSplitSlots) * kExpertSlotBytes < kMaxRegisteredBufBytes,
              "Per-slab byte size must stay strictly below Linux 1 GiB IORING_REGISTER_BUFFERS cap");
static_assert((uint64_t(kSlabSplitSlots) * kExpertSlotBytes) % kVmmHugepageBytes == 0ULL,
              "Per-slab byte size must be an exact multiple of 2 MiB VMM hugepages");
static_assert(kSlabsPerLayer * kSlabSplitSlots >= kNumExperts,
              "4 sub-slabs per layer must cover up to 384/384 resident experts");

inline constexpr uint16_t kInvalidExpert = 0xFFFFu;
inline constexpr int32_t  kNotResident   = -1;

enum class PoolBackingMode : uint8_t {
    // Mode A (Recommended Hybrid): hot resident pool in cudaMalloc (1,453 GB/s L2) +
    // cold demand staging ring, double-buffered prefill scratch banks & doorbell in
    // CU_MEM_LOCATION_TYPE_HOST_NUMA VMM (direct O_DIRECT io_uring READ_FIXED + async D2D promote).
    HybridCudaMallocHostNuma = 0u,
    // Mode B (Direct-to-VMM A/B mode): HOST_NUMA VMM sub-slabs of at most 1,008 MiB
    // (4 x 112 slots at 9 MiB, 7 x 56 slots at 18 MiB) with zero-copy direct-to-victim READ_FIXED.
    DirectHostNumaVmm        = 1u,
};

enum class EvictionPolicy : uint8_t {
    Lru          = 0u,
    DecayingLfu  = 1u,
    CoRouted     = 2u, // CoRoutingStats below
    CoRoutedNext = 3u, // the same score from pairs that look forward in time, see CoRoutingStats
};

inline constexpr bool is_co_routed(EvictionPolicy policy) noexcept {
    return policy == EvictionPolicy::CoRouted || policy == EvictionPolicy::CoRoutedNext;
}

// DS41_TP2_EVICTION, the same value on both ranks (the policy is part of the startup digest).
// False for an unknown name, so a typo stops the boot instead of picking a policy silently.
// Default: CoRoutedNext at W=1 and CoRouted at W=2. Against the LFU, CoRouted measured 6 to 9 % faster at W=1. W=2 keeps twice
// the experts in RAM, and there it measured 0.8 % faster for prose, 1.2 % for code and the same for structured text.
inline constexpr EvictionPolicy default_offload_eviction(int world_size) noexcept {
    return world_size == 1 ? EvictionPolicy::CoRoutedNext : world_size == 2 ? EvictionPolicy::CoRouted : EvictionPolicy::DecayingLfu;
}

inline bool parse_eviction_policy(const char* name, int world_size, EvictionPolicy& out) noexcept {
    out = default_offload_eviction(world_size);
    if (name == nullptr || name[0] == '\0') return true;
    if (std::strcmp(name, "lfu") == 0) {
        out = EvictionPolicy::DecayingLfu;
        return true;
    }
    if (std::strcmp(name, "corouted") == 0) {
        out = EvictionPolicy::CoRouted;
        return true;
    }
    if (std::strcmp(name, "corouted-next") == 0) {
        out = EvictionPolicy::CoRoutedNext;
        return true;
    }
    return false;
}

inline constexpr const char* eviction_policy_name(EvictionPolicy policy) noexcept {
    return policy == EvictionPolicy::CoRouted ? "corouted" : policy == EvictionPolicy::CoRoutedNext ? "corouted-next" :
           policy == EvictionPolicy::Lru ? "lru" : "lfu";
}

// Mode B address of a slot: sub-slab, byte offset inside it, and the registered buffer index (slabs are registered
// layer by layer). The stride is a required argument, because the split differs between 9 MiB and 18 MiB slots.
inline constexpr uint32_t slot_sub_slab(uint32_t slot, uint64_t slot_bytes) noexcept {
    return expert_slab_layout(slot_bytes).sub_slab(slot);
}

inline constexpr uint64_t slot_offset_in_slab(uint32_t slot, uint64_t slot_bytes) noexcept {
    return static_cast<uint64_t>(expert_slab_layout(slot_bytes).slot_in_slab(slot)) * slot_bytes;
}

inline constexpr uint32_t direct_vmm_buf_index(uint32_t layer, uint32_t slot, uint64_t slot_bytes) noexcept {
    return layer * expert_slab_layout(slot_bytes).slabs_per_layer + slot_sub_slab(slot, slot_bytes);
}

// Average cap of the standalone planners and of a default-constructed cache config. The runtime never uses it: it
// passes explicit layer caps, planned from NvmeOffloadSpec::default_avg_cap or DS41_TP2_AVG_CAP.
inline constexpr uint32_t kCalibratedBaseAvgCap = 265u;
inline constexpr uint32_t kDefaultMinLayerFloor = ds41::tp2_budget::kTp2MinLayerCap; // 192 (M <= 32 single-pass)

namespace detail {
inline constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
inline constexpr uint64_t kFnvPrime  = 1099511628211ULL;

inline constexpr uint64_t fnv_mix_u64(uint64_t h, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (8 * i)) & 0xFFULL;
        h *= kFnvPrime;
    }
    return h;
}

inline constexpr uint64_t fnv_mix_u32(uint64_t h, uint32_t v) noexcept {
    for (int i = 0; i < 4; ++i) {
        h ^= (v >> (8 * i)) & 0xFFULL;
        h *= kFnvPrime;
    }
    return h;
}

inline constexpr uint64_t fnv_mix_u16(uint64_t h, uint16_t v) noexcept {
    h ^= static_cast<uint64_t>(v & 0xFFu);
    h *= kFnvPrime;
    h ^= static_cast<uint64_t>((v >> 8) & 0xFFu);
    h *= kFnvPrime;
    return h;
}

inline constexpr uint64_t fnv_mix_u8(uint64_t h, uint8_t v) noexcept {
    h ^= static_cast<uint64_t>(v);
    h *= kFnvPrime;
    return h;
}
} // namespace detail

// ============================================================================
// Canonical Per-Layer Capacity & Pin Floor Computation
// (Consumes the single canonical ds41::tp2_budget::compute_nonuniform_layer_caps!)
// ============================================================================

inline void compute_layer_caps(
    uint32_t avg_cap,
    bool nonuniform,
    std::array<uint32_t, kNumLayers>& out_caps,
    uint32_t& out_min_cap,
    uint32_t& out_max_cap,
    uint32_t min_floor_req = kDefaultMinLayerFloor
) noexcept {
    const uint32_t clamped_avg = std::clamp<uint32_t>(avg_cap, 1u, kNumExperts);
    if (!nonuniform) {
        out_caps.fill(clamped_avg);
        out_min_cap = clamped_avg;
        out_max_cap = clamped_avg;
        return;
    }

    const uint32_t min_floor   = std::clamp<uint32_t>(std::min<uint32_t>(min_floor_req, clamped_avg), 1u, kNumExperts);
    const uint32_t total_slots = clamped_avg * kNumLayers;
    const auto weights = ds41::tp2_budget::default_1214_entropy_weights();
    if (!ds41::tp2_budget::compute_nonuniform_layer_caps(total_slots, weights, out_caps, min_floor)) {
        out_caps.fill(clamped_avg);
    }

    uint32_t mn = kNumExperts;
    uint32_t mx = 0u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        if (out_caps[l] < mn) mn = out_caps[l];
        if (out_caps[l] > mx) mx = out_caps[l];
    }
    out_min_cap = mn;
    out_max_cap = mx;
}

// Compute per-layer pin floor in [0..384].
// - If pin_ratio_pct > 0 (and explicit_pin == UINT32_MAX), computes floor(cap[L] * pct / 100)
//   clamped to leave >= min_dyn_headroom dynamic slots when cap[L] < kNumExperts.
// - If explicit_pin != UINT32_MAX, clamps explicit_pin cleanly to [0..cap[L]] (allowing
//   exact pin=0 all-dynamic, pin~30%, or pin=384 on fully resident layers).
inline void compute_layer_pins(
    const std::array<uint32_t, kNumLayers>& layer_caps,
    uint32_t explicit_pin,
    uint32_t pin_ratio_pct,
    uint32_t min_dyn_headroom,
    std::array<uint32_t, kNumLayers>& out_pins,
    uint32_t& out_min_pin,
    uint32_t& out_max_pin
) noexcept {
    uint32_t mn = kNumExperts;
    uint32_t mx = 0u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const uint32_t cap = std::min<uint32_t>(layer_caps[l], kNumExperts);
        uint32_t p = 0u;
        if (explicit_pin != std::numeric_limits<uint32_t>::max()) {
            p = std::min<uint32_t>(explicit_pin, cap);
            if (cap < kNumExperts && min_dyn_headroom > 0u) {
                const uint32_t safe_max = (cap > min_dyn_headroom) ? (cap - min_dyn_headroom) : 0u;
                p = std::min<uint32_t>(p, safe_max);
            }
        } else if (pin_ratio_pct > 0u) {
            const uint32_t pct = std::min<uint32_t>(pin_ratio_pct, 100u);
            p = (cap * pct) / 100u;
            if (cap < kNumExperts && min_dyn_headroom > 0u) {
                const uint32_t safe_max = (cap > min_dyn_headroom) ? (cap - min_dyn_headroom) : 0u;
                p = std::min<uint32_t>(p, safe_max);
            }
        }
        out_pins[l] = p;
        if (p < mn) mn = p;
        if (p > mx) mx = p;
    }
    out_min_pin = mn;
    out_max_pin = mx;
}

// ============================================================================
// Atomic Hotset Order Loader (Prevents Half-Mutated Duplicate-Slot Corruption)
// ============================================================================

using LayerOrderTable = std::array<std::array<uint16_t, kNumExperts>, kNumLayers>;

inline LayerOrderTable make_identity_order() noexcept {
    LayerOrderTable order{};
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            order[l][e] = static_cast<uint16_t>(e);
        }
    }
    return order;
}

inline bool validate_order_table(const LayerOrderTable& order) noexcept {
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        std::array<uint8_t, kNumExperts> seen{};
        for (uint32_t s = 0u; s < kNumExperts; ++s) {
            const uint16_t e = order[l][s];
            if (e >= kNumExperts || seen[e] != 0u) return false;
            seen[e] = 1u;
        }
    }
    return true;
}

// Extracts a full 40x384 LayerOrderTable directly from a canonical parsed `DS41EXPB` v1 index.
// Atomic: validates into a temporary table and swaps into `out_order` ONLY on 100% success.
inline bool extract_layer_order_from_expb(const Ds41ExpbIndex& expb_idx, LayerOrderTable& out_order) noexcept {
    if (!expb_idx.valid() ||
        expb_idx.hdr.num_layers != kNumLayers ||
        expb_idx.hdr.experts_per_layer != kNumExperts) {
        return false;
    }
    LayerOrderTable tmp{};
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        if (!expb_idx.has_layer[l]) return false;
        std::array<uint8_t, kNumExperts> seen{};
        for (uint32_t s = 0u; s < kNumExperts; ++s) {
            const uint16_t e = expb_idx.eid_of_disk_slot[l][s];
            if (e >= kNumExperts || seen[e] != 0u) return false;
            seen[e] = 1u;
            tmp[l][s] = e;
        }
    }
    out_order = tmp;
    return true;
}

// Loads a 40x384 LayerOrderTable atomically directly from a canonical `DS41EXPB` v1 file.
// Leaves `out_order` untouched on any header, bijection, `order_sha256`, or file error!
inline bool load_expb_order_atomic(
    const std::string& expb_path,
    LayerOrderTable& out_order,
    const ExpbValidateOptions& opts = ExpbValidateOptions{},
    std::string* err_out = nullptr
) {
    Ds41ExpbIndex idx;
    if (!load_expb_index(expb_path, idx, opts, err_out)) return false;
    return extract_layer_order_from_expb(idx, out_order);
}

// ============================================================================
// Full Uncompressed Startup Residency Agreement (Zero Hash-Collision Gaps)
// ============================================================================

struct Tp2ResidencyAgreement {
    uint32_t version           = 2u;
    uint32_t world_size        = kWorldSizeTp2;
    uint32_t num_layers        = kNumLayers;
    uint32_t num_experts       = kNumExperts;
    uint32_t avg_cap           = kCalibratedBaseAvgCap;
    uint32_t min_layer_cap     = 0u;
    uint32_t max_layer_cap     = 0u;
    uint32_t prefill_chunk_m   = 16384u;
    uint32_t slab_split_slots  = kSlabSplitSlots;
    // These decide which misses are admitted and which batches run the split decode path that updates the cache.
    uint32_t staging_slots      = 0u;
    uint32_t overflow_slots     = 0u;
    uint32_t prefill_bank_slots = 0u;
    uint64_t expert_slot_bytes = kExpertSlotBytes;
    uint8_t  nonuniform_caps   = 1u;
    uint8_t  eviction_policy   = static_cast<uint8_t>(EvictionPolicy::DecayingLfu);
    uint8_t  backing_mode      = static_cast<uint8_t>(PoolBackingMode::HybridCudaMallocHostNuma);
    uint8_t  reserved          = 0u;
    uint64_t boot_meta_digest  = 0ULL;
    uint64_t order_digest      = 0ULL;
    std::array<uint16_t, kNumLayers> layer_cap{};
    std::array<uint16_t, kNumLayers> layer_pin{};
};

inline uint64_t compute_residency_agreement_digest(const Tp2ResidencyAgreement& a) noexcept {
    uint64_t h = detail::kFnvOffset;
    h = detail::fnv_mix_u64(h, 0x3145525032505444ULL); // "DTP2PRE1"
    h = detail::fnv_mix_u32(h, a.version);
    h = detail::fnv_mix_u32(h, a.world_size);
    h = detail::fnv_mix_u32(h, a.num_layers);
    h = detail::fnv_mix_u32(h, a.num_experts);
    h = detail::fnv_mix_u32(h, a.avg_cap);
    h = detail::fnv_mix_u32(h, a.min_layer_cap);
    h = detail::fnv_mix_u32(h, a.max_layer_cap);
    h = detail::fnv_mix_u32(h, a.prefill_chunk_m);
    h = detail::fnv_mix_u32(h, a.slab_split_slots);
    h = detail::fnv_mix_u32(h, a.staging_slots);
    h = detail::fnv_mix_u32(h, a.overflow_slots);
    h = detail::fnv_mix_u32(h, a.prefill_bank_slots);
    h = detail::fnv_mix_u64(h, a.expert_slot_bytes);
    h = detail::fnv_mix_u8(h, a.nonuniform_caps);
    h = detail::fnv_mix_u8(h, a.eviction_policy);
    h = detail::fnv_mix_u8(h, a.backing_mode);
    h = detail::fnv_mix_u8(h, a.reserved);
    h = detail::fnv_mix_u64(h, a.boot_meta_digest);
    h = detail::fnv_mix_u64(h, a.order_digest);
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        h = detail::fnv_mix_u16(h, a.layer_cap[l]);
        h = detail::fnv_mix_u16(h, a.layer_pin[l]);
    }
    return h ? h : 0x3145525032505444ULL;
}

inline bool verify_residency_agreement(
    const Tp2ResidencyAgreement& r0,
    const Tp2ResidencyAgreement& r1,
    std::string* err_out = nullptr
) {
    if (err_out) err_out->clear();
    auto fail = [&](const char* field, uint64_t v0, uint64_t v1) -> bool {
        if (err_out) {
            char buf[192];
            std::snprintf(buf, sizeof(buf),
                          "tp2 residency agreement mismatch on %s (rank0=%llu, rank1=%llu)",
                          field,
                          static_cast<unsigned long long>(v0),
                          static_cast<unsigned long long>(v1));
            *err_out = buf;
        }
        return false;
    };
    if (r0.version != r1.version)                     return fail("version", r0.version, r1.version);
    if (r0.world_size != r1.world_size)               return fail("world_size", r0.world_size, r1.world_size);
    if (r0.num_layers != r1.num_layers)               return fail("num_layers", r0.num_layers, r1.num_layers);
    if (r0.num_experts != r1.num_experts)             return fail("num_experts", r0.num_experts, r1.num_experts);
    if (r0.avg_cap != r1.avg_cap)                     return fail("avg_cap", r0.avg_cap, r1.avg_cap);
    if (r0.min_layer_cap != r1.min_layer_cap)         return fail("min_layer_cap", r0.min_layer_cap, r1.min_layer_cap);
    if (r0.max_layer_cap != r1.max_layer_cap)         return fail("max_layer_cap", r0.max_layer_cap, r1.max_layer_cap);
    if (r0.prefill_chunk_m != r1.prefill_chunk_m)     return fail("prefill_chunk_m", r0.prefill_chunk_m, r1.prefill_chunk_m);
    if (r0.slab_split_slots != r1.slab_split_slots)   return fail("slab_split_slots", r0.slab_split_slots, r1.slab_split_slots);
    if (r0.staging_slots != r1.staging_slots)         return fail("staging_slots", r0.staging_slots, r1.staging_slots);
    if (r0.overflow_slots != r1.overflow_slots)       return fail("overflow_slots", r0.overflow_slots, r1.overflow_slots);
    if (r0.prefill_bank_slots != r1.prefill_bank_slots) {
        return fail("prefill_bank_slots", r0.prefill_bank_slots, r1.prefill_bank_slots);
    }
    if (r0.expert_slot_bytes != r1.expert_slot_bytes) return fail("expert_slot_bytes", r0.expert_slot_bytes, r1.expert_slot_bytes);
    if (r0.nonuniform_caps != r1.nonuniform_caps)     return fail("nonuniform_caps", r0.nonuniform_caps, r1.nonuniform_caps);
    if (r0.eviction_policy != r1.eviction_policy)     return fail("eviction_policy", r0.eviction_policy, r1.eviction_policy);
    if (r0.backing_mode != r1.backing_mode)           return fail("backing_mode", r0.backing_mode, r1.backing_mode);
    if (r0.reserved != r1.reserved)                   return fail("reserved", r0.reserved, r1.reserved);
    if (r0.boot_meta_digest != r1.boot_meta_digest)   return fail("boot_meta_digest", r0.boot_meta_digest, r1.boot_meta_digest);
    if (r0.order_digest != r1.order_digest)           return fail("order_digest", r0.order_digest, r1.order_digest);
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        if (r0.layer_cap[l] != r1.layer_cap[l]) {
            char fld[48];
            std::snprintf(fld, sizeof(fld), "layer_cap[%u]", l);
            return fail(fld, r0.layer_cap[l], r1.layer_cap[l]);
        }
        if (r0.layer_pin[l] != r1.layer_pin[l]) {
            char fld[48];
            std::snprintf(fld, sizeof(fld), "layer_pin[%u]", l);
            return fail(fld, r0.layer_pin[l], r1.layer_pin[l]);
        }
    }
    return true;
}

// ============================================================================
// Prefill Routing Histogram: rows of the current prompt per layer and expert
// ============================================================================

class PrefillRoutingHistogram {
public:
    PrefillRoutingHistogram() { reset(); }

    void reset() noexcept {
        for (auto& row : counts_) row.fill(0u);
        total_tokens_ = 0ULL;
    }

    void record(uint32_t layer, uint16_t expert_id, uint32_t delta = 1u) noexcept {
        if (layer >= kNumLayers || expert_id >= kNumExperts || delta == 0u) return;
        uint32_t& c = counts_[layer][expert_id];
        c = (c > std::numeric_limits<uint32_t>::max() - delta)
                ? std::numeric_limits<uint32_t>::max()
                : (c + delta);
    }

    void record_batch(uint32_t layer, const uint16_t* eids, size_t count, uint32_t delta = 1u) noexcept {
        if (layer >= kNumLayers || !eids || count == 0u) return;
        for (size_t i = 0u; i < count; ++i) record(layer, eids[i], delta);
    }

    // One layer of a routed batch in CSR form: active_exp[i] has offs[i + 1] - offs[i] rows.
    void record_csr(uint32_t layer, const int32_t* active_exp, const int32_t* offs, int n_active) noexcept {
        if (!active_exp || !offs) return;
        for (int i = 0; i < n_active; ++i) {
            if (active_exp[i] < 0 || offs[i + 1] <= offs[i]) continue;
            record(layer, static_cast<uint16_t>(active_exp[i]), static_cast<uint32_t>(offs[i + 1] - offs[i]));
        }
    }

    // Call before a prefill chunk. The counts go on while the chunks continue one prompt and start again
    // with any other chunk.
    void begin_chunk(int32_t first_slot, int32_t first_pos, int32_t last_slot, int32_t last_pos, uint64_t rows) noexcept {
        if (first_slot != next_slot_ || first_pos != next_pos_) reset();
        next_slot_ = last_slot;
        next_pos_  = last_pos + 1;
        add_tokens(rows);
    }

    void add_tokens(uint64_t tokens) noexcept { total_tokens_ += tokens; }
    uint64_t total_tokens() const noexcept { return total_tokens_; }

    uint32_t count(uint32_t layer, uint16_t expert_id) const noexcept {
        if (layer >= kNumLayers || expert_id >= kNumExperts) return 0u;
        return counts_[layer][expert_id];
    }

    uint64_t digest_u64() const noexcept {
        uint64_t h = detail::kFnvOffset;
        h = detail::fnv_mix_u64(h, total_tokens_);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                h = detail::fnv_mix_u32(h, counts_[l][e]);
            }
        }
        return h;
    }

private:
    std::array<std::array<uint32_t, kNumExperts>, kNumLayers> counts_{};
    uint64_t total_tokens_ = 0ULL;
    int32_t  next_slot_    = -1; // where the next chunk of the same prompt starts
    int32_t  next_pos_     = -1;
};

// What one wave sweep of a layer reads, and when. Both arrays have kNumExperts entries.
struct PrefillSweepOrder {
    const bool*    active      = nullptr; // experts that the batch is routed to
    const int16_t* wave_of_eid = nullptr; // the wave that computes the expert
};

struct PrefillAdmitEntry {
    uint32_t layer          = 0u;
    uint16_t expert_id      = 0u;
    int32_t  victim_eid     = -1; // -1 if filling an empty slot
    int32_t  ram_slot       = kNotResident;
    uint32_t prefill_count  = 0u;
};

struct PrefillAdmissionPlan {
    bool                           valid = false;
    std::vector<PrefillAdmitEntry> entries; // Deterministic order: (layer ASC, count DESC, eid ASC)
};

// ============================================================================
// Per-Layer Lockstep Expert Directory (LRU & Fixed-Point Decaying-LFU hl=32)
// ============================================================================

struct PendingAdmission {
    uint16_t expert_id  = 0u;
    int32_t  victim_eid = -1;           // -1 if filling a free slot
    int32_t  ram_slot   = kNotResident; // -1 if staging-only (no dynamic victim available)
};

struct LayerReservation {
    uint32_t                      layer                 = 0u;
    uint64_t                      generation            = 0ULL;
    bool                          active                = false;
    bool                          needs_scratch_subpass = false;
    std::vector<uint16_t>         hot_eids;
    std::vector<int32_t>          hot_slots;
    std::vector<uint16_t>         cold_eids;
    std::vector<PendingAdmission> admissions;
};

struct EvictedLoanSlot {
    uint32_t layer      = 0u;
    int32_t  expert_id  = -1; // -1 if the reclaimed loan slot was already empty
    int32_t  ram_slot   = kNotResident;
};

// An expert that goes from a loan slot to a slot of the base set.
struct LoanMove {
    uint32_t layer     = 0u;
    uint16_t expert_id = kInvalidExpert;
    int32_t  from      = kNotResident;
    int32_t  to        = kNotResident;
};

// log2(x) in Q10 for 1 <= x < 2^24, linear between powers of two. The conversion to float is exact in that range, so
// this is an integer function of x: the position of the top bit and the bits below it. It vectorizes, a clz does not
// with every compiler.
inline int32_t log2_q10(uint32_t x) noexcept {
    const float f = static_cast<float>(static_cast<int32_t>(x));
    int32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    return (bits - 0x3F800000) >> 13;
}

// EvictionPolicy::CoRouted and CoRoutedNext: what one layer has learned about which experts are used together.
//
// A frequency score only sees that an expert was used, not that the text has moved on. The experts of the present step
// say more: those that were often used next to them stay, the others go first. The score of an expert e is
//     log2(recent uses of e + uses of e in the topic) + 1/4 * sum over the active experts f of log2(P(e | f) / P(e)).
// The counts start at zero at boot and follow the traffic. All values are integers and depend only on the routed
// experts, so both ranks of W=2 keep the same state and choose the same victims.
//
// The pair count (f, e) says how often e was active in the same step as f or in the step next to it. CoRouted takes the
// step before f. CoRoutedNext takes the step after f, which is what the score needs: the experts that follow the active
// ones. It also smooths the ratios less. In replays of recorded decode steps on one Spark it had 0.8 to 1.5 % fewer cold
// experts than CoRouted on each of eight texts.
class CoRoutingStats {
public:
    static constexpr uint32_t kRecentUnit   = 1u << 12u; // one use in `recent`
    static constexpr uint32_t kRecentLoss   = 85u;       // of 1024 per step: half-life of 8 steps
    static constexpr uint32_t kTopicUnit    = 1u << 16u; // one use in `topic`; an expert of every step stays below 2^24
    static constexpr uint32_t kTopicLoss    = 6u;        // of 1024 per step: half-life of 118 steps
    static constexpr uint32_t kTopicShift   = 8u;        // brings `topic` to the level of `recent` with the same use
    static constexpr uint32_t kMaxSteps     = 8192u;     // then all counts are halved, so old traffic fades
    static constexpr uint32_t kRatioUnit    = 16u;
    static constexpr uint32_t kSmoothing    = 256u;      // pulls the ratio of rarely seen pairs towards the same value
    static constexpr uint32_t kSmoothingNext = 64u;      // the same for CoRoutedNext
    static constexpr int64_t  kUsesWeight   = 4;         // 1 : 1/4
    static constexpr uint64_t kPairBytes    = uint64_t{kNumExperts} * kNumExperts * sizeof(uint16_t); // memory of pairs_

    void reset(bool next = false) {
        next_ = next;
        pairs_.assign(static_cast<size_t>(kNumExperts) * kNumExperts, 0u);
        uses_.fill(0u);
        recent_.fill(0u);
        topic_.fill(0u);
        prev_.fill(0u);
        steps_ = 0u;
    }

    // Keep scores of all experts, given the experts of the present step. Higher stays longer.
    void keep_scores(const uint64_t active[kBitmapWords], std::array<int64_t, kNumExperts>& out) const noexcept {
        const uint32_t smoothing = next_ ? kSmoothingNext : kSmoothing;
        uint32_t lift[kNumExperts];
        int32_t  context[kNumExperts] = {};
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            lift[e] = static_cast<uint32_t>(std::min<uint64_t>(
                0xFFFFu, (static_cast<uint64_t>(steps_ + 1u) * kRatioUnit) / (uses_[e] + 1u)));
        }
        // A pair count is at most twice the uses of e, so pairs * lift stays below 2 * kRatioUnit * (kMaxSteps + 1) < 2^24.
        for (uint32_t w = 0u; w < kBitmapWords; ++w) {
            for (uint64_t v = active[w]; v != 0ULL; v &= (v - 1ULL)) {
                const uint32_t f = (w << 6u) | static_cast<uint32_t>(__builtin_ctzll(v));
                const uint16_t* const row = pairs_.data() + static_cast<size_t>(f) * kNumExperts;
                for (uint32_t e = 0u; e < kNumExperts; ++e) context[e] += log2_q10(row[e] * lift[e] + smoothing);
            }
        }
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            out[e] = kUsesWeight * log2_q10(recent_[e] + (topic_[e] >> kTopicShift) + 1u) + context[e];
        }
    }

    // One decode step of the layer. `active` holds all experts that the step was routed to.
    void record_step(const uint64_t active[kBitmapWords]) noexcept {
        uint16_t add[kNumExperts];
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const uint32_t now = static_cast<uint32_t>((active[e >> 6u] >> (e & 63u)) & 1ULL);
            const uint32_t was = static_cast<uint32_t>((prev_[e >> 6u] >> (e & 63u)) & 1ULL);
            add[e]      = static_cast<uint16_t>(next_ ? now : now + was);
            recent_[e] += now * kRecentUnit - ((recent_[e] * kRecentLoss) >> 10u);
            topic_[e]  += now * kTopicUnit - ((topic_[e] * kTopicLoss) >> 10u);
            uses_[e]   += now;
        }
        add_to_rows(active, add);
        if (next_) add_to_rows(prev_.data(), add);
        std::copy_n(active, kBitmapWords, prev_.begin());
        if (++steps_ >= kMaxSteps) {
            for (auto& c : pairs_) c = static_cast<uint16_t>(c >> 1u);
            for (auto& u : uses_) u = (u + 1u) >> 1u;
            steps_ >>= 1u;
        }
    }

    // The experts of the last step, for a score without a step of its own.
    const uint64_t* last_active() const noexcept { return prev_.data(); }

    // An expert that a prefill has made resident counts as used just now.
    void record_seed(uint16_t eid) noexcept { recent_[eid] = std::max(recent_[eid], kRecentUnit); }

    // Every use of e adds at most two to a pair count. keep_scores() relies on it.
    bool verify_invariants() const noexcept {
        if (steps_ >= kMaxSteps) return false;
        for (uint32_t f = 0u; f < kNumExperts; ++f) {
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                if (pairs_[static_cast<size_t>(f) * kNumExperts + e] > 2u * uses_[e]) return false;
            }
        }
        return std::all_of(uses_.begin(), uses_.end(), [&](uint32_t u) { return u <= steps_ + 1u; }) &&
               std::all_of(topic_.begin(), topic_.end(), [](uint32_t t) { return t < (1u << 24u); });
    }

    uint64_t digest_u64(uint64_t h) const noexcept {
        h = detail::fnv_mix_u32(h, steps_);
        for (const uint64_t w : prev_) h = detail::fnv_mix_u64(h, w);
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            h = detail::fnv_mix_u32(h, uses_[e]);
            h = detail::fnv_mix_u32(h, recent_[e]);
            h = detail::fnv_mix_u32(h, topic_[e]);
        }
        for (const uint16_t c : pairs_) h = detail::fnv_mix_u16(h, c);
        return h;
    }

private:
    void add_to_rows(const uint64_t rows[kBitmapWords], const uint16_t add[kNumExperts]) noexcept {
        for (uint32_t w = 0u; w < kBitmapWords; ++w) {
            for (uint64_t v = rows[w]; v != 0ULL; v &= (v - 1ULL)) {
                const uint32_t f = (w << 6u) | static_cast<uint32_t>(__builtin_ctzll(v));
                uint16_t* const row = pairs_.data() + static_cast<size_t>(f) * kNumExperts;
                for (uint32_t e = 0u; e < kNumExperts; ++e) row[e] = static_cast<uint16_t>(row[e] + add[e]);
            }
        }
    }

    std::vector<uint16_t>              pairs_;    // [f][e]: steps with f where e was active in the same or the last step,
                                                  // with next_ in the same or the next step
    std::array<uint32_t, kNumExperts>  uses_{};   // steps with e
    std::array<uint32_t, kNumExperts>  recent_{}; // uses of e that fade with a half-life of 8 steps
    std::array<uint32_t, kNumExperts>  topic_{};  // uses of e that fade with a half-life of 118 steps
    std::array<uint64_t, kBitmapWords> prev_{};   // active experts of the last step
    uint32_t                           steps_ = 0u;
    bool                               next_  = false; // CoRoutedNext
};

class Tp2LayerDirectory {
public:
    // Pure integer Q24.8 Decaying-LFU with exact half-life hl = 32 steps:
    //   decay every 4 steps by 939 / 1024 -> (939 / 1024)^8 = 0.499948 (exact hl=32.00!).
    static constexpr uint32_t kLfuScoreUnit           = 256u;
    static constexpr uint32_t kDefaultLfuAdmitScore   = 384u; // 1.5x unit: above coldest boot-seeded slots
    static constexpr uint32_t kDefaultMruProtectSteps = 4u;   // Probation window preventing instant re-eviction
    static constexpr uint32_t kLfuDecayInterval       = 4u;
    static constexpr uint32_t kLfuDecayNum            = 939u;
    static constexpr uint32_t kLfuDecayShift          = 10u;
    static constexpr uint32_t kLfuMaxScore            = 0xFFFFFF00u;

    Tp2LayerDirectory() {
        slot_of_.fill(kNotResident);
        eid_of_slot_.fill(kInvalidExpert);
        last_used_.fill(0ULL);
        last_step_.fill(0ULL);
        lfu_score_.fill(0u);
    }

    void init(
        uint32_t layer_idx,
        uint32_t base_cap,
        uint32_t pin_count,
        EvictionPolicy policy,
        uint32_t lfu_admit_score = kDefaultLfuAdmitScore,
        uint32_t mru_protect_steps = kDefaultMruProtectSteps
    ) {
        layer_idx_         = layer_idx;
        base_cap_          = std::min<uint32_t>(base_cap, kNumExperts);
        loaned_cap_        = 0u;
        lent_cap_          = 0u;
        pin_count_         = std::min<uint32_t>(pin_count, base_cap_);
        policy_            = policy;
        lfu_admit_score_   = (lfu_admit_score == 0u) ? 1u : std::min<uint32_t>(lfu_admit_score, kLfuMaxScore);
        mru_protect_steps_ = mru_protect_steps;
        tick_              = 0ULL;
        step_count_        = 0ULL;
        generation_        = 0ULL;
        has_pending_       = false;

        slot_of_.fill(kNotResident);
        eid_of_slot_.fill(kInvalidExpert);
        last_used_.fill(0ULL);
        last_step_.fill(0ULL);
        lfu_score_.fill(0u);
        if (is_co_routed(policy_)) co_routing_.reset(policy_ == EvictionPolicy::CoRoutedNext);
        unsettled_.fill(0ULL);
        has_unsettled_ = false;
    }

    // Assign initial boot-preloaded expert into slot s in [0 .. effective_cap() - 1].
    bool assign_initial(uint32_t slot, uint16_t eid, uint32_t initial_lfu_score = kLfuScoreUnit) noexcept {
        if (has_pending_ || slot >= effective_cap() || eid >= kNumExperts) return false;
        if (slot_of_[eid] != kNotResident || eid_of_slot_[slot] != kInvalidExpert) return false;
        slot_of_[eid]      = static_cast<int32_t>(slot);
        eid_of_slot_[slot] = eid;
        last_used_[slot]   = ++tick_;
        last_step_[slot]   = 0ULL; // Boot slots are not MRU-probation protected
        lfu_score_[slot]   = std::min<uint32_t>(initial_lfu_score, kLfuMaxScore);
        return true;
    }

    uint32_t       layer_idx() const noexcept { return layer_idx_; }
    uint32_t       base_cap() const noexcept { return base_cap_; }
    uint32_t       loaned_cap() const noexcept { return loaned_cap_; }
    uint32_t       effective_cap() const noexcept { return base_cap_ + loaned_cap_; }
    uint32_t       pin_count() const noexcept { return pin_count_; }
    uint32_t       dynamic_cap() const noexcept { return effective_cap() - pin_count_; }
    EvictionPolicy policy() const noexcept { return policy_; }
    uint64_t       tick() const noexcept { return tick_; }
    uint64_t       step_count() const noexcept { return step_count_; }
    bool           has_pending() const noexcept { return has_pending_; }

    bool     is_resident(uint16_t eid) const noexcept { return eid < kNumExperts && slot_of_[eid] != kNotResident; }
    int32_t  slot_of(uint16_t eid) const noexcept { return (eid < kNumExperts) ? slot_of_[eid] : kNotResident; }
    uint16_t eid_of_slot(uint32_t slot) const noexcept { return (slot < kNumExperts) ? eid_of_slot_[slot] : kInvalidExpert; }
    uint64_t last_used_of_slot(uint32_t slot) const noexcept { return (slot < kNumExperts) ? last_used_[slot] : 0ULL; }
    uint64_t last_step_of_slot(uint32_t slot) const noexcept { return (slot < kNumExperts) ? last_step_[slot] : 0ULL; }
    uint32_t lfu_score_of_slot(uint32_t slot) const noexcept { return (slot < kNumExperts) ? lfu_score_[slot] : 0u; }
    uint32_t mru_protect_steps() const noexcept { return mru_protect_steps_; }

    bool is_pinned_slot(uint32_t slot) const noexcept { return slot < pin_count_; }
    bool is_loan_slot(uint32_t slot) const noexcept { return slot >= base_cap_ && slot < effective_cap(); }

    uint32_t resident_count() const noexcept {
        uint32_t n = 0u;
        const uint32_t cap = effective_cap();
        for (uint32_t s = 0u; s < cap; ++s) {
            if (eid_of_slot_[s] != kInvalidExpert) ++n;
        }
        return n;
    }

    // Const prefill classifier: NEVER mutates ticks, LFU scores, or residency!
    void classify_const(
        const uint16_t* eids,
        size_t count,
        std::vector<uint16_t>& out_hot,
        std::vector<int32_t>& out_hot_slots,
        std::vector<uint16_t>& out_cold
    ) const {
        out_hot.clear();
        out_hot_slots.clear();
        out_cold.clear();
        if (!eids || count == 0u) return;

        uint64_t bm[kBitmapWords]{};
        for (size_t i = 0u; i < count; ++i) {
            const uint16_t e = eids[i];
            if (e < kNumExperts) bm[e >> 6u] |= (1ULL << (e & 63u));
        }
        classify_bitmap_const(bm, out_hot, out_hot_slots, out_cold);
    }

    void classify_bitmap_const(
        const uint64_t bm[kBitmapWords],
        std::vector<uint16_t>& out_hot,
        std::vector<int32_t>& out_hot_slots,
        std::vector<uint16_t>& out_cold
    ) const {
        out_hot.clear();
        out_hot_slots.clear();
        out_cold.clear();
        for (uint32_t w = 0u; w < kBitmapWords; ++w) {
            uint64_t v = bm[w];
            while (v != 0ULL) {
                const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(v));
                const uint16_t e = static_cast<uint16_t>((w << 6u) | b);
                const int32_t sl = slot_of_[e];
                if (sl != kNotResident) {
                    out_hot.push_back(e);
                    out_hot_slots.push_back(sl);
                } else {
                    out_cold.push_back(e);
                }
                v &= (v - 1ULL);
            }
        }
    }

    // Phase 1: Deterministic classification & victim reservation WITHOUT mutating state.
    // Abort is 100% side-effect free.
    bool reserve_decode_bitmap(
        const uint64_t active_bm[kBitmapWords],
        LayerReservation& res,
        bool admit_cold = true
    ) {
        res = LayerReservation{};
        res.layer = layer_idx_;
        if (has_pending_) return false;
        settle_step();

        classify_bitmap_const(active_bm, res.hot_eids, res.hot_slots, res.cold_eids);
        const uint32_t total_unique = static_cast<uint32_t>(res.hot_eids.size() + res.cold_eids.size());
        const uint32_t cap          = effective_cap();

        if (total_unique > cap) {
            res.needs_scratch_subpass = true;
            res.active                = false;
            return false;
        }

        std::array<uint8_t, kNumExperts> protected_slot{};
        for (int32_t sl : res.hot_slots) {
            if (sl >= 0 && static_cast<uint32_t>(sl) < cap) {
                protected_slot[static_cast<uint32_t>(sl)] = 1u;
            }
        }

        res.admissions.reserve(res.cold_eids.size());
        if (admit_cold && cap > pin_count_) {
            std::array<uint8_t, kNumExperts> claimed_slot{};
            std::array<int64_t, kNumExperts> keep{};
            if (is_co_routed(policy_) && !res.cold_eids.empty()) co_routing_.keep_scores(active_bm, keep);
            for (uint16_t cold_eid : res.cold_eids) {
                // 1. Prefer free base dynamic slots [pin .. base_cap - 1]
                int32_t chosen_slot = kNotResident;
                int32_t victim_eid  = -1;
                for (uint32_t s = pin_count_; s < base_cap_; ++s) {
                    if (!claimed_slot[s] && eid_of_slot_[s] == kInvalidExpert) {
                        chosen_slot = static_cast<int32_t>(s);
                        break;
                    }
                }
                // 2. Then free loaned slots [base_cap .. effective_cap - 1]
                if (chosen_slot == kNotResident) {
                    for (uint32_t s = base_cap_; s < cap; ++s) {
                        if (!claimed_slot[s] && eid_of_slot_[s] == kInvalidExpert) {
                            chosen_slot = static_cast<int32_t>(s);
                            break;
                        }
                    }
                }
                // 3. Otherwise pick deterministic victim in [pin .. effective_cap - 1]
                if (chosen_slot == kNotResident) {
                    chosen_slot = pick_victim_slot_const(protected_slot, claimed_slot, keep);
                    if (chosen_slot != kNotResident) {
                        const uint16_t ve = eid_of_slot_[static_cast<uint32_t>(chosen_slot)];
                        victim_eid = (ve != kInvalidExpert) ? static_cast<int32_t>(ve) : -1;
                    }
                }

                if (chosen_slot != kNotResident) {
                    claimed_slot[static_cast<uint32_t>(chosen_slot)] = 1u;
                    res.admissions.push_back({cold_eid, victim_eid, chosen_slot});
                } else {
                    res.admissions.push_back({cold_eid, -1, kNotResident});
                }
            }
        } else {
            for (uint16_t cold_eid : res.cold_eids) {
                res.admissions.push_back({cold_eid, -1, kNotResident});
            }
        }

        res.generation = ++generation_;
        res.active     = true;
        has_pending_   = true;
        return true;
    }

    bool reserve_decode_batch(
        const uint16_t* eids,
        size_t count,
        LayerReservation& res,
        bool admit_cold = true
    ) {
        uint64_t bm[kBitmapWords]{};
        if (eids) {
            for (size_t i = 0u; i < count; ++i) {
                const uint16_t e = eids[i];
                if (e < kNumExperts) bm[e >> 6u] |= (1ULL << (e & 63u));
            }
        }
        return reserve_decode_bitmap(bm, res, admit_cold);
    }

    // Phase 2a: Commit a reserved decode batch atomically in deterministic order.
    bool commit_reservation(LayerReservation& res) noexcept {
        if (!has_pending_ || !res.active || res.layer != layer_idx_ || res.generation != generation_) {
            return false;
        }

        ++step_count_;
        const uint32_t cap = effective_cap();
        if (policy_ == EvictionPolicy::DecayingLfu && (step_count_ % kLfuDecayInterval) == 0ULL) {
            for (uint32_t s = pin_count_; s < cap; ++s) {
                if (eid_of_slot_[s] != kInvalidExpert) {
                    lfu_score_[s] = static_cast<uint32_t>(
                        (static_cast<uint64_t>(lfu_score_[s]) * kLfuDecayNum) >> kLfuDecayShift);
                }
            }
        }

        // Reinforce hot experts in ascending expert-ID order
        for (size_t i = 0u; i < res.hot_eids.size(); ++i) {
            const uint16_t e = res.hot_eids[i];
            const int32_t sl = slot_of_[e];
            if (sl >= 0 && static_cast<uint32_t>(sl) < cap) {
                const uint32_t u = static_cast<uint32_t>(sl);
                last_used_[u] = ++tick_;
                last_step_[u] = step_count_;
                if (u >= pin_count_) {
                    lfu_score_[u] = (lfu_score_[u] <= kLfuMaxScore - kLfuScoreUnit)
                                        ? (lfu_score_[u] + kLfuScoreUnit)
                                        : kLfuMaxScore;
                }
            }
        }

        // Compute deterministic median-safe admission score ONCE before cold admissions so
        // freshly admitted cold experts are never placed below untouched boot-seeded slots
        // (`257..512`) and do not ping-pong evict on the very next step.
        const uint32_t eff_admit_score =
            res.admissions.empty() ? lfu_admit_score_ : compute_effective_admit_score_const();

        // Admit cold experts in ascending expert-ID order
        for (const auto& adm : res.admissions) {
            if (adm.ram_slot == kNotResident) continue;
            const uint32_t s = static_cast<uint32_t>(adm.ram_slot);
            if (s >= cap) continue;
            if (adm.victim_eid >= 0) {
                const uint16_t v = static_cast<uint16_t>(adm.victim_eid);
                if (v < kNumExperts && slot_of_[v] == adm.ram_slot) {
                    slot_of_[v] = kNotResident;
                }
            }
            slot_of_[adm.expert_id] = adm.ram_slot;
            eid_of_slot_[s]         = adm.expert_id;
            last_used_[s]           = ++tick_;
            last_step_[s]           = step_count_;
            lfu_score_[s]           = eff_admit_score;
        }

        if (is_co_routed(policy_)) {
            settle_step(); // normally done already, right after the last step
            for (const uint16_t e : res.hot_eids) unsettled_[e >> 6u] |= 1ULL << (e & 63u);
            for (const uint16_t e : res.cold_eids) unsettled_[e >> 6u] |= 1ULL << (e & 63u);
            has_unsettled_ = true;
        }

        res.active   = false;
        has_pending_ = false;
        return true;
    }

    // CoRouted: counts the last committed step. The proxy calls it after it has released the GPU, so that no layer
    // waits for the counting. Without that call the next reservation of the layer does it, with the same result.
    void settle_step() noexcept {
        if (!has_unsettled_) return;
        co_routing_.record_step(unsettled_.data());
        unsettled_.fill(0ULL);
        has_unsettled_ = false;
    }
    bool has_unsettled_step() const noexcept { return has_unsettled_; }

    // Phase 2b: Side-effect free abort (Mode A staging DMA failed before promotion).
    void abort_reservation(LayerReservation& res) noexcept {
        if (has_pending_ && res.active && res.layer == layer_idx_ && res.generation == generation_) {
            res.active   = false;
            has_pending_ = false;
        }
    }

    // Phase 2c: Abort when Mode B direct-to-VMM DMA already clobbered victim slots.
    void abort_reservation_invalidate_victims(LayerReservation& res) noexcept {
        if (!has_pending_ || !res.active || res.layer != layer_idx_ || res.generation != generation_) {
            return;
        }
        const uint32_t cap = effective_cap();
        for (const auto& adm : res.admissions) {
            if (adm.ram_slot == kNotResident) continue;
            const uint32_t s = static_cast<uint32_t>(adm.ram_slot);
            if (s >= cap) continue;
            const uint16_t cur = eid_of_slot_[s];
            if (cur != kInvalidExpert) {
                slot_of_[cur] = kNotResident;
                eid_of_slot_[s] = kInvalidExpert;
                last_used_[s]   = 0ULL;
                last_step_[s]   = 0ULL;
                lfu_score_[s]   = 0u;
            }
        }
        res.active   = false;
        has_pending_ = false;
    }

    // Elastic Idle-KV Loan expansion (adds empty loan slots [old_eff .. old_eff + add - 1]).
    bool can_expand_loan(uint32_t add_slots) const noexcept {
        return !has_pending_ && lent_cap_ == 0u && (effective_cap() + add_slots <= kNumExperts);
    }

    bool expand_loan(uint32_t add_slots) noexcept {
        if (!can_expand_loan(add_slots)) return false;
        const uint32_t old_eff = effective_cap();
        for (uint32_t s = old_eff; s < old_eff + add_slots; ++s) {
            eid_of_slot_[s] = kInvalidExpert;
            last_used_[s]   = 0ULL;
            last_step_[s]   = 0ULL;
            lfu_score_[s]   = 0u;
        }
        loaned_cap_ += add_slots;
        return true;
    }

    // Elastic Idle-KV Loan reclamation (reclaims top `reclaim_slots` loaned slots cleanly).
    bool can_reclaim_loan(uint32_t reclaim_slots) const noexcept {
        return !has_pending_ && (reclaim_slots <= loaned_cap_);
    }

    bool reclaim_loan(uint32_t reclaim_slots, std::vector<EvictedLoanSlot>& out_evicted) {
        if (!can_reclaim_loan(reclaim_slots)) return false;
        const uint32_t old_eff = effective_cap();
        const uint32_t new_eff = old_eff - reclaim_slots;
        for (uint32_t s = old_eff; s > new_eff; --s) {
            const uint32_t idx = s - 1u;
            const uint16_t old_eid = eid_of_slot_[idx];
            EvictedLoanSlot ev{};
            ev.layer    = layer_idx_;
            ev.ram_slot = static_cast<int32_t>(idx);
            if (old_eid != kInvalidExpert) {
                ev.expert_id      = static_cast<int32_t>(old_eid);
                slot_of_[old_eid] = kNotResident;
                eid_of_slot_[idx] = kInvalidExpert;
                last_used_[idx]   = 0ULL;
                last_step_[idx]   = 0ULL;
                lfu_score_[idx]   = 0u;
            }
            out_evicted.push_back(ev);
        }
        loaned_cap_ -= reclaim_slots;
        return true;
    }

    // Ends the loan and keeps the experts that decode needs most: the coldest residents leave the cache, in the order of
    // the decode eviction and whatever slot they have, and those in loan slots move into the free base slots. Adds at
    // most loaned_cap() entries to each list.
    bool reclaim_loan_keep_hot(std::vector<LoanMove>& moves, std::vector<EvictedLoanSlot>& out_evicted) {
        if (has_pending_ || lent_cap_ != 0u) return false;
        if (loaned_cap_ == 0u) return true;
        const uint32_t cap = effective_cap(), new_cap = base_cap_;
        uint32_t residents = 0u;
        for (uint32_t s = pin_count_; s < cap; ++s) residents += eid_of_slot_[s] != kInvalidExpert;
        const std::array<uint8_t, kNumExperts> none{};
        std::array<uint8_t, kNumExperts> evict{};
        std::array<int64_t, kNumExperts> keep{};
        if (is_co_routed(policy_)) {
            settle_step();
            const uint64_t no_rows[kBitmapWords]{};
            co_routing_.keep_scores(no_rows, keep);
        }
        for (uint32_t n = new_cap - pin_count_; n < residents; ++n) {
            const int32_t victim = pick_victim_slot_const(none, evict, keep);
            if (victim == kNotResident) return false;
            evict[static_cast<uint32_t>(victim)] = 1u;
        }
        const auto clear = [&](uint32_t s) {
            eid_of_slot_[s] = kInvalidExpert;
            last_used_[s]   = 0ULL;
            last_step_[s]   = 0ULL;
            lfu_score_[s]   = 0u;
        };
        for (uint32_t s = pin_count_; s < cap; ++s) {
            if (!evict[s]) continue;
            const uint16_t eid = eid_of_slot_[s];
            out_evicted.push_back({layer_idx_, static_cast<int32_t>(eid), static_cast<int32_t>(s)});
            slot_of_[eid] = kNotResident;
            clear(s);
        }
        uint32_t to = pin_count_;
        for (uint32_t s = new_cap; s < cap; ++s) {
            const uint16_t eid = eid_of_slot_[s];
            if (eid == kInvalidExpert) continue;
            while (eid_of_slot_[to] != kInvalidExpert) ++to; // there is one per expert left
            moves.push_back({layer_idx_, eid, static_cast<int32_t>(s), static_cast<int32_t>(to)});
            slot_of_[eid]    = static_cast<int32_t>(to);
            eid_of_slot_[to] = eid;
            last_used_[to]   = last_used_[s];
            last_step_[to]   = last_step_[s];
            lfu_score_[to]   = lfu_score_[s];
            clear(s);
        }
        loaned_cap_ = 0u;
        return true;
    }

    // The other direction: the last `slots` of the base set serve as plain memory for a while
    // (ds41_tp1_layer_major.hpp). Their experts are evicted and the cap shrinks, so nothing below can see or fill
    // them. return_slots() puts them back empty, and the next cold experts take them first.
    uint32_t lent_cap() const noexcept { return lent_cap_; }

    bool can_lend_slots(uint32_t slots) const noexcept {
        return !has_pending_ && loaned_cap_ == 0u && lent_cap_ == 0u && slots <= base_cap_ - pin_count_;
    }

    bool lend_slots(uint32_t slots, std::vector<EvictedLoanSlot>& out_evicted) {
        if (!can_lend_slots(slots)) return false;
        for (uint32_t s = base_cap_ - slots; s < base_cap_; ++s) {
            const uint16_t eid = eid_of_slot_[s];
            if (eid == kInvalidExpert) continue;
            EvictedLoanSlot ev{};
            ev.layer     = layer_idx_;
            ev.ram_slot  = static_cast<int32_t>(s);
            ev.expert_id = static_cast<int32_t>(eid);
            out_evicted.push_back(ev);
            slot_of_[eid]   = kNotResident;
            eid_of_slot_[s] = kInvalidExpert;
            last_used_[s]   = 0ULL;
            last_step_[s]   = 0ULL;
            lfu_score_[s]   = 0u;
        }
        base_cap_ -= slots;
        lent_cap_ = slots;
        return true;
    }

    void return_slots() noexcept {
        base_cap_ += lent_cap_;
        lent_cap_ = 0u;
    }

    // Plans which cold experts become resident after a prefill: those with the most rows first, the lower
    // expert id on a tie, up to `max_admit`. Each one takes a free slot or the coldest resident (in the
    // order of the decode eviction) that the prompt uses less. Slots that decode has just used stay.
    //
    // With `sweep` the experts come from the scratch banks of that sweep while it runs, so only experts that
    // it reads qualify, and a resident that a later wave still computes with cannot be replaced.
    bool plan_post_prefill_admit(
        const PrefillRoutingHistogram& hist,
        uint32_t max_admit,
        std::vector<PrefillAdmitEntry>& out_entries,
        const PrefillSweepOrder* sweep = nullptr
    ) const {
        if (has_pending_ || max_admit == 0u || effective_cap() <= pin_count_) return true;

        struct Cand {
            uint16_t eid;
            uint32_t count;
        };
        std::vector<Cand> cands;
        cands.reserve(kNumExperts);
        for (uint16_t e = 0u; e < kNumExperts; ++e) {
            if (slot_of_[e] != kNotResident) continue;
            if (sweep && !sweep->active[e]) continue;
            const uint32_t c = hist.count(layer_idx_, e);
            if (c > 0u) cands.push_back({e, c});
        }
        if (cands.empty()) return true;

        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) noexcept {
            if (a.count != b.count) return a.count > b.count;
            return a.eid < b.eid;
        });

        const uint32_t cap = effective_cap();
        std::array<uint8_t, kNumExperts> claimed_slot{};
        std::array<int64_t, kNumExperts> keep{};
        if (is_co_routed(policy_)) {
            const uint64_t none[kBitmapWords]{};
            settled_stats().keep_scores(none, keep);
        }
        uint32_t admitted = 0u;

        for (size_t i = 0u; i < cands.size() && admitted < max_admit; ++i) {
            int32_t chosen = kNotResident;
            int32_t victim = -1;
            for (uint32_t s = pin_count_; s < base_cap_; ++s) {
                if (!claimed_slot[s] && eid_of_slot_[s] == kInvalidExpert) {
                    chosen = static_cast<int32_t>(s);
                    break;
                }
            }
            if (chosen == kNotResident) {
                for (uint32_t s = base_cap_; s < cap; ++s) {
                    if (!claimed_slot[s] && eid_of_slot_[s] == kInvalidExpert) {
                        chosen = static_cast<int32_t>(s);
                        break;
                    }
                }
            }
            if (chosen == kNotResident) {
                std::array<uint8_t, kNumExperts> protected_slot{};
                for (uint32_t s = pin_count_; s < cap; ++s) {
                    const uint16_t r = eid_of_slot_[s];
                    if (r == kInvalidExpert) continue;
                    protected_slot[s] =
                        hist.count(layer_idx_, r) >= cands[i].count ||
                        (sweep && sweep->active[r] && sweep->wave_of_eid[r] > sweep->wave_of_eid[cands[i].eid]);
                }
                chosen = pick_victim_slot_const(protected_slot, claimed_slot, keep, /*allow_probation=*/false);
                if (chosen == kNotResident) continue; // a later wave may still have a slot for the next one
                victim = static_cast<int32_t>(eid_of_slot_[static_cast<uint32_t>(chosen)]);
            }
            claimed_slot[static_cast<uint32_t>(chosen)] = 1u;
            out_entries.push_back({layer_idx_, cands[i].eid, victim, chosen, cands[i].count});
            ++admitted;
        }
        return true;
    }

    // Plans which experts come in while no request runs (ds41_tp2_idle_load.hpp): the missing ones with the highest
    // `value`, up to `max_admit`. Each takes a free slot or replaces the resident with the lowest value among the `worst`
    // that the next decode steps would evict first, if that value is lower. Loan slots stay as they are.
    void plan_idle_load(const std::array<uint32_t, kNumExperts>& value, uint32_t worst, uint32_t max_admit,
                        std::vector<PrefillAdmitEntry>& out) const {
        if (has_pending_ || !is_co_routed(policy_)) return;
        std::vector<uint16_t> want;
        std::vector<int32_t>  free, go;
        for (uint16_t e = 0u; e < kNumExperts; ++e) {
            if (slot_of_[e] == kNotResident && value[e] > 0u) want.push_back(e);
        }
        for (uint32_t s = pin_count_; s < base_cap_; ++s) {
            (eid_of_slot_[s] == kInvalidExpert ? free : go).push_back(static_cast<int32_t>(s));
        }
        std::array<int64_t, kNumExperts> keep{};
        const CoRoutingStats stats = settled_stats();
        stats.keep_scores(stats.last_active(), keep);
        const auto eid = [&](int32_t s) { return eid_of_slot_[static_cast<uint32_t>(s)]; };
        std::sort(go.begin(), go.end(), [&](int32_t a, int32_t b) noexcept {
            return keep[eid(a)] != keep[eid(b)] ? keep[eid(a)] < keep[eid(b)] : eid(a) < eid(b);
        });
        if (go.size() > worst) go.resize(worst);
        std::stable_sort(go.begin(), go.end(), [&](int32_t a, int32_t b) noexcept { return value[eid(a)] < value[eid(b)]; });
        std::stable_sort(want.begin(), want.end(), [&](uint16_t a, uint16_t b) noexcept { return value[a] > value[b]; });
        size_t f = 0u, g = 0u;
        for (size_t i = 0u; i < want.size() && i < max_admit; ++i) {
            if (f < free.size()) {
                out.push_back({layer_idx_, want[i], -1, free[f++], 0u});
            } else if (g < go.size() && value[eid(go[g])] < value[want[i]]) {
                out.push_back({layer_idx_, want[i], static_cast<int32_t>(eid(go[g])), go[g], 0u});
                ++g;
            } else {
                break;
            }
        }
    }

    // `used`: the prompt that just ran needed the expert. Without it the expert is the first to leave again.
    bool apply_post_prefill_entry(const PrefillAdmitEntry& entry, bool used = true) noexcept {
        if (has_pending_ || entry.layer != layer_idx_ || entry.expert_id >= kNumExperts) return false;
        const uint32_t cap = effective_cap();
        if (entry.ram_slot < static_cast<int32_t>(pin_count_) ||
            static_cast<uint32_t>(entry.ram_slot) >= cap) {
            return false;
        }
        const uint32_t s = static_cast<uint32_t>(entry.ram_slot);
        if (slot_of_[entry.expert_id] != kNotResident) return false;
        const uint16_t cur = eid_of_slot_[s];
        if (entry.victim_eid >= 0) {
            if (cur != static_cast<uint16_t>(entry.victim_eid)) return false;
            slot_of_[cur] = kNotResident;
        } else {
            if (cur != kInvalidExpert) return false;
        }
        settle_step();
        const uint32_t eff_admit_score = compute_effective_admit_score_const();
        slot_of_[entry.expert_id] = entry.ram_slot;
        eid_of_slot_[s]           = entry.expert_id;
        last_used_[s]             = ++tick_;
        last_step_[s]             = !used ? 0ULL : (step_count_ > 0ULL) ? step_count_ : 1ULL;
        lfu_score_[s]             = eff_admit_score;
        if (used && is_co_routed(policy_)) co_routing_.record_seed(entry.expert_id);
        return true;
    }

    // The bytes of an admitted expert did not arrive. Its slot is empty, and the expert that was there stays out.
    bool drop_post_prefill_entry(const PrefillAdmitEntry& entry) noexcept {
        if (has_pending_ || entry.layer != layer_idx_ || entry.expert_id >= kNumExperts || entry.ram_slot < 0 ||
            slot_of_[entry.expert_id] != entry.ram_slot) {
            return false;
        }
        const uint32_t s = static_cast<uint32_t>(entry.ram_slot);
        slot_of_[entry.expert_id] = kNotResident;
        eid_of_slot_[s] = kInvalidExpert;
        last_used_[s]   = 0ULL;
        last_step_[s]   = 0ULL;
        lfu_score_[s]   = 0u;
        return true;
    }

    uint64_t state_digest_u64() const {
        uint64_t h = detail::kFnvOffset;
        h = detail::fnv_mix_u32(h, layer_idx_);
        h = detail::fnv_mix_u32(h, base_cap_);
        h = detail::fnv_mix_u32(h, loaned_cap_);
        h = detail::fnv_mix_u32(h, pin_count_);
        h = detail::fnv_mix_u8(h, static_cast<uint8_t>(policy_));
        h = detail::fnv_mix_u64(h, tick_);
        h = detail::fnv_mix_u64(h, step_count_);
        const uint32_t cap = effective_cap();
        for (uint32_t s = 0u; s < cap; ++s) {
            h = detail::fnv_mix_u16(h, eid_of_slot_[s]);
            h = detail::fnv_mix_u64(h, last_used_[s]);
            h = detail::fnv_mix_u64(h, last_step_[s]);
            h = detail::fnv_mix_u32(h, lfu_score_[s]);
        }
        if (is_co_routed(policy_)) h = settled_stats().digest_u64(h);
        return h;
    }

    bool verify_invariants() const noexcept {
        const uint32_t cap = effective_cap();
        if (cap > kNumExperts || pin_count_ > base_cap_) return false;
        if (is_co_routed(policy_) && !co_routing_.verify_invariants()) return false;
        uint32_t slot_occ = 0u;
        for (uint32_t s = 0u; s < cap; ++s) {
            const uint16_t e = eid_of_slot_[s];
            if (e == kInvalidExpert) continue;
            if (e >= kNumExperts) return false;
            if (slot_of_[e] != static_cast<int32_t>(s)) return false;
            ++slot_occ;
        }
        for (uint32_t s = cap; s < kNumExperts; ++s) {
            if (eid_of_slot_[s] != kInvalidExpert) return false;
        }
        uint32_t eid_occ = 0u;
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const int32_t sl = slot_of_[e];
            if (sl == kNotResident) continue;
            if (sl < 0 || static_cast<uint32_t>(sl) >= cap) return false;
            if (eid_of_slot_[static_cast<uint32_t>(sl)] != static_cast<uint16_t>(e)) return false;
            ++eid_occ;
        }
        return slot_occ == eid_occ;
    }

private:
    // The counts with every committed step in them, whether or not settle_step() has run.
    CoRoutingStats settled_stats() const {
        CoRoutingStats stats = co_routing_;
        if (has_unsettled_) stats.record_step(unsettled_.data());
        return stats;
    }

    // Deterministic median unpinned LFU admission score: ensures newly admitted cold experts
    // enter at >= max(lfu_admit_score_, median_unpinned_lfu_score) so untouched boot-seeded
    // slots (257..512) are evicted before newly admitted warm experts.
    uint32_t compute_effective_admit_score_const() const noexcept {
        if (policy_ != EvictionPolicy::DecayingLfu) return lfu_admit_score_;
        const uint32_t cap = effective_cap();
        uint32_t scores[kNumExperts];
        uint32_t n = 0u;
        for (uint32_t s = pin_count_; s < cap; ++s) {
            if (eid_of_slot_[s] != kInvalidExpert) {
                scores[n++] = lfu_score_[s];
            }
        }
        if (n == 0u) return lfu_admit_score_;
        const uint32_t mid = n / 2u;
        std::nth_element(scores, scores + mid, scores + n);
        const uint32_t median_score = scores[mid];
        return std::min<uint32_t>(std::max<uint32_t>(lfu_admit_score_, median_score), kLfuMaxScore);
    }

    bool is_mru_probation_protected(uint32_t slot) const noexcept {
        return policy_ != EvictionPolicy::Lru &&
               mru_protect_steps_ > 0u &&
               last_step_[slot] > 0ULL &&
               step_count_ < last_step_[slot] + static_cast<uint64_t>(mru_protect_steps_);
    }

    // `keep` holds the CoRouted scores per expert id. The other policies ignore it.
    int32_t pick_victim_slot_const(
        const std::array<uint8_t, kNumExperts>& protected_slot,
        const std::array<uint8_t, kNumExperts>& claimed_slot,
        const std::array<int64_t, kNumExperts>& keep,
        bool allow_probation = true
    ) const noexcept {
        const uint32_t cap = effective_cap();
        // Pass 0: honor MRU probation window (never evict a slot touched within the last
        // `mru_protect_steps_` steps unless all unpinned unprotected slots are in probation).
        // Pass 1: deterministic fallback when all unpinned candidates are within probation.
        // CoRouted needs no window in decode: its score knows which recent experts belong to the present text.
        const bool has_window = mru_protect_steps_ > 0u &&
                                (policy_ == EvictionPolicy::DecayingLfu ||
                                 (is_co_routed(policy_) && !allow_probation));
        for (int pass = 0; pass < (allow_probation ? 2 : 1); ++pass) {
            const bool enforce_mru = pass == 0 && has_window;
            if (pass == 1 && !has_window) break;
            int32_t best = kNotResident;
            for (uint32_t s = pin_count_; s < cap; ++s) {
                if (protected_slot[s] || claimed_slot[s]) continue;
                const uint16_t ce = eid_of_slot_[s];
                if (ce == kInvalidExpert) continue;
                if (enforce_mru && is_mru_probation_protected(s)) continue;
                if (best == kNotResident) {
                    best = static_cast<int32_t>(s);
                    continue;
                }
                const uint32_t bs = static_cast<uint32_t>(best);
                const uint16_t be = eid_of_slot_[bs];
                bool better = false;
                if (is_co_routed(policy_) && keep[ce] != keep[be]) {
                    better = keep[ce] < keep[be];
                } else if (policy_ == EvictionPolicy::DecayingLfu) {
                    if (lfu_score_[s] != lfu_score_[bs]) {
                        better = lfu_score_[s] < lfu_score_[bs];
                    } else if (last_used_[s] != last_used_[bs]) {
                        better = last_used_[s] < last_used_[bs];
                    } else if (ce != be) {
                        better = ce < be;
                    } else {
                        better = s < bs;
                    }
                } else {
                    if (last_used_[s] != last_used_[bs]) {
                        better = last_used_[s] < last_used_[bs];
                    } else if (ce != be) {
                        better = ce < be;
                    } else {
                        better = s < bs;
                    }
                }
                if (better) best = static_cast<int32_t>(s);
            }
            if (best != kNotResident) return best;
        }
        return kNotResident;
    }

    uint32_t       layer_idx_         = 0u;
    uint32_t       base_cap_          = 0u;
    uint32_t       loaned_cap_        = 0u;
    uint32_t       lent_cap_          = 0u; // slots behind base_cap_ that are lent out
    uint32_t       pin_count_         = 0u;
    EvictionPolicy policy_            = EvictionPolicy::DecayingLfu;
    uint32_t       lfu_admit_score_   = kDefaultLfuAdmitScore;
    uint32_t       mru_protect_steps_ = kDefaultMruProtectSteps;
    uint64_t       tick_              = 0ULL;
    uint64_t       step_count_        = 0ULL;
    uint64_t       generation_        = 0ULL;
    bool           has_pending_       = false;

    std::array<int32_t,  kNumExperts> slot_of_{};
    std::array<uint16_t, kNumExperts> eid_of_slot_{};
    std::array<uint64_t, kNumExperts> last_used_{};
    std::array<uint64_t, kNumExperts> last_step_{};
    std::array<uint32_t, kNumExperts> lfu_score_{};
    CoRoutingStats                     co_routing_;    // empty unless is_co_routed(policy_)
    std::array<uint64_t, kBitmapWords> unsettled_{};   // active experts of a step that co_routing_ has not counted yet
    bool                               has_unsettled_ = false;
};

// ============================================================================
// Multi-Layer Lockstep Expert Cache Directory (40 Layers)
// ============================================================================

struct Tp2ExpertCacheConfig {
    uint32_t        avg_cap           = kCalibratedBaseAvgCap; // Default 265 / 384
    bool            nonuniform_caps   = true;
    uint32_t        min_layer_floor   = kDefaultMinLayerFloor; // 192 -> supports M<=32 single-pass
    // Pin floor: set explicit_pin in [0..384] OR leave UINT32_MAX to use pin_ratio_pct.
    uint32_t        explicit_pin      = 0u;                    // Default pin=0 (all-dynamic)
    uint32_t        pin_ratio_pct     = 0u;                    // e.g. 30 for ~30% pin A/B
    uint32_t        min_dyn_headroom  = 0u;                    // Optional guard (e.g. 32)
    EvictionPolicy  policy            = EvictionPolicy::DecayingLfu;
    PoolBackingMode backing_mode      = PoolBackingMode::HybridCudaMallocHostNuma;
    uint32_t        lfu_admit_score   = Tp2LayerDirectory::kDefaultLfuAdmitScore;
    uint32_t        mru_protect_steps = Tp2LayerDirectory::kDefaultMruProtectSteps;
    uint32_t        prefill_chunk_m   = 16384u;
    uint32_t        world_size        = kWorldSizeTp2;         // recorded in the residency agreement
    // Effective staging capacities of this rank, for the startup agreement only.
    uint32_t        staging_slots      = 0u;
    uint32_t        overflow_slots     = 0u;
    uint32_t        prefill_bank_slots = 0u;
    uint64_t        expert_slot_bytes = kExpertSlotBytes;
    uint64_t        boot_meta_digest  = 0ULL;
    // Optional explicit per-layer overrides (if has_explicit_layer_caps is true).
    bool            has_explicit_layer_caps = false;
    std::array<uint32_t, kNumLayers> explicit_layer_caps{};
    // Stage B W1 optional unified cross-layer GlobalExpertSlotPool (default OFF for Stage-A compat).
    bool            use_global_slot_pool    = false;
    uint32_t        global_total_slots      = 0u;    // 0 => sum of base_caps_
    double          lru_window_frac         = 0.5;   // Protects MRU 50% of dynamic slots from LFU thrashing
    uint32_t        lfu_half_life           = 128u;  // Decaying-LFU half-life for GlobalExpertSlotPool
};

// ============================================================================
// Stage B W1: Unified Cross-Layer GlobalExpertSlotPool + LBA-Sorted Slot Binding
//
// Attribution / Credit:
//   Technique originated by Christopher Owen (`spark-ds41f`
//   `expert_slots/cache.py`, Apache-2.0): `GlobalExpertSlotPool`,
//   `allocate_dynamic_slots_lba()`, and `lru_window_frac = 0.5`.
//
// Invariants:
//   - Unified pool of `total_slots` physical slots (up to 15,360 = 40 x 384)
//     shared dynamically across all 40 MoE layers!
//   - Every layer maintains `layer_resident_count[L] >= min_layer_guarantee`
//     (default 192 -> M <= 32 always fits single-pass!) while hot/high-entropy
//     layers dynamically expand all the way to 384/384 (100%)!
//   - `allocate_dynamic_slots_lba()` sorts missed expert IDs by ascending disk
//     LBA (`disk_slot_of[L][eid]`) and chosen victim slots by ascending physical
//     `global_slot_id` before pairing -> coalesced NVMe reads + DRAM locality!
//   - `lru_window_frac = 0.5` protects the most recently used 50% of dynamic
//     slots from decayed-LFU thrashing while remaining 100% deterministic &
//     bit-identical across both TP=2 ranks (`BINV=1`).
// ============================================================================

struct GlobalPendingAdmission {
    uint16_t expert_id    = 0u;
    uint16_t disk_slot    = 0u;           // LBA order key in DS41EXPB
    int16_t  victim_layer = -1;           // -1 if filling an empty slot
    int32_t  victim_eid   = -1;           // -1 if filling an empty slot
    int32_t  global_slot  = kNotResident; // Bound physical global slot ID
};

struct GlobalLayerReservation {
    uint32_t                            layer                 = 0u;
    uint64_t                            generation            = 0ULL;
    bool                                active                = false;
    bool                                needs_scratch_subpass = false;
    std::vector<uint16_t>               hot_eids;
    std::vector<int32_t>                hot_global_slots;
    std::vector<uint16_t>               cold_eids;   // Sorted ascending by disk LBA!
    std::vector<GlobalPendingAdmission> admissions;  // Paired ascending LBA <-> ascending global_slot!
};

struct GlobalEvictedLoanSlot {
    int16_t  owner_layer = -1;
    int32_t  expert_id   = -1;
    int32_t  global_slot = kNotResident;
};

struct GlobalExpertSlotPoolConfig {
    uint32_t       total_slots         = 11855u; // Stage B-2 Hybrid default (77.2%)
    uint32_t       min_layer_guarantee = kDefaultMinLayerFloor; // 192 (32 x top-6)
    uint32_t       static_pinned_per_layer = 0u; // Default 0 (all-dynamic)
    double         lru_window_frac     = 0.5;    // Protect MRU 50% of dynamic slots
    uint32_t       lfu_half_life       = 128u;   // Supported: 32 or 128 (pure integer Q24.8!)
    EvictionPolicy policy              = EvictionPolicy::DecayingLfu;
    uint32_t       lfu_admit_score     = Tp2LayerDirectory::kDefaultLfuAdmitScore;
};

class GlobalExpertSlotPool {
public:
    static constexpr uint32_t kMaxGlobalSlots   = kNumLayers * kNumExperts; // 15,360
    static constexpr uint32_t kLfuScoreUnit     = Tp2LayerDirectory::kLfuScoreUnit; // 256
    static constexpr uint32_t kLfuMaxScore      = Tp2LayerDirectory::kLfuMaxScore;

    GlobalExpertSlotPool() = default;

    bool init(
        const GlobalExpertSlotPoolConfig& cfg,
        const LayerOrderTable* preload_order = nullptr,
        const std::array<uint32_t, kNumLayers>* initial_layer_caps = nullptr
    ) {
        if (cfg.total_slots == 0u || cfg.total_slots > kMaxGlobalSlots) return false;
        if (cfg.min_layer_guarantee == 0u || cfg.min_layer_guarantee > kNumExperts) return false;
        if (cfg.static_pinned_per_layer > cfg.min_layer_guarantee) return false;
        if (cfg.total_slots < kNumLayers * cfg.min_layer_guarantee) return false;
        if (cfg.lru_window_frac < 0.0 || cfg.lru_window_frac > 1.0) return false;

        LayerOrderTable order = preload_order ? *preload_order : make_identity_order();
        if (!validate_order_table(order)) return false;

        std::array<uint32_t, kNumLayers> init_caps{};
        if (initial_layer_caps) {
            uint64_t sum = 0ULL;
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                if ((*initial_layer_caps)[l] < cfg.min_layer_guarantee ||
                    (*initial_layer_caps)[l] > kNumExperts) {
                    return false;
                }
                init_caps[l] = (*initial_layer_caps)[l];
                sum += init_caps[l];
            }
            if (sum != cfg.total_slots) return false;
        } else {
            const auto weights = ds41::tp2_budget::default_1214_entropy_weights();
            if (!ds41::tp2_budget::compute_nonuniform_layer_caps(
                    cfg.total_slots, weights, init_caps, cfg.min_layer_guarantee)) {
                return false;
            }
        }

        cfg_              = cfg;
        base_total_slots_ = cfg.total_slots;
        loaned_slots_     = 0u;
        tick_             = 0ULL;
        step_count_       = 0ULL;
        generation_       = 0ULL;
        has_pending_      = false;

        // Quantize lru_window_frac to exact deterministic rational ppm [0..1,000,000].
        lru_window_ppm_ = static_cast<uint32_t>(cfg.lru_window_frac * 1000000.0 + 0.5);
        if (lru_window_ppm_ > 1000000u) lru_window_ppm_ = 1000000u;

        // Exact integer Q10 decay matching hl=128 ((1002/1024)^32 = 0.4994) or hl=32 ((939/1024)^8 = 0.4999).
        if (cfg.lfu_half_life <= 48u) {
            decay_interval_ = 4u;
            decay_num_      = 939u;
        } else {
            decay_interval_ = 4u;
            decay_num_      = 1002u;
        }

        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            slot_of_[l].fill(kNotResident);
            layer_resident_count_[l] = 0u;
            for (uint32_t s = 0u; s < kNumExperts; ++s) {
                const uint16_t eid = order[l][s];
                disk_slot_of_[l][eid] = static_cast<uint16_t>(s);
            }
        }

        slots_.assign(base_total_slots_, SlotMeta{});
        uint32_t cursor = 0u;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint32_t cap = init_caps[l];
            for (uint32_t s = 0u; s < cap; ++s) {
                const uint16_t eid = order[l][s];
                const uint32_t gs  = cursor++;
                SlotMeta& m        = slots_[gs];
                m.owner_layer      = static_cast<int16_t>(l);
                m.owner_eid        = eid;
                m.last_used        = ++tick_;
                m.lfu_score        = (cfg.policy == EvictionPolicy::DecayingLfu)
                                         ? (kLfuScoreUnit + (cap - s))
                                         : kLfuScoreUnit;
                m.pinned           = (s < cfg.static_pinned_per_layer) ? 1u : 0u;
                m.loaned           = 0u;
                slot_of_[l][eid]   = static_cast<int32_t>(gs);
                ++layer_resident_count_[l];
            }
        }

        initialized_ = true;
        return verify_invariants();
    }

    bool init_from_expb(const GlobalExpertSlotPoolConfig& cfg, const Ds41ExpbIndex& expb_idx) {
        LayerOrderTable order{};
        if (!extract_layer_order_from_expb(expb_idx, order)) return false;
        return init(cfg, &order, nullptr);
    }

    bool     is_initialized() const noexcept { return initialized_; }
    uint32_t base_total_slots() const noexcept { return base_total_slots_; }
    uint32_t loaned_slots() const noexcept { return loaned_slots_; }
    uint32_t total_slots() const noexcept { return base_total_slots_ + loaned_slots_; }
    uint32_t min_layer_guarantee() const noexcept { return cfg_.min_layer_guarantee; }
    double   lru_window_frac() const noexcept { return cfg_.lru_window_frac; }
    uint32_t layer_resident_count(uint32_t l) const noexcept {
        return (l < kNumLayers) ? layer_resident_count_[l] : 0u;
    }
    int32_t  global_slot_of(uint32_t l, uint16_t eid) const noexcept {
        return (l < kNumLayers && eid < kNumExperts) ? slot_of_[l][eid] : kNotResident;
    }
    bool     is_resident(uint32_t l, uint16_t eid) const noexcept {
        return global_slot_of(l, eid) != kNotResident;
    }
    uint16_t disk_slot_of(uint32_t l, uint16_t eid) const noexcept {
        return (l < kNumLayers && eid < kNumExperts) ? disk_slot_of_[l][eid] : kInvalidExpert;
    }
    uint64_t step_count() const noexcept { return step_count_; }
    uint64_t tick() const noexcept { return tick_; }
    bool     has_pending() const noexcept { return has_pending_; }

    // Physical sub-slab mapping for Mode B / IORING_REGISTER_BUFFERS (< 1 GiB per slab):
    static constexpr uint32_t global_slot_sub_slab(uint32_t global_slot, uint64_t slot_bytes) noexcept {
        return slot_sub_slab(global_slot, slot_bytes);
    }
    static constexpr uint64_t global_slot_offset_in_slab(uint32_t global_slot, uint64_t slot_bytes) noexcept {
        return slot_offset_in_slab(global_slot, slot_bytes);
    }

    // Const prefill classification (NEVER mutates ticks, LFU scores, or residency!).
    void classify_bitmap_const(
        uint32_t layer,
        const uint64_t bm[kBitmapWords],
        std::vector<uint16_t>& out_hot,
        std::vector<int32_t>& out_hot_slots,
        std::vector<uint16_t>& out_cold
    ) const {
        out_hot.clear();
        out_hot_slots.clear();
        out_cold.clear();
        if (!initialized_ || layer >= kNumLayers) return;
        for (uint32_t w = 0u; w < kBitmapWords; ++w) {
            uint64_t v = bm[w];
            while (v != 0ULL) {
                const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(v));
                const uint16_t e = static_cast<uint16_t>((w << 6u) | b);
                const int32_t sl = slot_of_[layer][e];
                if (sl != kNotResident) {
                    out_hot.push_back(e);
                    out_hot_slots.push_back(sl);
                } else {
                    out_cold.push_back(e);
                }
                v &= (v - 1ULL);
            }
        }
    }

    // LBA-sorted dynamic slot allocation (`allocate_dynamic_slots_lba`):
    //   1. Sorts missed expert IDs by ascending disk LBA (`disk_slot_of_[layer][eid]`).
    //   2. Selects `k = cold_eids.size()` free or evictable global slots while strictly
    //      honoring `min_layer_guarantee` across all 40 layers AND protecting the MRU
    //      `lru_window_frac` (default 0.5) of dynamic slots from decayed-LFU thrashing!
    //   3. Sorts the chosen target physical slot IDs by ascending `global_slot_id`
    //      and binds `sorted_misses[i] <-> sorted_slots[i]`!
    bool allocate_dynamic_slots_lba(
        uint32_t layer,
        const uint64_t active_bm[kBitmapWords],
        GlobalLayerReservation& res,
        bool admit_cold = true
    ) {
        res = GlobalLayerReservation{};
        res.layer = layer;
        if (!initialized_ || has_pending_ || layer >= kNumLayers) return false;

        classify_bitmap_const(layer, active_bm, res.hot_eids, res.hot_global_slots, res.cold_eids);
        const uint32_t total_unique = static_cast<uint32_t>(res.hot_eids.size() + res.cold_eids.size());
        if (total_unique > kNumExperts) {
            res.needs_scratch_subpass = true;
            return false;
        }

        // 1. Sort missed expert IDs by ascending NVMe disk LBA (`disk_slot_of_[layer][eid]`).
        std::sort(res.cold_eids.begin(), res.cold_eids.end(), [&](uint16_t a, uint16_t b) noexcept {
            const uint16_t la = disk_slot_of_[layer][a];
            const uint16_t lb = disk_slot_of_[layer][b];
            if (la != lb) return la < lb;
            return a < b;
        });

        const size_t k_need = res.cold_eids.size();
        res.admissions.reserve(k_need);

        if (!admit_cold || k_need == 0u) {
            for (uint16_t ce : res.cold_eids) {
                res.admissions.push_back({ce, disk_slot_of_[layer][ce], -1, -1, kNotResident});
            }
            res.generation = ++generation_;
            res.active     = true;
            has_pending_   = true;
            return true;
        }

        const uint32_t S = total_slots();
        std::vector<uint8_t> protected_slot(S, 0u);
        for (int32_t hs : res.hot_global_slots) {
            if (hs >= 0 && static_cast<uint32_t>(hs) < S) {
                protected_slot[static_cast<uint32_t>(hs)] = 1u;
            }
        }

        // 2. Collect free slots first (base slots before loan slots).
        std::vector<uint32_t> chosen_slots;
        chosen_slots.reserve(k_need);
        for (uint32_t s = 0u; s < S && chosen_slots.size() < k_need; ++s) {
            if (slots_[s].owner_layer < 0 && !slots_[s].pinned) {
                chosen_slots.push_back(s);
            }
        }

        // 3. If more slots are needed, pick victims from dynamic slots respecting:
        //    (a) !pinned && !protected_slot[s]
        //    (b) cross-layer min_layer_guarantee: a layer L2 != layer can only donate down
        //        to `min_layer_guarantee` (layer itself can always self-evict!).
        //    (c) `lru_window_frac = 0.5`: protect MRU 50% of dynamic slots from LFU thrashing!
        if (chosen_slots.size() < k_need) {
            const size_t rem_need = k_need - chosen_slots.size();

            struct Cand {
                uint32_t slot;
                uint64_t last_used;
                uint32_t lfu_score;
                int16_t  owner_layer;
                uint16_t owner_eid;
            };
            std::vector<Cand> cands;
            cands.reserve(S);
            for (uint32_t s = 0u; s < S; ++s) {
                const SlotMeta& m = slots_[s];
                if (m.owner_layer < 0 || m.pinned || protected_slot[s]) continue;
                const uint32_t ol = static_cast<uint32_t>(m.owner_layer);
                if (ol != layer && layer_resident_count_[ol] <= cfg_.min_layer_guarantee) {
                    continue;
                }
                cands.push_back(Cand{s, m.last_used, m.lfu_score, m.owner_layer, m.owner_eid});
            }

            // Compute exact deterministic recency cutoff for the protected MRU window!
            // Sort candidates by last_used ASC (oldest first); the oldest `(1 - lru_window_frac)`
            // fraction forms the unprotected eviction pool, and the newest `lru_window_frac`
            // fraction is protected unless the unprotected pool cannot satisfy `rem_need`.
            const size_t n_cands = cands.size();
            const size_t protected_mru = static_cast<size_t>(
                (static_cast<uint64_t>(n_cands) * static_cast<uint64_t>(lru_window_ppm_)) / 1000000ULL);
            const size_t unprotected_cnt = (n_cands > protected_mru) ? (n_cands - protected_mru) : 0u;

            auto cmp_oldest = [](const Cand& a, const Cand& b) noexcept {
                if (a.last_used != b.last_used) return a.last_used < b.last_used;
                if (a.owner_layer != b.owner_layer) return a.owner_layer < b.owner_layer;
                if (a.owner_eid != b.owner_eid) return a.owner_eid < b.owner_eid;
                return a.slot < b.slot;
            };

            auto cmp_victim = [&](const Cand& a, const Cand& b) noexcept {
                if (cfg_.policy == EvictionPolicy::DecayingLfu && a.lfu_score != b.lfu_score) {
                    return a.lfu_score < b.lfu_score;
                }
                if (a.last_used != b.last_used) return a.last_used < b.last_used;
                if (a.owner_layer != b.owner_layer) return a.owner_layer < b.owner_layer;
                if (a.owner_eid != b.owner_eid) return a.owner_eid < b.owner_eid;
                return a.slot < b.slot;
            };

            if (unprotected_cnt > 0u && unprotected_cnt < n_cands) {
                std::nth_element(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(unprotected_cnt),
                                 cands.end(), cmp_oldest);
                std::sort(cands.begin(), cands.begin() + static_cast<ptrdiff_t>(unprotected_cnt), cmp_victim);
                std::sort(cands.begin() + static_cast<ptrdiff_t>(unprotected_cnt), cands.end(), cmp_oldest);
            } else {
                std::sort(cands.begin(), cands.end(), cmp_victim);
            }

            std::array<uint32_t, kNumLayers> pending_layer_counts = layer_resident_count_;
            for (size_t i = 0u; i < n_cands && chosen_slots.size() < k_need; ++i) {
                const uint32_t ol = static_cast<uint32_t>(cands[i].owner_layer);
                if (ol != layer && pending_layer_counts[ol] <= cfg_.min_layer_guarantee) {
                    continue;
                }
                chosen_slots.push_back(cands[i].slot);
                if (ol != layer) {
                    --pending_layer_counts[ol];
                }
            }
            (void)rem_need;
        }

        // 4. Sort chosen target physical slots by ascending `global_slot_id` (ascending DRAM addr!)
        //    and pair `cold_eids[i]` (ascending disk LBA) <-> `chosen_slots[i]` (ascending addr)!
        std::sort(chosen_slots.begin(), chosen_slots.end());

        for (size_t i = 0u; i < k_need; ++i) {
            const uint16_t ce = res.cold_eids[i];
            const uint16_t ds = disk_slot_of_[layer][ce];
            if (i < chosen_slots.size()) {
                const uint32_t gs = chosen_slots[i];
                const SlotMeta& m = slots_[gs];
                res.admissions.push_back(GlobalPendingAdmission{
                    ce,
                    ds,
                    m.owner_layer,
                    (m.owner_eid != kInvalidExpert) ? static_cast<int32_t>(m.owner_eid) : -1,
                    static_cast<int32_t>(gs)
                });
            } else {
                res.admissions.push_back(GlobalPendingAdmission{ce, ds, -1, -1, kNotResident});
            }
        }

        res.generation = ++generation_;
        res.active     = true;
        has_pending_   = true;
        return true;
    }

    bool allocate_dynamic_slots_lba_batch(
        uint32_t layer,
        const uint16_t* eids,
        size_t count,
        GlobalLayerReservation& res,
        bool admit_cold = true
    ) {
        uint64_t bm[kBitmapWords]{};
        if (eids) {
            for (size_t i = 0u; i < count; ++i) {
                const uint16_t e = eids[i];
                if (e < kNumExperts) bm[e >> 6u] |= (1ULL << (e & 63u));
            }
        }
        return allocate_dynamic_slots_lba(layer, bm, res, admit_cold);
    }

    bool commit_reservation(GlobalLayerReservation& res) noexcept {
        if (!initialized_ || !has_pending_ || !res.active || res.generation != generation_ ||
            res.layer >= kNumLayers) {
            return false;
        }

        ++step_count_;
        const uint32_t S = total_slots();
        if (cfg_.policy == EvictionPolicy::DecayingLfu && (step_count_ % decay_interval_) == 0ULL) {
            for (uint32_t s = 0u; s < S; ++s) {
                if (slots_[s].owner_layer >= 0 && !slots_[s].pinned) {
                    slots_[s].lfu_score = static_cast<uint32_t>(
                        (static_cast<uint64_t>(slots_[s].lfu_score) * decay_num_) >> 10u);
                }
            }
        }

        // Reinforce hot experts in ascending expert-ID order
        for (size_t i = 0u; i < res.hot_eids.size(); ++i) {
            const uint16_t e = res.hot_eids[i];
            const int32_t gs = slot_of_[res.layer][e];
            if (gs >= 0 && static_cast<uint32_t>(gs) < S) {
                SlotMeta& m = slots_[static_cast<uint32_t>(gs)];
                m.last_used = ++tick_;
                if (!m.pinned) {
                    m.lfu_score = (m.lfu_score <= kLfuMaxScore - kLfuScoreUnit)
                                      ? (m.lfu_score + kLfuScoreUnit)
                                      : kLfuMaxScore;
                }
            }
        }

        // Compute median unpinned LFU score for `res.layer` once before cold admissions so
        // newly admitted experts are not immediately below untouched boot-seeded slots.
        uint32_t eff_admit_score = cfg_.lfu_admit_score;
        if (cfg_.policy == EvictionPolicy::DecayingLfu && !res.admissions.empty()) {
            uint32_t scores[kNumExperts];
            uint32_t n = 0u;
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                const int32_t gs = slot_of_[res.layer][e];
                if (gs >= 0 && static_cast<uint32_t>(gs) < S && !slots_[static_cast<uint32_t>(gs)].pinned) {
                    scores[n++] = slots_[static_cast<uint32_t>(gs)].lfu_score;
                }
            }
            if (n > 0u) {
                const uint32_t mid = n / 2u;
                std::nth_element(scores, scores + mid, scores + n);
                eff_admit_score = std::min<uint32_t>(
                    std::max<uint32_t>(cfg_.lfu_admit_score, scores[mid]), kLfuMaxScore);
            }
        }

        // Evict victims & admit cold experts in LBA-sorted order
        for (const auto& adm : res.admissions) {
            if (adm.global_slot == kNotResident) continue;
            const uint32_t gs = static_cast<uint32_t>(adm.global_slot);
            if (gs >= S) continue;
            SlotMeta& m = slots_[gs];
            if (m.owner_layer >= 0 && m.owner_eid != kInvalidExpert) {
                const uint32_t ol = static_cast<uint32_t>(m.owner_layer);
                if (ol < kNumLayers && slot_of_[ol][m.owner_eid] == adm.global_slot) {
                    slot_of_[ol][m.owner_eid] = kNotResident;
                    if (layer_resident_count_[ol] > 0u) --layer_resident_count_[ol];
                }
            }
            m.owner_layer = static_cast<int16_t>(res.layer);
            m.owner_eid   = adm.expert_id;
            m.last_used   = ++tick_;
            m.lfu_score   = eff_admit_score;
            slot_of_[res.layer][adm.expert_id] = adm.global_slot;
            ++layer_resident_count_[res.layer];
        }

        res.active   = false;
        has_pending_ = false;
        return true;
    }

    void abort_reservation(GlobalLayerReservation& res) noexcept {
        if (has_pending_ && res.active && res.generation == generation_) {
            res.active   = false;
            has_pending_ = false;
        }
    }

    void abort_reservation_invalidate_victims(GlobalLayerReservation& res) noexcept {
        if (!has_pending_ || !res.active || res.generation != generation_) return;
        const uint32_t S = total_slots();
        for (const auto& adm : res.admissions) {
            if (adm.global_slot == kNotResident) continue;
            const uint32_t gs = static_cast<uint32_t>(adm.global_slot);
            if (gs >= S) continue;
            SlotMeta& m = slots_[gs];
            if (m.owner_layer >= 0 && m.owner_eid != kInvalidExpert) {
                const uint32_t ol = static_cast<uint32_t>(m.owner_layer);
                if (ol < kNumLayers && slot_of_[ol][m.owner_eid] == adm.global_slot) {
                    slot_of_[ol][m.owner_eid] = kNotResident;
                    if (layer_resident_count_[ol] > 0u) --layer_resident_count_[ol];
                }
                m.owner_layer = -1;
                m.owner_eid   = kInvalidExpert;
                m.last_used   = 0ULL;
                m.lfu_score   = 0u;
            }
        }
        res.active   = false;
        has_pending_ = false;
    }

    // Elastic KV Loan expand / reclaim on the unified global pool.
    bool expand_global_loan(uint32_t add_slots) {
        if (!initialized_ || has_pending_ || add_slots == 0u) return false;
        if (total_slots() + add_slots > kMaxGlobalSlots) return false;
        const uint32_t old_total = total_slots();
        slots_.resize(old_total + add_slots);
        for (uint32_t s = old_total; s < old_total + add_slots; ++s) {
            slots_[s]        = SlotMeta{};
            slots_[s].loaned = 1u;
        }
        loaned_slots_ += add_slots;
        return true;
    }

    bool reclaim_global_loan(uint32_t reclaim_slots, std::vector<GlobalEvictedLoanSlot>& out_evicted) {
        out_evicted.clear();
        if (!initialized_ || has_pending_ || reclaim_slots > loaned_slots_) return false;
        const uint32_t old_total = total_slots();
        const uint32_t new_total = old_total - reclaim_slots;
        // Pre-validate atomically that evicting tail loaned slots `[new_total, old_total)`
        // never evicts a pinned slot and never pushes any donor layer below `min_layer_guarantee`.
        std::array<uint32_t, kNumLayers> tail_evicts{};
        for (uint32_t s = new_total; s < old_total; ++s) {
            const SlotMeta& m = slots_[s];
            if (m.pinned != 0u) return false;
            if (m.owner_layer >= 0 && m.owner_eid != kInvalidExpert) {
                const uint32_t ol = static_cast<uint32_t>(m.owner_layer);
                if (ol < kNumLayers && slot_of_[ol][m.owner_eid] == static_cast<int32_t>(s)) {
                    ++tail_evicts[ol];
                }
            }
        }
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (tail_evicts[l] > 0u &&
                (layer_resident_count_[l] < cfg_.min_layer_guarantee ||
                 layer_resident_count_[l] - tail_evicts[l] < cfg_.min_layer_guarantee)) {
                return false;
            }
        }
        for (uint32_t s = old_total; s > new_total; --s) {
            const uint32_t gs = s - 1u;
            SlotMeta& m       = slots_[gs];
            GlobalEvictedLoanSlot ev{};
            ev.global_slot = static_cast<int32_t>(gs);
            if (m.owner_layer >= 0 && m.owner_eid != kInvalidExpert) {
                const uint32_t ol = static_cast<uint32_t>(m.owner_layer);
                ev.owner_layer    = m.owner_layer;
                ev.expert_id      = static_cast<int32_t>(m.owner_eid);
                if (ol < kNumLayers && slot_of_[ol][m.owner_eid] == static_cast<int32_t>(gs)) {
                    slot_of_[ol][m.owner_eid] = kNotResident;
                    if (layer_resident_count_[ol] > 0u) --layer_resident_count_[ol];
                }
            }
            out_evicted.push_back(ev);
        }
        slots_.resize(new_total);
        loaned_slots_ -= reclaim_slots;
        return true;
    }

    uint64_t state_digest_u64() const noexcept {
        uint64_t h = detail::kFnvOffset;
        h = detail::fnv_mix_u64(h, 0x314C504732505444ULL); // "DTP2GPL1"
        h = detail::fnv_mix_u32(h, base_total_slots_);
        h = detail::fnv_mix_u32(h, loaned_slots_);
        h = detail::fnv_mix_u32(h, cfg_.min_layer_guarantee);
        h = detail::fnv_mix_u32(h, lru_window_ppm_);
        h = detail::fnv_mix_u64(h, tick_);
        h = detail::fnv_mix_u64(h, step_count_);
        for (uint32_t s = 0u; s < slots_.size(); ++s) {
            h = detail::fnv_mix_u16(h, static_cast<uint16_t>(slots_[s].owner_layer));
            h = detail::fnv_mix_u16(h, slots_[s].owner_eid);
            h = detail::fnv_mix_u64(h, slots_[s].last_used);
            h = detail::fnv_mix_u32(h, slots_[s].lfu_score);
        }
        return h;
    }

    bool verify_invariants() const noexcept {
        const uint32_t S = total_slots();
        if (slots_.size() != S || S > kMaxGlobalSlots) return false;
        std::array<uint32_t, kNumLayers> counted{};
        uint32_t slot_occ = 0u;
        for (uint32_t s = 0u; s < S; ++s) {
            const SlotMeta& m = slots_[s];
            if (m.owner_layer < 0) {
                if (m.owner_eid != kInvalidExpert) return false;
                continue;
            }
            const uint32_t ol = static_cast<uint32_t>(m.owner_layer);
            if (ol >= kNumLayers || m.owner_eid >= kNumExperts) return false;
            if (slot_of_[ol][m.owner_eid] != static_cast<int32_t>(s)) return false;
            ++counted[ol];
            ++slot_occ;
        }
        uint32_t map_occ = 0u;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (counted[l] != layer_resident_count_[l]) return false;
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                const int32_t gs = slot_of_[l][e];
                if (gs == kNotResident) continue;
                if (gs < 0 || static_cast<uint32_t>(gs) >= S) return false;
                if (slots_[static_cast<uint32_t>(gs)].owner_layer != static_cast<int16_t>(l) ||
                    slots_[static_cast<uint32_t>(gs)].owner_eid != static_cast<uint16_t>(e)) {
                    return false;
                }
                ++map_occ;
            }
        }
        return slot_occ == map_occ;
    }

private:
    struct SlotMeta {
        int16_t  owner_layer = -1;
        uint16_t owner_eid   = kInvalidExpert;
        uint64_t last_used   = 0ULL;
        uint32_t lfu_score   = 0u;
        uint8_t  pinned      = 0u;
        uint8_t  loaned      = 0u;
    };

    bool                       initialized_      = false;
    GlobalExpertSlotPoolConfig cfg_{};
    uint32_t                   base_total_slots_ = 0u;
    uint32_t                   loaned_slots_     = 0u;
    uint32_t                   lru_window_ppm_   = 500000u;
    uint32_t                   decay_interval_   = 4u;
    uint32_t                   decay_num_        = 1002u;
    uint64_t                   tick_             = 0ULL;
    uint64_t                   step_count_       = 0ULL;
    uint64_t                   generation_       = 0ULL;
    bool                       has_pending_      = false;

    std::vector<SlotMeta>                                     slots_;
    std::array<std::array<int32_t,  kNumExperts>, kNumLayers> slot_of_{};
    std::array<std::array<uint16_t, kNumExperts>, kNumLayers> disk_slot_of_{};
    std::array<uint32_t, kNumLayers>                          layer_resident_count_{};
};

// Atomic single-base-pointer + physical-slot-ID table shared with GPU kernels.
// GPU reads slot_ptrs[L][e] via ld.relaxed.sys.global.u64 after done_seq acquire.
struct alignas(64) Tp2SlotPtrTable {
    std::array<std::array<std::atomic<const uint8_t*>, kNumExperts>, kNumLayers> ptrs{};
    std::array<std::array<std::atomic<int32_t>,        kNumExperts>, kNumLayers> slot_ids{};

    Tp2SlotPtrTable() noexcept { clear(); }

    void clear() noexcept {
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                ptrs[l][e].store(nullptr, std::memory_order_relaxed);
                slot_ids[l][e].store(kNotResident, std::memory_order_relaxed);
            }
        }
    }

    void publish(uint32_t layer, uint16_t eid, const uint8_t* ptr, int32_t slot_id) noexcept {
        if (layer >= kNumLayers || eid >= kNumExperts) return;
        slot_ids[layer][eid].store(slot_id, std::memory_order_release);
        ptrs[layer][eid].store(ptr, std::memory_order_release);
    }

    void clear_entry(uint32_t layer, uint16_t eid) noexcept {
        if (layer >= kNumLayers || eid >= kNumExperts) return;
        ptrs[layer][eid].store(nullptr, std::memory_order_release);
        slot_ids[layer][eid].store(kNotResident, std::memory_order_release);
    }

    const uint8_t* load_ptr_acquire(uint32_t layer, uint16_t eid) const noexcept {
        if (layer >= kNumLayers || eid >= kNumExperts) return nullptr;
        return ptrs[layer][eid].load(std::memory_order_acquire);
    }

    int32_t load_slot_id_acquire(uint32_t layer, uint16_t eid) const noexcept {
        if (layer >= kNumLayers || eid >= kNumExperts) return kNotResident;
        return slot_ids[layer][eid].load(std::memory_order_acquire);
    }

    uint64_t slot_id_digest_u64() const noexcept {
        uint64_t h = detail::kFnvOffset;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                h = detail::fnv_mix_u32(
                    h, static_cast<uint32_t>(slot_ids[l][e].load(std::memory_order_acquire)));
            }
        }
        return h;
    }
};

class Tp2ExpertCacheDir {
public:
    Tp2ExpertCacheDir() = default;

    bool init(const Tp2ExpertCacheConfig& cfg, const LayerOrderTable* preload_order = nullptr) {
        if (cfg.avg_cap == 0u || cfg.avg_cap > kNumExperts) return false;
        if (cfg.expert_slot_bytes == 0ULL || (cfg.expert_slot_bytes % kPageBytes) != 0ULL) return false;
        const ExpertSlabLayout slab_layout = expert_slab_layout(cfg.expert_slot_bytes);
        if (!slab_layout.valid() || !ds41::tp::uses_nvme_offload(static_cast<int>(cfg.world_size))) return false;

        LayerOrderTable order = preload_order ? *preload_order : make_identity_order();
        if (!validate_order_table(order)) return false;

        cfg_ = cfg;
        fewest_residents_ = kNumExperts;
        if (cfg.has_explicit_layer_caps) {
            uint64_t sum = 0ULL;
            min_base_cap_ = kNumExperts;
            max_base_cap_ = 0u;
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                const uint32_t c = std::clamp<uint32_t>(cfg.explicit_layer_caps[l], 1u, kNumExperts);
                base_caps_[l] = c;
                sum += c;
                if (c < min_base_cap_) min_base_cap_ = c;
                if (c > max_base_cap_) max_base_cap_ = c;
            }
            cfg_.avg_cap = static_cast<uint32_t>(sum / kNumLayers);
        } else {
            compute_layer_caps(cfg.avg_cap, cfg.nonuniform_caps, base_caps_,
                               min_base_cap_, max_base_cap_, cfg.min_layer_floor);
        }

        compute_layer_pins(base_caps_, cfg.explicit_pin, cfg.pin_ratio_pct,
                           cfg.min_dyn_headroom, layer_pins_, min_pin_, max_pin_);

        // Compute deterministic order digest over initial resident sets [0 .. base_caps_[L] - 1]
        uint64_t oh = detail::kFnvOffset;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t s = 0u; s < base_caps_[l]; ++s) {
                oh = detail::fnv_mix_u16(oh, order[l][s]);
            }
        }

        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            layers_[l].init(l, base_caps_[l], layer_pins_[l], cfg.policy,
                            cfg.lfu_admit_score, cfg.mru_protect_steps);
            for (uint32_t s = 0u; s < base_caps_[l]; ++s) {
                // Tiny deterministic boot tie-breaker score so early evictions follow hotset rank
                const uint32_t boot_score =
                    (cfg.policy == EvictionPolicy::DecayingLfu)
                        ? (Tp2LayerDirectory::kLfuScoreUnit + (base_caps_[l] - s))
                        : Tp2LayerDirectory::kLfuScoreUnit;
                if (!layers_[l].assign_initial(s, order[l][s], boot_score)) {
                    return false;
                }
            }
        }

        agreement_ = Tp2ResidencyAgreement{};
        agreement_.world_size        = cfg_.world_size;
        agreement_.num_layers        = kNumLayers;
        agreement_.num_experts       = kNumExperts;
        agreement_.avg_cap           = cfg_.avg_cap;
        agreement_.min_layer_cap     = min_base_cap_;
        agreement_.max_layer_cap     = max_base_cap_;
        agreement_.prefill_chunk_m   = cfg_.prefill_chunk_m;
        agreement_.slab_split_slots  = slab_layout.split_slots;
        agreement_.staging_slots      = cfg_.staging_slots;
        agreement_.overflow_slots     = cfg_.overflow_slots;
        agreement_.prefill_bank_slots = cfg_.prefill_bank_slots;
        agreement_.expert_slot_bytes = cfg_.expert_slot_bytes;
        agreement_.nonuniform_caps   = cfg_.nonuniform_caps ? 1u : 0u;
        agreement_.eviction_policy   = static_cast<uint8_t>(cfg_.policy);
        agreement_.backing_mode      = static_cast<uint8_t>(cfg_.backing_mode);
        agreement_.reserved          = 0u;
        agreement_.boot_meta_digest  = cfg_.boot_meta_digest;
        agreement_.order_digest      = oh;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            agreement_.layer_cap[l] = static_cast<uint16_t>(base_caps_[l]);
            agreement_.layer_pin[l] = static_cast<uint16_t>(layer_pins_[l]);
        }
        startup_digest_ = compute_residency_agreement_digest(agreement_);
        preload_order_  = order;
        has_global_pool_ = false;
        if (cfg.use_global_slot_pool) {
            GlobalExpertSlotPoolConfig gcfg{};
            uint32_t sum_caps = 0u;
            for (uint32_t l = 0u; l < kNumLayers; ++l) sum_caps += base_caps_[l];
            gcfg.total_slots             = (cfg.global_total_slots > 0u) ? cfg.global_total_slots : sum_caps;
            gcfg.min_layer_guarantee     = std::min<uint32_t>(cfg.min_layer_floor, min_base_cap_);
            gcfg.static_pinned_per_layer = min_pin_;
            gcfg.lru_window_frac         = cfg.lru_window_frac;
            gcfg.lfu_half_life           = cfg.lfu_half_life;
            gcfg.policy                  = cfg.policy;
            gcfg.lfu_admit_score         = cfg.lfu_admit_score;
            const bool use_caps = (gcfg.total_slots == sum_caps);
            if (!global_pool_.init(gcfg, &order, use_caps ? &base_caps_ : nullptr)) {
                return false;
            }
            has_global_pool_ = true;
        }
        initialized_    = true;
        return true;
    }

    bool init_from_expb(const Tp2ExpertCacheConfig& cfg, const Ds41ExpbIndex& expb_idx) {
        LayerOrderTable order{};
        if (!extract_layer_order_from_expb(expb_idx, order)) return false;
        return init(cfg, &order);
    }

    bool is_initialized() const noexcept { return initialized_; }

    const Tp2ExpertCacheConfig&  config() const noexcept { return cfg_; }
    const Tp2ResidencyAgreement& residency_agreement() const noexcept { return agreement_; }
    uint64_t                     startup_digest_u64() const noexcept { return startup_digest_; }
    const LayerOrderTable&       preload_order() const noexcept { return preload_order_; }

    uint32_t min_layer_base_cap() const noexcept { // without loan slots
        uint32_t mn = kNumExperts;
        for (const auto& layer : layers_) mn = std::min(mn, layer.base_cap());
        return mn;
    }

    // Residents of the emptiest layer that has free base slots, which are those that a prefill has given back.
    // kNumExperts: no layer has any. From the last count_residents(), so it does not change during a forward pass.
    uint32_t fewest_residents() const noexcept { return fewest_residents_; }

    void count_residents() noexcept {
        fewest_residents_ = kNumExperts;
        for (const auto& layer : layers_) {
            const uint32_t n = layer.resident_count();
            if (n < layer.base_cap()) fewest_residents_ = std::min(fewest_residents_, n);
        }
    }

    uint32_t min_layer_cap() const noexcept {
        uint32_t mn = kNumExperts;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint32_t c = layers_[l].effective_cap();
            if (c < mn) mn = c;
        }
        return mn;
    }

    uint32_t max_layer_cap() const noexcept {
        uint32_t mx = 0u;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint32_t c = layers_[l].effective_cap();
            if (c > mx) mx = c;
        }
        return mx;
    }

    uint32_t layer_cap(uint32_t layer) const noexcept {
        return (layer < kNumLayers) ? layers_[layer].effective_cap() : 0u;
    }

    uint32_t layer_base_cap(uint32_t layer) const noexcept {
        return (layer < kNumLayers) ? layers_[layer].base_cap() : 0u;
    }

    uint32_t layer_loaned_cap(uint32_t layer) const noexcept {
        return (layer < kNumLayers) ? layers_[layer].loaned_cap() : 0u;
    }

    uint32_t layer_pin(uint32_t layer) const noexcept {
        return (layer < kNumLayers) ? layers_[layer].pin_count() : 0u;
    }

    uint64_t total_effective_slots() const noexcept {
        uint64_t total = 0ULL;
        for (uint32_t l = 0u; l < kNumLayers; ++l) total += layers_[l].effective_cap();
        return total;
    }

    uint64_t total_loaned_slots() const noexcept {
        uint64_t total = 0ULL;
        for (uint32_t l = 0u; l < kNumLayers; ++l) total += layers_[l].loaned_cap();
        return total;
    }

    // Batch safety guard: M * 6 <= min_layer_cap (returns false -> caller must use scratch sub-pass!).
    bool batch_fits_single_pass(uint32_t batch_rows_m) const noexcept {
        return static_cast<uint64_t>(batch_rows_m) * static_cast<uint64_t>(kTopK) <=
               static_cast<uint64_t>(min_layer_cap());
    }

    uint32_t max_safe_single_pass_m() const noexcept {
        return min_layer_cap() / kTopK;
    }

    bool needs_scratch_subpass(uint32_t batch_rows_m) const noexcept {
        return !batch_fits_single_pass(batch_rows_m);
    }

    // Decode reservation / commit / abort
    bool reserve_decode_batch(
        uint32_t layer,
        const uint16_t* eids,
        size_t count,
        LayerReservation& res,
        bool admit_cold = true
    ) {
        if (!initialized_ || layer >= kNumLayers) return false;
        return layers_[layer].reserve_decode_batch(eids, count, res, admit_cold);
    }

    bool reserve_decode_bitmap(
        uint32_t layer,
        const uint64_t active_bm[kBitmapWords],
        LayerReservation& res,
        bool admit_cold = true
    ) {
        if (!initialized_ || layer >= kNumLayers) return false;
        return layers_[layer].reserve_decode_bitmap(active_bm, res, admit_cold);
    }

    bool commit_reservation(LayerReservation& res) noexcept {
        if (!initialized_ || res.layer >= kNumLayers) return false;
        return layers_[res.layer].commit_reservation(res);
    }

    // See Tp2LayerDirectory::settle_step.
    void settle_step(uint32_t layer) noexcept {
        if (initialized_ && layer < kNumLayers) layers_[layer].settle_step();
    }

    void abort_reservation(LayerReservation& res) noexcept {
        if (!initialized_ || res.layer >= kNumLayers) return;
        layers_[res.layer].abort_reservation(res);
    }

    void abort_reservation_invalidate_victims(LayerReservation& res) noexcept {
        if (!initialized_ || res.layer >= kNumLayers) return;
        layers_[res.layer].abort_reservation_invalidate_victims(res);
    }

    // Strict const prefill classification (NEVER mutates decode directory!)
    bool classify_prefill_batch(
        uint32_t layer,
        const uint16_t* eids,
        size_t count,
        std::vector<uint16_t>& out_hot,
        std::vector<int32_t>& out_hot_slots,
        std::vector<uint16_t>& out_cold
    ) const {
        if (!initialized_ || layer >= kNumLayers) return false;
        layers_[layer].classify_const(eids, count, out_hot, out_hot_slots, out_cold);
        return true;
    }

    // Optional deterministic post-prefill Top-K routing histogram lockstep admission.
    PrefillAdmissionPlan plan_post_prefill_admission(
        const PrefillRoutingHistogram& hist,
        uint32_t max_admit_per_layer
    ) const {
        PrefillAdmissionPlan plan{};
        if (!initialized_ || max_admit_per_layer == 0u) return plan;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (layers_[l].has_pending()) return PrefillAdmissionPlan{};
        }
        plan.entries.reserve(size_t(kNumLayers) * max_admit_per_layer);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (!layers_[l].plan_post_prefill_admit(hist, max_admit_per_layer, plan.entries)) {
                return PrefillAdmissionPlan{};
            }
        }
        plan.valid = true;
        return plan;
    }

    bool commit_post_prefill_admission(const PrefillAdmissionPlan& plan) noexcept {
        if (!initialized_ || !plan.valid) return false;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (layers_[l].has_pending()) return false;
        }
        for (const auto& entry : plan.entries) {
            if (entry.layer >= kNumLayers) return false;
            if (!layers_[entry.layer].apply_post_prefill_entry(entry)) return false;
        }
        return true;
    }

    // Atomic all-layer Elastic Idle-KV Loan expand / reclaim (fails closed if any layer invalid).
    // Optionally acquires `io_mu` (e.g., Tp2NvmeProxy::io_mutex()) and issues ARM64 `dmb osh`
    // after clearing reclaimed `slot_table` pointers to prevent GPU UAF during VMM unmap.
    bool expand_layer_caps(
        const std::array<uint32_t, kNumLayers>& add_slots,
        std::mutex* io_mu = nullptr
    ) noexcept {
        std::unique_lock<std::mutex> lk;
        if (io_mu) lk = std::unique_lock<std::mutex>(*io_mu);
        if (!initialized_) return false;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (!layers_[l].can_expand_loan(add_slots[l])) return false;
        }
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            (void)layers_[l].expand_loan(add_slots[l]);
        }
        return true;
    }

    bool expand_layer_caps_uniform(uint32_t add_per_layer, std::mutex* io_mu = nullptr) noexcept {
        std::unique_lock<std::mutex> lk;
        if (io_mu) lk = std::unique_lock<std::mutex>(*io_mu);
        if (!initialized_) return false;
        std::array<uint32_t, kNumLayers> add{};
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint32_t avail = kNumExperts - layers_[l].effective_cap();
            add[l] = std::min<uint32_t>(add_per_layer, avail);
        }
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (!layers_[l].can_expand_loan(add[l])) return false;
        }
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            (void)layers_[l].expand_loan(add[l]);
        }
        return true;
    }

    bool reclaim_loaned_slots(
        const std::array<uint32_t, kNumLayers>& reclaim_slots,
        std::vector<EvictedLoanSlot>& out_evicted,
        Tp2SlotPtrTable* slot_table = nullptr,
        std::mutex* io_mu = nullptr
    ) {
        std::unique_lock<std::mutex> lk;
        if (io_mu) lk = std::unique_lock<std::mutex>(*io_mu);
        out_evicted.clear();
        if (!initialized_) return false;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (!layers_[l].can_reclaim_loan(reclaim_slots[l])) return false;
        }
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            (void)layers_[l].reclaim_loan(reclaim_slots[l], out_evicted);
        }
        if (slot_table) {
            for (const auto& ev : out_evicted) {
                if (ev.expert_id >= 0) {
                    slot_table->clear_entry(ev.layer, static_cast<uint16_t>(ev.expert_id));
                }
            }
            // Flush cleared slot_table pointers across Grace-Blackwell C2C before releasing io_mu
            // or unmapping reclaimed physical VMM granules.
            host_to_gpu_dma_fence();
        }
        return true;
    }

    bool reclaim_all_loaned_slots(
        std::vector<EvictedLoanSlot>& out_evicted,
        Tp2SlotPtrTable* slot_table = nullptr,
        std::mutex* io_mu = nullptr
    ) {
        std::unique_lock<std::mutex> lk;
        if (io_mu) lk = std::unique_lock<std::mutex>(*io_mu);
        out_evicted.clear();
        if (!initialized_) return false;
        std::array<uint32_t, kNumLayers> rec{};
        for (uint32_t l = 0u; l < kNumLayers; ++l) rec[l] = layers_[l].loaned_cap();
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (!layers_[l].can_reclaim_loan(rec[l])) return false;
        }
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            (void)layers_[l].reclaim_loan(rec[l], out_evicted);
        }
        if (slot_table) {
            for (const auto& ev : out_evicted) {
                if (ev.expert_id >= 0) {
                    slot_table->clear_entry(ev.layer, static_cast<uint16_t>(ev.expert_id));
                }
            }
            host_to_gpu_dma_fence();
        }
        return true;
    }

    // Ends every loan (Tp2LayerDirectory::reclaim_loan_keep_hot), all layers or none.
    bool reclaim_loans_keep_hot(std::vector<LoanMove>& moves, std::vector<EvictedLoanSlot>& out_evicted) {
        if (!initialized_ || has_global_pool_) return false;
        for (const auto& layer : layers_) {
            if (layer.has_pending() || layer.lent_cap() != 0u) return false;
        }
        // Room for everything first, so that no exception stops this halfway.
        const size_t most = static_cast<size_t>(total_loaned_slots());
        moves.reserve(moves.size() + most);
        out_evicted.reserve(out_evicted.size() + most);
        bool ok = true;
        for (auto& layer : layers_) ok = layer.reclaim_loan_keep_hot(moves, out_evicted) && ok;
        return ok;
    }

    // Lends the last slots of each layer, all layers or none. The caller holds the lock of the proxy
    // (Tp2NvmeProxy::lend_resident_slots) and clears the pointers of `out_evicted`.
    bool lend_slots(const std::array<uint32_t, kNumLayers>& slots, std::vector<EvictedLoanSlot>& out_evicted) {
        out_evicted.clear();
        if (!initialized_ || has_global_pool_) return false;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (slots[l] > 0u && !layers_[l].can_lend_slots(slots[l])) return false;
        }
        out_evicted.reserve(std::accumulate(slots.begin(), slots.end(), size_t{0})); // no exception stops this halfway
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (slots[l] > 0u) (void)layers_[l].lend_slots(slots[l], out_evicted);
        }
        count_residents();
        return true;
    }

    void return_slots() noexcept {
        for (auto& layer : layers_) layer.return_slots();
        count_residents();
    }

    const Tp2LayerDirectory& layer(uint32_t l) const noexcept { return layers_[l]; }
    Tp2LayerDirectory&       layer_mut(uint32_t l) noexcept { return layers_[l]; }

    bool is_expert_resident(uint32_t layer, uint16_t eid) const noexcept {
        return layer < kNumLayers && layers_[layer].is_resident(eid);
    }

    int32_t ram_slot_of(uint32_t layer, uint16_t eid) const noexcept {
        return (layer < kNumLayers) ? layers_[layer].slot_of(eid) : kNotResident;
    }

    uint64_t state_digest_u64() const {
        uint64_t h = detail::kFnvOffset;
        h = detail::fnv_mix_u64(h, startup_digest_);
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            h = detail::fnv_mix_u64(h, layers_[l].state_digest_u64());
        }
        return h;
    }

    bool verify_all_invariants() const noexcept {
        if (!initialized_) return false;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (!layers_[l].verify_invariants()) return false;
        }
        if (has_global_pool_ && !global_pool_.verify_invariants()) return false;
        return true;
    }

    // Stage B W1 optional GlobalExpertSlotPool accessors (zero impact when inactive).
    bool has_global_pool() const noexcept { return has_global_pool_; }
    const GlobalExpertSlotPool& global_pool() const noexcept { return global_pool_; }
    GlobalExpertSlotPool&       global_pool_mut() noexcept { return global_pool_; }

    bool allocate_dynamic_slots_lba(
        uint32_t layer,
        const uint64_t active_bm[kBitmapWords],
        GlobalLayerReservation& res,
        bool admit_cold = true
    ) {
        if (!initialized_ || !has_global_pool_) return false;
        return global_pool_.allocate_dynamic_slots_lba(layer, active_bm, res, admit_cold);
    }

private:
    bool                                        initialized_    = false;
    bool                                        has_global_pool_ = false;
    Tp2ExpertCacheConfig                        cfg_{};
    std::array<uint32_t, kNumLayers>            base_caps_{};
    std::array<uint32_t, kNumLayers>            layer_pins_{};
    uint32_t                                    min_base_cap_   = 0u;
    uint32_t                                    max_base_cap_   = 0u;
    uint32_t                                    min_pin_        = 0u;
    uint32_t                                    max_pin_        = 0u;
    Tp2ResidencyAgreement                       agreement_{};
    uint64_t                                    startup_digest_ = 0ULL;
    uint32_t                                    fewest_residents_ = kNumExperts; // see fewest_residents()
    LayerOrderTable                             preload_order_{};
    std::array<Tp2LayerDirectory, kNumLayers>   layers_{};
    GlobalExpertSlotPool                        global_pool_{};
};

} // namespace ds41::tp2
