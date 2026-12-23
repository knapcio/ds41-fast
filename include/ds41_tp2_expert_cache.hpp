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
//       * Mode B (DirectHostNumaVmm, A/B mode): 4 < 1 GiB HOST_NUMA VMM
//         sub-slabs/layer (112 x 9.00 MiB = 1,008 MiB = 504 x 2 MiB hugepages
//         each, strictly below Linux's 1 GiB IORING_REGISTER_BUFFERS limit).
//   - Strict prefill isolation: prefill classification is const and NEVER
//     mutates the decode directory; optional deterministic post-prefill Top-K
//     routing histogram admission runs explicitly between prefill and decode.
//   - Full uncompressed startup residency agreement & 64-bit FNV-1a digest.
//   - Batch capacity guard (M * 6 <= min_layer_cap) signaling scratch sub-pass
//     fallback for wide batches (M > min_layer_cap / 6).
//   - Atomic all-layer Elastic Idle-KV Loan expand_layer_caps() /
//     reclaim_loaned_slots() with zero dangling pointers.
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace ds41::tp2 {

// ============================================================================
// Exact TP=2 DeepSeek-V4.1-Flash-1214 Geometry & 9.000 MiB Aligned Expert Blob
// ============================================================================

inline constexpr uint32_t kNumLayers        = static_cast<uint32_t>(ds41::kNumLayers);        // 40
inline constexpr uint32_t kNumExperts       = static_cast<uint32_t>(ds41::kNumRoutedExperts); // 384
inline constexpr uint32_t kTopK             = static_cast<uint32_t>(ds41::kTopK);             // 6
inline constexpr uint32_t kBitmapWords      = (kNumExperts + 63u) / 64u;                      // 6 (6*64=384 exact)
inline constexpr uint32_t kWorldSizeTp2     = 2u;
inline constexpr uint32_t kHiddenSize       = static_cast<uint32_t>(ds41::kHiddenSize);       // 5120
inline constexpr uint32_t kInterRank        = static_cast<uint32_t>(ds41::kMoeInterSize) / kWorldSizeTp2; // 1152

static_assert(kNumLayers == 40u, "TP=2 cache expects 40 MoE layers");
static_assert(kNumExperts == 384u, "TP=2 cache expects 384 routed experts per layer");
static_assert(kBitmapWords * 64u == kNumExperts, "Bitmap words must cover kNumExperts exactly");
static_assert(kInterRank == 1152u, "TP=2 I_rank must be 1152");

// Contiguous single-base-pointer TP=2 routed expert blob:
//   [w1.weight, w3.weight, w2.weight, w1.scale, w3.scale, w2.scale, zero pad]
// Padded to 9.000 MiB = 9,437,184 B = 72 x 128 KiB = 9 x 8 mod-8 exact!
inline constexpr uint64_t kExpertW1Bytes    = 2949120ULL; // [1152, 2560] MXFP4 (45 * 64 KiB)
inline constexpr uint64_t kExpertW3Bytes    = 2949120ULL; // [1152, 2560] MXFP4 (45 * 64 KiB)
inline constexpr uint64_t kExpertW2Bytes    = 2949120ULL; // [5120,  576] MXFP4 (45 * 64 KiB)
inline constexpr uint64_t kExpertS1Bytes    = 184320ULL;  // [1152,  160] UE8M0 (45 * 4 KiB)
inline constexpr uint64_t kExpertS3Bytes    = 184320ULL;  // [1152,  160] UE8M0 (45 * 4 KiB)
inline constexpr uint64_t kExpertS2Bytes    = 184320ULL;  // [5120,   36] UE8M0 (45 * 4 KiB)

inline constexpr uint64_t kOffW1Weight      = 0ULL;
inline constexpr uint64_t kOffW3Weight      = kOffW1Weight + kExpertW1Bytes;
inline constexpr uint64_t kOffW2Weight      = kOffW3Weight + kExpertW3Bytes;
inline constexpr uint64_t kOffW1Scale       = kOffW2Weight + kExpertW2Bytes;
inline constexpr uint64_t kOffW3Scale       = kOffW1Scale  + kExpertS1Bytes;
inline constexpr uint64_t kOffW2Scale       = kOffW3Scale  + kExpertS3Bytes;
inline constexpr uint64_t kExpertRawBytes   = kOffW2Scale  + kExpertS2Bytes; // 9,400,320 B
inline constexpr uint64_t kExpertSlotBytes  = 9437184ULL;                    // 9.000 MiB (9,216 KiB)
inline constexpr uint64_t kExpertPadBytes   = kExpertSlotBytes - kExpertRawBytes; // 36,864 B

inline constexpr uint32_t kPageBytes        = 4096u;
inline constexpr uint32_t kTmaAlignBytes    = 65536u;
inline constexpr uint32_t kMdtsBytes        = 131072u; // 128 KiB GB10 hardware max_hw_sectors_kb
inline constexpr uint32_t kIrqModulus       = 8u;      // Gen4 NVMe mod-8 IRQ coalescing alignment
inline constexpr uint32_t kExpertMdtsChunks = static_cast<uint32_t>(kExpertSlotBytes / kMdtsBytes); // 72

static_assert(kExpertRawBytes == 9400320ULL, "TP=2 raw expert byte size mismatch");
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

// Linux IORING_REGISTER_BUFFERS 1 GiB per-iovec cap -> 4 x 1,008 MiB slabs/layer
inline constexpr uint64_t kMaxRegisteredBufBytes = 1ULL << 30; // 1 GiB
inline constexpr uint64_t kVmmHugepageBytes      = 2ULL << 20; // 2 MiB
inline constexpr uint32_t kSlabSplitSlots        = 112u;       // 112 * 9 MiB = 1,008 MiB = 504 * 2 MiB
inline constexpr uint32_t kSlabsPerLayer         = 4u;         // 4 * 112 = 448 >= 384
inline constexpr uint32_t kLayerSlabBufCount     = kNumLayers * kSlabsPerLayer; // 160

static_assert(uint64_t(kSlabSplitSlots) * kExpertSlotBytes < kMaxRegisteredBufBytes,
              "Per-slab byte size must stay strictly below Linux 1 GiB IORING_REGISTER_BUFFERS cap");
static_assert((uint64_t(kSlabSplitSlots) * kExpertSlotBytes) % kVmmHugepageBytes == 0ULL,
              "Per-slab byte size must be an exact multiple of 2 MiB VMM hugepages");
static_assert(kSlabsPerLayer * kSlabSplitSlots >= kNumExperts,
              "4 sub-slabs per layer must cover up to 384/384 resident experts");

inline constexpr uint16_t kInvalidExpert = 0xFFFFu;
inline constexpr int32_t  kNotResident   = -1;

// File format magics for atomic hotset / rank-ordered sidecar loading
inline constexpr uint64_t kHotsetMagic   = 0x31544F4831345344ULL; // "DS41HOT1"
inline constexpr uint64_t kOrderMagic    = 0x3144524F31345344ULL; // "DS41ORD1"

enum class PoolBackingMode : uint8_t {
    // Mode A (Recommended Hybrid): hot resident pool in cudaMalloc (1,453 GB/s L2) +
    // cold demand staging ring, double-buffered prefill scratch banks & doorbell in
    // CU_MEM_LOCATION_TYPE_HOST_NUMA VMM (direct O_DIRECT io_uring READ_FIXED + async D2D promote).
    HybridCudaMallocHostNuma = 0u,
    // Mode B (Direct-to-VMM A/B mode): 4 < 1 GiB HOST_NUMA VMM sub-slabs/layer
    // (112 x 9.00 MiB = 1,008 MiB each) with zero-copy direct-to-victim READ_FIXED.
    DirectHostNumaVmm        = 1u,
};

enum class EvictionPolicy : uint8_t {
    Lru         = 0u,
    DecayingLfu = 1u,
};

inline constexpr uint32_t slot_sub_slab(uint32_t slot) noexcept {
    return slot / kSlabSplitSlots;
}

inline constexpr uint64_t slot_offset_in_slab(uint32_t slot, uint64_t slot_bytes = kExpertSlotBytes) noexcept {
    return static_cast<uint64_t>(slot % kSlabSplitSlots) * slot_bytes;
}

inline constexpr uint32_t direct_vmm_buf_index(uint32_t layer, uint32_t slot) noexcept {
    return layer * kSlabsPerLayer + slot_sub_slab(slot);
}

// Calibrated 40-layer non-uniform capacity curve anchored at avg_cap = 280 (exact sum = 11,200).
// Allocates higher capacity to broad early layers (L0..L3) and trims sharper middle layers (L14/L16).
inline constexpr std::array<uint16_t, kNumLayers> kCalibratedLayerCaps280 = {
    348u, 336u, 312u, 304u, 296u, 296u, 288u, 294u, 280u, 288u,
    278u, 276u, 288u, 276u, 248u, 286u, 242u, 276u, 266u, 288u,
    292u, 284u, 280u, 276u, 272u, 270u, 268u, 266u, 264u, 262u,
    266u, 268u, 270u, 272u, 274u, 272u, 270u, 268u, 270u, 270u,
};

inline constexpr uint32_t kCalibratedBaseAvgCap = 280u;
inline constexpr uint32_t kDefaultMinLayerFloor = 192u; // Covers M <= 32 single-pass (32 * 6 = 192)

namespace detail {
inline constexpr uint64_t sum_calibrated_caps() noexcept {
    uint64_t s = 0ULL;
    for (uint32_t l = 0u; l < kNumLayers; ++l) s += kCalibratedLayerCaps280[l];
    return s;
}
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

static_assert(detail::sum_calibrated_caps() == uint64_t(kNumLayers) * kCalibratedBaseAvgCap,
              "Calibrated 40-layer cap curve must sum exactly to 40 * 280");

// ============================================================================
// Deterministic Per-Layer Capacity & Pin Floor Computation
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

    const uint32_t min_floor = std::min<uint32_t>(min_floor_req, clamped_avg);
    const int32_t  shift     = static_cast<int32_t>(clamped_avg) - static_cast<int32_t>(kCalibratedBaseAvgCap);

    int64_t sum = 0;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        int32_t v = static_cast<int32_t>(kCalibratedLayerCaps280[l]) + shift;
        if (v < static_cast<int32_t>(min_floor))   v = static_cast<int32_t>(min_floor);
        if (v > static_cast<int32_t>(kNumExperts)) v = static_cast<int32_t>(kNumExperts);
        out_caps[l] = static_cast<uint32_t>(v);
        sum += v;
    }

    const int64_t target = static_cast<int64_t>(kNumLayers) * static_cast<int64_t>(clamped_avg);
    int64_t rem = target - sum;
    if (rem != 0) {
        std::array<uint32_t, kNumLayers> prio{};
        for (uint32_t l = 0u; l < kNumLayers; ++l) prio[l] = l;
        if (rem > 0) {
            std::sort(prio.begin(), prio.end(), [](uint32_t a, uint32_t b) noexcept {
                if (kCalibratedLayerCaps280[a] != kCalibratedLayerCaps280[b]) {
                    return kCalibratedLayerCaps280[a] > kCalibratedLayerCaps280[b];
                }
                return a < b;
            });
            while (rem > 0) {
                bool progressed = false;
                for (uint32_t l : prio) {
                    if (rem == 0) break;
                    if (out_caps[l] < kNumExperts) {
                        ++out_caps[l];
                        --rem;
                        progressed = true;
                    }
                }
                if (!progressed) break;
            }
        } else {
            std::sort(prio.begin(), prio.end(), [](uint32_t a, uint32_t b) noexcept {
                if (kCalibratedLayerCaps280[a] != kCalibratedLayerCaps280[b]) {
                    return kCalibratedLayerCaps280[a] < kCalibratedLayerCaps280[b];
                }
                return a < b;
            });
            while (rem < 0) {
                bool progressed = false;
                for (uint32_t l : prio) {
                    if (rem == 0) break;
                    if (out_caps[l] > min_floor) {
                        --out_caps[l];
                        ++rem;
                        progressed = true;
                    }
                }
                if (!progressed) break;
            }
        }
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

// Parses a DS41HOT1 binary file into a temporary table and swaps into out_order
// ONLY after every layer's 384-element permutation validates cleanly.
inline bool load_hotset_order_atomic(const std::string& path, LayerOrderTable& out_order) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff raw_sz = f.tellg();
    constexpr size_t kLayerRecU16 = 1u + kNumExperts; // [uint16_t layer_cap, uint16_t eids[384]]
    constexpr size_t kExpectedBytes = 32u + size_t(kNumLayers) * kLayerRecU16 * sizeof(uint16_t);
    if (raw_sz != static_cast<std::streamoff>(kExpectedBytes)) return false;

    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(kExpectedBytes);
    if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(kExpectedBytes))) {
        return false;
    }

    uint64_t magic = 0ULL;
    uint32_t ver = 0u, nl = 0u, ne = 0u;
    std::memcpy(&magic, buf.data() + 0u, 8u);
    std::memcpy(&ver,   buf.data() + 8u, 4u);
    std::memcpy(&nl,    buf.data() + 12u, 4u);
    std::memcpy(&ne,    buf.data() + 16u, 4u);
    if (magic != kHotsetMagic || ver != 1u || nl != kNumLayers || ne != kNumExperts) {
        return false;
    }

    LayerOrderTable tmp{};
    const uint8_t* base = buf.data() + 32u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const uint8_t* rec = base + size_t(l) * kLayerRecU16 * sizeof(uint16_t);
        std::array<uint8_t, kNumExperts> seen{};
        for (uint32_t s = 0u; s < kNumExperts; ++s) {
            uint16_t e = 0u;
            std::memcpy(&e, rec + size_t(1u + s) * sizeof(uint16_t), sizeof(uint16_t));
            if (e >= kNumExperts || seen[e] != 0u) return false;
            seen[e] = 1u;
            tmp[l][s] = e;
        }
    }
    out_order = tmp;
    return true;
}

inline bool write_hotset_order_atomic(
    const std::string& path,
    const std::array<uint32_t, kNumLayers>& layer_caps,
    uint32_t avg_cap,
    uint32_t min_pin,
    const LayerOrderTable& order
) {
    if (!validate_order_table(order)) return false;
    constexpr size_t kLayerRecU16 = 1u + kNumExperts;
    constexpr size_t kTotalBytes  = 32u + size_t(kNumLayers) * kLayerRecU16 * sizeof(uint16_t);
    std::vector<uint8_t> buf(kTotalBytes, 0u);

    const uint64_t magic = kHotsetMagic;
    const uint32_t ver   = 1u;
    const uint32_t nl    = kNumLayers;
    const uint32_t ne    = kNumExperts;
    std::memcpy(buf.data() + 0u,  &magic,   8u);
    std::memcpy(buf.data() + 8u,  &ver,     4u);
    std::memcpy(buf.data() + 12u, &nl,      4u);
    std::memcpy(buf.data() + 16u, &ne,      4u);
    std::memcpy(buf.data() + 20u, &avg_cap, 4u);
    std::memcpy(buf.data() + 24u, &min_pin, 4u);

    uint8_t* base = buf.data() + 32u;
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        uint8_t* rec = base + size_t(l) * kLayerRecU16 * sizeof(uint16_t);
        const uint16_t lcap = static_cast<uint16_t>(std::min<uint32_t>(layer_caps[l], kNumExperts));
        std::memcpy(rec, &lcap, sizeof(uint16_t));
        std::memcpy(rec + sizeof(uint16_t), order[l].data(), kNumExperts * sizeof(uint16_t));
    }

    const std::string tmp_path = path + ".tmp";
    {
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f || !f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
            return false;
        }
        f.flush();
        if (!f.good()) return false;
    }
    return std::rename(tmp_path.c_str(), path.c_str()) == 0;
}

// ============================================================================
// Full Uncompressed Startup Residency Agreement (Zero Hash-Collision Gaps)
// ============================================================================

struct Tp2ResidencyAgreement {
    uint32_t version           = 1u;
    uint32_t world_size        = kWorldSizeTp2;
    uint32_t num_layers        = kNumLayers;
    uint32_t num_experts       = kNumExperts;
    uint32_t avg_cap           = kCalibratedBaseAvgCap;
    uint32_t min_layer_cap     = 0u;
    uint32_t max_layer_cap     = 0u;
    uint32_t prefill_chunk_m   = 16384u;
    uint32_t slab_split_slots  = kSlabSplitSlots;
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
// Prefill Routing Histogram (Zero Decode Directory Mutation During Prefill)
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

class Tp2LayerDirectory {
public:
    // Pure integer Q24.8 Decaying-LFU with exact half-life hl = 32 steps:
    //   decay every 4 steps by 939 / 1024 -> (939 / 1024)^8 = 0.499948 (exact hl=32.00!).
    static constexpr uint32_t kLfuScoreUnit     = 256u;
    static constexpr uint32_t kLfuDecayInterval = 4u;
    static constexpr uint32_t kLfuDecayNum      = 939u;
    static constexpr uint32_t kLfuDecayShift    = 10u;
    static constexpr uint32_t kLfuMaxScore      = 0xFFFFFF00u;

    Tp2LayerDirectory() {
        slot_of_.fill(kNotResident);
        eid_of_slot_.fill(kInvalidExpert);
        last_used_.fill(0ULL);
        lfu_score_.fill(0u);
    }

    void init(
        uint32_t layer_idx,
        uint32_t base_cap,
        uint32_t pin_count,
        EvictionPolicy policy,
        uint32_t lfu_admit_score = kLfuScoreUnit
    ) noexcept {
        layer_idx_       = layer_idx;
        base_cap_        = std::min<uint32_t>(base_cap, kNumExperts);
        loaned_cap_      = 0u;
        pin_count_       = std::min<uint32_t>(pin_count, base_cap_);
        policy_          = policy;
        lfu_admit_score_ = (lfu_admit_score == 0u) ? 1u : std::min<uint32_t>(lfu_admit_score, kLfuMaxScore);
        tick_            = 0ULL;
        step_count_      = 0ULL;
        generation_      = 0ULL;
        has_pending_     = false;

        slot_of_.fill(kNotResident);
        eid_of_slot_.fill(kInvalidExpert);
        last_used_.fill(0ULL);
        lfu_score_.fill(0u);
    }

    // Assign initial boot-preloaded expert into slot s in [0 .. effective_cap() - 1].
    bool assign_initial(uint32_t slot, uint16_t eid, uint32_t initial_lfu_score = kLfuScoreUnit) noexcept {
        if (has_pending_ || slot >= effective_cap() || eid >= kNumExperts) return false;
        if (slot_of_[eid] != kNotResident || eid_of_slot_[slot] != kInvalidExpert) return false;
        slot_of_[eid]      = static_cast<int32_t>(slot);
        eid_of_slot_[slot] = eid;
        last_used_[slot]   = ++tick_;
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
    uint32_t lfu_score_of_slot(uint32_t slot) const noexcept { return (slot < kNumExperts) ? lfu_score_[slot] : 0u; }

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
                    chosen_slot = pick_victim_slot_const(protected_slot, claimed_slot);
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
                if (u >= pin_count_) {
                    lfu_score_[u] = (lfu_score_[u] <= kLfuMaxScore - kLfuScoreUnit)
                                        ? (lfu_score_[u] + kLfuScoreUnit)
                                        : kLfuMaxScore;
                }
            }
        }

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
            lfu_score_[s]           = lfu_admit_score_;
        }

        res.active   = false;
        has_pending_ = false;
        return true;
    }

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
                lfu_score_[s]   = 0u;
            }
        }
        res.active   = false;
        has_pending_ = false;
    }

    // Elastic Idle-KV Loan expansion (adds empty loan slots [old_eff .. old_eff + add - 1]).
    bool can_expand_loan(uint32_t add_slots) const noexcept {
        return !has_pending_ && (effective_cap() + add_slots <= kNumExperts);
    }

    bool expand_loan(uint32_t add_slots) noexcept {
        if (!can_expand_loan(add_slots)) return false;
        const uint32_t old_eff = effective_cap();
        for (uint32_t s = old_eff; s < old_eff + add_slots; ++s) {
            eid_of_slot_[s] = kInvalidExpert;
            last_used_[s]   = 0ULL;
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
                lfu_score_[idx]   = 0u;
            }
            out_evicted.push_back(ev);
        }
        loaned_cap_ -= reclaim_slots;
        return true;
    }

    // Deterministic post-prefill Top-K cold expert admission (outside any decode reservation).
    bool plan_post_prefill_admit(
        const PrefillRoutingHistogram& hist,
        uint32_t max_admit,
        std::vector<PrefillAdmitEntry>& out_entries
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
            const uint32_t c = hist.count(layer_idx_, e);
            if (c > 0u) cands.push_back({e, c});
        }
        if (cands.empty()) return true;

        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) noexcept {
            if (a.count != b.count) return a.count > b.count;
            return a.eid < b.eid;
        });

        const uint32_t limit = std::min<uint32_t>(max_admit, static_cast<uint32_t>(cands.size()));
        const uint32_t cap   = effective_cap();
        std::array<uint8_t, kNumExperts> protected_slot{};
        std::array<uint8_t, kNumExperts> claimed_slot{};

        for (uint32_t i = 0u; i < limit; ++i) {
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
                chosen = pick_victim_slot_const(protected_slot, claimed_slot);
                if (chosen != kNotResident) {
                    const uint16_t ve = eid_of_slot_[static_cast<uint32_t>(chosen)];
                    victim = (ve != kInvalidExpert) ? static_cast<int32_t>(ve) : -1;
                }
            }
            if (chosen == kNotResident) break;
            claimed_slot[static_cast<uint32_t>(chosen)] = 1u;
            out_entries.push_back({layer_idx_, cands[i].eid, victim, chosen, cands[i].count});
        }
        return true;
    }

    bool apply_post_prefill_entry(const PrefillAdmitEntry& entry) noexcept {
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
        slot_of_[entry.expert_id] = entry.ram_slot;
        eid_of_slot_[s]           = entry.expert_id;
        last_used_[s]             = ++tick_;
        lfu_score_[s]             = lfu_admit_score_;
        return true;
    }

    uint64_t state_digest_u64() const noexcept {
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
            h = detail::fnv_mix_u32(h, lfu_score_[s]);
        }
        return h;
    }

    bool verify_invariants() const noexcept {
        const uint32_t cap = effective_cap();
        if (cap > kNumExperts || pin_count_ > base_cap_) return false;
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
    int32_t pick_victim_slot_const(
        const std::array<uint8_t, kNumExperts>& protected_slot,
        const std::array<uint8_t, kNumExperts>& claimed_slot
    ) const noexcept {
        const uint32_t cap = effective_cap();
        int32_t best = kNotResident;
        for (uint32_t s = pin_count_; s < cap; ++s) {
            if (protected_slot[s] || claimed_slot[s]) continue;
            const uint16_t ce = eid_of_slot_[s];
            if (ce == kInvalidExpert) continue;
            if (best == kNotResident) {
                best = static_cast<int32_t>(s);
                continue;
            }
            const uint32_t bs = static_cast<uint32_t>(best);
            const uint16_t be = eid_of_slot_[bs];
            bool better = false;
            if (policy_ == EvictionPolicy::DecayingLfu) {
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
        return best;
    }

    uint32_t       layer_idx_       = 0u;
    uint32_t       base_cap_        = 0u;
    uint32_t       loaned_cap_      = 0u;
    uint32_t       pin_count_       = 0u;
    EvictionPolicy policy_          = EvictionPolicy::DecayingLfu;
    uint32_t       lfu_admit_score_ = kLfuScoreUnit;
    uint64_t       tick_            = 0ULL;
    uint64_t       step_count_      = 0ULL;
    uint64_t       generation_      = 0ULL;
    bool           has_pending_     = false;

    std::array<int32_t,  kNumExperts> slot_of_{};
    std::array<uint16_t, kNumExperts> eid_of_slot_{};
    std::array<uint64_t, kNumExperts> last_used_{};
    std::array<uint32_t, kNumExperts> lfu_score_{};
};

// ============================================================================
// Multi-Layer Lockstep Expert Cache Directory (40 Layers)
// ============================================================================

struct Tp2ExpertCacheConfig {
    uint32_t        avg_cap          = kCalibratedBaseAvgCap; // Default 280 / 384 (72.9%)
    bool            nonuniform_caps  = true;
    uint32_t        min_layer_floor  = kDefaultMinLayerFloor; // 192 -> supports M<=32 single-pass
    // Pin floor: set explicit_pin in [0..384] OR leave UINT32_MAX to use pin_ratio_pct.
    uint32_t        explicit_pin     = 0u;                    // Default pin=0 (all-dynamic)
    uint32_t        pin_ratio_pct    = 0u;                    // e.g. 30 for ~30% pin A/B
    uint32_t        min_dyn_headroom = 0u;                    // Optional guard (e.g. 32)
    EvictionPolicy  policy           = EvictionPolicy::DecayingLfu;
    PoolBackingMode backing_mode     = PoolBackingMode::HybridCudaMallocHostNuma;
    uint32_t        lfu_admit_score  = Tp2LayerDirectory::kLfuScoreUnit;
    uint32_t        prefill_chunk_m  = 16384u;
    uint64_t        expert_slot_bytes = kExpertSlotBytes;
    uint64_t        boot_meta_digest = 0ULL;
    // Optional explicit per-layer overrides (if has_explicit_layer_caps is true).
    bool            has_explicit_layer_caps = false;
    std::array<uint32_t, kNumLayers> explicit_layer_caps{};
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

        LayerOrderTable order = preload_order ? *preload_order : make_identity_order();
        if (!validate_order_table(order)) return false;

        cfg_ = cfg;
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
            layers_[l].init(l, base_caps_[l], layer_pins_[l], cfg.policy, cfg.lfu_admit_score);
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
        agreement_.version           = 1u;
        agreement_.world_size        = kWorldSizeTp2;
        agreement_.num_layers        = kNumLayers;
        agreement_.num_experts       = kNumExperts;
        agreement_.avg_cap           = cfg_.avg_cap;
        agreement_.min_layer_cap     = min_base_cap_;
        agreement_.max_layer_cap     = max_base_cap_;
        agreement_.prefill_chunk_m   = cfg_.prefill_chunk_m;
        agreement_.slab_split_slots  = kSlabSplitSlots;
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
        initialized_    = true;
        return true;
    }

    bool is_initialized() const noexcept { return initialized_; }

    const Tp2ExpertCacheConfig&  config() const noexcept { return cfg_; }
    const Tp2ResidencyAgreement& residency_agreement() const noexcept { return agreement_; }
    uint64_t                     startup_digest_u64() const noexcept { return startup_digest_; }
    const LayerOrderTable&       preload_order() const noexcept { return preload_order_; }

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
    bool expand_layer_caps(const std::array<uint32_t, kNumLayers>& add_slots) noexcept {
        if (!initialized_) return false;
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            if (!layers_[l].can_expand_loan(add_slots[l])) return false;
        }
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            (void)layers_[l].expand_loan(add_slots[l]);
        }
        return true;
    }

    bool expand_layer_caps_uniform(uint32_t add_per_layer) noexcept {
        std::array<uint32_t, kNumLayers> add{};
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const uint32_t avail = kNumExperts - layers_[l].effective_cap();
            add[l] = std::min<uint32_t>(add_per_layer, avail);
        }
        return expand_layer_caps(add);
    }

    bool reclaim_loaned_slots(
        const std::array<uint32_t, kNumLayers>& reclaim_slots,
        std::vector<EvictedLoanSlot>& out_evicted,
        Tp2SlotPtrTable* slot_table = nullptr
    ) {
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
        }
        return true;
    }

    bool reclaim_all_loaned_slots(
        std::vector<EvictedLoanSlot>& out_evicted,
        Tp2SlotPtrTable* slot_table = nullptr
    ) {
        std::array<uint32_t, kNumLayers> rec{};
        for (uint32_t l = 0u; l < kNumLayers; ++l) rec[l] = layers_[l].loaned_cap();
        return reclaim_loaned_slots(rec, out_evicted, slot_table);
    }

    const Tp2LayerDirectory& layer(uint32_t l) const noexcept { return layers_[l]; }
    Tp2LayerDirectory&       layer_mut(uint32_t l) noexcept { return layers_[l]; }

    bool is_expert_resident(uint32_t layer, uint16_t eid) const noexcept {
        return layer < kNumLayers && layers_[layer].is_resident(eid);
    }

    int32_t ram_slot_of(uint32_t layer, uint16_t eid) const noexcept {
        return (layer < kNumLayers) ? layers_[layer].slot_of(eid) : kNotResident;
    }

    uint64_t state_digest_u64() const noexcept {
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
        return true;
    }

private:
    bool                                        initialized_    = false;
    Tp2ExpertCacheConfig                        cfg_{};
    std::array<uint32_t, kNumLayers>            base_caps_{};
    std::array<uint32_t, kNumLayers>            layer_pins_{};
    uint32_t                                    min_base_cap_   = 0u;
    uint32_t                                    max_base_cap_   = 0u;
    uint32_t                                    min_pin_        = 0u;
    uint32_t                                    max_pin_        = 0u;
    Tp2ResidencyAgreement                       agreement_{};
    uint64_t                                    startup_digest_ = 0ULL;
    LayerOrderTable                             preload_order_{};
    std::array<Tp2LayerDirectory, kNumLayers>   layers_{};
};

} // namespace ds41::tp2
