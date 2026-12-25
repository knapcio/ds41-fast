#pragma once

// ============================================================================
// ds41_engram_hot_cache.hpp — Deterministic Sub-500 MB/rank 2-Tier Engram
//                             Hot-RAM Cache + Previous-Turn Replay Cache
//                             (DS4.1-Fast v0.5.0, §E14-E18)
//
// Strictly 100% lossless / 0-ULP deterministic design:
//   - Physical lookup accounting (DeepSeek-V4.1-Flash-1214):
//       * Engram layers 1 & 14, orders 2/3/4, 8 hash heads/order.
//       * 1 physical row = 256 FP8 bytes + 8 UE8M0 scale bytes = 264 B.
//       * 1 token across both layers = 48 rows = 12,672 B (TP4: 3,168 B/rank).
//       * 50K-token previous-turn footprint = 158.4 MB/rank (balanced TP4).
//       * Lossless 4 KiB NVMe packing: 15 * 264 B = 3,960 B/page (no straddle).
//   - Tier 1 (`StaticZipfHotTable`):
//       * Read-only pinned table of hottest N Engram slots (default <= 256 MiB).
//       * Immutable after build() -> O(1) lock-free lookup, zero eviction,
//         zero cross-rank divergence.
//   - Tier 2 (`SessionEngramReplayCache`):
//       * Bounded flat-pool O(1) intrusive LRU cache (default <= 192 MiB),
//         keyed by exact canonical (layer_id, table_id, checkpoint_gen,
//         ngram_hash) — completely independent of token position!
//       * When an agentic Turn N+1 edits 20 lines inside a 50K-token file,
//         every unchanged n-gram both BEFORE and AFTER the edit hits Tier 2
//         in RAM (0.000 ms NVMe I/O), even when post-edit positions shift.
//   - Exact Byte-Identity Guard:
//       * Stores exact raw NVMe bytes (FP8 + UE8M0 scales or BF16 slice) plus
//         a 64-bit (CRC32 | FNV-1a-32) integrity tag binding key + payload.
//       * Corrupted entries are rejected and evicted -> fallback to NVMe.
//       * Cache hits never alter lookup order, dequantization, or reduction
//         order -> guaranteed 0-ULP bit-identical to cold NVMe reads.
//   - Hard Combined Budget Cap:
//       * Default combined cap <= 448 MiB/rank (< 500 MiB/rank), counting BOTH
//         raw payload slabs AND hash-index / LRU metadata arrays.
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_rowcache_4way.hpp"
#include "ds41_engram_uring.hpp"
#include "ds41_nvme_offload_spec.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <unordered_map>
#include <vector>

namespace ds41 {
namespace engram {

// ============================================================================
// Physical DeepSeek-V4.1-Flash-1214 Engram Constants (§E14, §E15, §E18)
// ============================================================================
inline constexpr size_t kPhysicalFp8Bytes          = 256u;
inline constexpr size_t kPhysicalScaleBytes        = 8u;
inline constexpr size_t kPhysicalRowBytes          = kPhysicalFp8Bytes + kPhysicalScaleBytes; // 264 B
inline constexpr size_t kEngramNgramOrders         = 3u;   // 2-gram, 3-gram, 4-gram
inline constexpr size_t kRowsPerOrderPerLayer      = static_cast<size_t>(kEngramHeads);       // 8
inline constexpr size_t kRowsPerTokenPerLayer      = kEngramNgramOrders * kRowsPerOrderPerLayer; // 24
inline constexpr size_t kRowsPerTokenAllLayers     = static_cast<size_t>(kNumEngramLayers) * kRowsPerTokenPerLayer; // 48
inline constexpr size_t kBytesPerTokenAllLayers    = kRowsPerTokenAllLayers * kPhysicalRowBytes; // 12,672 B
inline constexpr size_t kBytesPerTokenTp4Rank      = kBytesPerTokenAllLayers / static_cast<size_t>(kWorldSize); // 3,168 B

// Lossless 4 KiB NVMe page packing (§E18): 15 x 264 B = 3,960 B/page (136 B padding)
inline constexpr size_t kRowsPerPackedPage         = kPageBytes / kPhysicalRowBytes;          // 15
inline constexpr size_t kPackedPagePayloadBytes    = kRowsPerPackedPage * kPhysicalRowBytes;  // 3,960 B
inline constexpr size_t kPackedPagePaddingBytes    = kPageBytes - kPackedPagePayloadBytes;    // 136 B

// Default sub-500 MiB/rank cache budgets (unit-test defaults)
inline constexpr size_t kDefaultTier1BudgetBytes     = 256ull * 1024ull * 1024ull; // 256 MiB
inline constexpr size_t kDefaultTier2BudgetBytes     = 192ull * 1024ull * 1024ull; // 192 MiB
inline constexpr size_t kDefaultCombinedBudgetBytes  = 448ull * 1024ull * 1024ull; // 448 MiB (< 500 MiB/rank)
inline constexpr size_t kMaxEntryBytes               = 1u << 24;                   // 16 MiB hard row bound

// Pass 9D: Engine-side 4 GiB default hot-RAM Engram cache with MemAvailable safety clamp
// (never exceeds max(256 MiB, (MemAvailable - 16384 MiB) / 4), preserving >= 8 GiB RAM floor).
inline constexpr size_t kDefaultEngineCacheMiB       = 4096u;  // 4 GiB default
inline constexpr size_t kMinSafeEngineCacheMiB       = 256u;   // Lower safe cap under tight RAM
inline constexpr size_t kMemAvailableReserveMiB      = 16384u; // 16 GiB safety reserve (8 GiB floor + 8 GiB margin)
inline constexpr size_t kMaxEngineCacheMiB           = 16384u; // 16 GiB hard upper bound

inline size_t clamp_engram_cache_mib(
    size_t requested_mib,
    size_t mem_available_mib,
    bool has_mem_available
) noexcept {
    if (requested_mib == 0u) return 0u;
    const size_t capped = std::min<size_t>(requested_mib, kMaxEngineCacheMiB);
    if (!has_mem_available) return capped;
    const size_t safe_quarter = (mem_available_mib > kMemAvailableReserveMiB)
        ? ((mem_available_mib - kMemAvailableReserveMiB) / 4u)
        : 0u;
    const size_t max_safe = std::max<size_t>(kMinSafeEngineCacheMiB, safe_quarter);
    return std::min<size_t>(capped, max_safe);
}

// ============================================================================
// Packed 4 KiB Page Addressing Helpers (§E18)
// ============================================================================
inline constexpr uint64_t packed_page_index(uint64_t row_id) noexcept {
    return row_id / static_cast<uint64_t>(kRowsPerPackedPage);
}

inline constexpr uint64_t packed_page_file_offset(uint64_t row_id) noexcept {
    return packed_page_index(row_id) * static_cast<uint64_t>(kPageBytes);
}

inline constexpr uint32_t packed_row_offset_in_page(uint64_t row_id) noexcept {
    return static_cast<uint32_t>((row_id % static_cast<uint64_t>(kRowsPerPackedPage)) *
                                 static_cast<uint64_t>(kPhysicalRowBytes));
}

inline constexpr uint64_t packed_row_file_offset(uint64_t row_id) noexcept {
    return packed_page_file_offset(row_id) + static_cast<uint64_t>(packed_row_offset_in_page(row_id));
}

// ============================================================================
// Canonical Position-Independent Engram Key (§E15, §E17)
// ============================================================================
struct EngramKey {
    uint16_t layer_id       = 0; // e.g., 1 or 14
    uint16_t table_id       = 0; // e.g., order/head table selector
    uint32_t checkpoint_gen = 0; // checkpoint identity / generation tag
    uint64_t ngram_hash     = 0; // canonical n-gram hash / physical row ID (position-independent)

    bool operator==(const EngramKey& o) const noexcept {
        return layer_id == o.layer_id &&
               table_id == o.table_id &&
               checkpoint_gen == o.checkpoint_gen &&
               ngram_hash == o.ngram_hash;
    }

    bool operator!=(const EngramKey& o) const noexcept {
        return !(*this == o);
    }
};

static_assert(sizeof(EngramKey) == 16, "EngramKey must be 16 bytes");

namespace detail {

inline bool checked_add_size(size_t a, size_t b, size_t& out) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul_size(size_t a, size_t b, size_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > std::numeric_limits<size_t>::max() / b) return false;
    out = a * b;
    return true;
}

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline uint32_t crc32_ieee_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    static const uint32_t table[256] = {
        0x00000000u, 0x77073096u, 0xEE0E612Cu, 0x990951BAu, 0x076DC419u, 0x706AF48Fu, 0xE963A535u, 0x9E6495A3u,
        0x0EDB8832u, 0x79DCB8A4u, 0xE0D5E91Eu, 0x97D2D988u, 0x09B64C2Bu, 0x7EB17CBDu, 0xE7B82D07u, 0x90BF1D91u,
        0x1DB71064u, 0x6AB020F2u, 0xF3B97148u, 0x84BE41DEu, 0x1ADAD47Du, 0x6DDDE4EBu, 0xF4D4B551u, 0x83D385C7u,
        0x136C9856u, 0x646BA8C0u, 0xFD62F97Au, 0x8A65C9ECu, 0x14015C4Fu, 0x63066CD9u, 0xFA0F3D63u, 0x8D080DF5u,
        0x3B6E20C8u, 0x4C69105Eu, 0xD56041E4u, 0xA2677172u, 0x3C03E4D1u, 0x4B04D447u, 0xD20D85FDu, 0xA50AB56Bu,
        0x35B5A8FAu, 0x42B2986Cu, 0xDBBBC9D6u, 0xACBCF940u, 0x32D86CE3u, 0x45DF5C75u, 0xDCD60DCFu, 0xABD13D59u,
        0x26D930ACu, 0x51DE003Au, 0xC8D75180u, 0xBFD06116u, 0x21B4F4B5u, 0x56B3C423u, 0xCFBA9599u, 0xB8BDA50Fu,
        0x2802B89Eu, 0x5F058808u, 0xC60CD9B2u, 0xB10BE924u, 0x2F6F7C87u, 0x58684C11u, 0xC1611DABu, 0xB6662D3Du,
        0x76DC4190u, 0x01DB7106u, 0x98D220BCu, 0xEFD5102Au, 0x71B18589u, 0x06B6B51Fu, 0x9FBFE4A5u, 0xE8B8D433u,
        0x7807C9A2u, 0x0F00F934u, 0x9609A88Eu, 0xE10E9818u, 0x7F6A0DBBu, 0x086D3D2Du, 0x91646C97u, 0xE6635C01u,
        0x6B6B51F4u, 0x1C6C6162u, 0x856530D8u, 0xF262004Eu, 0x6C0695EDu, 0x1B01A57Bu, 0x8208F4C1u, 0xF50FC457u,
        0x65B0D9C6u, 0x12B7E950u, 0x8BBEB8EAu, 0xFCB9887Cu, 0x62DD1DDFu, 0x15DA2D49u, 0x8CD37CF3u, 0xFBD44C65u,
        0x4DB26158u, 0x3AB551CEu, 0xA3BC0074u, 0xD4BB30E2u, 0x4ADFA541u, 0x3DD895D7u, 0xA4D1C46Du, 0xD3D6F4FBu,
        0x4369E96Au, 0x346ED9FCu, 0xAD678846u, 0xDA60B8D0u, 0x44042D73u, 0x33031DE5u, 0xAA0A4C5Fu, 0xDD0D7CC9u,
        0x5005713Cu, 0x270241AAu, 0xBE0B1010u, 0xC90C2086u, 0x5768B525u, 0x206F85B3u, 0xB966D409u, 0xCE61E49Fu,
        0x5EDEF90Eu, 0x29D9C998u, 0xB0D09822u, 0xC7D7A8B4u, 0x59B33D17u, 0x2EB40D81u, 0xB7BD5C3Bu, 0xC0BA6CADu,
        0xEDB88320u, 0x9ABFB3B6u, 0x03B6E20Cu, 0x74B1D29Au, 0xEAD54739u, 0x9DD277AFu, 0x04DB2615u, 0x73DC1683u,
        0xE3630B12u, 0x94643B84u, 0x0D6D6A3Eu, 0x7A6A5AA8u, 0xE40ECF0Bu, 0x9309FF9Du, 0x0A00AE27u, 0x7D079EB1u,
        0xF00F9344u, 0x8708A3D2u, 0x1E01F268u, 0x6906C2FEu, 0xF762575Du, 0x806567CBu, 0x196C3671u, 0x6E6B06E7u,
        0xFED41B76u, 0x89D32BE0u, 0x10DA7A5Au, 0x67DD4ACCu, 0xF9B9DF6Fu, 0x8EBEEFF9u, 0x17B7BE43u, 0x60B08ED5u,
        0xD6D6A3E8u, 0xA1D1937Eu, 0x38D8C2C4u, 0x4FDFF252u, 0xD1BB67F1u, 0xA6BC5767u, 0x3FB506DDu, 0x48B2364Bu,
        0xD80D2BDAu, 0xAF0A1B4Cu, 0x36034AF6u, 0x41047A60u, 0xDF60EFC3u, 0xA867DF55u, 0x316E8EEFu, 0x4669BE79u,
        0xCB61B38Cu, 0xBC66831Au, 0x256FD2A0u, 0x5268E236u, 0xCC0C7795u, 0xBB0B4703u, 0x220216B9u, 0x5505262Fu,
        0xC5BA3BBEu, 0xB2BD0B28u, 0x2BB45A92u, 0x5CB36A04u, 0xC2D7FFA7u, 0xB5D0CF31u, 0x2CD99E8Bu, 0x5BDEAE1Du,
        0x9B64C2B0u, 0xEC63F226u, 0x756AA39Cu, 0x026D930Au, 0x9C0906A9u, 0xEB0E363Fu, 0x72076785u, 0x05005713u,
        0x95BF4A82u, 0xE2B87A14u, 0x7BB12BAEu, 0x0CB61B38u, 0x92D28E9Bu, 0xE5D5BE0Du, 0x7CDCEFB7u, 0x0BDBDF21u,
        0x86D3D2D4u, 0xF1D4E242u, 0x68DDB3F8u, 0x1FDA836Eu, 0x81BE16CDu, 0xF6B9265Bu, 0x6FB077E1u, 0x18B74777u,
        0x88085AE6u, 0xFF0F6A70u, 0x66063BCAu, 0x11010B5Cu, 0x8F659EFFu, 0xF862AE69u, 0x616BFFD3u, 0x166CCF45u,
        0xA00AE278u, 0xD70DD2EEu, 0x4E048354u, 0x3903B3C2u, 0xA7672661u, 0xD06016F7u, 0x4969474Du, 0x3E6E77DBu,
        0xAED16A4Au, 0xD9D65ADCu, 0x40DF0B66u, 0x37D83BF0u, 0xA9BCAE53u, 0xDEBB9EC5u, 0x47B2CF7Fu, 0x30B5FFE9u,
        0xBDBDF21Cu, 0xCABAC28Au, 0x53B39330u, 0x24B4A3A6u, 0xBAD03605u, 0xCDD70693u, 0x54DE5729u, 0x23D967BFu,
        0xB3667A2Eu, 0xC4614AB8u, 0x5D681B02u, 0x2A6F2B94u, 0xB40BBE37u, 0xC30C8EA1u, 0x5A05DF1Bu, 0x2D02EF8Du
    };
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

inline uint32_t fnv1a_32_update(uint32_t h, const uint8_t* data, size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint32_t>(data[i]);
        h *= 16777619u;
    }
    return h;
}

inline size_t next_pow2_size(size_t v) noexcept {
    if (v <= 1u) return 1u;
    size_t p = 1u;
    while (p < v && p <= (std::numeric_limits<size_t>::max() >> 1)) {
        p <<= 1u;
    }
    return p;
}

} // namespace detail

// Deterministic O(1) hash over all fields of EngramKey
inline uint64_t hash_engram_key(const EngramKey& k) noexcept {
    const uint64_t meta = (static_cast<uint64_t>(k.checkpoint_gen) << 32) |
                          (static_cast<uint64_t>(k.layer_id) << 16) |
                          static_cast<uint64_t>(k.table_id);
    return detail::splitmix64(k.ngram_hash ^ detail::splitmix64(meta));
}

// Position-independent canonical n-gram key builder for orders 2, 3, or 4.
// Depends ONLY on local token identities [t0, t1, ..., t_{order-1}], layer,
// table/head, and checkpoint_gen — NEVER on absolute token position.
inline EngramKey make_ngram_key(uint16_t layer_id,
                                uint16_t table_id,
                                uint32_t checkpoint_gen,
                                const int32_t* local_tokens,
                                uint32_t ngram_order,
                                uint64_t modulo_rows = 0u) noexcept {
    uint64_t h = detail::splitmix64(
        (static_cast<uint64_t>(layer_id) << 48) ^
        (static_cast<uint64_t>(table_id) << 32) ^
        static_cast<uint64_t>(ngram_order) ^
        0x517CC1B727220A95ULL);
    for (uint32_t i = 0u; i < ngram_order; ++i) {
        const uint32_t tok = local_tokens ? static_cast<uint32_t>(local_tokens[i])
                                          : static_cast<uint32_t>(kEngramPadTokenId);
        h = detail::splitmix64(h ^ (static_cast<uint64_t>(tok) + 0x9E3779B97F4A7C15ULL * (i + 1u)));
    }
    if (modulo_rows > 0u) {
        h %= modulo_rows;
    }
    return EngramKey{layer_id, table_id, checkpoint_gen, h};
}

// 64-bit integrity tag combining IEEE CRC32 (upper 32b) + FNV-1a-32 (lower 32b)
// over canonical EngramKey fields and exact payload bytes.
inline uint64_t compute_integrity_tag(const EngramKey& key,
                                      const uint8_t* payload,
                                      size_t len) noexcept {
    uint8_t key_bytes[16];
    key_bytes[0]  = static_cast<uint8_t>(key.layer_id & 0xFFu);
    key_bytes[1]  = static_cast<uint8_t>((key.layer_id >> 8) & 0xFFu);
    key_bytes[2]  = static_cast<uint8_t>(key.table_id & 0xFFu);
    key_bytes[3]  = static_cast<uint8_t>((key.table_id >> 8) & 0xFFu);
    key_bytes[4]  = static_cast<uint8_t>(key.checkpoint_gen & 0xFFu);
    key_bytes[5]  = static_cast<uint8_t>((key.checkpoint_gen >> 8) & 0xFFu);
    key_bytes[6]  = static_cast<uint8_t>((key.checkpoint_gen >> 16) & 0xFFu);
    key_bytes[7]  = static_cast<uint8_t>((key.checkpoint_gen >> 24) & 0xFFu);
    for (int i = 0; i < 8; ++i) {
        key_bytes[8 + i] = static_cast<uint8_t>((key.ngram_hash >> (8 * i)) & 0xFFu);
    }

    uint32_t crc = detail::crc32_ieee_update(0u, key_bytes, sizeof(key_bytes));
    uint32_t fnv = detail::fnv1a_32_update(2166136261u, key_bytes, sizeof(key_bytes));
    if (payload && len > 0u) {
        crc = detail::crc32_ieee_update(crc, payload, len);
        fnv = detail::fnv1a_32_update(fnv, payload, len);
    }
    return (static_cast<uint64_t>(crc) << 32) | static_cast<uint64_t>(fnv);
}

// ============================================================================
// Tier 1: StaticZipfHotTable
// Read-only pinned table of the hottest N Engram slots.
// Immutable during inference -> lock-free O(1) lookup, zero eviction,
// zero cross-rank divergence.
// ============================================================================
class StaticZipfHotTable {
public:
    struct EntryInput {
        EngramKey      key;
        const uint8_t* data = nullptr;
    };

    StaticZipfHotTable() = default;

    // Exact total RAM footprint (metadata + hash buckets + payload slab) for C entries.
    static size_t required_bytes_for_entries(size_t count, size_t entry_bytes) noexcept {
        if (count == 0u || entry_bytes == 0u) return 0u;
        if (entry_bytes > kMaxEntryBytes) return std::numeric_limits<size_t>::max();
        size_t per_entry = 0u;
        if (!detail::checked_add_size(sizeof(Meta), entry_bytes, per_entry) || per_entry == 0u) {
            return std::numeric_limits<size_t>::max();
        }
        const size_t buckets = bucket_count_for(count);
        size_t entries_bytes = 0u;
        size_t buckets_bytes = 0u;
        size_t total_bytes   = 0u;
        if (!detail::checked_mul_size(count, per_entry, entries_bytes) ||
            !detail::checked_mul_size(buckets, sizeof(uint32_t), buckets_bytes) ||
            !detail::checked_add_size(entries_bytes, buckets_bytes, total_bytes)) {
            return std::numeric_limits<size_t>::max();
        }
        return total_bytes;
    }

    // Maximum entries that strictly fit inside budget_bytes (including index + metadata).
    static size_t max_entries_for_budget(size_t budget_bytes, size_t entry_bytes) noexcept {
        if (budget_bytes == 0u || entry_bytes == 0u || entry_bytes > kMaxEntryBytes) return 0u;
        size_t per_entry = 0u;
        if (!detail::checked_add_size(sizeof(Meta), entry_bytes, per_entry) || per_entry == 0u) {
            return 0u;
        }
        size_t lo = 0u;
        size_t hi = std::min<size_t>(budget_bytes / per_entry,
                                     static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 1u));
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1u) / 2u;
            if (required_bytes_for_entries(mid, entry_bytes) <= budget_bytes) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
        }
        return lo;
    }

    void reset() noexcept {
        buckets_.clear();
        buckets_.shrink_to_fit();
        metas_.clear();
        metas_.shrink_to_fit();
        payloads_.clear();
        payloads_.shrink_to_fit();
        entry_bytes_      = 0u;
        budget_bytes_     = 0u;
        verify_integrity_ = true;
        sealed_           = false;
    }

    // Build and seal the read-only pinned table from caller-supplied hot entries
    // (ordered hottest-first). Duplicates are skipped deterministically; entries
    // beyond the budget cap are cleanly truncated so memory_bytes() <= budget_bytes.
    bool build(const EntryInput* entries,
               size_t count,
               size_t entry_bytes,
               size_t budget_bytes,
               bool verify_integrity = true) {
        reset();
        if (entry_bytes == 0u || entry_bytes > kMaxEntryBytes) return false;

        entry_bytes_      = entry_bytes;
        budget_bytes_     = budget_bytes;
        verify_integrity_ = verify_integrity;

        const size_t cap = max_entries_for_budget(budget_bytes, entry_bytes);
        if (count == 0u || cap == 0u || !entries) {
            sealed_ = true;
            return (count == 0u || entries != nullptr);
        }

        const size_t target_max = std::min(count, cap);
        // Allocate exact hash table for up to target_max entries (shrink-free, bounded <= budget)
        const size_t bucket_cnt = bucket_count_for(target_max);
        size_t payload_bytes = 0u;
        if (!detail::checked_mul_size(target_max, entry_bytes_, payload_bytes)) {
            reset();
            return false;
        }
        try {
            buckets_.assign(bucket_cnt, kEmptyBucket);
            metas_.reserve(target_max);
            payloads_.reserve(payload_bytes);
        } catch (const std::bad_alloc&) {
            reset();
            return false;
        }

        const size_t mask = bucket_cnt - 1u;
        for (size_t i = 0u; i < count && metas_.size() < target_max; ++i) {
            if (!entries[i].data) {
                reset();
                return false;
            }
            const EngramKey& k = entries[i].key;
            size_t slot = static_cast<size_t>(hash_engram_key(k)) & mask;
            bool dup = false;
            while (buckets_[slot] != kEmptyBucket) {
                const uint32_t existing = buckets_[slot];
                if (metas_[existing].key == k) {
                    dup = true;
                    break;
                }
                slot = (slot + 1u) & mask;
            }
            if (dup) continue;

            const uint32_t idx = static_cast<uint32_t>(metas_.size());
            Meta m{};
            m.key = k;
            m.tag = compute_integrity_tag(k, entries[i].data, entry_bytes_);
            metas_.push_back(m);

            const size_t old_sz = payloads_.size();
            payloads_.resize(old_sz + entry_bytes_);
            std::memcpy(payloads_.data() + old_sz, entries[i].data, entry_bytes_);
            buckets_[slot] = idx;
        }

        // If duplicates reduced actual count significantly, compact to actual count
        // so memory_bytes() reflects exact stored entries.
        if (metas_.size() < target_max) {
            if (metas_.empty()) {
                buckets_.clear();
                buckets_.shrink_to_fit();
            } else {
                const size_t tight_buckets = bucket_count_for(metas_.size());
                if (tight_buckets < buckets_.size()) {
                    buckets_.assign(tight_buckets, kEmptyBucket);
                    const size_t tight_mask = tight_buckets - 1u;
                    for (uint32_t idx = 0u; idx < static_cast<uint32_t>(metas_.size()); ++idx) {
                        size_t slot = static_cast<size_t>(hash_engram_key(metas_[idx].key)) & tight_mask;
                        while (buckets_[slot] != kEmptyBucket) {
                            slot = (slot + 1u) & tight_mask;
                        }
                        buckets_[slot] = idx;
                    }
                }
            }
            metas_.shrink_to_fit();
            payloads_.shrink_to_fit();
            buckets_.shrink_to_fit();
        }

        sealed_ = true;
        return true;
    }

    // Lock-free O(1) read-only lookup during inference.
    // Copies exact raw bytes into dst_buf if found and integrity tag matches.
    bool lookup(const EngramKey& key,
                void* dst_buf,
                size_t dst_len,
                bool* corrupted_out = nullptr) const noexcept {
        if (corrupted_out) *corrupted_out = false;
        if (!sealed_ || buckets_.empty() || !dst_buf || dst_len != entry_bytes_) {
            return false;
        }

        const size_t mask = buckets_.size() - 1u;
        size_t slot = static_cast<size_t>(hash_engram_key(key)) & mask;
        while (true) {
            const uint32_t idx = buckets_[slot];
            if (idx == kEmptyBucket) return false;
            const Meta& m = metas_[idx];
            if (m.key == key) {
                const uint8_t* src = payloads_.data() + static_cast<size_t>(idx) * entry_bytes_;
                if (verify_integrity_) {
                    const uint64_t actual = compute_integrity_tag(m.key, src, entry_bytes_);
                    if (actual != m.tag) {
                        if (corrupted_out) *corrupted_out = true;
                        return false;
                    }
                }
                std::memcpy(dst_buf, src, entry_bytes_);
                return true;
            }
            slot = (slot + 1u) & mask;
        }
    }

    bool contains(const EngramKey& key) const noexcept {
        if (!sealed_ || buckets_.empty()) return false;
        const size_t mask = buckets_.size() - 1u;
        size_t slot = static_cast<size_t>(hash_engram_key(key)) & mask;
        while (true) {
            const uint32_t idx = buckets_[slot];
            if (idx == kEmptyBucket) return false;
            if (metas_[idx].key == key) return true;
            slot = (slot + 1u) & mask;
        }
    }

    bool   is_sealed() const noexcept    { return sealed_; }
    size_t size() const noexcept         { return metas_.size(); }
    size_t entry_bytes() const noexcept  { return entry_bytes_; }
    size_t budget_bytes() const noexcept { return budget_bytes_; }

    size_t memory_bytes() const noexcept {
        return metas_.capacity() * sizeof(Meta) +
               buckets_.capacity() * sizeof(uint32_t) +
               payloads_.capacity();
    }

    // Diagnostic/test helper: intentionally flip a single bit in a stored entry's
    // payload to verify corrupted-tag rejection. Returns false if key not found.
    bool inject_bitflip_for_test(const EngramKey& key, size_t byte_offset = 0u, uint8_t xor_mask = 0x01u) noexcept {
        if (!sealed_ || buckets_.empty() || byte_offset >= entry_bytes_) return false;
        const size_t mask = buckets_.size() - 1u;
        size_t slot = static_cast<size_t>(hash_engram_key(key)) & mask;
        while (true) {
            const uint32_t idx = buckets_[slot];
            if (idx == kEmptyBucket) return false;
            if (metas_[idx].key == key) {
                payloads_[static_cast<size_t>(idx) * entry_bytes_ + byte_offset] ^= xor_mask;
                return true;
            }
            slot = (slot + 1u) & mask;
        }
    }

private:
    struct Meta {
        EngramKey key;
        uint64_t  tag = 0;
    };

    static constexpr uint32_t kEmptyBucket = std::numeric_limits<uint32_t>::max();

    static size_t bucket_count_for(size_t count) noexcept {
        if (count == 0u) return 0u;
        // Maintain load factor <= 0.5 for fast linear probing
        const size_t min_buckets = (count > (std::numeric_limits<size_t>::max() / 2u))
                                       ? std::numeric_limits<size_t>::max()
                                       : std::max<size_t>(16u, count * 2u);
        return detail::next_pow2_size(min_buckets);
    }

    std::vector<uint32_t> buckets_;
    std::vector<Meta>     metas_;
    std::vector<uint8_t>  payloads_;
    size_t                entry_bytes_      = 0u;
    size_t                budget_bytes_     = 0u;
    bool                  verify_integrity_ = true;
    bool                  sealed_           = false;
};

// ============================================================================
// Tier 2: SessionEngramReplayCache
// Bounded flat-pool O(1) intrusive LRU cache keyed by exact canonical
// (layer_id, table_id, checkpoint_gen, ngram_hash).
// Zero heap allocations after init(), zero tombstones, strict hard memory cap.
// ============================================================================
class SessionEngramReplayCache {
public:
    SessionEngramReplayCache() = default;

    static size_t required_bytes_for_capacity(size_t capacity, size_t entry_bytes) noexcept {
        if (capacity == 0u || entry_bytes == 0u) return 0u;
        if (entry_bytes > kMaxEntryBytes) return std::numeric_limits<size_t>::max();
        size_t per_slot = 0u;
        if (!detail::checked_add_size(sizeof(Node), entry_bytes, per_slot) || per_slot == 0u) {
            return std::numeric_limits<size_t>::max();
        }
        const size_t buckets = bucket_count_for(capacity);
        size_t slots_bytes   = 0u;
        size_t buckets_bytes = 0u;
        size_t total_bytes   = 0u;
        if (!detail::checked_mul_size(capacity, per_slot, slots_bytes) ||
            !detail::checked_mul_size(buckets, sizeof(uint32_t), buckets_bytes) ||
            !detail::checked_add_size(slots_bytes, buckets_bytes, total_bytes)) {
            return std::numeric_limits<size_t>::max();
        }
        return total_bytes;
    }

    static size_t max_capacity_for_budget(size_t budget_bytes, size_t entry_bytes) noexcept {
        if (budget_bytes == 0u || entry_bytes == 0u || entry_bytes > kMaxEntryBytes) return 0u;
        size_t per_slot = 0u;
        if (!detail::checked_add_size(sizeof(Node), entry_bytes, per_slot) || per_slot == 0u) {
            return 0u;
        }
        size_t lo = 0u;
        size_t hi = std::min<size_t>(budget_bytes / per_slot,
                                     static_cast<size_t>(std::numeric_limits<uint32_t>::max() - 1u));
        while (lo < hi) {
            const size_t mid = lo + (hi - lo + 1u) / 2u;
            if (required_bytes_for_capacity(mid, entry_bytes) <= budget_bytes) {
                lo = mid;
            } else {
                hi = mid - 1u;
            }
        }
        return lo;
    }

    static constexpr size_t kMaxShards = 16u;

    // Initialize fixed-capacity flat pool bounded strictly by budget_bytes.
    // Optionally restrict capacity further with max_entries_override (> 0).
    // Pass 18B: Uses 16-way layer+hash sharding (L1 -> shards 8..15, L14 -> shards 0..7)
    // whenever capacity >= 512 and max_entries_override == 0 so L1 deferred commit
    // NEVER blocks L14 lookup!
    bool init(size_t entry_bytes,
              size_t budget_bytes,
              bool verify_integrity = true,
              size_t max_entries_override = 0u) {
        std::array<std::unique_lock<std::mutex>, kMaxShards> locks;
        for (size_t s = 0u; s < kMaxShards; ++s) {
            locks[s] = std::unique_lock<std::mutex>(shards_[s].mu);
        }
        return init_locked(entry_bytes, budget_bytes, verify_integrity, max_entries_override);
    }

    void clear() noexcept {
        for (size_t s = 0u; s < kMaxShards; ++s) {
            std::lock_guard<std::mutex> lk(shards_[s].mu);
            clear_shard_locked(shards_[s]);
        }
    }

    // O(1) lookup. On hit, promotes entry to MRU and copies exact raw bytes.
    // If integrity check fails, immediately evicts the corrupted slot, sets
    // *corrupted_out = true, and returns false so caller re-reads from NVMe.
    bool lookup(const EngramKey& key,
                void* dst_buf,
                size_t dst_len,
                bool* corrupted_out = nullptr) noexcept {
        Shard& sh = shards_[shard_index_for(key)];
        std::lock_guard<std::mutex> lk(sh.mu);
        return lookup_shard_locked(sh, key, dst_buf, dst_len, corrupted_out);
    }

    // O(1) insert or update. If cache is full, evicts the LRU tail entry.
    // Returns true if inserted/updated, false if disabled (capacity == 0) or invalid input.
    bool insert(const EngramKey& key,
                const void* src_buf,
                size_t src_len,
                bool* evicted_out = nullptr) noexcept {
        Shard& sh = shards_[shard_index_for(key)];
        std::lock_guard<std::mutex> lk(sh.mu);
        return insert_shard_locked(sh, key, src_buf, src_len, evicted_out);
    }

    bool contains(const EngramKey& key) const noexcept {
        const Shard& sh = shards_[shard_index_for(key)];
        std::lock_guard<std::mutex> lk(sh.mu);
        return find_index_shard_locked(sh, key) != kInvalidIdx;
    }

    size_t num_shards() const noexcept {
        return num_shards_;
    }

    size_t shard_index_for(const EngramKey& key) const noexcept {
        if (num_shards_ <= 1u) return 0u;
        // Bit 3 = layer_id & 1u (separates L1=1 -> shards 8..15 vs L14=14 -> shards 0..7)
        // Bits 2..0 = hash bits -> 8-way intra-layer concurrency!
        return ((static_cast<size_t>(key.layer_id) & 1u) << 3u) |
               (static_cast<size_t>(hash_engram_key(key)) & 7u);
    }

    size_t size() const noexcept {
        size_t total = 0u;
        for (size_t s = 0u; s < num_shards_; ++s) {
            std::lock_guard<std::mutex> lk(shards_[s].mu);
            total += shards_[s].size;
        }
        return total;
    }

    size_t capacity() const noexcept {
        return capacity_;
    }

    size_t entry_bytes() const noexcept {
        return entry_bytes_;
    }

    size_t budget_bytes() const noexcept {
        return budget_bytes_;
    }

    uint64_t eviction_count() const noexcept {
        uint64_t total = 0u;
        for (size_t s = 0u; s < num_shards_; ++s) {
            std::lock_guard<std::mutex> lk(shards_[s].mu);
            total += shards_[s].evictions;
        }
        return total;
    }

    uint64_t insert_count() const noexcept {
        uint64_t total = 0u;
        for (size_t s = 0u; s < num_shards_; ++s) {
            std::lock_guard<std::mutex> lk(shards_[s].mu);
            total += shards_[s].inserts;
        }
        return total;
    }

    uint64_t integrity_rejection_count() const noexcept {
        uint64_t total = 0u;
        for (size_t s = 0u; s < num_shards_; ++s) {
            std::lock_guard<std::mutex> lk(shards_[s].mu);
            total += shards_[s].integrity_rejections;
        }
        return total;
    }

    size_t memory_bytes() const noexcept {
        size_t total = 0u;
        for (size_t s = 0u; s < num_shards_; ++s) {
            std::lock_guard<std::mutex> lk(shards_[s].mu);
            total += shards_[s].nodes.capacity() * sizeof(Node) +
                     shards_[s].buckets.capacity() * sizeof(uint32_t) +
                     shards_[s].payloads.capacity();
        }
        return total;
    }

    // Diagnostic/test helper: flip a bit in a cached payload to verify integrity rejection.
    bool inject_bitflip_for_test(const EngramKey& key, size_t byte_offset = 0u, uint8_t xor_mask = 0x01u) noexcept {
        Shard& sh = shards_[shard_index_for(key)];
        std::lock_guard<std::mutex> lk(sh.mu);
        if (byte_offset >= entry_bytes_) return false;
        const uint32_t idx = find_index_shard_locked(sh, key);
        if (idx == kInvalidIdx) return false;
        sh.payloads[static_cast<size_t>(idx) * entry_bytes_ + byte_offset] ^= xor_mask;
        return true;
    }

private:
    friend class EngramHotCache;

    struct Node {
        EngramKey key;
        uint64_t  tag       = 0u;
        uint32_t  prev      = kInvalidIdx;
        uint32_t  next      = kInvalidIdx;
        uint32_t  hash_next = kInvalidIdx;
        uint32_t  flags     = 0u; // bit 0: occupied
    };

    static_assert(sizeof(Node) == 40, "SessionEngramReplayCache::Node must be 40 bytes");

    static constexpr uint32_t kInvalidIdx   = std::numeric_limits<uint32_t>::max();
    static constexpr uint32_t kFlagOccupied = 1u;

    struct alignas(64) Shard {
        mutable std::mutex    mu;
        std::vector<uint32_t> buckets;
        std::vector<Node>     nodes;
        std::vector<uint8_t>  payloads;
        size_t                capacity             = 0u;
        size_t                size                 = 0u;
        size_t                allocated            = 0u;
        uint32_t              head                 = kInvalidIdx;
        uint32_t              tail                 = kInvalidIdx;
        uint32_t              free_head            = kInvalidIdx;
        uint64_t              evictions            = 0u;
        uint64_t              inserts              = 0u;
        uint64_t              integrity_rejections = 0u;
    };

    static size_t bucket_count_for(size_t capacity) noexcept {
        if (capacity == 0u) return 0u;
        return detail::next_pow2_size(std::max<size_t>(16u, capacity));
    }

    static void reset_shard_locked(Shard& sh) noexcept {
        sh.nodes.clear();
        sh.nodes.shrink_to_fit();
        sh.buckets.clear();
        sh.buckets.shrink_to_fit();
        sh.payloads.clear();
        sh.payloads.shrink_to_fit();
        sh.capacity             = 0u;
        sh.size                 = 0u;
        sh.allocated            = 0u;
        sh.head                 = kInvalidIdx;
        sh.tail                 = kInvalidIdx;
        sh.free_head            = kInvalidIdx;
        sh.evictions            = 0u;
        sh.inserts              = 0u;
        sh.integrity_rejections = 0u;
    }

    bool init_locked(size_t entry_bytes,
                     size_t budget_bytes,
                     bool verify_integrity,
                     size_t max_entries_override) {
        for (size_t s = 0u; s < kMaxShards; ++s) {
            reset_shard_locked(shards_[s]);
        }

        entry_bytes_      = entry_bytes;
        budget_bytes_     = budget_bytes;
        verify_integrity_ = verify_integrity;
        capacity_         = 0u;
        num_shards_       = 1u;

        if (entry_bytes == 0u || entry_bytes > kMaxEntryBytes) return false;
        size_t cap = max_capacity_for_budget(budget_bytes, entry_bytes);
        if (max_entries_override > 0u && max_entries_override < cap) {
            cap = max_entries_override;
        }
        if (cap == 0u) {
            return true; // Disabled cleanly within budget
        }

        // Shard into 16 independent layer+hash LRU shards for all non-tiny caches
        // (preserves exact single-LRU behavior for tiny unit-test capacities / overrides).
        const size_t nsh = (cap >= 512u && max_entries_override == 0u) ? kMaxShards : 1u;
        std::array<size_t, kMaxShards> shard_caps{};
        if (nsh == 1u) {
            shard_caps[0] = cap;
        } else {
            const size_t base = cap / nsh;
            const size_t rem  = cap % nsh;
            for (size_t s = 0u; s < nsh; ++s) {
                shard_caps[s] = base + ((s < rem) ? 1u : 0u);
            }
            // Enforce strict hard budget cap even across pow2 per-shard bucket tables
            auto total_req = [&]() noexcept -> size_t {
                size_t tot = 0u;
                for (size_t s = 0u; s < nsh; ++s) {
                    const size_t r = required_bytes_for_capacity(shard_caps[s], entry_bytes_);
                    if (r == std::numeric_limits<size_t>::max() || tot > (std::numeric_limits<size_t>::max() - r)) {
                        return std::numeric_limits<size_t>::max();
                    }
                    tot += r;
                }
                return tot;
            };
            while (total_req() > budget_bytes) {
                size_t over = total_req() - budget_bytes;
                const size_t per_slot = sizeof(Node) + entry_bytes_;
                size_t step_all = std::max<size_t>(1u, over / (nsh * per_slot));
                bool any_dec = false;
                for (size_t s = 0u; s < nsh; ++s) {
                    if (shard_caps[s] > 1u) {
                        const size_t dec = std::min(step_all, shard_caps[s] - 1u);
                        shard_caps[s] -= dec;
                        any_dec = true;
                        if (total_req() <= budget_bytes) break;
                    }
                }
                if (!any_dec) break;
            }
        }

        size_t total_allocated_cap = 0u;
        try {
            for (size_t s = 0u; s < nsh; ++s) {
                const size_t scap = shard_caps[s];
                if (scap == 0u) continue;
                const size_t bucket_cnt = bucket_count_for(scap);
                size_t payload_bytes = 0u;
                if (!detail::checked_mul_size(scap, entry_bytes_, payload_bytes)) {
                    for (size_t k = 0u; k <= s; ++k) reset_shard_locked(shards_[k]);
                    return false;
                }
                shards_[s].buckets.assign(bucket_cnt, kInvalidIdx);
                shards_[s].nodes.resize(scap);
                shards_[s].payloads.resize(payload_bytes);
                shards_[s].capacity = scap;
                total_allocated_cap += scap;
            }
        } catch (const std::bad_alloc&) {
            for (size_t s = 0u; s < nsh; ++s) reset_shard_locked(shards_[s]);
            return false;
        }

        num_shards_ = nsh;
        capacity_   = total_allocated_cap;
        return true;
    }

    static void clear_shard_locked(Shard& sh) noexcept {
        if (!sh.buckets.empty()) {
            std::fill(sh.buckets.begin(), sh.buckets.end(), kInvalidIdx);
        }
        for (size_t i = 0u; i < sh.allocated; ++i) {
            sh.nodes[i] = Node{};
        }
        sh.size      = 0u;
        sh.allocated = 0u;
        sh.head      = kInvalidIdx;
        sh.tail      = kInvalidIdx;
        sh.free_head = kInvalidIdx;
    }

    static uint32_t find_index_shard_locked(const Shard& sh, const EngramKey& key) noexcept {
        if (sh.buckets.empty() || sh.size == 0u) return kInvalidIdx;
        const size_t b = static_cast<size_t>(hash_engram_key(key)) & (sh.buckets.size() - 1u);
        uint32_t cur = sh.buckets[b];
        while (cur != kInvalidIdx) {
            if (sh.nodes[cur].key == key) return cur;
            cur = sh.nodes[cur].hash_next;
        }
        return kInvalidIdx;
    }

    static void prefetch_bucket_shard_locked(const Shard& sh, const EngramKey& key) noexcept {
#if defined(__GNUC__) || defined(__clang__)
        if (!sh.buckets.empty()) {
            const size_t b = static_cast<size_t>(hash_engram_key(key)) & (sh.buckets.size() - 1u);
            __builtin_prefetch(&sh.buckets[b], 0, 1);
        }
#else
        (void)sh;
        (void)key;
#endif
    }

    static void hash_insert_shard_locked(Shard& sh, uint32_t idx) noexcept {
        const size_t b = static_cast<size_t>(hash_engram_key(sh.nodes[idx].key)) & (sh.buckets.size() - 1u);
        sh.nodes[idx].hash_next = sh.buckets[b];
        sh.buckets[b] = idx;
    }

    static void hash_remove_shard_locked(Shard& sh, uint32_t idx) noexcept {
        const size_t b = static_cast<size_t>(hash_engram_key(sh.nodes[idx].key)) & (sh.buckets.size() - 1u);
        uint32_t cur  = sh.buckets[b];
        uint32_t prev = kInvalidIdx;
        while (cur != kInvalidIdx) {
            if (cur == idx) {
                if (prev == kInvalidIdx) {
                    sh.buckets[b] = sh.nodes[cur].hash_next;
                } else {
                    sh.nodes[prev].hash_next = sh.nodes[cur].hash_next;
                }
                sh.nodes[cur].hash_next = kInvalidIdx;
                return;
            }
            prev = cur;
            cur  = sh.nodes[cur].hash_next;
        }
    }

    static void lru_unlink_shard_locked(Shard& sh, uint32_t idx) noexcept {
        const uint32_t p = sh.nodes[idx].prev;
        const uint32_t n = sh.nodes[idx].next;
        if (p != kInvalidIdx) {
            sh.nodes[p].next = n;
        } else {
            sh.head = n;
        }
        if (n != kInvalidIdx) {
            sh.nodes[n].prev = p;
        } else {
            sh.tail = p;
        }
        sh.nodes[idx].prev = kInvalidIdx;
        sh.nodes[idx].next = kInvalidIdx;
    }

    static void lru_push_front_shard_locked(Shard& sh, uint32_t idx) noexcept {
        sh.nodes[idx].prev = kInvalidIdx;
        sh.nodes[idx].next = sh.head;
        if (sh.head != kInvalidIdx) {
            sh.nodes[sh.head].prev = idx;
        } else {
            sh.tail = idx;
        }
        sh.head = idx;
    }

    static void lru_move_to_front_shard_locked(Shard& sh, uint32_t idx) noexcept {
        if (sh.head == idx) return;
        lru_unlink_shard_locked(sh, idx);
        lru_push_front_shard_locked(sh, idx);
    }

    static void remove_and_free_shard_locked(Shard& sh, uint32_t idx) noexcept {
        hash_remove_shard_locked(sh, idx);
        lru_unlink_shard_locked(sh, idx);
        sh.nodes[idx].flags = 0u;
        sh.nodes[idx].next  = sh.free_head;
        sh.free_head        = idx;
        --sh.size;
    }

    bool lookup_shard_locked(Shard& sh,
                             const EngramKey& key,
                             void* dst_buf,
                             size_t dst_len,
                             bool* corrupted_out) noexcept {
        if (corrupted_out) *corrupted_out = false;
        if (sh.capacity == 0u || !dst_buf || dst_len != entry_bytes_) return false;
        const uint32_t idx = find_index_shard_locked(sh, key);
        if (idx == kInvalidIdx) return false;

        const uint8_t* src = sh.payloads.data() + static_cast<size_t>(idx) * entry_bytes_;
        if (verify_integrity_) {
            const uint64_t actual = compute_integrity_tag(sh.nodes[idx].key, src, entry_bytes_);
            if (actual != sh.nodes[idx].tag) {
                ++sh.integrity_rejections;
                remove_and_free_shard_locked(sh, idx);
                if (corrupted_out) *corrupted_out = true;
                return false;
            }
        }
        lru_move_to_front_shard_locked(sh, idx);
        std::memcpy(dst_buf, src, entry_bytes_);
        return true;
    }

    bool insert_shard_locked(Shard& sh,
                             const EngramKey& key,
                             const void* src_buf,
                             size_t src_len,
                             bool* evicted_out) noexcept {
        if (evicted_out) *evicted_out = false;
        if (sh.capacity == 0u || !src_buf || src_len != entry_bytes_) return false;

        const auto* src_bytes = static_cast<const uint8_t*>(src_buf);
        const uint64_t tag = verify_integrity_ ? compute_integrity_tag(key, src_bytes, entry_bytes_) : 0u;

        const uint32_t existing = find_index_shard_locked(sh, key);
        if (existing != kInvalidIdx) {
            uint8_t* dst = sh.payloads.data() + static_cast<size_t>(existing) * entry_bytes_;
            std::memcpy(dst, src_bytes, entry_bytes_);
            sh.nodes[existing].tag = tag;
            lru_move_to_front_shard_locked(sh, existing);
            ++sh.inserts;
            return true;
        }

        uint32_t idx = kInvalidIdx;
        if (sh.free_head != kInvalidIdx) {
            idx = sh.free_head;
            sh.free_head = sh.nodes[idx].next;
            sh.nodes[idx].next = kInvalidIdx;
            ++sh.size;
        } else if (sh.allocated < sh.capacity) {
            idx = static_cast<uint32_t>(sh.allocated++);
            ++sh.size;
        } else {
            // Evict LRU tail within this shard
            idx = sh.tail;
            hash_remove_shard_locked(sh, idx);
            lru_unlink_shard_locked(sh, idx);
            ++sh.evictions;
            if (evicted_out) *evicted_out = true;
        }

        sh.nodes[idx].key       = key;
        sh.nodes[idx].tag       = tag;
        sh.nodes[idx].prev      = kInvalidIdx;
        sh.nodes[idx].next      = kInvalidIdx;
        sh.nodes[idx].hash_next = kInvalidIdx;
        sh.nodes[idx].flags     = kFlagOccupied;
        std::memcpy(sh.payloads.data() + static_cast<size_t>(idx) * entry_bytes_, src_bytes, entry_bytes_);
        hash_insert_shard_locked(sh, idx);
        lru_push_front_shard_locked(sh, idx);
        ++sh.inserts;
        return true;
    }

    std::array<Shard, kMaxShards> shards_;
    size_t                        num_shards_       = 1u;
    size_t                        entry_bytes_      = 0u;
    size_t                        budget_bytes_     = 0u;
    size_t                        capacity_         = 0u;
    bool                          verify_integrity_ = true;
};

// ============================================================================
// Unified 2-Tier Deterministic Engram Hot-RAM Cache + Batch Resolver
// ============================================================================
struct HotCacheConfig {
    size_t   entry_bytes           = kPhysicalRowBytes;          // 264 B (256 FP8 + 8 UE8M0)
    size_t   tier1_budget_bytes    = kDefaultTier1BudgetBytes;   // 256 MiB
    size_t   tier2_budget_bytes    = kDefaultTier2BudgetBytes;   // 192 MiB
    size_t   combined_budget_bytes = kDefaultCombinedBudgetBytes;// 448 MiB (< 500 MiB/rank)
    size_t   tier2_max_entries     = 0u;                         // 0 = derive strictly from tier2_budget_bytes
    bool     verify_integrity       = true;
    bool     admit_misses_to_tier2  = true;
    // Stage B W2: 4-way 64B-aligned RowCache + decaying Count-Min Sketch Tier-2 backend
    // (Credit: NVIDIA/Flare `helios/src/engram/cache.rs`, Apache-2.0).
    bool     use_rowcache_4way      = false;
    bool     rowcache_cms_admission = true;
};

struct CacheStats {
    uint64_t total_lookups        = 0u;
    uint64_t tier1_hits           = 0u;
    uint64_t tier2_hits           = 0u;
    uint64_t nvme_misses          = 0u;
    uint64_t bytes_saved_nvme     = 0u;
    uint64_t nvme_bytes_missed    = 0u;
    uint64_t tier2_inserts        = 0u;
    uint64_t tier2_evictions      = 0u;
    uint64_t integrity_rejections = 0u;

    uint64_t total_hits() const noexcept {
        return tier1_hits + tier2_hits;
    }

    double hit_rate() const noexcept {
        return total_lookups ? (static_cast<double>(total_hits()) / static_cast<double>(total_lookups)) : 0.0;
    }

    double tier1_hit_rate() const noexcept {
        return total_lookups ? (static_cast<double>(tier1_hits) / static_cast<double>(total_lookups)) : 0.0;
    }

    double tier2_hit_rate() const noexcept {
        return total_lookups ? (static_cast<double>(tier2_hits) / static_cast<double>(total_lookups)) : 0.0;
    }
};

struct EngramLookup {
    EngramKey key;
    uint64_t  nvme_file_offset = 0u;      // Byte offset in NVMe Engram shard file
    void*     dst_buf          = nullptr; // Canonical output buffer for this lookup
    uint32_t  byte_len         = 0u;      // 0 -> cache entry_bytes; otherwise must match entry_bytes
    uint32_t  token_pos        = 0u;      // Caller metadata ONLY (never enters cache key!)
};

struct EngramMiss {
    uint32_t  lookup_index     = 0u;
    EngramKey key;
    uint64_t  nvme_file_offset = 0u;
    void*     dst_buf          = nullptr;
    uint32_t  byte_len         = 0u;
    bool      tier1_rejected   = false;
};

struct ResolveBatchResult {
    std::vector<EngramMiss>  misses;        // Compacted list of true NVMe misses in canonical order
    std::vector<ReadRequest> read_requests; // 1:1 ready for RawUringEngramReader::read_batch()
    uint32_t                 tier1_hits           = 0u;
    uint32_t                 tier2_hits           = 0u;
    uint32_t                 nvme_misses          = 0u;
    uint32_t                 integrity_rejections = 0u;

    void clear() noexcept {
        misses.clear();
        read_requests.clear();
        tier1_hits           = 0u;
        tier2_hits           = 0u;
        nvme_misses          = 0u;
        integrity_rejections = 0u;
    }
};

// Optional 4 KiB-packed NVMe page deduplication plan (§E18: 15 x 264 B rows/page).
// Maps multiple misses falling on the same 4 KiB NVMe page into a SINGLE aligned
// ReadRequest inside a caller-provided staging buffer (e.g., reader.slab_data()).
struct PackedPagePlan {
    struct MissPlacement {
        uint32_t  miss_index           = 0u;
        uint32_t  page_slot            = 0u;
        uint32_t  byte_offset_in_page  = 0u;
        uint32_t  expected_byte_len    = 0u;
        uint64_t  expected_file_offset = 0u;
        EngramKey expected_key{};
    };

    std::vector<ReadRequest>   page_reads; // Unique 4 KiB-aligned ReadRequests for read_batch()
    std::vector<MissPlacement> placements;
    uint32_t                   unique_pages      = 0u;
    uint32_t                   coalesced_misses  = 0u;
    size_t                     staging_bytes     = 0u;

    void clear() noexcept {
        page_reads.clear();
        placements.clear();
        unique_pages     = 0u;
        coalesced_misses = 0u;
        staging_bytes    = 0u;
    }
};

// Which rows of a batch have come up before. A new batch raises the epoch instead of clearing the table. Several threads may
// ask at once if each has its own part of the table (`lane` of `lanes`, a power of two) and the same row always the same lane.
class SeenRows {
public:
    void begin(size_t rows) {
        size_t cap = 256u;
        while (cap < rows * 2u && cap <= (std::numeric_limits<size_t>::max() >> 1u)) cap <<= 1u;
        if (ids_.size() < cap) {
            std::vector<uint64_t> ids(cap, 0u); // both or none: only the size of the first is checked above
            std::vector<uint32_t> epochs(cap, 0u);
            ids_.swap(ids);
            epochs_.swap(epochs);
            epoch_ = 0u;
        }
        if (++epoch_ == 0u) {
            std::fill(epochs_.begin(), epochs_.end(), 0u);
            epoch_ = 1u;
        }
    }
    // True the first time. A lane that got far more rows than its share runs full; it then says true again.
    bool first(uint64_t id, size_t lane = 0u, size_t lanes = 1u) noexcept {
        const size_t part = ids_.size() / lanes, base = lane * part;
        size_t at = static_cast<size_t>(detail::splitmix64(id)) & (part - 1u);
        for (size_t tries = 0u; tries < part; ++tries, at = (at + 1u) & (part - 1u)) {
            if (epochs_[base + at] != epoch_) {
                epochs_[base + at] = epoch_;
                ids_[base + at]    = id;
                return true;
            }
            if (ids_[base + at] == id) return false;
        }
        return true;
    }

private:
    std::vector<uint64_t> ids_;
    std::vector<uint32_t> epochs_;
    uint32_t              epoch_ = 0u;
};

class EngramHotCache {
public:
    EngramHotCache() = default;

    // Initialize the 2-tier cache. Enforces hard budget invariant:
    //   tier1_budget_bytes + tier2_budget_bytes <= combined_budget_bytes.
    bool init(const HotCacheConfig& cfg = HotCacheConfig{}) {
        if (cfg.entry_bytes == 0u || cfg.entry_bytes > kMaxEntryBytes || cfg.combined_budget_bytes == 0u) {
            return false;
        }
        if (cfg.tier1_budget_bytes > cfg.combined_budget_bytes ||
            cfg.tier2_budget_bytes > (cfg.combined_budget_bytes - cfg.tier1_budget_bytes)) {
            return false;
        }

        cfg_ = cfg;
        tier1_.reset();
        rowcache_4way_.reset();
        if (cfg_.use_rowcache_4way) {
            tier2_.clear();
            if (cfg_.tier2_budget_bytes > 0u) {
                RowCacheConfig rcfg{};
                rcfg.budget_bytes         = cfg_.tier2_budget_bytes;
                rcfg.row_bytes            = cfg_.entry_bytes;
                rcfg.enable_cms_admission = cfg_.rowcache_cms_admission;
                if (!rowcache_4way_.init(rcfg)) {
                    return false;
                }
            }
        } else {
            if (!tier2_.init(cfg_.entry_bytes, cfg_.tier2_budget_bytes, cfg_.verify_integrity, cfg_.tier2_max_entries)) {
                return false;
            }
        }
        reset_stats();
        initialized_ = true;
        return true;
    }

    // Build and seal the read-only Tier-1 StaticZipfHotTable within cfg_.tier1_budget_bytes.
    bool build_tier1(const StaticZipfHotTable::EntryInput* entries, size_t count) {
        if (!initialized_) return false;
        return tier1_.build(entries, count, cfg_.entry_bytes, cfg_.tier1_budget_bytes, cfg_.verify_integrity);
    }

    bool build_tier1(const std::vector<StaticZipfHotTable::EntryInput>& entries) {
        return build_tier1(entries.empty() ? nullptr : entries.data(), entries.size());
    }

    // Resolve a batch of Engram lookups in canonical order:
    //   1. Checks Tier 1 (lock-free read-only pinned hot table).
    //   2. On Tier 1 miss, checks Tier 2 (session replay LRU cache).
    //   3. All hits copy exact raw bytes directly into lookup.dst_buf in O(1).
    //   4. True NVMe misses are compacted into out.misses AND out.read_requests
    //      ready for RawUringEngramReader::read_batch().
    bool resolve_batch(const EngramLookup* lookups, uint32_t count, ResolveBatchResult& out) {
        out.clear();
        if (!initialized_) return false;
        if (count == 0u) return true;
        if (!lookups) return false;

        try {
            out.misses.reserve(count);
            out.read_requests.reserve(count);
        } catch (const std::bad_alloc&) {
            out.clear();
            return false;
        }

        // Pass 18B: Sharded lock-split resolve_batch!
        //   - Tier-1 lookup runs 100% lock-free.
        //   - Tier-2 misses are grouped by shard (L1 -> shards 8..15, L14 -> shards 0..7)
        //     so L1 deferred commit NEVER blocks L14 lookup!
        //   - Compacted misses & read_requests are emitted in strictly canonical order.
        uint32_t batch_t1 = 0u;
        uint32_t batch_t2 = 0u;
        uint32_t batch_miss = 0u;
        uint32_t batch_reject = 0u;

        std::vector<uint8_t> resolved_flag;
        std::vector<uint8_t> t1_corrupt_flag;
        std::array<std::vector<uint32_t>, SessionEngramReplayCache::kMaxShards> shard_buckets{};
        try {
            resolved_flag.assign(count, 0u);
            t1_corrupt_flag.assign(count, 0u);
        } catch (const std::bad_alloc&) {
            out.clear();
            return false;
        }

        const size_t nsh = tier2_.num_shards();
        for (uint32_t i = 0u; i < count; ++i) {
            const EngramLookup& req = lookups[i];
            const size_t req_len = (req.byte_len == 0u) ? cfg_.entry_bytes : static_cast<size_t>(req.byte_len);
            if (!req.dst_buf || req_len != cfg_.entry_bytes) {
                out.clear();
                return false;
            }
            bool t1_corrupt = false;
            if (tier1_.lookup(req.key, req.dst_buf, req_len, &t1_corrupt)) {
                resolved_flag[i] = 1u;
                ++batch_t1;
                continue;
            }
            if (t1_corrupt) {
                t1_corrupt_flag[i] = 1u;
                ++batch_reject;
            }
            if (tier2_.capacity() > 0u) {
                const size_t s = tier2_.shard_index_for(req.key);
                shard_buckets[s].push_back(i);
            }
        }

        if (cfg_.use_rowcache_4way) {
            if (rowcache_4way_.is_initialized()) {
                for (uint32_t i = 0u; i < count; ++i) {
                    if (resolved_flag[i] != 0u) continue;
                    if (i + 4u < count) {
                        const EngramKey& pk = lookups[i + 4u].key;
                        rowcache_4way_.prefetch_key(RowCacheKey{pk.layer_id, pk.table_id, pk.checkpoint_gen, pk.ngram_hash});
                    }
                    const EngramLookup& req = lookups[i];
                    const RowCacheKey rk{req.key.layer_id, req.key.table_id, req.key.checkpoint_gen, req.key.ngram_hash};
                    if (rowcache_4way_.lookup(rk, req.dst_buf, cfg_.entry_bytes, /*consume_advisory_pin=*/true)) {
                        resolved_flag[i] = 1u;
                        ++batch_t2;
                    }
                }
            }
        } else if (tier2_.capacity() > 0u) {
            for (size_t s = 0u; s < nsh; ++s) {
                const auto& idxs = shard_buckets[s];
                if (idxs.empty()) continue;
                auto& sh = tier2_.shards_[s];
                std::lock_guard<std::mutex> lk(sh.mu);
                for (uint32_t i : idxs) {
                    const EngramLookup& req = lookups[i];
                    bool t2_corrupt = false;
                    if (tier2_.lookup_shard_locked(sh, req.key, req.dst_buf, cfg_.entry_bytes, &t2_corrupt)) {
                        resolved_flag[i] = 1u;
                        ++batch_t2;
                    } else if (t2_corrupt) {
                        ++batch_reject;
                    }
                }
            }
        }

        for (uint32_t i = 0u; i < count; ++i) {
            if (resolved_flag[i] != 0u) continue;
            const EngramLookup& req = lookups[i];
            const uint32_t req_len_u32 = static_cast<uint32_t>(cfg_.entry_bytes);

            EngramMiss miss{};
            miss.lookup_index     = i;
            miss.key              = req.key;
            miss.nvme_file_offset = req.nvme_file_offset;
            miss.dst_buf          = req.dst_buf;
            miss.byte_len         = req_len_u32;
            miss.tier1_rejected   = (t1_corrupt_flag[i] != 0u);
            out.misses.push_back(miss);

            ReadRequest rr{};
            rr.file_offset = req.nvme_file_offset;
            rr.dst_buf     = req.dst_buf;
            rr.byte_len    = req_len_u32;
            out.read_requests.push_back(rr);
            ++batch_miss;
        }

        out.tier1_hits           = batch_t1;
        out.tier2_hits           = batch_t2;
        out.nvme_misses          = batch_miss;
        out.integrity_rejections = batch_reject;

        stats_total_lookups_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
        stats_tier1_hits_.fetch_add(static_cast<uint64_t>(batch_t1), std::memory_order_relaxed);
        stats_tier2_hits_.fetch_add(static_cast<uint64_t>(batch_t2), std::memory_order_relaxed);
        stats_nvme_misses_.fetch_add(static_cast<uint64_t>(batch_miss), std::memory_order_relaxed);
        stats_bytes_saved_nvme_.fetch_add(
            static_cast<uint64_t>(batch_t1 + batch_t2) * static_cast<uint64_t>(cfg_.entry_bytes),
            std::memory_order_relaxed);
        stats_nvme_bytes_missed_.fetch_add(
            static_cast<uint64_t>(batch_miss) * static_cast<uint64_t>(cfg_.entry_bytes),
            std::memory_order_relaxed);
        stats_integrity_rejections_.fetch_add(static_cast<uint64_t>(batch_reject), std::memory_order_relaxed);
        return true;
    }

    // Pass 18E: 8-Way Parallel Sharded Resolve (0-ULP bit-exact canonical miss order!).
    // Exploits the 16 independent Tier-2 shards (L1 -> shards 8..15, L14 -> shards 0..7)
    // to run shard lookups in parallel across Grace cores with 4-ahead hash-bucket prefetch.
    // `parallel_for(size_t count, size_t min_chunk, Fn&& fn)` invokes `fn(size_t begin, size_t end)`.
    template <typename ParallelForFn>
    bool resolve_batch_parallel(
        const EngramLookup* lookups,
        uint32_t count,
        ResolveBatchResult& out,
        ParallelForFn&& parallel_for
    ) {
        if (!initialized_) {
            out.clear();
            return false;
        }
        if (count == 0u) {
            out.clear();
            return true;
        }
        if (!lookups) {
            out.clear();
            return false;
        }
        if (cfg_.use_rowcache_4way) {
            return resolve_batch(lookups, count, out);
        }
        const size_t nsh = tier2_.num_shards();
        if (count < 1024u || nsh <= 1u || tier2_.capacity() == 0u) {
            return resolve_batch(lookups, count, out);
        }

        out.clear();
        std::vector<uint8_t> resolved_flag;
        std::vector<uint8_t> t1_corrupt_flag;
        std::vector<uint8_t> shard_of;
        std::array<std::vector<uint32_t>, SessionEngramReplayCache::kMaxShards> shard_buckets{};
        try {
            resolved_flag.assign(count, 0u);
            t1_corrupt_flag.assign(count, 0u);
            shard_of.resize(count);
        } catch (const std::bad_alloc&) {
            out.clear();
            return false;
        }

        const bool has_t1 = tier1_.is_sealed() && (tier1_.size() > 0u);
        const size_t n_chunks = std::min<size_t>(8u, (static_cast<size_t>(count) + 1023u) / 1024u);
        const size_t chunk_sz = (static_cast<size_t>(count) + n_chunks - 1u) / n_chunks;
        std::array<std::array<uint32_t, SessionEngramReplayCache::kMaxShards>, 8> chunk_counts{};
        std::array<uint32_t, 8> chunk_t1_hits{};
        std::array<uint32_t, 8> chunk_t1_rej{};
        std::atomic<bool> bad_arg{false};

        // Pass 1: Parallel validate + optional lock-free Tier-1 lookup + per-shard counting
        parallel_for(n_chunks, 1u, [&](size_t cs, size_t ce) {
            for (size_t c = cs; c < ce; ++c) {
                const size_t s = c * chunk_sz;
                const size_t e = std::min<size_t>(count, s + chunk_sz);
                auto& loc_cnt = chunk_counts[c];
                uint32_t loc_t1 = 0u;
                uint32_t loc_rej = 0u;
                for (size_t i = s; i < e; ++i) {
                    const EngramLookup& req = lookups[i];
                    const size_t req_len = (req.byte_len == 0u) ? cfg_.entry_bytes : static_cast<size_t>(req.byte_len);
                    if (!req.dst_buf || req_len != cfg_.entry_bytes) {
                        bad_arg.store(true, std::memory_order_relaxed);
                        return;
                    }
                    if (has_t1) {
                        bool t1_corrupt = false;
                        if (tier1_.lookup(req.key, req.dst_buf, req_len, &t1_corrupt)) {
                            resolved_flag[i] = 1u;
                            ++loc_t1;
                            continue;
                        }
                        if (t1_corrupt) {
                            t1_corrupt_flag[i] = 1u;
                            ++loc_rej;
                        }
                    }
                    const size_t sh_idx = tier2_.shard_index_for(req.key);
                    shard_of[i] = static_cast<uint8_t>(sh_idx);
                    ++loc_cnt[sh_idx];
                }
                chunk_t1_hits[c] = loc_t1;
                chunk_t1_rej[c] = loc_rej;
            }
        });
        if (bad_arg.load(std::memory_order_relaxed)) {
            out.clear();
            return false;
        }

        // Prefix sum across chunks per shard -> exact pre-sized canonical-order buckets
        std::array<std::array<uint32_t, SessionEngramReplayCache::kMaxShards>, 8> chunk_offs{};
        std::array<uint32_t, SessionEngramReplayCache::kMaxShards> shard_totals{};
        for (size_t c = 0u; c < n_chunks; ++c) {
            for (size_t s = 0u; s < nsh; ++s) {
                chunk_offs[c][s] = shard_totals[s];
                shard_totals[s] += chunk_counts[c][s];
            }
        }
        std::array<size_t, SessionEngramReplayCache::kMaxShards> active_shards{};
        size_t n_active_shards = 0u;
        try {
            for (size_t s = 0u; s < nsh; ++s) {
                if (shard_totals[s] > 0u) {
                    shard_buckets[s].resize(shard_totals[s]);
                    active_shards[n_active_shards++] = s;
                }
            }
        } catch (const std::bad_alloc&) {
            out.clear();
            return false;
        }

        // Pass 2: Parallel canonical-order scatter into shard buckets
        if (n_active_shards > 0u) {
            parallel_for(n_chunks, 1u, [&](size_t cs, size_t ce) {
                for (size_t c = cs; c < ce; ++c) {
                    const size_t s = c * chunk_sz;
                    const size_t e = std::min<size_t>(count, s + chunk_sz);
                    auto cur = chunk_offs[c];
                    for (size_t i = s; i < e; ++i) {
                        if (has_t1 && resolved_flag[i] != 0u) continue;
                        const size_t sh_idx = static_cast<size_t>(shard_of[i]);
                        shard_buckets[sh_idx][cur[sh_idx]++] = static_cast<uint32_t>(i);
                    }
                }
            });
        }

        // Pass 3: Parallel per-shard Tier-2 resolve with 4-ahead hash-bucket prefetch
        std::array<uint32_t, SessionEngramReplayCache::kMaxShards> shard_t2_hits{};
        std::array<uint32_t, SessionEngramReplayCache::kMaxShards> shard_t2_rej{};
        if (n_active_shards > 0u) {
            parallel_for(n_active_shards, 1u, [&](size_t as, size_t ae) {
                for (size_t a = as; a < ae; ++a) {
                    const size_t s = active_shards[a];
                    const auto& idxs = shard_buckets[s];
                    const size_t m = idxs.size();
                    auto& sh = tier2_.shards_[s];
                    uint32_t loc_hits = 0u;
                    uint32_t loc_rej = 0u;
                    std::lock_guard<std::mutex> lk(sh.mu);
                    for (size_t p = 0u; p < m; ++p) {
                        if (p + 4u < m) {
                            SessionEngramReplayCache::prefetch_bucket_shard_locked(sh, lookups[idxs[p + 4u]].key);
                        }
                        const uint32_t i = idxs[p];
                        const EngramLookup& req = lookups[i];
                        bool t2_corrupt = false;
                        if (tier2_.lookup_shard_locked(sh, req.key, req.dst_buf, cfg_.entry_bytes, &t2_corrupt)) {
                            resolved_flag[i] = 1u;
                            ++loc_hits;
                        } else if (t2_corrupt) {
                            ++loc_rej;
                        }
                    }
                    shard_t2_hits[s] = loc_hits;
                    shard_t2_rej[s] = loc_rej;
                }
            });
        }

        uint32_t batch_t1 = 0u;
        uint32_t batch_t2 = 0u;
        uint32_t batch_reject = 0u;
        for (size_t c = 0u; c < n_chunks; ++c) {
            batch_t1 += chunk_t1_hits[c];
            batch_reject += chunk_t1_rej[c];
        }
        for (size_t a = 0u; a < n_active_shards; ++a) {
            const size_t s = active_shards[a];
            batch_t2 += shard_t2_hits[s];
            batch_reject += shard_t2_rej[s];
        }

        // Pass 4: Compact remaining misses in strictly canonical order (O(1) skip on 100% hit!)
        const uint32_t expected_misses = count - (batch_t1 + batch_t2);
        uint32_t batch_miss = 0u;
        if (expected_misses > 0u) {
            try {
                out.misses.reserve(expected_misses);
                out.read_requests.reserve(expected_misses);
            } catch (const std::bad_alloc&) {
                out.clear();
                return false;
            }
            const uint32_t req_len_u32 = static_cast<uint32_t>(cfg_.entry_bytes);
            for (uint32_t i = 0u; i < count; ++i) {
                if (resolved_flag[i] != 0u) continue;
                const EngramLookup& req = lookups[i];

                EngramMiss miss{};
                miss.lookup_index     = i;
                miss.key              = req.key;
                miss.nvme_file_offset = req.nvme_file_offset;
                miss.dst_buf          = req.dst_buf;
                miss.byte_len         = req_len_u32;
                miss.tier1_rejected   = (t1_corrupt_flag[i] != 0u);
                out.misses.push_back(miss);

                ReadRequest rr{};
                rr.file_offset = req.nvme_file_offset;
                rr.dst_buf     = req.dst_buf;
                rr.byte_len    = req_len_u32;
                out.read_requests.push_back(rr);
                ++batch_miss;
            }
        }

        out.tier1_hits           = batch_t1;
        out.tier2_hits           = batch_t2;
        out.nvme_misses          = batch_miss;
        out.integrity_rejections = batch_reject;

        stats_total_lookups_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
        stats_tier1_hits_.fetch_add(static_cast<uint64_t>(batch_t1), std::memory_order_relaxed);
        stats_tier2_hits_.fetch_add(static_cast<uint64_t>(batch_t2), std::memory_order_relaxed);
        stats_nvme_misses_.fetch_add(static_cast<uint64_t>(batch_miss), std::memory_order_relaxed);
        stats_bytes_saved_nvme_.fetch_add(
            static_cast<uint64_t>(batch_t1 + batch_t2) * static_cast<uint64_t>(cfg_.entry_bytes),
            std::memory_order_relaxed);
        stats_nvme_bytes_missed_.fetch_add(
            static_cast<uint64_t>(batch_miss) * static_cast<uint64_t>(cfg_.entry_bytes),
            std::memory_order_relaxed);
        stats_integrity_rejections_.fetch_add(static_cast<uint64_t>(batch_reject), std::memory_order_relaxed);
        return true;
    }

    // Commit freshly read NVMe miss bytes into Tier 2 (after RawUringEngramReader::read_batch).
    // Pass 18B: Sharded per-shard commit (in bounded 256-entry slices) so L1 deferred commit
    // NEVER blocks L14 resolve_batch and keeps intra-layer lock holds <= ~15 us!
    void commit_misses(const std::vector<EngramMiss>& misses) noexcept {
        if (!initialized_ || !cfg_.admit_misses_to_tier2 || misses.empty()) return;
        if (cfg_.use_rowcache_4way) {
            if (!rowcache_4way_.is_initialized()) return;
            uint64_t ins = 0u;
            for (const EngramMiss& m : misses) {
                if (!m.dst_buf || static_cast<size_t>(m.byte_len) != cfg_.entry_bytes) continue;
                if (!m.tier1_rejected && tier1_.contains(m.key)) continue;
                const RowCacheKey rk{m.key.layer_id, m.key.table_id, m.key.checkpoint_gen, m.key.ngram_hash};
                if (rowcache_4way_.insert(rk, m.dst_buf, cfg_.entry_bytes)) {
                    ++ins;
                }
            }
            if (ins) stats_tier2_inserts_.fetch_add(ins, std::memory_order_relaxed);
            return;
        }
        if (tier2_.capacity() == 0u) return;

        const size_t nsh = tier2_.num_shards();
        if (nsh <= 1u) {
            uint64_t ins = 0u, ev = 0u;
            std::lock_guard<std::mutex> lk(tier2_.shards_[0].mu);
            for (const EngramMiss& m : misses) {
                if (!m.dst_buf || static_cast<size_t>(m.byte_len) != cfg_.entry_bytes) continue;
                if (!m.tier1_rejected && tier1_.contains(m.key)) continue;
                bool evicted = false;
                if (tier2_.insert_shard_locked(tier2_.shards_[0], m.key, m.dst_buf, cfg_.entry_bytes, &evicted)) {
                    ++ins;
                    if (evicted) ++ev;
                }
            }
            if (ins) stats_tier2_inserts_.fetch_add(ins, std::memory_order_relaxed);
            if (ev)  stats_tier2_evictions_.fetch_add(ev, std::memory_order_relaxed);
            return;
        }

        std::array<std::vector<const EngramMiss*>, SessionEngramReplayCache::kMaxShards> per_shard{};
        for (const EngramMiss& m : misses) {
            if (!m.dst_buf || static_cast<size_t>(m.byte_len) != cfg_.entry_bytes) continue;
            if (!m.tier1_rejected && tier1_.contains(m.key)) continue;
            per_shard[tier2_.shard_index_for(m.key)].push_back(&m);
        }

        constexpr size_t kCommitSlice = 256u;
        uint64_t total_ins = 0u, total_ev = 0u;
        for (size_t s = 0u; s < nsh; ++s) {
            const auto& vec = per_shard[s];
            if (vec.empty()) continue;
            auto& sh = tier2_.shards_[s];
            for (size_t off = 0u; off < vec.size(); off += kCommitSlice) {
                const size_t end = std::min(vec.size(), off + kCommitSlice);
                std::lock_guard<std::mutex> lk(sh.mu);
                for (size_t k = off; k < end; ++k) {
                    bool evicted = false;
                    if (tier2_.insert_shard_locked(sh, vec[k]->key, vec[k]->dst_buf, cfg_.entry_bytes, &evicted)) {
                        ++total_ins;
                        if (evicted) ++total_ev;
                    }
                }
            }
        }
        if (total_ins) stats_tier2_inserts_.fetch_add(total_ins, std::memory_order_relaxed);
        if (total_ev)  stats_tier2_evictions_.fetch_add(total_ev, std::memory_order_relaxed);
    }

    // commit_misses() with the first of every repeated row, on the threads of `parallel_for(n, min, fn(begin, end))`. Every row
    // belongs to one lane by its set, so no two threads write the same place, and the cache ends up the same for any number of
    // threads in any order. Against commit_misses() only the admission differs: it sees the frequencies of the whole batch.
    // Returns when all threads are done. False: this cache has no lanes and nothing was done. Throws only before a thread writes
    // rows, if there is no memory for the lists or a thread cannot start: the cache then keeps what it had.
    struct CommitLanes {
        SeenRows                                                       seen;
        std::array<std::vector<uint32_t>, EngramRowCache4Way::kLanes> rows;
    };
    template <class ParallelFor>
    bool commit_misses_lanes(const std::vector<EngramMiss>& misses, CommitLanes& c, ParallelFor&& parallel_for) {
        if (!initialized_ || !cfg_.admit_misses_to_tier2 || !cfg_.use_rowcache_4way || !rowcache_4way_.is_initialized()) return false;
        constexpr size_t kLanes = EngramRowCache4Way::kLanes;
        const auto key_of = [](const EngramMiss& m) {
            return RowCacheKey{m.key.layer_id, m.key.table_id, m.key.checkpoint_gen, m.key.ngram_hash};
        };
        // Room for the lists is made here, so that no other thread has to allocate. A lane gets an eighth of the rows, give or
        // take a few percent, and has room for a quarter more than that. Rows beyond it are not cached.
        const size_t room = misses.size() / kLanes + misses.size() / (4u * kLanes) + 256u;
        c.seen.begin(misses.size());
        for (auto& r : c.rows) {
            r.clear();
            r.reserve(room);
        }
        parallel_for(kLanes, size_t{1}, [&](size_t begin, size_t end) {
            for (size_t lane = begin; lane < end; ++lane) {
                for (size_t i = 0u; i < misses.size(); ++i) {
                    const EngramMiss& m   = misses[i];
                    const RowCacheKey key = key_of(m);
                    if (rowcache_4way_.lane_of(key) != lane || !c.seen.first(m.key.ngram_hash, lane, kLanes)) continue;
                    if (!m.dst_buf || static_cast<size_t>(m.byte_len) != cfg_.entry_bytes) continue;
                    if (!m.tier1_rejected && tier1_.contains(m.key)) continue;
                    if (c.rows[lane].size() == room) break;
                    rowcache_4way_.record(key);
                    c.rows[lane].push_back(static_cast<uint32_t>(i));
                }
            }
        });
        size_t rows = 0u;
        for (const auto& r : c.rows) rows += r.size();
        rowcache_4way_.record_done(rows);
        std::atomic<uint64_t> inserted{0u};
        parallel_for(kLanes, size_t{1}, [&](size_t begin, size_t end) {
            uint64_t n = 0u;
            for (size_t lane = begin; lane < end; ++lane) {
                const auto& r = c.rows[lane];
                for (size_t k = 0u; k < r.size(); ++k) {
                    if (k + 8u < r.size()) rowcache_4way_.prefetch_key(key_of(misses[r[k + 8u]]));
                    const EngramMiss& m = misses[r[k]];
                    if (rowcache_4way_.insert_recorded(key_of(m), m.dst_buf, cfg_.entry_bytes)) ++n;
                }
            }
            inserted.fetch_add(n, std::memory_order_relaxed);
        });
        if (inserted.load(std::memory_order_relaxed) != 0u) {
            stats_tier2_inserts_.fetch_add(inserted.load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        return true;
    }

    // Convenience end-to-end helper:
    //   1. resolve_batch() fills Tier 1 + Tier 2 hits directly into dst_bufs.
    //   2. Dispatches ONLY the compacted misses to RawUringEngramReader::read_batch()
    //      (automatically routing sub-4KiB packed rows through the 4 KiB page planner
    //      when the reader is operating in O_DIRECT mode!).
    //   3. Commits newly fetched exact NVMe rows into Tier 2.
    bool resolve_and_fetch_batch(const EngramLookup* lookups,
                                 uint32_t count,
                                 RawUringEngramReader& reader,
                                 ResolveBatchResult& out,
                                 ReadMode mode = ReadMode::Auto) {
        if (!resolve_batch(lookups, count, out)) return false;
        if (!out.read_requests.empty()) {
            const uint32_t req_cnt = static_cast<uint32_t>(out.read_requests.size());
            if (reader.is_o_direct() && !validate_o_direct_requests(out.read_requests.data(), req_cnt)) {
                SlabLease lease = reader.acquire_slab_lease();
                if (!lease) return false;
                PackedPagePlan plan;
                if (!build_packed_page_plan(out.misses, lease.data(), lease.bytes(), plan)) {
                    return false;
                }
                if (!reader.read_batch(plan.page_reads.data(),
                                       static_cast<uint32_t>(plan.page_reads.size()),
                                       mode)) {
                    return false;
                }
                return scatter_packed_page_misses(out.misses, plan, lease.data(), lease.bytes());
            }
            if (!reader.read_batch(out.read_requests.data(), req_cnt, mode)) {
                return false;
            }
            commit_misses(out.misses);
        }
        return true;
    }

    // Build a 4 KiB-aligned page-deduplicated read plan for O_DIRECT READ_FIXED (§E18).
    // Each miss's nvme_file_offset must stay within a single 4 KiB page (always true for
    // the 15 x 264 B packed layout). staging_buf must be 4 KiB aligned and large enough
    // to hold all unique 4 KiB pages.
    bool build_packed_page_plan(const std::vector<EngramMiss>& misses,
                                void* staging_buf,
                                size_t staging_bytes,
                                PackedPagePlan& plan) const {
        plan.clear();
        if (!initialized_) return false;
        if (misses.empty()) return true;
        if (!staging_buf || staging_bytes < kPageBytes) return false;

        const size_t max_pages = staging_bytes / kPageBytes;
        std::unordered_map<uint64_t, uint32_t> page_to_slot;
        page_to_slot.reserve(misses.size());
        plan.placements.reserve(misses.size());
        plan.staging_bytes = staging_bytes;

        auto* base = static_cast<uint8_t*>(staging_buf);
        for (uint32_t i = 0u; i < static_cast<uint32_t>(misses.size()); ++i) {
            const EngramMiss& m = misses[i];
            if (!m.dst_buf || static_cast<size_t>(m.byte_len) != cfg_.entry_bytes) {
                plan.clear();
                return false;
            }
            const uint64_t page_off = (m.nvme_file_offset / static_cast<uint64_t>(kPageBytes)) *
                                      static_cast<uint64_t>(kPageBytes);
            const uint32_t in_page  = static_cast<uint32_t>(m.nvme_file_offset - page_off);
            if (static_cast<size_t>(in_page) > kPageBytes ||
                static_cast<size_t>(m.byte_len) > (kPageBytes - static_cast<size_t>(in_page))) {
                plan.clear();
                return false; // Row straddles 4 KiB page boundary
            }

            uint32_t slot = 0u;
            auto it = page_to_slot.find(page_off);
            if (it == page_to_slot.end()) {
                if (plan.page_reads.size() >= max_pages) {
                    plan.clear();
                    return false;
                }
                slot = static_cast<uint32_t>(plan.page_reads.size());
                page_to_slot.emplace(page_off, slot);

                ReadRequest rr{};
                rr.file_offset = page_off;
                rr.dst_buf     = base + static_cast<size_t>(slot) * kPageBytes;
                rr.byte_len    = static_cast<uint32_t>(kPageBytes);
                plan.page_reads.push_back(rr);
            } else {
                slot = it->second;
                ++plan.coalesced_misses;
            }

            PackedPagePlan::MissPlacement mp{};
            mp.miss_index           = i;
            mp.page_slot            = slot;
            mp.byte_offset_in_page  = in_page;
            mp.expected_byte_len    = m.byte_len;
            mp.expected_file_offset = m.nvme_file_offset;
            mp.expected_key         = m.key;
            plan.placements.push_back(mp);
        }

        plan.unique_pages = static_cast<uint32_t>(plan.page_reads.size());
        return true;
    }

    // Scatter exact row bytes from staged 4 KiB pages into miss dst_bufs and admit to Tier 2.
    // Validates EVERY placement's expected file_offset, key, page read binding, and staging
    // bounds BEFORE copying or committing any row!
    bool scatter_packed_page_misses(const std::vector<EngramMiss>& misses,
                                    const PackedPagePlan& plan,
                                    const void* staging_buf,
                                    size_t staging_bytes_override = 0u) noexcept {
        if (!initialized_) return false;
        if (misses.empty()) return plan.placements.empty();
        if (!staging_buf || plan.placements.size() != misses.size()) return false;
        if (plan.page_reads.size() != static_cast<size_t>(plan.unique_pages)) return false;

        const size_t staging_bytes = (staging_bytes_override > 0u) ? staging_bytes_override : plan.staging_bytes;
        size_t min_staging_bytes = 0u;
        if (!detail::checked_mul_size(static_cast<size_t>(plan.unique_pages), kPageBytes, min_staging_bytes) ||
            staging_bytes < min_staging_bytes) {
            return false;
        }

        // Pass 1: Validate the entire mapping BEFORE copying or committing a single byte.
        for (size_t idx = 0u; idx < plan.placements.size(); ++idx) {
            const auto& mp = plan.placements[idx];
            if (mp.miss_index != idx) return false;
            if (mp.page_slot >= plan.unique_pages) return false;
            const EngramMiss& m = misses[mp.miss_index];
            if (!m.dst_buf || static_cast<size_t>(m.byte_len) != cfg_.entry_bytes) return false;
            if (mp.expected_byte_len != m.byte_len ||
                mp.expected_file_offset != m.nvme_file_offset ||
                mp.expected_key != m.key) {
                return false;
            }
            const ReadRequest& pr = plan.page_reads[mp.page_slot];
            if (pr.byte_len != static_cast<uint32_t>(kPageBytes)) return false;
            if (static_cast<uint64_t>(mp.byte_offset_in_page) >
                (std::numeric_limits<uint64_t>::max() - pr.file_offset)) {
                return false;
            }
            if (pr.file_offset + static_cast<uint64_t>(mp.byte_offset_in_page) != m.nvme_file_offset) {
                return false;
            }
            if (static_cast<size_t>(mp.byte_offset_in_page) > kPageBytes ||
                cfg_.entry_bytes > (kPageBytes - static_cast<size_t>(mp.byte_offset_in_page))) {
                return false;
            }
            const size_t staging_offset =
                static_cast<size_t>(mp.page_slot) * kPageBytes + static_cast<size_t>(mp.byte_offset_in_page);
            if (staging_offset > staging_bytes || cfg_.entry_bytes > (staging_bytes - staging_offset)) {
                return false;
            }
        }

        // Pass 2: All placements validated -> scatter exact row bytes and commit to Tier 2.
        const auto* base = static_cast<const uint8_t*>(staging_buf);
        for (const auto& mp : plan.placements) {
            const EngramMiss& m = misses[mp.miss_index];
            const size_t staging_offset =
                static_cast<size_t>(mp.page_slot) * kPageBytes + static_cast<size_t>(mp.byte_offset_in_page);
            std::memcpy(m.dst_buf, base + staging_offset, cfg_.entry_bytes);
        }
        commit_misses(misses);
        return true;
    }

    void clear_tier2() noexcept {
        if (cfg_.use_rowcache_4way) {
            rowcache_4way_.clear();
        } else {
            tier2_.clear();
        }
    }

    // Stage B W2: Bit-63 advisory lookahead pin & insert forwarding for 4-way RowCache.
    bool pin_if_present(const EngramKey& key) noexcept {
        if (!initialized_ || !cfg_.use_rowcache_4way || !rowcache_4way_.is_initialized()) return false;
        return rowcache_4way_.pin_if_present(RowCacheKey{key.layer_id, key.table_id, key.checkpoint_gen, key.ngram_hash});
    }

    bool insert_advisory(const EngramKey& key, const void* src_buf, size_t src_len) noexcept {
        if (!initialized_ || !cfg_.use_rowcache_4way || !rowcache_4way_.is_initialized()) return false;
        return rowcache_4way_.insert_advisory(
            RowCacheKey{key.layer_id, key.table_id, key.checkpoint_gen, key.ngram_hash}, src_buf, src_len);
    }

    bool using_rowcache_4way() const noexcept { return cfg_.use_rowcache_4way && rowcache_4way_.is_initialized(); }
    EngramRowCache4Way&       rowcache_4way() noexcept       { return rowcache_4way_; }
    const EngramRowCache4Way& rowcache_4way() const noexcept { return rowcache_4way_; }

    void reset_stats() noexcept {
        stats_total_lookups_.store(0u, std::memory_order_relaxed);
        stats_tier1_hits_.store(0u, std::memory_order_relaxed);
        stats_tier2_hits_.store(0u, std::memory_order_relaxed);
        stats_nvme_misses_.store(0u, std::memory_order_relaxed);
        stats_bytes_saved_nvme_.store(0u, std::memory_order_relaxed);
        stats_nvme_bytes_missed_.store(0u, std::memory_order_relaxed);
        stats_tier2_inserts_.store(0u, std::memory_order_relaxed);
        stats_tier2_evictions_.store(0u, std::memory_order_relaxed);
        stats_integrity_rejections_.store(0u, std::memory_order_relaxed);
    }

    CacheStats stats() const noexcept {
        CacheStats s{};
        s.total_lookups        = stats_total_lookups_.load(std::memory_order_relaxed);
        s.tier1_hits           = stats_tier1_hits_.load(std::memory_order_relaxed);
        s.tier2_hits           = stats_tier2_hits_.load(std::memory_order_relaxed);
        s.nvme_misses          = stats_nvme_misses_.load(std::memory_order_relaxed);
        s.bytes_saved_nvme     = stats_bytes_saved_nvme_.load(std::memory_order_relaxed);
        s.nvme_bytes_missed    = stats_nvme_bytes_missed_.load(std::memory_order_relaxed);
        s.tier2_inserts        = stats_tier2_inserts_.load(std::memory_order_relaxed);
        s.tier2_evictions      = stats_tier2_evictions_.load(std::memory_order_relaxed);
        s.integrity_rejections = stats_integrity_rejections_.load(std::memory_order_relaxed);
        return s;
    }

    const HotCacheConfig&     config() const noexcept { return cfg_; }
    StaticZipfHotTable&       tier1() noexcept        { return tier1_; }
    const StaticZipfHotTable& tier1() const noexcept  { return tier1_; }
    SessionEngramReplayCache& tier2() noexcept        { return tier2_; }
    const SessionEngramReplayCache& tier2() const noexcept { return tier2_; }

    size_t tier1_memory_bytes() const noexcept { return tier1_.memory_bytes(); }
    size_t tier2_memory_bytes() const noexcept {
        return cfg_.use_rowcache_4way ? rowcache_4way_.total_memory_bytes() : tier2_.memory_bytes();
    }
    size_t total_memory_bytes() const noexcept { return tier1_memory_bytes() + tier2_memory_bytes(); }

private:
    HotCacheConfig           cfg_{};
    StaticZipfHotTable       tier1_;
    SessionEngramReplayCache tier2_;
    EngramRowCache4Way       rowcache_4way_;
    std::atomic<uint64_t>    stats_total_lookups_{0u};
    std::atomic<uint64_t>    stats_tier1_hits_{0u};
    std::atomic<uint64_t>    stats_tier2_hits_{0u};
    std::atomic<uint64_t>    stats_nvme_misses_{0u};
    std::atomic<uint64_t>    stats_bytes_saved_nvme_{0u};
    std::atomic<uint64_t>    stats_nvme_bytes_missed_{0u};
    std::atomic<uint64_t>    stats_tier2_inserts_{0u};
    std::atomic<uint64_t>    stats_tier2_evictions_{0u};
    std::atomic<uint64_t>    stats_integrity_rejections_{0u};
    bool                     initialized_ = false;
};

// ============================================================================
// Pass 14B: Native 264 B MXFP8+UE8M0 Sparse Packed All-to-All Codec
//
// Wire entry format (268 B per locally-owned (m, head_idx) tuple):
//   - Bytes [0..4):   uint32_t header = (local_m << 5) | (head_idx & 0x1F)
//                     (supports m_sp_stride up to 2^27 = 134M rows, 24 heads)
//   - Bytes [4..260): 256 B raw FP8 e4m3 weights
//   - Bytes [260..268): 8 B raw UE8M0 block scales
//
// Replaces 100 MiB BF16 zero-fill + 75.5 MiB 2-hop disjoint BF16 ReduceScatter
// with 1-hop 1-factorization pairwise exchange of ONLY ~9.88 MiB packed MXFP8
// (~7.64x wire reduction, 4x less CPU dequant, 4x less pinned host RAM, 0-ULP!).
// ============================================================================
inline constexpr size_t   kSparseA2aHeaderBytes = sizeof(uint32_t); // 4 B
inline constexpr size_t   kSparseA2aEntryBytes  = kSparseA2aHeaderBytes + kPhysicalRowBytes; // 268 B
inline constexpr uint32_t kSparseA2aHeadMask    = 0x1Fu;
inline constexpr uint32_t kSparseA2aMaxLocalM   = (1u << 27u) - 1u;

static_assert(kRowsPerTokenPerLayer <= 32u, "head_idx must fit in 5-bit sparse A2A header field");
static_assert(kSparseA2aEntryBytes == 268u, "sparse A2A entry must be packed 268 bytes");

inline bool pack_sparse_a2a_header(
    uint32_t local_m,
    uint32_t head_idx,
    uint32_t& out_hdr
) noexcept {
    if (local_m > kSparseA2aMaxLocalM || head_idx >= static_cast<uint32_t>(kRowsPerTokenPerLayer)) {
        return false;
    }
    out_hdr = (local_m << 5u) | (head_idx & kSparseA2aHeadMask);
    return true;
}

inline bool unpack_sparse_a2a_header(
    uint32_t hdr,
    uint32_t sp_rows,
    uint32_t& out_local_m,
    uint32_t& out_head_idx
) noexcept {
    const uint32_t local_m  = hdr >> 5u;
    const uint32_t head_idx = hdr & kSparseA2aHeadMask;
    if (local_m >= sp_rows || head_idx >= static_cast<uint32_t>(kRowsPerTokenPerLayer)) {
        return false;
    }
    out_local_m  = local_m;
    out_head_idx = head_idx;
    return true;
}

inline bool write_sparse_a2a_entry(
    uint8_t* dst268,
    uint32_t local_m,
    uint32_t head_idx,
    const uint8_t* raw_row264
) noexcept {
    uint32_t hdr = 0u;
    if (!dst268 || !raw_row264 || !pack_sparse_a2a_header(local_m, head_idx, hdr)) {
        return false;
    }
    std::memcpy(dst268, &hdr, sizeof(hdr));
    std::memcpy(dst268 + kSparseA2aHeaderBytes, raw_row264, kPhysicalRowBytes);
    return true;
}

inline bool read_sparse_a2a_entry_header(
    const uint8_t* src268,
    uint32_t sp_rows,
    uint32_t& out_local_m,
    uint32_t& out_head_idx
) noexcept {
    if (!src268) return false;
    uint32_t hdr = 0u;
    std::memcpy(&hdr, src268, sizeof(hdr));
    return unpack_sparse_a2a_header(hdr, sp_rows, out_local_m, out_head_idx);
}

inline bool parse_engram_bool_env(const char* name, bool default_val) noexcept {
    const char* env = std::getenv(name);
    if (!env || env[0] == '\0') return default_val;
    if (std::strcmp(env, "0") == 0 ||
        std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0 ||
        std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0 ||
        std::strcmp(env, "no") == 0 || std::strcmp(env, "NO") == 0) {
        return false;
    }
    if (std::strcmp(env, "1") == 0 ||
        std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0 ||
        std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0 ||
        std::strcmp(env, "yes") == 0 || std::strcmp(env, "YES") == 0) {
        return true;
    }
    return std::atoi(env) != 0;
}

inline bool engram_sparse_a2a_enabled_from_env() noexcept {
    return parse_engram_bool_env("DS41_ENGRAM_SPARSE_A2A", true);
}

inline bool engram_gpu_dequant_enabled_from_env() noexcept {
    return parse_engram_bool_env("DS41_ENGRAM_GPU_DEQUANT", true);
}

inline bool engram_lookahead_enabled_from_env() noexcept {
    return parse_engram_bool_env("DS41_ENGRAM_LOOKAHEAD", true);
}

// Pass 18E: 8-way parallel sharded HotCache resolve (`DS41_ENGRAM_PAR_CACHE`, default ON=1).
inline bool engram_par_cache_enabled_from_env() noexcept {
    return parse_engram_bool_env("DS41_ENGRAM_PAR_CACHE", true);
}

// Pass 18E: Zero-copy Direct-Destination Sparse A2A (`DS41_ENGRAM_DIRECT_DST`, default ON=1).
// Eliminates intermediate `raw_rows` + `pack_chunk` 104 MB/step DRAM copy when GPU dequant is active.
inline bool engram_direct_dst_enabled_from_env() noexcept {
    return parse_engram_bool_env("DS41_ENGRAM_DIRECT_DST", true);
}

// Stage B W2: 4-way 64B-aligned RowCache + Count-Min Sketch selector (`DS41_ENGRAM_ROWCACHE_4WAY`).
// Default on with NVMe offload (one or two ranks), opt-in on three and four.
inline bool engram_rowcache_4way_enabled_from_env(int world_size = 4) noexcept {
    return parse_engram_bool_env("DS41_ENGRAM_ROWCACHE_4WAY", ds41::tp::uses_nvme_offload(world_size));
}

// Pass 18B: L1 -> L14 NVMe pipeline release mode (`DS41_ENGRAM_PRIO_L1`):
//   0 = immediate parallel (L1 and L14 race from t=0)
//   1 = submit-pipelined (L1 submits its NVMe SQEs first, then L14 immediately overlaps)
//   2 = strict serialize (default: L14 waits until L1 finishes NVMe + scatter + pack + dequant)
inline int engram_prio_l1_mode_from_env() noexcept {
    const char* env = std::getenv("DS41_ENGRAM_PRIO_L1");
    if (!env || env[0] == '\0') return 2;
    if (std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0 ||
        std::strcmp(env, "off") == 0 || std::strcmp(env, "OFF") == 0 ||
        std::strcmp(env, "no") == 0 || std::strcmp(env, "NO") == 0) {
        return 0;
    }
    if (std::strcmp(env, "true") == 0 || std::strcmp(env, "TRUE") == 0 ||
        std::strcmp(env, "on") == 0 || std::strcmp(env, "ON") == 0 ||
        std::strcmp(env, "yes") == 0 || std::strcmp(env, "YES") == 0) {
        return 1;
    }
    const int v = std::atoi(env);
    if (v <= 0) return 0;
    if (v >= 2) return 2;
    return 1;
}

inline bool startup_pretouch_enabled_from_env() noexcept {
    return parse_engram_bool_env("DS41_STARTUP_PRETOUCH", true);
}

// Pass 22A: Async background prefill Engram sparse-A2A RoCE over isolated legacy `peer_links_::qp`.
// Default OFF (=0) after live 4-Spark A/B (task-10158) showed synchronous sparse-A2A beat async
// across PF_4K (-64 ms), PF_64K (+290 tok/s -> 13,445), and PF_128K (+81 tok/s -> 13,687).
// Opt-in via DS41_ENGRAM_ASYNC_ROCE_PREFILL=1.
inline bool engram_async_roce_prefill_enabled_from_env() noexcept {
    return parse_engram_bool_env("DS41_ENGRAM_ASYNC_ROCE_PREFILL", false);
}

inline bool should_use_async_prefill_engram_roce(
    bool env_enabled,
    bool ring_direct_active,
    bool direct_mr_active,
    bool ring_prefill_ag_enabled,
    bool ring_prefill_rs_enabled,
    bool sp_active,
    bool sparse_a2a_eligible,
    bool lazy_cqsp64_pending,
    int world_size,
    int M
) noexcept {
    return env_enabled &&
           (world_size == 4) &&
           (M > 96) &&
           ring_direct_active &&
           direct_mr_active &&
           ring_prefill_ag_enabled &&
           ring_prefill_rs_enabled &&
           sp_active &&
           sparse_a2a_eligible &&
           !lazy_cqsp64_pending;
}

// ============================================================================
// Pass 18B: Balanced Head-to-Rank Engram Shard Format V2 (`DS41ENG2`)
//
// Solves the 4.85x Rank-3 NVMe straggler measured on live 4-Spark GB10 clusters
// where contiguous row-sharding placed all 2-gram heads (0..5) on Rank 0 and
// all 4-gram heads (18..23) on Rank 3.
//
// With `owner(head_flat) = head_flat % world_size` (world_size == 4):
//   - Every rank owns EXACTLY 2 x 2-gram + 2 x 3-gram + 2 x 4-gram heads (6 heads)!
//   - Page 0 (`[0..4095]`) carries `BalancedShardHeaderV2` with magic `"DS41ENG2"`,
//     explicit per-head ownership + global/local row offsets, and 64-bit integrity digest.
//   - Pages `1..N` (`offset = data_offset_bytes + packed_page_file_offset(local_row)`)
//     keep the exact 4 KiB packed-page layout (`15` rows x `264 B` per page) for O_DIRECT.
//   - 100% backward-compatible: existing headerless contiguous `engram_L*_rank*.bin` files
//     lack `"DS41ENG2"` and transparently continue using V1 contiguous sharding!
// ============================================================================

inline constexpr char     kBalancedShardMagicV2[8]   = {'D','S','4','1','E','N','G','2'};
inline constexpr uint32_t kBalancedShardVersionV2    = 2u;
inline constexpr uint32_t kBalancedShardFlagHeadModW = 1u; // owner = head_flat % world_size (2+2+2 per rank)
inline constexpr uint32_t kBalancedShardHeaderBytes  = static_cast<uint32_t>(kPageBytes); // 4096 B
inline constexpr uint64_t kBalancedHeadNotOwned      = std::numeric_limits<uint64_t>::max();

struct BalancedShardHeaderV2 {
    char     magic[8]                = {'D','S','4','1','E','N','G','2'};
    uint32_t version                 = kBalancedShardVersionV2;
    uint32_t flags                   = kBalancedShardFlagHeadModW;
    uint32_t layer_id                = 0u;
    uint32_t rank                    = 0u;
    uint32_t world_size              = 4u;
    uint32_t num_heads               = static_cast<uint32_t>(kRowsPerTokenPerLayer); // 24
    uint64_t total_rows              = 0u;
    uint64_t local_rows              = 0u;
    uint64_t data_offset_bytes       = kBalancedShardHeaderBytes; // 4096
    uint8_t  head_owner[24]          = {};
    uint64_t head_global_start[24]   = {};
    uint64_t head_num_rows[24]       = {};
    uint64_t head_local_start[24]    = {}; // kBalancedHeadNotOwned if head_owner[h] != rank
    uint64_t header_digest           = 0u; // FNV-1a 64-bit over encoded header bytes [0..payload_end)
};

inline constexpr uint8_t balanced_head_owner_mod(uint32_t head_flat, uint32_t world_size) noexcept {
    return (world_size == 0u) ? 0u : static_cast<uint8_t>(head_flat % world_size);
}

inline uint64_t fnv1a_64_bytes(const uint8_t* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Encodes `BalancedShardHeaderV2` into a 4096-byte little-endian page (zero-padded).
// Fixed binary layout (664 bytes + 8-byte digest = 672 bytes, zero-padded to 4096):
//   [  0..  7] magic (8B)
//   [  8.. 11] version (u32)
//   [ 12.. 15] flags (u32)
//   [ 16.. 19] layer_id (u32)
//   [ 20.. 23] rank (u32)
//   [ 24.. 27] world_size (u32)
//   [ 28.. 31] num_heads (u32)
//   [ 32.. 39] total_rows (u64)
//   [ 40.. 47] local_rows (u64)
//   [ 48.. 55] data_offset_bytes (u64)
//   [ 56.. 79] head_owner[24] (24B)
//   [ 80..271] head_global_start[24] (192B)
//   [272..463] head_num_rows[24] (192B)
//   [464..655] head_local_start[24] (192B)
//   [656..663] header_digest (u64, FNV-1a 64 over bytes [0..656))
inline constexpr size_t kBalancedHeaderDigestOff = 656u;

inline void encode_balanced_shard_header_v2(const BalancedShardHeaderV2& hdr, uint8_t out_page[kBalancedShardHeaderBytes]) noexcept {
    std::memset(out_page, 0, kBalancedShardHeaderBytes);
    auto put_u32 = [&](size_t off, uint32_t v) noexcept {
        for (size_t i = 0u; i < 4u; ++i) out_page[off + i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
    };
    auto put_u64 = [&](size_t off, uint64_t v) noexcept {
        for (size_t i = 0u; i < 8u; ++i) out_page[off + i] = static_cast<uint8_t>((v >> (8u * i)) & 0xFFu);
    };
    std::memcpy(out_page, kBalancedShardMagicV2, 8u);
    put_u32(8u,  hdr.version);
    put_u32(12u, hdr.flags);
    put_u32(16u, hdr.layer_id);
    put_u32(20u, hdr.rank);
    put_u32(24u, hdr.world_size);
    put_u32(28u, hdr.num_heads);
    put_u64(32u, hdr.total_rows);
    put_u64(40u, hdr.local_rows);
    put_u64(48u, hdr.data_offset_bytes);
    std::memcpy(out_page + 56u, hdr.head_owner, 24u);
    for (size_t h = 0u; h < 24u; ++h) put_u64(80u  + h * 8u, hdr.head_global_start[h]);
    for (size_t h = 0u; h < 24u; ++h) put_u64(272u + h * 8u, hdr.head_num_rows[h]);
    for (size_t h = 0u; h < 24u; ++h) put_u64(464u + h * 8u, hdr.head_local_start[h]);
    const uint64_t digest = fnv1a_64_bytes(out_page, kBalancedHeaderDigestOff);
    put_u64(kBalancedHeaderDigestOff, digest);
}

inline bool decode_balanced_shard_header_v2(const uint8_t page[kBalancedShardHeaderBytes], BalancedShardHeaderV2& out) noexcept {
    if (!page) return false;
    if (std::memcmp(page, kBalancedShardMagicV2, 8u) != 0) return false;
    auto get_u32 = [&](size_t off) noexcept -> uint32_t {
        uint32_t v = 0u;
        for (size_t i = 0u; i < 4u; ++i) v |= (static_cast<uint32_t>(page[off + i]) << (8u * i));
        return v;
    };
    auto get_u64 = [&](size_t off) noexcept -> uint64_t {
        uint64_t v = 0u;
        for (size_t i = 0u; i < 8u; ++i) v |= (static_cast<uint64_t>(page[off + i]) << (8u * i));
        return v;
    };
    const uint64_t expected_digest = fnv1a_64_bytes(page, kBalancedHeaderDigestOff);
    const uint64_t stored_digest   = get_u64(kBalancedHeaderDigestOff);
    if (stored_digest != expected_digest) return false;

    BalancedShardHeaderV2 h{};
    std::memcpy(h.magic, page, 8u);
    h.version           = get_u32(8u);
    h.flags             = get_u32(12u);
    h.layer_id          = get_u32(16u);
    h.rank              = get_u32(20u);
    h.world_size        = get_u32(24u);
    h.num_heads         = get_u32(28u);
    h.total_rows        = get_u64(32u);
    h.local_rows        = get_u64(40u);
    h.data_offset_bytes = get_u64(48u);
    std::memcpy(h.head_owner, page + 56u, 24u);
    for (size_t i = 0u; i < 24u; ++i) h.head_global_start[i] = get_u64(80u  + i * 8u);
    for (size_t i = 0u; i < 24u; ++i) h.head_num_rows[i]     = get_u64(272u + i * 8u);
    for (size_t i = 0u; i < 24u; ++i) h.head_local_start[i]  = get_u64(464u + i * 8u);
    h.header_digest = stored_digest;
    out = h;
    return true;
}

inline bool validate_balanced_shard_header_v2(
    const BalancedShardHeaderV2& hdr,
    uint32_t expected_layer_id,
    uint32_t expected_rank,
    uint32_t expected_world_size,
    uint64_t file_size_bytes
) noexcept {
    if (std::memcmp(hdr.magic, kBalancedShardMagicV2, 8u) != 0) return false;
    if (hdr.version != kBalancedShardVersionV2) return false;
    if (hdr.layer_id != expected_layer_id) return false;
    if (hdr.rank != expected_rank) return false;
    if (hdr.world_size != expected_world_size || hdr.world_size == 0u || hdr.rank >= hdr.world_size) return false;
    if (hdr.num_heads != static_cast<uint32_t>(kRowsPerTokenPerLayer)) return false;
    if (hdr.data_offset_bytes < kPageBytes || (hdr.data_offset_bytes % kPageBytes) != 0u) return false;
    if (hdr.total_rows == 0u || hdr.local_rows == 0u || hdr.local_rows > hdr.total_rows) return false;

    uint64_t sum_global = 0u;
    uint64_t sum_local  = 0u;
    for (uint32_t h = 0u; h < hdr.num_heads; ++h) {
        if (hdr.head_owner[h] >= hdr.world_size) return false;
        if (hdr.head_global_start[h] != sum_global) return false;
        if (hdr.head_num_rows[h] == 0u) return false;
        sum_global += hdr.head_num_rows[h];
        if (hdr.head_owner[h] == hdr.rank) {
            if (hdr.head_local_start[h] != sum_local) return false;
            sum_local += hdr.head_num_rows[h];
        } else {
            if (hdr.head_local_start[h] != kBalancedHeadNotOwned) return false;
        }
    }
    if (sum_global != hdr.total_rows || sum_local != hdr.local_rows) return false;

    const uint64_t needed_pages = (hdr.local_rows + kRowsPerPackedPage - 1u) / kRowsPerPackedPage;
    const uint64_t needed_bytes = hdr.data_offset_bytes + needed_pages * kPageBytes;
    if (file_size_bytes < needed_bytes) return false;
    return true;
}

// True if every head is owned by rank `h % world_size`. A rank sees only its own header, so this is
// what tells it that all ranks use the same map and the gather gets each row exactly once.
inline bool balanced_owner_map_is_mod(const BalancedShardHeaderV2& hdr) noexcept {
    for (uint32_t h = 0u; h < static_cast<uint32_t>(kRowsPerTokenPerLayer); ++h) {
        if (hdr.head_owner[h] != balanced_head_owner_mod(h, hdr.world_size)) return false;
    }
    return true;
}

inline bool balanced_shard_v2_map_row(
    const BalancedShardHeaderV2& hdr,
    uint32_t head_flat,
    uint64_t global_row,
    uint64_t& out_local_row
) noexcept {
    if (head_flat >= hdr.num_heads) return false;
    if (hdr.head_owner[head_flat] != hdr.rank) return false;
    const uint64_t g0 = hdr.head_global_start[head_flat];
    const uint64_t gn = hdr.head_num_rows[head_flat];
    if (global_row < g0 || global_row >= g0 + gn) return false;
    out_local_row = hdr.head_local_start[head_flat] + (global_row - g0);
    return true;
}

} // namespace engram
} // namespace ds41
