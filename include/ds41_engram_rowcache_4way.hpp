#pragma once

// ============================================================================
// include/ds41_engram_rowcache_4way.hpp — 4-Way 64B-Aligned Engram RowCache,
//   Decaying 4-Hash Count-Min Sketch, Zero-Tombstone Backward-Shift Map, and
//   12-Layer (L2..L13) L14 Engram Lookahead Drip Scheduler
//
// Attribution Credits:
//   - NVIDIA/Flare (`helios/src/engram/{cache,reader}.rs`, Apache-2.0):
//     4-way 64B-aligned set-associative RowCache, decaying 4-hash Count-Min
//     Sketch admission filter, bit-63 advisory lookahead pinning.
//   - MiaAI-Lab (`0046`, `0048`, `0051`):
//     zero-tombstone backward-shift hash map & demand-preemptible lookahead.
//
// Architectural & 0-ULP Lossless Invariants:
//   - Stores exact 264 B `DS41ENG2` rows (256 B FP8 + 8 B inline UE8M0 scale)
//     with exact full `EngramKey` verification on tag match -> 0% false hits,
//     100% 0-ULP bit-identical to cold NVMe reads!
//   - `alignas(64) EntrySet` is EXACTLY 64 bytes (1 ARM64 cache line) fitting
//     all 4 ways' 64-bit tags (bit 63 = advisory pin, bit 62 = valid,
//     bits 0..61 = key fingerprint) + 4 x 32-bit recency ticks + metadata so a
//     single `PRFM PLDL1KEEP` prefetch brings the entire set into L1D!
//   - Decaying 4-hash Count-Min Sketch (`1/64` of budget, e.g. 4-6 MiB for
//     384 MiB TP=2 default) halves all counters every `10 x capacity` samples
//     so 1-shot prefill tokens NEVER thrash hot decode n-grams.
//   - Bit-63 advisory lookahead pin (`pin_if_present()` / `insert_advisory()`):
//     protects prefetched L14 rows from eviction until consumed by `lookup()`.
//   - 12-Layer (`L2..L13`) L14 Engram Lookahead (`L14EngramLookaheadScheduler`):
//     drips deduplicated L14 4 KiB reads ONLY during idle windows of the
//     unified `NvmeArbiter` (`P2`), instantly preempted by `P0` MoE W13 misses!
// ============================================================================

#include "ds41_config.h"
#include "ds41_tp2_nvme_uring.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <vector>

namespace ds41 {
namespace engram {

// Canonical TP=2 Engram RowCache budget defaults (256-512 MiB configurable, default 384 MiB).
inline constexpr size_t kTp2RowCacheMinBudgetBytes     = 256ULL * 1024ULL * 1024ULL; // 256 MiB
inline constexpr size_t kTp2RowCacheDefaultBudgetBytes = 384ULL * 1024ULL * 1024ULL; // 384 MiB
inline constexpr size_t kTp2RowCacheMaxBudgetBytes     = 512ULL * 1024ULL * 1024ULL; // 512 MiB
inline constexpr size_t kRowCacheWays                  = 4u;
inline constexpr size_t kRowCacheLineBytes             = 64u;
inline constexpr size_t kRowCachePhysicalRowBytes      = 264u; // 256 B FP8 + 8 B inline UE8M0 scale

// Bit-63 advisory lookahead pin & bit-62 valid bit inside EntrySet::tags[way].
inline constexpr uint64_t kRowTagPinBit   = (1ULL << 63u);
inline constexpr uint64_t kRowTagValidBit = (1ULL << 62u);
inline constexpr uint64_t kRowTagKeyMask  = ((1ULL << 62u) - 1ULL);

// ============================================================================
// Portable Key Struct (Exact 16-Byte Mirror of EngramKey Without Circular Deps)
// ============================================================================
struct RowCacheKey {
    uint16_t layer_id       = 0u;
    uint16_t table_id       = 0u;
    uint32_t checkpoint_gen = 0u;
    uint64_t ngram_hash     = 0ULL;

    bool operator==(const RowCacheKey& o) const noexcept {
        return layer_id == o.layer_id &&
               table_id == o.table_id &&
               checkpoint_gen == o.checkpoint_gen &&
               ngram_hash == o.ngram_hash;
    }
    bool operator!=(const RowCacheKey& o) const noexcept { return !(*this == o); }
};
static_assert(sizeof(RowCacheKey) == 16u, "RowCacheKey must be 16 bytes");

namespace rowcache_detail {

inline constexpr uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31u);
}

inline uint64_t hash_key(const RowCacheKey& k) noexcept {
    const uint64_t meta = (static_cast<uint64_t>(k.checkpoint_gen) << 32u) |
                          (static_cast<uint64_t>(k.layer_id) << 16u) |
                          static_cast<uint64_t>(k.table_id);
    return splitmix64(k.ngram_hash ^ splitmix64(meta));
}

inline uint64_t key_fingerprint_62(const RowCacheKey& k, uint64_t h) noexcept {
    const uint64_t mix = splitmix64(h ^ (static_cast<uint64_t>(k.layer_id) * 0xD6E8FEB86659FD93ULL) ^
                                    (static_cast<uint64_t>(k.table_id) * 0xA0761D6478BD642FULL) ^
                                    (static_cast<uint64_t>(k.checkpoint_gen) * 0xE7037ED1A0B428DBULL));
    const uint64_t fp = mix & kRowTagKeyMask;
    return (fp == 0ULL) ? 1ULL : fp;
}

inline size_t prev_pow2_size(size_t v) noexcept {
    if (v == 0u) return 0u;
    size_t p = 1u;
    while (p <= (v >> 1u)) p <<= 1u;
    return p;
}

inline size_t next_pow2_size(size_t v) noexcept {
    if (v <= 1u) return 1u;
    size_t p = 1u;
    while (p < v && p <= (std::numeric_limits<size_t>::max() >> 1u)) p <<= 1u;
    return p;
}

inline void prefetch_l1_read(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(ptr, 0, 3);
#else
    (void)ptr;
#endif
}

} // namespace rowcache_detail

// ============================================================================
// Zero-Tombstone Backward-Shift Open-Addressing Hash Map (MiaAI-Lab 0051)
// ============================================================================
template <typename KeyT, typename ValT, typename HashFn>
class BackwardShiftMap {
public:
    BackwardShiftMap() = default;

    explicit BackwardShiftMap(size_t initial_cap) {
        reserve(initial_cap);
    }

    void clear() noexcept {
        for (auto& s : slots_) {
            s.occupied = false;
        }
        size_ = 0u;
    }

    void reserve(size_t expected_entries) {
        const size_t min_cap = std::max<size_t>(16u, rowcache_detail::next_pow2_size(expected_entries * 2u));
        if (min_cap > slots_.size()) {
            rehash(min_cap);
        }
    }

    size_t size() const noexcept { return size_; }
    size_t capacity() const noexcept { return slots_.size(); }
    bool   empty() const noexcept { return size_ == 0u; }

    ValT* find(const KeyT& key) noexcept {
        if (slots_.empty()) return nullptr;
        const size_t mask = slots_.size() - 1u;
        size_t idx = static_cast<size_t>(hasher_(key)) & mask;
        while (slots_[idx].occupied) {
            if (slots_[idx].key == key) return &slots_[idx].val;
            idx = (idx + 1u) & mask;
        }
        return nullptr;
    }

    const ValT* find(const KeyT& key) const noexcept {
        if (slots_.empty()) return nullptr;
        const size_t mask = slots_.size() - 1u;
        size_t idx = static_cast<size_t>(hasher_(key)) & mask;
        while (slots_[idx].occupied) {
            if (slots_[idx].key == key) return &slots_[idx].val;
            idx = (idx + 1u) & mask;
        }
        return nullptr;
    }

    // Returns true if newly inserted, false if updated existing key.
    bool insert_or_assign(const KeyT& key, const ValT& val) {
        if (slots_.empty() || (size_ + 1u) * 10u >= slots_.size() * 7u) {
            rehash(slots_.empty() ? 16u : slots_.size() * 2u);
        }
        const size_t mask = slots_.size() - 1u;
        size_t idx = static_cast<size_t>(hasher_(key)) & mask;
        while (slots_[idx].occupied) {
            if (slots_[idx].key == key) {
                slots_[idx].val = val;
                return false;
            }
            idx = (idx + 1u) & mask;
        }
        slots_[idx].key      = key;
        slots_[idx].val      = val;
        slots_[idx].occupied = true;
        ++size_;
        return true;
    }

    // Backward-shift deletion: ZERO tombstones ever created!
    bool erase(const KeyT& key) noexcept {
        if (slots_.empty()) return false;
        const size_t mask = slots_.size() - 1u;
        size_t idx = static_cast<size_t>(hasher_(key)) & mask;
        while (slots_[idx].occupied) {
            if (slots_[idx].key == key) {
                size_t hole = idx;
                size_t cur  = (hole + 1u) & mask;
                while (slots_[cur].occupied) {
                    const size_t ideal = static_cast<size_t>(hasher_(slots_[cur].key)) & mask;
                    // Move cur back to hole if hole lies cyclically in [ideal, cur).
                    const size_t dist_cur  = (cur - ideal) & mask;
                    const size_t dist_hole = (hole - ideal) & mask;
                    if (dist_hole < dist_cur) {
                        slots_[hole] = slots_[cur];
                        hole = cur;
                    }
                    cur = (cur + 1u) & mask;
                }
                slots_[hole].occupied = false;
                --size_;
                return true;
            }
            idx = (idx + 1u) & mask;
        }
        return false;
    }

private:
    struct Slot {
        KeyT key{};
        ValT val{};
        bool occupied = false;
    };

    void rehash(size_t new_cap) {
        std::vector<Slot> old = std::move(slots_);
        slots_.assign(new_cap, Slot{});
        size_ = 0u;
        const size_t mask = new_cap - 1u;
        for (const auto& s : old) {
            if (!s.occupied) continue;
            size_t idx = static_cast<size_t>(hasher_(s.key)) & mask;
            while (slots_[idx].occupied) idx = (idx + 1u) & mask;
            slots_[idx] = s;
            ++size_;
        }
    }

    HashFn            hasher_{};
    std::vector<Slot> slots_;
    size_t            size_ = 0u;
};

// ============================================================================
// Decaying 4-Hash 4-Bit Count-Min Sketch (Credit: NVIDIA/Flare `cache.rs` & W-TinyLFU)
//   - 4 rows of packed 4-bit saturating counters (2 counters/byte, max = 15),
//     doubling sketch width for the exact same `1/64` RAM budget!
//   - Halves all counters via `(b >> 1) & 0x77` every `10 * cache_capacity`
//     observations so 1-shot prefill bursts never evict hot decode n-grams.
//   - Thread-safe via atomic CAS updates & atomic halving epoch.
// ============================================================================
class DecayingCountMinSketch4 {
public:
    static constexpr size_t  kRows       = 4u;
    static constexpr uint8_t kMaxCounter = 15u;

    DecayingCountMinSketch4() = default;

    bool init(size_t budget_bytes, size_t cache_capacity_rows) {
        reset();
        // 2 x 4-bit counters per byte -> byte_width = width / 2 per row.
        const size_t raw_byte_width = std::max<size_t>(32u, budget_bytes / kRows);
        size_t bw = rowcache_detail::prev_pow2_size(raw_byte_width);
        if (bw < 32u) bw = 32u;
        if (budget_bytes >= 128u && bw * kRows > budget_bytes) {
            bw = std::max<size_t>(32u, rowcache_detail::prev_pow2_size(budget_bytes / kRows));
        }
        byte_width_      = bw;
        width_           = bw * 2u; // Exact power-of-2 counter width per row!
        mask_            = width_ - 1u;
        reset_threshold_ = std::max<uint64_t>(256ULL, static_cast<uint64_t>(cache_capacity_rows) * 10ULL);
        table_           = std::make_unique<std::atomic<uint8_t>[]>(kRows * byte_width_);
        for (size_t i = 0u; i < kRows * byte_width_; ++i) {
            table_[i].store(0u, std::memory_order_relaxed);
        }
        samples_.store(0ULL, std::memory_order_relaxed);
        halvings_.store(0ULL, std::memory_order_relaxed);
        return true;
    }

    void reset() noexcept {
        table_.reset();
        byte_width_      = 0u;
        width_           = 0u;
        mask_            = 0u;
        reset_threshold_ = 0ULL;
        samples_.store(0ULL, std::memory_order_relaxed);
        halvings_.store(0ULL, std::memory_order_relaxed);
    }

    void clear() noexcept {
        if (!table_) return;
        for (size_t i = 0u; i < kRows * byte_width_; ++i) {
            table_[i].store(0u, std::memory_order_relaxed);
        }
        samples_.store(0ULL, std::memory_order_relaxed);
    }

    // Increment all 4 hash slots (saturating at 15) and return updated min estimate.
    // Triggers halving decay automatically every `reset_threshold_` samples.
    uint8_t record_and_estimate(uint64_t key_hash) noexcept {
        if (!table_ || width_ == 0u) return 1u;
        const uint8_t min_est = record(key_hash);
        count_samples(1ULL);
        return min_est;
    }

    // The first half of it. Several threads may record a batch: the counters end up the same in any order. Then one of
    // them reports the size of the batch, so that no counter is halved in the middle of it.
    uint8_t record(uint64_t key_hash) noexcept {
        uint8_t min_est = kMaxCounter;
        if (!table_ || width_ == 0u) return min_est;
        for (size_t r = 0u; r < kRows; ++r) {
            const size_t cidx  = static_cast<size_t>(row_hash(key_hash, r)) & mask_;
            const size_t bidx  = r * byte_width_ + (cidx >> 1u);
            const uint8_t shift = static_cast<uint8_t>((cidx & 1u) * 4u);
            uint8_t cur = table_[bidx].load(std::memory_order_relaxed);
            uint8_t val = static_cast<uint8_t>((cur >> shift) & 0x0Fu);
            while (val < kMaxCounter) {
                const uint8_t nval = static_cast<uint8_t>(val + 1u);
                const uint8_t next = static_cast<uint8_t>((cur & ~(0x0Fu << shift)) | (nval << shift));
                if (table_[bidx].compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
                    val = nval;
                    break;
                }
                val = static_cast<uint8_t>((cur >> shift) & 0x0Fu);
            }
            if (val < min_est) min_est = val;
        }
        return min_est;
    }

    void count_samples(uint64_t n) noexcept {
        const uint64_t s = samples_.fetch_add(n, std::memory_order_relaxed) + n;
        if (reset_threshold_ > 0ULL && s >= reset_threshold_) {
            uint64_t expected = s;
            if (samples_.compare_exchange_strong(expected, 0ULL, std::memory_order_acq_rel)) {
                decay_halve();
            }
        }
    }

    uint8_t estimate(uint64_t key_hash) const noexcept {
        if (!table_ || width_ == 0u) return 0u;
        uint8_t min_est = kMaxCounter;
        for (size_t r = 0u; r < kRows; ++r) {
            const size_t cidx   = static_cast<size_t>(row_hash(key_hash, r)) & mask_;
            const size_t bidx   = r * byte_width_ + (cidx >> 1u);
            const uint8_t shift = static_cast<uint8_t>((cidx & 1u) * 4u);
            const uint8_t v = static_cast<uint8_t>((table_[bidx].load(std::memory_order_relaxed) >> shift) & 0x0Fu);
            if (v < min_est) min_est = v;
        }
        return min_est;
    }

    void decay_halve() noexcept {
        if (!table_ || byte_width_ == 0u) return;
        const size_t total = kRows * byte_width_;
        for (size_t i = 0u; i < total; ++i) {
            uint8_t cur = table_[i].load(std::memory_order_relaxed);
            while (cur != 0u) {
                const uint8_t halved = static_cast<uint8_t>((cur >> 1u) & 0x77u);
                if (table_[i].compare_exchange_weak(cur, halved, std::memory_order_relaxed)) break;
            }
        }
        halvings_.fetch_add(1ULL, std::memory_order_relaxed);
    }

    size_t   width() const noexcept           { return width_; }
    size_t   memory_bytes() const noexcept    { return table_ ? (kRows * byte_width_) : 0u; }
    uint64_t halving_count() const noexcept   { return halvings_.load(std::memory_order_relaxed); }
    uint64_t reset_threshold() const noexcept { return reset_threshold_; }

private:
    static inline uint64_t row_hash(uint64_t h, size_t r) noexcept {
        static constexpr uint64_t kSeeds[kRows] = {
            0x9E3779B97F4A7C15ULL,
            0xBF58476D1CE4E5B9ULL,
            0x94D049BB133111EBULL,
            0xD6E8FEB86659FD93ULL,
        };
        return rowcache_detail::splitmix64(h ^ kSeeds[r]);
    }

    std::unique_ptr<std::atomic<uint8_t>[]> table_;
    size_t                                  byte_width_      = 0u;
    size_t                                  width_           = 0u;
    size_t                                  mask_            = 0u;
    uint64_t                                reset_threshold_ = 0ULL;
    std::atomic<uint64_t>                   samples_{0ULL};
    std::atomic<uint64_t>                   halvings_{0ULL};
};

// ============================================================================
// 4-Way 64B-Aligned Set-Associative Engram RowCache
//   Credit: NVIDIA/Flare (`helios/src/engram/cache.rs`, Apache-2.0)
// ============================================================================

struct alignas(kRowCacheLineBytes) RowCacheEntrySet {
    // 4 x 8 B tags = 32 B:
    //   bit 63     : kRowTagPinBit   (advisory lookahead pin — protected from eviction!)
    //   bit 62     : kRowTagValidBit (occupied way)
    //   bits 0..61 : 62-bit key fingerprint
    uint64_t tags[kRowCacheWays];
    // 4 x 4 B per-way LRU recency ticks = 16 B
    uint32_t recency[kRowCacheWays];
    // 16 B set-local clock & diagnostics -> EXACT 64 B (single ARM64 cache line!)
    uint32_t set_clock;
    uint32_t pin_mask;      // Low 4 bits mirror pinned ways for fast O(1) scan
    uint64_t reserved_pad;
};

static_assert(alignof(RowCacheEntrySet) == kRowCacheLineBytes,
              "RowCacheEntrySet must be 64-byte aligned");
static_assert(sizeof(RowCacheEntrySet) == kRowCacheLineBytes,
              "RowCacheEntrySet must fit in exactly one 64-byte ARM64 cache line!");
static_assert(std::is_trivially_copyable<RowCacheEntrySet>::value,
              "RowCacheEntrySet must be trivially copyable");

struct RowCacheConfig {
    size_t budget_bytes             = kTp2RowCacheDefaultBudgetBytes; // 384 MiB default on TP=2
    size_t row_bytes                = kRowCachePhysicalRowBytes;      // 264 B (256 FP8 + 8 UE8M0 inline)
    bool   enable_cms_admission     = true;                           // TinyLFU 4-hash CMS filter
    size_t cms_budget_divisor       = 64u;                            // 1/64 of total budget (4-8 MiB)
};

struct RowCacheStats {
    uint64_t lookups            = 0ULL;
    uint64_t hits               = 0ULL;
    uint64_t misses             = 0ULL;
    uint64_t inserts            = 0ULL;
    uint64_t cms_rejections     = 0ULL;
    uint64_t evictions          = 0ULL;
    uint64_t advisory_pins      = 0ULL;
    uint64_t advisory_inserts   = 0ULL;
    uint64_t pin_evict_skips    = 0ULL;
    uint64_t pin_full_rejects   = 0ULL;
    uint64_t pin_consumptions   = 0ULL;
    uint64_t cms_halvings       = 0ULL;
};

class EngramRowCache4Way {
public:
    static constexpr size_t kNumStripes = 256u; // 256 cache-line-aligned lock stripes (0 contention)

    EngramRowCache4Way() = default;
    ~EngramRowCache4Way() { reset(); }

    EngramRowCache4Way(const EngramRowCache4Way&)            = delete;
    EngramRowCache4Way& operator=(const EngramRowCache4Way&) = delete;

    // Exact per-set memory cost: EntrySet (64 B) + 4 x RowCacheKey (64 B) + 4 x row_bytes (1,056 B @ 264 B)
    static constexpr size_t bytes_per_set(size_t row_bytes) noexcept {
        return sizeof(RowCacheEntrySet) + kRowCacheWays * sizeof(RowCacheKey) + kRowCacheWays * row_bytes;
    }

    bool init(const RowCacheConfig& cfg = RowCacheConfig{}) {
        std::array<std::unique_lock<std::mutex>, kNumStripes> locks;
        for (size_t s = 0u; s < kNumStripes; ++s) {
            locks[s] = std::unique_lock<std::mutex>(stripes_[s].mu);
        }
        reset_locked();

        if (cfg.row_bytes == 0u || cfg.row_bytes > (1u << 20u)) return false;
        const size_t set_bytes = bytes_per_set(cfg.row_bytes);
        if (cfg.budget_bytes < set_bytes) return false;

        // Allocate 1/64 budget for Count-Min Sketch (when enabled and budget allows)
        size_t cms_bytes = 0u;
        if (cfg.enable_cms_admission && cfg.cms_budget_divisor > 0u) {
            const size_t raw_cms = cfg.budget_bytes / cfg.cms_budget_divisor;
            if (raw_cms >= 256u && cfg.budget_bytes - raw_cms >= set_bytes) {
                cms_bytes = raw_cms;
            }
        }
        const size_t data_budget = cfg.budget_bytes - cms_bytes;
        const size_t max_sets = data_budget / set_bytes;
        const size_t num_sets = rowcache_detail::prev_pow2_size(max_sets);
        if (num_sets == 0u) return false;

        // Allocate 64B-aligned EntrySet array
        void* raw_sets = nullptr;
        const size_t sets_alloc_bytes = num_sets * sizeof(RowCacheEntrySet);
        if (::posix_memalign(&raw_sets, kRowCacheLineBytes, sets_alloc_bytes) != 0 || !raw_sets) {
            reset_locked();
            return false;
        }
        std::memset(raw_sets, 0, sets_alloc_bytes);

        try {
            keys_.assign(num_sets * kRowCacheWays, RowCacheKey{});
            payloads_.assign(num_sets * kRowCacheWays * cfg.row_bytes, 0u);
        } catch (...) {
            std::free(raw_sets);
            reset_locked();
            return false;
        }

        sets_          = static_cast<RowCacheEntrySet*>(raw_sets);
        num_sets_      = num_sets;
        set_mask_      = num_sets - 1u;
        row_bytes_     = cfg.row_bytes;
        budget_bytes_  = cfg.budget_bytes;
        cms_enabled_   = cfg.enable_cms_admission && (cms_bytes >= 256u);
        if (cms_enabled_) {
            (void)cms_.init(cms_bytes, num_sets * kRowCacheWays);
        }
        reset_stats_locked();
        initialized_ = true;
        return true;
    }

    void reset() noexcept {
        std::array<std::unique_lock<std::mutex>, kNumStripes> locks;
        for (size_t s = 0u; s < kNumStripes; ++s) {
            locks[s] = std::unique_lock<std::mutex>(stripes_[s].mu);
        }
        reset_locked();
    }

    void clear() noexcept {
        if (!initialized_) return;
        for (size_t s = 0u; s < kNumStripes; ++s) {
            std::lock_guard<std::mutex> lk(stripes_[s].mu);
            for (size_t set_idx = s; set_idx < num_sets_; set_idx += kNumStripes) {
                std::memset(&sets_[set_idx], 0, sizeof(RowCacheEntrySet));
            }
        }
        if (cms_enabled_) cms_.clear();
        occupied_rows_.store(0ULL, std::memory_order_relaxed);
        pinned_rows_.store(0ULL, std::memory_order_relaxed);
    }

    // Software prefetch of the single 64B `EntrySet` cache line (`PRFM PLDL1KEEP` on ARM64).
    void prefetch_key(const RowCacheKey& key) const noexcept {
        if (!initialized_ || !sets_) return;
        const size_t set_idx = static_cast<size_t>(rowcache_detail::hash_key(key)) & set_mask_;
        rowcache_detail::prefetch_l1_read(&sets_[set_idx]);
    }

    // Lookup exact row payload (264 B: 256 B FP8 + 8 B inline UE8M0 scale).
    // When `consume_advisory_pin == true` (default), clears bit-63 pin once read so
    // consumed lookahead rows return cleanly to the normal CMS/LRU eviction pool!
    bool lookup(
        const RowCacheKey& key,
        void* dst_buf,
        size_t dst_len,
        bool consume_advisory_pin = true
    ) noexcept {
        if (!initialized_ || !dst_buf || dst_len != row_bytes_) return false;
        const uint64_t h  = rowcache_detail::hash_key(key);
        const uint64_t fp = rowcache_detail::key_fingerprint_62(key, h);
        const size_t set_idx = static_cast<size_t>(h) & set_mask_;
        rowcache_detail::prefetch_l1_read(&sets_[set_idx]);

        if (cms_enabled_) {
            (void)cms_.record_and_estimate(h);
        }

        std::lock_guard<std::mutex> lk(stripes_[set_idx & (kNumStripes - 1u)].mu);
        RowCacheEntrySet& set = sets_[set_idx];
        const size_t base_way = set_idx * kRowCacheWays;
        for (size_t w = 0u; w < kRowCacheWays; ++w) {
            const uint64_t t = set.tags[w];
            if ((t & kRowTagValidBit) != 0ULL && (t & kRowTagKeyMask) == fp) {
                if (keys_[base_way + w] == key) {
                    const uint8_t* src = payloads_.data() + (base_way + w) * row_bytes_;
                    std::memcpy(dst_buf, src, row_bytes_);
                    set.recency[w] = ++set.set_clock;
                    if (consume_advisory_pin && (t & kRowTagPinBit) != 0ULL) {
                        set.tags[w] = t & ~kRowTagPinBit;
                        set.pin_mask &= ~(1u << w);
                        dec_pinned_rows();
                        stats_pin_consumptions_.fetch_add(1ULL, std::memory_order_relaxed);
                    }
                    stats_lookups_.fetch_add(1ULL, std::memory_order_relaxed);
                    stats_hits_.fetch_add(1ULL, std::memory_order_relaxed);
                    return true;
                }
            }
        }
        stats_lookups_.fetch_add(1ULL, std::memory_order_relaxed);
        stats_misses_.fetch_add(1ULL, std::memory_order_relaxed);
        return false;
    }

    // Advisory lookahead pin (`bit 63`): if `key` is already cached, pins it in-place
    // (preventing eviction before L14 runs!) and returns true (0 NVMe I/O needed!).
    bool pin_if_present(const RowCacheKey& key) noexcept {
        if (!initialized_) return false;
        const uint64_t h  = rowcache_detail::hash_key(key);
        const uint64_t fp = rowcache_detail::key_fingerprint_62(key, h);
        const size_t set_idx = static_cast<size_t>(h) & set_mask_;

        std::lock_guard<std::mutex> lk(stripes_[set_idx & (kNumStripes - 1u)].mu);
        RowCacheEntrySet& set = sets_[set_idx];
        const size_t base_way = set_idx * kRowCacheWays;
        for (size_t w = 0u; w < kRowCacheWays; ++w) {
            const uint64_t t = set.tags[w];
            if ((t & kRowTagValidBit) != 0ULL && (t & kRowTagKeyMask) == fp &&
                keys_[base_way + w] == key) {
                if ((t & kRowTagPinBit) == 0ULL) {
                    set.tags[w] = t | kRowTagPinBit;
                    set.pin_mask |= (1u << w);
                    pinned_rows_.fetch_add(1ULL, std::memory_order_relaxed);
                }
                set.recency[w] = ++set.set_clock;
                stats_advisory_pins_.fetch_add(1ULL, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

    // Explicitly clear bit-63 advisory pin (e.g. if a speculative step was cancelled).
    bool unpin(const RowCacheKey& key) noexcept {
        if (!initialized_) return false;
        const uint64_t h  = rowcache_detail::hash_key(key);
        const uint64_t fp = rowcache_detail::key_fingerprint_62(key, h);
        const size_t set_idx = static_cast<size_t>(h) & set_mask_;

        std::lock_guard<std::mutex> lk(stripes_[set_idx & (kNumStripes - 1u)].mu);
        RowCacheEntrySet& set = sets_[set_idx];
        const size_t base_way = set_idx * kRowCacheWays;
        for (size_t w = 0u; w < kRowCacheWays; ++w) {
            const uint64_t t = set.tags[w];
            if ((t & kRowTagValidBit) != 0ULL && (t & kRowTagKeyMask) == fp &&
                keys_[base_way + w] == key) {
                if ((t & kRowTagPinBit) != 0ULL) {
                    set.tags[w] = t & ~kRowTagPinBit;
                    set.pin_mask &= ~(1u << w);
                    dec_pinned_rows();
                }
                return true;
            }
        }
        return false;
    }

    // Returns true iff `key` is present AND bit-63 advisory pin is set.
    bool is_pinned(const RowCacheKey& key) const noexcept {
        if (!initialized_) return false;
        const uint64_t h  = rowcache_detail::hash_key(key);
        const uint64_t fp = rowcache_detail::key_fingerprint_62(key, h);
        const size_t set_idx = static_cast<size_t>(h) & set_mask_;

        std::lock_guard<std::mutex> lk(stripes_[set_idx & (kNumStripes - 1u)].mu);
        const RowCacheEntrySet& set = sets_[set_idx];
        const size_t base_way = set_idx * kRowCacheWays;
        for (size_t w = 0u; w < kRowCacheWays; ++w) {
            const uint64_t t = set.tags[w];
            if ((t & kRowTagValidBit) != 0ULL && (t & kRowTagKeyMask) == fp &&
                keys_[base_way + w] == key) {
                return (t & kRowTagPinBit) != 0ULL;
            }
        }
        return false;
    }

    bool contains(const RowCacheKey& key) const noexcept {
        if (!initialized_) return false;
        const uint64_t h  = rowcache_detail::hash_key(key);
        const uint64_t fp = rowcache_detail::key_fingerprint_62(key, h);
        const size_t set_idx = static_cast<size_t>(h) & set_mask_;

        std::lock_guard<std::mutex> lk(stripes_[set_idx & (kNumStripes - 1u)].mu);
        const RowCacheEntrySet& set = sets_[set_idx];
        const size_t base_way = set_idx * kRowCacheWays;
        for (size_t w = 0u; w < kRowCacheWays; ++w) {
            const uint64_t t = set.tags[w];
            if ((t & kRowTagValidBit) != 0ULL && (t & kRowTagKeyMask) == fp &&
                keys_[base_way + w] == key) {
                return true;
            }
        }
        return false;
    }

    // Standard insert governed by decaying 4-hash Count-Min Sketch admission filter
    // AND strict bit-63 pin safety (NEVER evicts a bit-63 pinned way!).
    bool insert(const RowCacheKey& key, const void* src_buf, size_t src_len) noexcept {
        return insert_impl(key, src_buf, src_len, /*advisory_pin=*/false);
    }

    // Advisory lookahead insert: bypasses CMS rejection and sets bit-63 pin so prefetched
    // L14 rows land safely (still NEVER evicting another live bit-63 pinned row!).
    bool insert_advisory(const RowCacheKey& key, const void* src_buf, size_t src_len) noexcept {
        return insert_impl(key, src_buf, src_len, /*advisory_pin=*/true);
    }

    bool   is_initialized() const noexcept { return initialized_; }
    size_t num_sets() const noexcept       { return num_sets_; }
    size_t capacity_rows() const noexcept  { return num_sets_ * kRowCacheWays; }
    size_t row_bytes() const noexcept      { return row_bytes_; }
    size_t budget_bytes() const noexcept   { return budget_bytes_; }
    // For a batch that several threads insert: lane_of() gives every row to one thread, which then owns the whole sets of its
    // lane. First all rows are recorded, then record_done() with their number, then each lane inserts its rows in order.
    static constexpr size_t kLanes = 8u;
    static_assert(kNumStripes % kLanes == 0u, "a lock stripe belongs to one lane");
    size_t lane_of(const RowCacheKey& key) const noexcept {
        return static_cast<size_t>(rowcache_detail::hash_key(key)) & set_mask_ & (kLanes - 1u);
    }
    void record(const RowCacheKey& key) noexcept {
        if (cms_enabled_) (void)cms_.record(rowcache_detail::hash_key(key));
    }
    void record_done(uint64_t rows) noexcept {
        if (cms_enabled_) cms_.count_samples(rows);
    }
    bool insert_recorded(const RowCacheKey& key, const void* src_buf, size_t src_len) noexcept {
        return insert_impl(key, src_buf, src_len, /*advisory_pin=*/false, /*recorded=*/true);
    }

    size_t cms_memory_bytes() const noexcept { return cms_enabled_ ? cms_.memory_bytes() : 0u; }
    size_t total_memory_bytes() const noexcept {
        if (!initialized_) return 0u;
        return num_sets_ * bytes_per_set(row_bytes_) + cms_memory_bytes();
    }
    uint64_t occupied_rows() const noexcept { return occupied_rows_.load(std::memory_order_relaxed); }
    uint64_t pinned_rows() const noexcept   { return pinned_rows_.load(std::memory_order_relaxed); }
    const DecayingCountMinSketch4& cms() const noexcept { return cms_; }
    DecayingCountMinSketch4&       cms() noexcept       { return cms_; }

    RowCacheStats stats() const noexcept {
        RowCacheStats s{};
        s.lookups          = stats_lookups_.load(std::memory_order_relaxed);
        s.hits             = stats_hits_.load(std::memory_order_relaxed);
        s.misses           = stats_misses_.load(std::memory_order_relaxed);
        s.inserts          = stats_inserts_.load(std::memory_order_relaxed);
        s.cms_rejections   = stats_cms_rejections_.load(std::memory_order_relaxed);
        s.evictions        = stats_evictions_.load(std::memory_order_relaxed);
        s.advisory_pins    = stats_advisory_pins_.load(std::memory_order_relaxed);
        s.advisory_inserts = stats_advisory_inserts_.load(std::memory_order_relaxed);
        s.pin_evict_skips  = stats_pin_evict_skips_.load(std::memory_order_relaxed);
        s.pin_full_rejects = stats_pin_full_rejects_.load(std::memory_order_relaxed);
        s.pin_consumptions = stats_pin_consumptions_.load(std::memory_order_relaxed);
        s.cms_halvings     = cms_enabled_ ? cms_.halving_count() : 0ULL;
        return s;
    }

private:
    struct alignas(kRowCacheLineBytes) LockStripe {
        mutable std::mutex mu;
    };

    void dec_pinned_rows() noexcept {
        uint64_t cur = pinned_rows_.load(std::memory_order_relaxed);
        while (cur > 0ULL && !pinned_rows_.compare_exchange_weak(cur, cur - 1ULL, std::memory_order_relaxed)) {}
    }

    bool insert_impl(const RowCacheKey& key, const void* src_buf, size_t src_len, bool advisory_pin, bool recorded = false) noexcept {
        if (!initialized_ || !src_buf || src_len != row_bytes_) return false;
        const uint64_t h  = rowcache_detail::hash_key(key);
        const uint64_t fp = rowcache_detail::key_fingerprint_62(key, h);
        const size_t set_idx = static_cast<size_t>(h) & set_mask_;

        const uint8_t cand_freq = !cms_enabled_ ? uint8_t{255u} : recorded ? cms_.estimate(h) : cms_.record_and_estimate(h);

        std::lock_guard<std::mutex> lk(stripes_[set_idx & (kNumStripes - 1u)].mu);
        RowCacheEntrySet& set = sets_[set_idx];
        const size_t base_way = set_idx * kRowCacheWays;

        // 1. Update in-place if key already exists.
        int empty_way = -1;
        for (size_t w = 0u; w < kRowCacheWays; ++w) {
            const uint64_t t = set.tags[w];
            if ((t & kRowTagValidBit) == 0ULL) {
                if (empty_way < 0) empty_way = static_cast<int>(w);
                continue;
            }
            if ((t & kRowTagKeyMask) == fp && keys_[base_way + w] == key) {
                std::memcpy(payloads_.data() + (base_way + w) * row_bytes_, src_buf, row_bytes_);
                set.recency[w] = ++set.set_clock;
                if (advisory_pin && (t & kRowTagPinBit) == 0ULL) {
                    set.tags[w] = t | kRowTagPinBit;
                    set.pin_mask |= (1u << w);
                    pinned_rows_.fetch_add(1ULL, std::memory_order_relaxed);
                }
                stats_inserts_.fetch_add(1ULL, std::memory_order_relaxed);
                if (advisory_pin) stats_advisory_inserts_.fetch_add(1ULL, std::memory_order_relaxed);
                return true;
            }
        }

        // 2. Empty way available -> admit directly (no eviction!).
        if (empty_way >= 0) {
            const size_t w = static_cast<size_t>(empty_way);
            keys_[base_way + w] = key;
            std::memcpy(payloads_.data() + (base_way + w) * row_bytes_, src_buf, row_bytes_);
            set.tags[w] = kRowTagValidBit | fp | (advisory_pin ? kRowTagPinBit : 0ULL);
            set.recency[w] = ++set.set_clock;
            if (advisory_pin) {
                set.pin_mask |= (1u << w);
                pinned_rows_.fetch_add(1ULL, std::memory_order_relaxed);
                stats_advisory_inserts_.fetch_add(1ULL, std::memory_order_relaxed);
            }
            occupied_rows_.fetch_add(1ULL, std::memory_order_relaxed);
            stats_inserts_.fetch_add(1ULL, std::memory_order_relaxed);
            return true;
        }

        // 3. Set full -> find LRU unpinned victim way (NEVER evict a bit-63 pinned way!).
        int victim_way = -1;
        uint32_t oldest_recency = std::numeric_limits<uint32_t>::max();
        for (size_t w = 0u; w < kRowCacheWays; ++w) {
            if ((set.tags[w] & kRowTagPinBit) != 0ULL) {
                stats_pin_evict_skips_.fetch_add(1ULL, std::memory_order_relaxed);
                continue;
            }
            if (victim_way < 0 || set.recency[w] < oldest_recency) {
                oldest_recency = set.recency[w];
                victim_way     = static_cast<int>(w);
            }
        }
        if (victim_way < 0) {
            // All 4 ways are actively pinned by lookahead -> fail safely without evicting pinned rows!
            stats_pin_full_rejects_.fetch_add(1ULL, std::memory_order_relaxed);
            return false;
        }

        // 4. TinyLFU / Count-Min Sketch admission filter (bypassed ONLY for advisory lookahead inserts).
        //    Requires strictly higher frequency (`cand_freq > vic_freq`) to evict an existing resident
        //    entry so 1-shot prefill scans (`cand_freq == 1`) NEVER thrash cached decode n-grams!
        if (!advisory_pin && cms_enabled_) {
            const uint64_t vic_h = rowcache_detail::hash_key(keys_[base_way + static_cast<size_t>(victim_way)]);
            const uint8_t vic_freq = cms_.estimate(vic_h);
            if (cand_freq <= vic_freq) {
                stats_cms_rejections_.fetch_add(1ULL, std::memory_order_relaxed);
                return false;
            }
        }

        // 5. Evict unpinned victim & install new row.
        const size_t vw = static_cast<size_t>(victim_way);
        keys_[base_way + vw] = key;
        std::memcpy(payloads_.data() + (base_way + vw) * row_bytes_, src_buf, row_bytes_);
        set.tags[vw]    = kRowTagValidBit | fp | (advisory_pin ? kRowTagPinBit : 0ULL);
        set.recency[vw] = ++set.set_clock;
        if (advisory_pin) {
            set.pin_mask |= (1u << vw);
            pinned_rows_.fetch_add(1ULL, std::memory_order_relaxed);
            stats_advisory_inserts_.fetch_add(1ULL, std::memory_order_relaxed);
        }
        stats_evictions_.fetch_add(1ULL, std::memory_order_relaxed);
        stats_inserts_.fetch_add(1ULL, std::memory_order_relaxed);
        return true;
    }

    void reset_stats_locked() noexcept {
        stats_lookups_.store(0ULL, std::memory_order_relaxed);
        stats_hits_.store(0ULL, std::memory_order_relaxed);
        stats_misses_.store(0ULL, std::memory_order_relaxed);
        stats_inserts_.store(0ULL, std::memory_order_relaxed);
        stats_cms_rejections_.store(0ULL, std::memory_order_relaxed);
        stats_evictions_.store(0ULL, std::memory_order_relaxed);
        stats_advisory_pins_.store(0ULL, std::memory_order_relaxed);
        stats_advisory_inserts_.store(0ULL, std::memory_order_relaxed);
        stats_pin_evict_skips_.store(0ULL, std::memory_order_relaxed);
        stats_pin_full_rejects_.store(0ULL, std::memory_order_relaxed);
        stats_pin_consumptions_.store(0ULL, std::memory_order_relaxed);
    }

    void reset_locked() noexcept {
        if (sets_) {
            std::free(sets_);
            sets_ = nullptr;
        }
        keys_.clear();
        keys_.shrink_to_fit();
        payloads_.clear();
        payloads_.shrink_to_fit();
        cms_.reset();
        num_sets_     = 0u;
        set_mask_     = 0u;
        row_bytes_    = 0u;
        budget_bytes_ = 0u;
        cms_enabled_  = false;
        initialized_  = false;
        occupied_rows_.store(0ULL, std::memory_order_relaxed);
        pinned_rows_.store(0ULL, std::memory_order_relaxed);
        reset_stats_locked();
    }

    std::array<LockStripe, kNumStripes> stripes_{};
    RowCacheEntrySet*                   sets_         = nullptr;
    std::vector<RowCacheKey>            keys_;
    std::vector<uint8_t>                payloads_;
    DecayingCountMinSketch4             cms_;
    size_t                              num_sets_     = 0u;
    size_t                              set_mask_     = 0u;
    size_t                              row_bytes_    = 0u;
    size_t                              budget_bytes_ = 0u;
    bool                                cms_enabled_  = false;
    bool                                initialized_  = false;

    std::atomic<uint64_t> occupied_rows_{0ULL};
    std::atomic<uint64_t> pinned_rows_{0ULL};
    std::atomic<uint64_t> stats_lookups_{0ULL};
    std::atomic<uint64_t> stats_hits_{0ULL};
    std::atomic<uint64_t> stats_misses_{0ULL};
    std::atomic<uint64_t> stats_inserts_{0ULL};
    std::atomic<uint64_t> stats_cms_rejections_{0ULL};
    std::atomic<uint64_t> stats_evictions_{0ULL};
    std::atomic<uint64_t> stats_advisory_pins_{0ULL};
    std::atomic<uint64_t> stats_advisory_inserts_{0ULL};
    std::atomic<uint64_t> stats_pin_evict_skips_{0ULL};
    std::atomic<uint64_t> stats_pin_full_rejects_{0ULL};
    std::atomic<uint64_t> stats_pin_consumptions_{0ULL};
};

// ============================================================================
// 12-Layer (L2..L13) L14 Engram Lookahead Drip Scheduler
//
// Exploits DS4.1-Flash's structural 12-layer gap between L1 and L14:
//   - Both L1 & L14 Engram keys depend ONLY on input token IDs (known before L0).
//   - `arm_step()` deduplicates L14 rows via zero-tombstone `BackwardShiftMap`,
//     pins already-cached rows in-place via `pin_if_present()`, and sorts
//     remaining misses by ascending 4 KiB page offset (`DS41ENG2` 15 rows/page).
//   - `drip_on_layer_gap(layer, arbiter, ...)` runs ONLY on layers `L2..L13`
//     at `NvmePriority::P2_L14Engram_Lookahead`: instantly preempted whenever
//     `P0` MoE W13 or `P1` W2/L1 demand is active!
// ============================================================================

struct L14LookaheadRowReq {
    RowCacheKey key{};
    uint64_t    page_file_offset  = 0ULL; // 4 KiB-aligned DS41ENG2 page offset
    uint16_t    in_page_offset    = 0u;   // Byte offset within 4 KiB page (0..3960-264)
};

struct L14LookaheadStats {
    uint64_t steps_armed        = 0ULL;
    uint64_t rows_requested     = 0ULL;
    uint64_t rows_deduped       = 0ULL;
    uint64_t rows_prepinned     = 0ULL;
    uint64_t pages_dripped      = 0ULL;
    uint64_t rows_dripped       = 0ULL;
    uint64_t gaps_preempted_p0  = 0ULL;
    uint64_t io_errors          = 0ULL;
};

class L14EngramLookaheadScheduler {
public:
    static constexpr uint32_t kFirstDripLayer = 2u;  // L2
    static constexpr uint32_t kLastDripLayer  = 13u; // L13 (12 full layers before L14!)
    static constexpr size_t   kPageSizeBytes  = 4096u;

    // Callback reads `page_bytes` (4096 B) at `page_offset` into `dst_4k_buf`.
    using PageReadFn = std::function<bool(uint64_t page_offset, uint8_t* dst_4k_buf)>;

    L14EngramLookaheadScheduler() = default;

    // Arm L14 lookahead for `step_id` using known token n-gram rows before Layer 0/2.
    // Pins hits in-place (bit-63) and queues unique missing pages sorted by ascending offset.
    void arm_step(
        uint64_t step_id,
        const L14LookaheadRowReq* reqs,
        size_t count,
        EngramRowCache4Way& cache
    ) {
        std::lock_guard<std::mutex> lk(mu_);
        // Release any lingering advisory pins from a prior uncancelled step before re-arming.
        if (cache.is_initialized()) {
            for (const auto& pk : pinned_keys_) {
                (void)cache.unpin(pk);
            }
        }
        pinned_keys_.clear();
        step_id_ = step_id;
        pending_pages_.clear();
        cursor_ = 0u;
        dedup_map_.clear();
        ++stats_.steps_armed;

        if (!reqs || count == 0u || !cache.is_initialized()) return;
        stats_.rows_requested += count;
        dedup_map_.reserve(count);

        // 1. Deduplicate keys and pin any already-resident rows immediately (0 I/O!).
        struct RowTask {
            RowCacheKey key;
            uint64_t    page_off;
            uint16_t    in_page;
        };
        std::vector<RowTask> misses;
        misses.reserve(count);

        for (size_t i = 0u; i < count; ++i) {
            const auto& r = reqs[i];
            if ((r.page_file_offset % kPageSizeBytes) != 0ULL) continue;
            if (static_cast<size_t>(r.in_page_offset) + cache.row_bytes() > kPageSizeBytes) continue;
            if (dedup_map_.find(r.key) != nullptr) {
                ++stats_.rows_deduped;
                continue;
            }
            dedup_map_.insert_or_assign(r.key, 1u);
            if (cache.pin_if_present(r.key)) {
                pinned_keys_.push_back(r.key);
                ++stats_.rows_prepinned;
                continue;
            }
            misses.push_back(RowTask{r.key, r.page_file_offset, r.in_page_offset});
        }
        if (misses.empty()) return;

        // 2. Sort misses by ascending 4 KiB page offset and coalesce co-located rows per page.
        std::sort(misses.begin(), misses.end(), [](const RowTask& a, const RowTask& b) noexcept {
            if (a.page_off != b.page_off) return a.page_off < b.page_off;
            return a.in_page < b.in_page;
        });

        for (size_t i = 0u; i < misses.size(); ) {
            PendingPage pp{};
            pp.page_off = misses[i].page_off;
            size_t j = i;
            while (j < misses.size() && misses[j].page_off == pp.page_off) {
                pp.rows.push_back(PendingRow{misses[j].key, misses[j].in_page});
                ++j;
            }
            pending_pages_.push_back(std::move(pp));
            i = j;
        }
    }

    // Drip up to `max_pages_per_gap` 4 KiB pages into idle gaps of layers `L2..L13`.
    // Acquires `NvmePriority::P2_L14Engram_Lookahead` on `arbiter` (if non-null) and
    // aborts IMMEDIATELY the microsecond `P0` MoE W13 or `P1` W2/L1 demand arrives!
    // Returns number of pages successfully dripped in this gap.
    size_t drip_on_layer_gap(
        uint32_t current_layer,
        ds41::tp2::NvmeArbiter* arbiter,
        EngramRowCache4Way& cache,
        const PageReadFn& read_page_fn,
        size_t max_pages_per_gap = 8u
    ) {
        if (current_layer < kFirstDripLayer || current_layer > kLastDripLayer ||
            max_pages_per_gap == 0u || !read_page_fn || !cache.is_initialized()) {
            return 0u;
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (cursor_ >= pending_pages_.size()) return 0u;

        // Adaptive pacing: spread remaining pages smoothly across remaining layers in [L2..L13].
        const uint32_t rem_layers = (kLastDripLayer - current_layer) + 1u;
        const size_t rem_pages    = pending_pages_.size() - cursor_;
        const size_t paced_budget = std::max<size_t>(1u, (rem_pages + rem_layers - 1u) / rem_layers);
        const size_t target_pages = std::min<size_t>(max_pages_per_gap, std::min<size_t>(rem_pages, paced_budget));

        size_t dripped = 0u;
        alignas(64) uint8_t page_buf[kPageSizeBytes];
        for (size_t p = 0u; p < target_pages && cursor_ < pending_pages_.size(); ++p) {
            if (arbiter && !arbiter->p2_permitted()) {
                ++stats_.gaps_preempted_p0;
                break;
            }
            if (arbiter && !arbiter->try_acquire_bytes(
                               ds41::tp2::NvmePriority::P2_L14Engram_Lookahead, kPageSizeBytes)) {
                ++stats_.gaps_preempted_p0;
                break;
            }

            const PendingPage& pp = pending_pages_[cursor_];
            const bool ok = read_page_fn(pp.page_off, page_buf);
            if (arbiter) {
                arbiter->release_bytes(ds41::tp2::NvmePriority::P2_L14Engram_Lookahead, kPageSizeBytes);
            }
            if (!ok) {
                ++stats_.io_errors;
                break;
            }

            for (const auto& r : pp.rows) {
                if (cache.insert_advisory(r.key, page_buf + r.in_page, cache.row_bytes())) {
                    pinned_keys_.push_back(r.key);
                    ++stats_.rows_dripped;
                }
            }
            ++stats_.pages_dripped;
            ++dripped;
            ++cursor_;
        }
        return dripped;
    }

    void cancel_step(EngramRowCache4Way& cache) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (cache.is_initialized()) {
            for (const auto& pk : pinned_keys_) {
                (void)cache.unpin(pk);
            }
        }
        pinned_keys_.clear();
        pending_pages_.clear();
        cursor_ = 0u;
        dedup_map_.clear();
    }

    void cancel_step() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        pinned_keys_.clear();
        pending_pages_.clear();
        cursor_ = 0u;
        dedup_map_.clear();
    }

    bool is_complete() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return cursor_ >= pending_pages_.size();
    }

    size_t remaining_pages() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return (cursor_ < pending_pages_.size()) ? (pending_pages_.size() - cursor_) : 0u;
    }

    uint64_t current_step_id() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return step_id_;
    }

    L14LookaheadStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

private:
    struct KeyHash {
        uint64_t operator()(const RowCacheKey& k) const noexcept { return rowcache_detail::hash_key(k); }
    };
    struct PendingRow {
        RowCacheKey key{};
        uint16_t    in_page = 0u;
    };
    struct PendingPage {
        uint64_t                page_off = 0ULL;
        std::vector<PendingRow> rows;
    };

    mutable std::mutex                      mu_;
    uint64_t                                step_id_ = 0ULL;
    std::vector<PendingPage>                pending_pages_;
    std::vector<RowCacheKey>                pinned_keys_;
    size_t                                  cursor_  = 0u;
    BackwardShiftMap<RowCacheKey, uint8_t, KeyHash> dedup_map_;
    L14LookaheadStats                       stats_{};
};

} // namespace engram
} // namespace ds41
