#pragma once

// ============================================================================
// include/ds41_kv_vmm.hpp — Elastic CUDA VMM KV Pool (`DS41_KV_VMM`)
//
// Pure C++17 (zero CUDA dependency) slab-granule manager, lowest-page-ID-first
// free-page bitmap, two-vote cross-rank grow/shrink transaction protocols, and
// elastic cold-slab shrink policy for `Ds41KvPool`.
//
// Design invariants:
//   1. Contiguous virtual address space for the full `max_kv_tokens` capacity is
//      reserved once at `Ds41KvPool::init()`. Base pointers and tensor strides
//      never change, so captured CUDA Graphs remain valid across grow & shrink.
//   2. `LowestFreeBitmap` ONLY marks free pages inside currently physically
//      mapped slabs. A page returned by `alloc_page()` is guaranteed to reside
//      in a mapped slab on every TP4 rank.
//   3. A slab can NEVER be unmapped while `slab_live_pages_[s] > 0` (active,
//      forked, shared, parked, or NVMe-spilling pages all keep live count > 0).
//   4. Per-granule reference counts (`uint16_t`) track boundary granules shared
//      between adjacent slabs (e.g., 4,352 B packed index pages vs 2 MiB VMM
//      granularity), so interior cold slabs can be unmapped cleanly without
//      disturbing live neighbors.
//   5. Mapping, async zero-fill + stream synchronization, and page publication
//      are strictly separated phases so partial rollback NEVER unmaps memory
//      with in-flight CUDA writes.
//   6. All transaction scratch buffers are preallocated in `init()` so grow,
//      shrink, validation, and rollback perform zero heap allocations.
//   7. Both grow and shrink use two-vote distributed transactions:
//      - Grow: Vote 1 (map + zero + sync + post-map floor check), Vote 2 on
//        rejection (all ranks confirm clean rollback).
//      - Shrink: Vote 1 (all ranks validate slab liveness before any mutation),
//        physical stream sync + unmap, Vote 2 (all ranks acknowledge completion
//        before rank 0 can issue any subsequent RDMA/TCP command).
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <array>
#include "ds41_prefix_resume.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace ds41::kv_vmm {

inline constexpr int      kMaxVmmBufs                = 4;
inline constexpr int      kDefaultSlabPages          = 2048; // ~44.5 MiB packed (36 MiB comp_fp4 + 8.5 MiB idx_packed)
inline constexpr int      kMinSlabPages              = 256;
inline constexpr int      kMaxSlabPages              = 8192;
inline constexpr int      kDefaultInitSlabs          = 8;    // ~356 MiB warm boot pool (~420K tokens; avoids first-32K..256K map stall)
inline constexpr int      kDefaultMinSlabs           = 16;   // ~712 MiB steady-state floor (still shrinks to 1 slab under pressure)
inline constexpr int      kDefaultHeadroomSlabs      = 2;    // ~89 MiB warm headroom ahead of active demand
inline constexpr int      kDefaultShrinkHysteresis   = 4;    // avoid map/unmap thrash between consecutive requests
inline constexpr int      kDefaultShrinkCooldownMs   = 30000;
inline constexpr uint64_t kDefaultPressureMarginMiB  = 1024ULL;
inline constexpr int      kForkReservePages          = 64;   // covers F<=4 COW forks + partial tail copy + rollback
inline constexpr uint32_t kMaxWireSlabs              = 16384u;
inline constexpr size_t   kDefaultEngramReserveMiB   = 4096u;
inline constexpr uint32_t kVmmMsgMagic               = 0x564D4D32u; // "VMM2"
inline constexpr int64_t  kDefaultTxTimeoutMs        = 15000;       // single bounded deadline per VMM tx
// A rank asks for no more KV pages after this time. The slowest page measured took 3.7 s, so 6.3 s of the transaction are
// left for the rollback, the votes and the clock of a worker, which starts later than the one of rank 0.
inline constexpr int64_t  kGrowMapMs                 = 5000;
inline constexpr int64_t  kSlowGrowMs                = 2000;        // with free 2 MiB pages a growth takes milliseconds
inline constexpr int64_t  kGrowPauseMs               = 30000;

// Rank 0. A growth that is refused only after seconds stalls every request, and the callers of the growth try again for
// each parked slot that they drop. So once refused tries have cost kSlowGrowMs, no extra pages are asked for during
// kGrowPauseMs. The pages that are needed get one more try, which goes on with the pages that the ranks kept, and if that
// fails too, no pages at all are asked for in that time: the callers take the pages of parked slots or refuse the request.
struct GrowPace {
    using TimePoint = std::chrono::steady_clock::time_point;
    TimePoint extras_after{};
    TimePoint paused_until{};
    TimePoint last_refused{};
    std::chrono::steady_clock::duration lost{}; // time of the refused tries since the last growth
    bool slow = false;                          // a try of this admission was refused, and `lost` is kSlowGrowMs or more
    bool first_slow = false;                    // the last refused try was the one that reached it

    void note(bool committed, TimePoint t0, TimePoint t1) noexcept {
        constexpr std::chrono::milliseconds pause(kGrowPauseMs);
        if (committed || t0 - last_refused >= pause) lost = {};
        if (committed) return;
        first_slow = lost < std::chrono::milliseconds(kSlowGrowMs);
        lost += t1 - t0;
        last_refused = t1;
        if (lost < std::chrono::milliseconds(kSlowGrowMs)) return;
        slow = true;
        extras_after = t1 + pause;
    }
};

// Asks for `soft` free pages and the headroom, then for less, at least for `hard`. try_grow(target_free, headroom, grew)
// notes its result in `pace` and returns false after a fatal error, and so does this function.
template <class TryGrowFn>
bool grow_by_size(GrowPace& pace, GrowPace::TimePoint now, int soft, int hard, int headroom,
                  TryGrowFn&& try_grow, bool& grew) {
    grew = false;
    if (now < pace.paused_until) return true;
    const bool extras = now >= pace.extras_after;
    if (extras && !try_grow(soft, headroom, grew)) return false;
    if (extras && !grew && !pace.slow && headroom > 0 && !try_grow(soft, 0, grew)) return false;
    if (grew || (extras && !pace.slow && hard >= soft)) return true;
    if (!try_grow(hard, 0, grew)) return false;
    if (!grew && pace.slow && pace.first_slow && !try_grow(hard, 0, grew)) return false;
    if (!grew && pace.slow) pace.paused_until = pace.extras_after;
    return true;
}

// Allocation-free parser for Linux /proc/meminfo (`MemAvailable: <kb> kB`).
inline bool parse_memavailable_mib_from_buf(const char* buf, size_t len, uint64_t& out_mib) noexcept {
    out_mib = 0ULL;
    if (!buf || len == 0u) return false;
    static constexpr char kKey[] = "MemAvailable:";
    static constexpr size_t kKeyLen = sizeof(kKey) - 1u;
    size_t pos = 0u;
    while (pos < len) {
        size_t line_end = pos;
        while (line_end < len && buf[line_end] != '\n') ++line_end;
        const size_t line_len = line_end - pos;
        if (line_len > kKeyLen && std::memcmp(buf + pos, kKey, kKeyLen) == 0) {
            size_t p = pos + kKeyLen;
            while (p < line_end && (buf[p] == ' ' || buf[p] == '\t')) ++p;
            if (p >= line_end || buf[p] < '0' || buf[p] > '9') return false;
            uint64_t kb = 0ULL;
            while (p < line_end && buf[p] >= '0' && buf[p] <= '9') {
                const uint64_t d = static_cast<uint64_t>(buf[p] - '0');
                if (kb > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) return false;
                kb = kb * 10ULL + d;
                ++p;
            }
            out_mib = kb / 1024ULL;
            return true;
        }
        pos = (line_end < len) ? (line_end + 1u) : len;
    }
    return false;
}

// Allocation-free /proc/meminfo reader (no stdio FILE*, zero heap allocations).
inline bool read_proc_memavailable_mib_noalloc(uint64_t& out_mib) noexcept {
    out_mib = 0ULL;
#if defined(__linux__)
    const int fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[4096];
    size_t total = 0u;
    while (total < sizeof(buf)) {
        const ssize_t n = ::read(fd, buf + total, sizeof(buf) - total);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            return false;
        }
        if (n == 0) break;
        total += static_cast<size_t>(n);
    }
    ::close(fd);
    return parse_memavailable_mib_from_buf(buf, total, out_mib);
#else
    return false;
#endif
}

struct Config {
    bool     enabled                 = false;
    int      slab_pages              = kDefaultSlabPages;
    int      init_slabs              = kDefaultInitSlabs;
    int      min_slabs               = kDefaultMinSlabs;
    int      headroom_slabs          = kDefaultHeadroomSlabs;
    int      shrink_hysteresis_slabs = kDefaultShrinkHysteresis;
    int      shrink_cooldown_ms      = kDefaultShrinkCooldownMs;
    uint64_t pressure_margin_mib     = kDefaultPressureMarginMiB;
    size_t   engram_reserve_mib      = kDefaultEngramReserveMiB;

    static int parse_int_clamped(const char* name, int def_v, int lo, int hi) noexcept {
        const char* v = std::getenv(name);
        if (!v || !*v) return def_v;
        char* end = nullptr;
        long parsed = std::strtol(v, &end, 10);
        if (end == v || (end && *end != '\0')) return def_v;
        if (parsed < lo) return lo;
        if (parsed > hi) return hi;
        return static_cast<int>(parsed);
    }

    static bool parse_enabled(const char* en) noexcept {
        if (!en || !*en) return true;
        return en[0] == '1' && en[1] == '\0';
    }

    static Config from_env() noexcept {
        Config c{};
        c.enabled                 = parse_enabled(std::getenv("DS41_KV_VMM"));
        int sp = parse_int_clamped("DS41_KV_VMM_SLAB_PAGES", kDefaultSlabPages, kMinSlabPages, kMaxSlabPages);
        sp = ((sp + 63) / 64) * 64;
        if (sp > kMaxSlabPages) sp = kMaxSlabPages;
        c.slab_pages              = sp;
        c.init_slabs              = parse_int_clamped("DS41_KV_VMM_INIT_SLABS", kDefaultInitSlabs, 1, 1024);
        c.min_slabs               = parse_int_clamped("DS41_KV_VMM_MIN_SLABS", kDefaultMinSlabs, 1, 1024);
        c.headroom_slabs          = parse_int_clamped("DS41_KV_VMM_HEADROOM_SLABS", kDefaultHeadroomSlabs, 0, 64);
        c.shrink_hysteresis_slabs = parse_int_clamped("DS41_KV_VMM_SHRINK_HYSTERESIS", kDefaultShrinkHysteresis, 0, 128);
        c.shrink_cooldown_ms      = parse_int_clamped("DS41_KV_VMM_SHRINK_COOLDOWN_MS", kDefaultShrinkCooldownMs, 0, 3600000);
        c.pressure_margin_mib     = static_cast<uint64_t>(parse_int_clamped(
            "DS41_KV_VMM_PRESSURE_MARGIN_MIB", static_cast<int>(kDefaultPressureMarginMiB), 128, 65536));
        c.engram_reserve_mib      = static_cast<size_t>(parse_int_clamped(
            "DS41_KV_VMM_ENGRAM_RESERVE_MIB", static_cast<int>(kDefaultEngramReserveMiB), 0, 65536));
        return c;
    }
};

// StartupAgreement protocol tag: strictly 0 when DS41_KV_VMM=0 (no VMM-specific digest contribution),
// non-zero config digest covering ALL effective VMM settings when enabled.
inline uint64_t startup_proto_tag(const Config& cfg) noexcept {
    if (!cfg.enabled) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    auto mix_u64 = [&](uint64_t v) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8 * i)) & 0xFFULL;
            h *= 1099511628211ULL;
        }
    };
    mix_u64(0x445334314B56564DULL); // "DS41KVVM"
    mix_u64(static_cast<uint64_t>(cfg.slab_pages));
    mix_u64(static_cast<uint64_t>(cfg.init_slabs));
    mix_u64(static_cast<uint64_t>(cfg.min_slabs));
    mix_u64(static_cast<uint64_t>(cfg.headroom_slabs));
    mix_u64(static_cast<uint64_t>(cfg.shrink_hysteresis_slabs));
    mix_u64(static_cast<uint64_t>(cfg.shrink_cooldown_ms));
    mix_u64(cfg.pressure_margin_mib);
    mix_u64(static_cast<uint64_t>(cfg.engram_reserve_mib));
    return h | 1ULL;
}

// Conservative MiB estimate for newly mapped physical bytes, including +5% GB10 UMA
// kernel page-table / allocator overhead observed on live silicon (~1.6% measured).
constexpr uint64_t estimate_required_mem_mib(size_t add_bytes) noexcept {
    if (add_bytes == 0u) return 0ULL;
    const size_t overhead = add_bytes / 20u;
    const size_t total = (add_bytes <= std::numeric_limits<size_t>::max() - overhead)
        ? (add_bytes + overhead)
        : std::numeric_limits<size_t>::max();
    return static_cast<uint64_t>((total >> 20) + ((total & ((size_t{1} << 20) - 1u)) ? 1u : 0u));
}

// Fail closed when MemAvailable cannot be measured for any positive physical allocation!
constexpr bool fits_mem_floor(uint64_t avail_mib, bool has_avail, uint64_t floor_mib, size_t add_bytes) noexcept {
    if (add_bytes == 0u) return true;
    if (!has_avail) return false;
    const uint64_t need_mib = estimate_required_mem_mib(add_bytes);
    return avail_mib >= floor_mib && (avail_mib - floor_mib) >= need_mib;
}

// Checked Engram hard cap under VMM: never allow Engram cache (auto or explicit) to breach
// `engine_floor_mib + pending_kv_reserve_mib`. Returns 0 when MemAvailable is unreadable.
constexpr size_t compute_vmm_engram_hard_cap_mib(
    size_t avail_mib,
    bool has_avail,
    uint64_t engine_floor_mib,
    size_t pending_kv_reserve_mib
) noexcept {
    if (!has_avail) return 0u;
    const uint64_t reserve = static_cast<uint64_t>(pending_kv_reserve_mib);
    if (engine_floor_mib > std::numeric_limits<uint64_t>::max() - reserve) return 0u;
    const uint64_t total_reserve = engine_floor_mib + reserve;
    if (static_cast<uint64_t>(avail_mib) <= total_reserve) return 0u;
    return static_cast<size_t>(static_cast<uint64_t>(avail_mib) - total_reserve);
}

// ============================================================================
// LowestFreeBitmap — Deterministic O(1) lowest-page-ID-first free allocator
// ============================================================================
class LowestFreeBitmap {
public:
    void init(int total_pages) {
        total_pages_ = std::max(0, total_pages);
        free_count_ = 0;
        const size_t n0 = (static_cast<size_t>(total_pages_) + 63u) / 64u;
        const size_t n1 = (n0 + 63u) / 64u;
        const size_t n2 = (n1 + 63u) / 64u;
        const size_t n3 = (n2 + 63u) / 64u;
        l0_.assign(n0, 0ULL);
        l1_.assign(n1, 0ULL);
        l2_.assign(n2, 0ULL);
        l3_.assign(n3, 0ULL);
    }

    void clear() noexcept {
        total_pages_ = 0;
        free_count_ = 0;
        l0_.clear();
        l1_.clear();
        l2_.clear();
        l3_.clear();
    }

    int total_pages() const noexcept { return total_pages_; }
    int free_count() const noexcept { return free_count_; }

    bool is_free(int32_t pg) const noexcept {
        if (pg < 0 || pg >= total_pages_) return false;
        const size_t u = static_cast<size_t>(pg);
        return ((l0_[u >> 6] >> (u & 63u)) & 1ULL) != 0ULL;
    }

    bool range_all_free(int begin_pg, int end_pg) const noexcept {
        if (begin_pg < 0 || end_pg < begin_pg || end_pg > total_pages_) return false;
        for (int p = begin_pg; p < end_pg; ++p) {
            if (!is_free(p)) return false;
        }
        return true;
    }

    bool enable_range(int begin_pg, int end_pg) noexcept {
        if (begin_pg < 0 || end_pg < begin_pg || end_pg > total_pages_) return false;
        for (int p = begin_pg; p < end_pg; ++p) {
            if (is_free(p)) return false;
        }
        for (int p = begin_pg; p < end_pg; ++p) {
            set_bit_unchecked_(static_cast<size_t>(p));
        }
        free_count_ += (end_pg - begin_pg);
        return true;
    }

    bool disable_range(int begin_pg, int end_pg) noexcept {
        if (!range_all_free(begin_pg, end_pg)) return false;
        for (int p = begin_pg; p < end_pg; ++p) {
            clear_bit_unchecked_(static_cast<size_t>(p));
        }
        free_count_ -= (end_pg - begin_pg);
        return true;
    }

    int32_t alloc_lowest() noexcept {
        if (free_count_ <= 0) return -1;
        for (size_t i3 = 0u; i3 < l3_.size(); ++i3) {
            const uint64_t w3 = l3_[i3];
            if (!w3) continue;
            const size_t i2 = (i3 << 6) | static_cast<size_t>(ctz64_(w3));
            const size_t i1 = (i2 << 6) | static_cast<size_t>(ctz64_(l2_[i2]));
            const size_t i0 = (i1 << 6) | static_cast<size_t>(ctz64_(l1_[i1]));
            const size_t pg = (i0 << 6) | static_cast<size_t>(ctz64_(l0_[i0]));
            if (pg >= static_cast<size_t>(total_pages_)) return -1;
            clear_bit_unchecked_(pg);
            --free_count_;
            return static_cast<int32_t>(pg);
        }
        return -1;
    }

    bool free_page(int32_t pg) noexcept {
        if (pg < 0 || pg >= total_pages_ || is_free(pg)) return false;
        set_bit_unchecked_(static_cast<size_t>(pg));
        ++free_count_;
        return true;
    }

private:
    static int ctz64_(uint64_t x) noexcept {
        return __builtin_ctzll(x);
    }

    void set_bit_unchecked_(size_t pg) noexcept {
        const size_t i0 = pg >> 6;
        const size_t i1 = i0 >> 6;
        const size_t i2 = i1 >> 6;
        const size_t i3 = i2 >> 6;
        l0_[i0] |= (1ULL << (pg & 63u));
        l1_[i1] |= (1ULL << (i0 & 63u));
        l2_[i2] |= (1ULL << (i1 & 63u));
        l3_[i3] |= (1ULL << (i2 & 63u));
    }

    void clear_bit_unchecked_(size_t pg) noexcept {
        const size_t i0 = pg >> 6;
        const size_t i1 = i0 >> 6;
        const size_t i2 = i1 >> 6;
        const size_t i3 = i2 >> 6;
        l0_[i0] &= ~(1ULL << (pg & 63u));
        if (l0_[i0] == 0ULL) {
            l1_[i1] &= ~(1ULL << (i0 & 63u));
            if (l1_[i1] == 0ULL) {
                l2_[i2] &= ~(1ULL << (i1 & 63u));
                if (l2_[i2] == 0ULL) {
                    l3_[i3] &= ~(1ULL << (i2 & 63u));
                }
            }
        }
    }

    int total_pages_ = 0;
    int free_count_  = 0;
    std::vector<uint64_t> l0_;
    std::vector<uint64_t> l1_;
    std::vector<uint64_t> l2_;
    std::vector<uint64_t> l3_;
};

// ============================================================================
// VmmBackend — Abstract granule mapper (separated map / zero / sync / unmap)
// ============================================================================
enum class GranuleOpResult : uint8_t {
    kOk               = 0, // Physical granule created, mapped, and access installed cleanly
    kFailedClean      = 1, // Recoverable capacity failure (OOM) and EVERY intermediate resource cleanly released
    kFailedDirty      = 2, // Failed AND cleanup was incomplete (handle or mapping remains allocated -> terminal!)
    kFailedFatalClean = 3, // Terminal non-capacity CUDA/driver error, intermediate resources cleanly released
};

struct VmmBackend {
    virtual ~VmmBackend() = default;
    // Phase 1: create physical handle, map VA, set RW access (NO async GPU writes queued!).
    virtual GranuleOpResult map_granule(int buf_idx, size_t granule_idx, size_t gran_bytes) = 0;
    // Phase 2: queue async zero-fill on the engine stream after ALL granules in batch are mapped.
    virtual bool zero_granule(int buf_idx, size_t granule_idx, size_t gran_bytes) = 0;
    // Stream completion fence: called after all zero_granule calls and before any unmap of
    // granules that may have had queued writes.
    virtual bool sync_stream() = 0;
    // Unmap VA and release physical handle. Preserves handle ownership on partial failure.
    virtual bool unmap_granule(int buf_idx, size_t granule_idx, size_t gran_bytes) = 0;
};

enum class MapResult : uint8_t {
    kOk            = 0, // Mapped, zeroed, synced, and published cleanly
    kRejectedClean = 1, // Rejected/failed and 100% cleanly rolled back (state unchanged)
    kFatal         = 2, // Failed with incomplete cleanup or stream sync fault (terminal!)
};

// ============================================================================
// ElasticKvVmm — Allocation-Free Transactional Slab/Granule State Machine
// ============================================================================
class ElasticKvVmm {
public:
    bool init(int total_pages, int slab_pages, size_t gran_bytes, int num_bufs, const size_t* page_bytes) {
        clear();
        if (total_pages <= 0 || slab_pages <= 0 || gran_bytes == 0u ||
            num_bufs <= 0 || num_bufs > kMaxVmmBufs || !page_bytes) {
            return false;
        }
        // Overflow-safe slab count: avoid `total_pages + slab_pages - 1` signed overflow
        const int nslabs = 1 + (total_pages - 1) / slab_pages;
        if (nslabs <= 0 || static_cast<uint32_t>(nslabs) > kMaxWireSlabs) return false;

        std::array<size_t, kMaxVmmBufs> pbytes{};
        std::array<size_t, kMaxVmmBufs> ngrans{};
        size_t total_va = 0u;
        size_t total_granules = 0u;
        for (int b = 0; b < num_bufs; ++b) {
            if (page_bytes[b] == 0u) return false;
            if (static_cast<size_t>(total_pages) > std::numeric_limits<size_t>::max() / page_bytes[b]) {
                return false;
            }
            const size_t raw_bytes = static_cast<size_t>(total_pages) * page_bytes[b];
            const size_t ng = (raw_bytes / gran_bytes) + ((raw_bytes % gran_bytes) ? 1u : 0u);
            if (ng == 0u || ng > std::numeric_limits<size_t>::max() / gran_bytes) return false;
            const size_t va_b = ng * gran_bytes;
            if (va_b > std::numeric_limits<size_t>::max() - total_va) return false;
            if (ng > std::numeric_limits<size_t>::max() - total_granules) return false;
            pbytes[static_cast<size_t>(b)] = page_bytes[b];
            ngrans[static_cast<size_t>(b)] = ng;
            total_va += va_b;
            total_granules += ng;
        }

        total_pages_ = total_pages;
        slab_pages_  = slab_pages;
        num_slabs_   = nslabs;
        gran_bytes_  = gran_bytes;
        num_bufs_    = num_bufs;
        page_bytes_  = pbytes;
        num_granules_ = ngrans;
        reserved_va_bytes_ = total_va;

        for (int b = 0; b < num_bufs_; ++b) {
            granule_refs_[static_cast<size_t>(b)].assign(num_granules_[static_cast<size_t>(b)], 0u);
        }
        slab_mapped_.assign(static_cast<size_t>(num_slabs_), 0u);
        slab_live_pages_.assign(static_cast<size_t>(num_slabs_), 0);
        free_bm_.init(total_pages_);

        // Preallocate ALL transaction scratch so map/unmap/validate/estimate never allocate!
        seen_slabs_.assign(static_cast<size_t>(num_slabs_), 0u);
        est_ranges_.reserve(static_cast<size_t>(num_slabs_));
        tx_newly_mapped_.reserve(total_granules);
        tx_bumped_.reserve(total_granules + static_cast<size_t>(num_slabs_) * static_cast<size_t>(num_bufs_));

        initialized_ = true;
        return true;
    }

    void clear() noexcept {
        initialized_ = false;
        total_pages_ = 0;
        slab_pages_ = 0;
        num_slabs_ = 0;
        gran_bytes_ = 0u;
        num_bufs_ = 0;
        mapped_pages_ = 0;
        mapped_slabs_ = 0;
        used_pages_ = 0;
        reserved_va_bytes_ = 0u;
        physical_mapped_bytes_ = 0u;
        page_bytes_.fill(0u);
        num_granules_.fill(0u);
        for (auto& v : granule_refs_) v.clear();
        slab_mapped_.clear();
        slab_live_pages_.clear();
        free_bm_.clear();
        seen_slabs_.clear();
        est_ranges_.clear();
        tx_newly_mapped_.clear();
        tx_bumped_.clear();
        gpu_sync_lost_ = false;
        quarantined_ = false;
    }

    bool gpu_sync_lost() const noexcept { return gpu_sync_lost_; }
    bool quarantined() const noexcept { return quarantined_; }
    void set_gpu_sync_lost() noexcept { gpu_sync_lost_ = true; quarantined_ = true; }
    void set_quarantined() noexcept { quarantined_ = true; }

    bool   initialized() const noexcept { return initialized_; }
    int    total_pages() const noexcept { return total_pages_; }
    int    slab_pages() const noexcept { return slab_pages_; }
    int    num_slabs() const noexcept { return num_slabs_; }
    size_t gran_bytes() const noexcept { return gran_bytes_; }
    int    num_bufs() const noexcept { return num_bufs_; }
    int    mapped_pages() const noexcept { return mapped_pages_; }
    int    mapped_slabs() const noexcept { return mapped_slabs_; }
    int    used_pages() const noexcept { return used_pages_; }
    int    free_pages() const noexcept { return free_bm_.free_count(); }
    size_t reserved_va_bytes() const noexcept { return reserved_va_bytes_; }
    size_t physical_mapped_bytes() const noexcept { return physical_mapped_bytes_; }

    size_t buf_va_bytes(int buf_idx) const noexcept {
        if (buf_idx < 0 || buf_idx >= num_bufs_) return 0u;
        return num_granules_[static_cast<size_t>(buf_idx)] * gran_bytes_;
    }

    size_t buf_num_granules(int buf_idx) const noexcept {
        if (buf_idx < 0 || buf_idx >= num_bufs_) return 0u;
        return num_granules_[static_cast<size_t>(buf_idx)];
    }

    bool slab_is_mapped(int slab_id) const noexcept {
        return slab_id >= 0 && slab_id < num_slabs_ && slab_mapped_[static_cast<size_t>(slab_id)] != 0u;
    }

    int slab_live_pages(int slab_id) const noexcept {
        return (slab_id >= 0 && slab_id < num_slabs_) ? slab_live_pages_[static_cast<size_t>(slab_id)] : 0;
    }

    int empty_mapped_slabs() const noexcept {
        int cnt = 0;
        for (int s = 0; s < num_slabs_; ++s) {
            if (slab_mapped_[static_cast<size_t>(s)] && slab_live_pages_[static_cast<size_t>(s)] == 0) ++cnt;
        }
        return cnt;
    }

    int mapped_contiguous_prefix_pages() const noexcept {
        int pages = 0;
        for (int s = 0; s < num_slabs_; ++s) {
            if (!slab_mapped_[static_cast<size_t>(s)]) break;
            int p0 = 0, p1 = 0;
            slab_page_range(s, p0, p1);
            pages = p1;
        }
        return pages;
    }

    void slab_page_range(int slab_id, int& p0, int& p1) const noexcept {
        p0 = slab_id * slab_pages_;
        p1 = p0 + std::min(slab_pages_, total_pages_ - p0);
    }

    void slab_granule_range(int buf_idx, int slab_id, size_t& g0, size_t& g1) const noexcept {
        int p0 = 0, p1 = 0;
        slab_page_range(slab_id, p0, p1);
        const size_t pb = page_bytes_[static_cast<size_t>(buf_idx)];
        const size_t b0 = static_cast<size_t>(p0) * pb;
        const size_t b1 = static_cast<size_t>(p1) * pb;
        g0 = b0 / gran_bytes_;
        g1 = (b1 / gran_bytes_) + ((b1 % gran_bytes_) ? 1u : 0u);
    }

    // Exact physical bytes of NEW granules required to map `slabs` (allocation-free!).
    size_t estimate_map_additional_bytes(const std::vector<int32_t>& slabs) const noexcept {
        if (!initialized_ || slabs.empty()) return 0u;
        size_t add_granules = 0u;
        for (int b = 0; b < num_bufs_; ++b) {
            const auto& refs = granule_refs_[static_cast<size_t>(b)];
            est_ranges_.clear();
            for (int32_t sid : slabs) {
                if (sid < 0 || sid >= num_slabs_ || slab_mapped_[static_cast<size_t>(sid)]) continue;
                size_t g0 = 0u, g1 = 0u;
                slab_granule_range(b, sid, g0, g1);
                if (g0 < g1 && est_ranges_.size() < est_ranges_.capacity()) {
                    est_ranges_.emplace_back(g0, g1);
                }
            }
            if (est_ranges_.empty()) continue;
            std::sort(est_ranges_.begin(), est_ranges_.end());
            size_t cur_lo = est_ranges_[0].first;
            size_t cur_hi = est_ranges_[0].second;
            auto count_unmapped = [&](size_t lo, size_t hi) noexcept {
                for (size_t g = lo; g < hi; ++g) {
                    if (refs[g] == 0u) ++add_granules;
                }
            };
            for (size_t i = 1u; i < est_ranges_.size(); ++i) {
                if (est_ranges_[i].first <= cur_hi) {
                    cur_hi = std::max(cur_hi, est_ranges_[i].second);
                } else {
                    count_unmapped(cur_lo, cur_hi);
                    cur_lo = est_ranges_[i].first;
                    cur_hi = est_ranges_[i].second;
                }
            }
            count_unmapped(cur_lo, cur_hi);
        }
        return add_granules * gran_bytes_;
    }

    // Deterministic lowest-slab-ID selection to reach at least `need_free_pages` free mapped pages
    // plus optional `headroom_slabs` extra warm slabs.
    void select_slabs_to_map(int need_free_pages, int headroom_slabs, std::vector<int32_t>& out_slabs) const {
        out_slabs.clear();
        if (!initialized_ || need_free_pages <= 0) return;
        const int64_t deficit = static_cast<int64_t>(need_free_pages) - static_cast<int64_t>(free_bm_.free_count());
        if (deficit <= 0) return;
        const int hr = std::max(0, headroom_slabs);

        int64_t added_pages = 0;
        int extra_slabs = 0;
        for (int s = 0; s < num_slabs_; ++s) {
            if (slab_mapped_[static_cast<size_t>(s)]) continue;
            int p0 = 0, p1 = 0;
            slab_page_range(s, p0, p1);
            const int64_t sp = static_cast<int64_t>(p1 - p0);
            if (added_pages < deficit) {
                out_slabs.push_back(s);
                added_pages += sp;
            } else if (extra_slabs < hr) {
                out_slabs.push_back(s);
                added_pages += sp;
                ++extra_slabs;
            } else {
                break;
            }
        }
    }

    // Deterministic highest-slab-ID selection of empty (live_pages == 0) mapped slabs to unmap,
    // strictly preserving at least `reserved_free_pages` mapped free pages for active requests.
    void select_slabs_to_shrink(
        int min_total_slabs,
        int keep_empty_slabs,
        std::vector<int32_t>& out_slabs,
        int reserved_free_pages = 0
    ) const {
        out_slabs.clear();
        if (!initialized_) return;
        const int min_tot = std::max(0, std::min(min_total_slabs, num_slabs_));
        const int keep_emp = std::max(0, keep_empty_slabs);
        const int64_t res_free = std::max<int64_t>(0, static_cast<int64_t>(reserved_free_pages));
        const int empty_cnt = empty_mapped_slabs();
        const int to_unmap = std::min(empty_cnt - keep_emp, mapped_slabs_ - min_tot);
        if (to_unmap <= 0) return;

        int64_t remaining_free = static_cast<int64_t>(free_bm_.free_count());
        if (remaining_free <= res_free) return;

        out_slabs.reserve(static_cast<size_t>(to_unmap));
        for (int s = num_slabs_ - 1; s >= 0 && static_cast<int>(out_slabs.size()) < to_unmap; --s) {
            if (slab_mapped_[static_cast<size_t>(s)] && slab_live_pages_[static_cast<size_t>(s)] == 0) {
                int p0 = 0, p1 = 0;
                slab_page_range(s, p0, p1);
                const int64_t sp = static_cast<int64_t>(p1 - p0);
                if (remaining_free - sp < res_free) continue;
                remaining_free -= sp;
                out_slabs.push_back(s);
            }
        }
    }

    void plan_shrink_slabs(
        const Config& cfg,
        bool under_pressure,
        bool cluster_idle,
        uint64_t ms_since_last_grow,
        std::vector<int32_t>& out_slabs,
        int reserved_free_pages = 0
    ) const {
        out_slabs.clear();
        if (!initialized_ || !cfg.enabled) return;
        if (under_pressure) {
            select_slabs_to_shrink(/*min_total_slabs=*/1, /*keep_empty_slabs=*/0, out_slabs, reserved_free_pages);
            return;
        }
        if (ms_since_last_grow < static_cast<uint64_t>(cfg.shrink_cooldown_ms)) return;
        const int empty_cnt = empty_mapped_slabs();
        const int keep_empty = cluster_idle ? 0 : cfg.headroom_slabs;
        const int trigger_threshold = keep_empty + cfg.shrink_hysteresis_slabs;
        if (empty_cnt <= trigger_threshold) return;
        select_slabs_to_shrink(cfg.min_slabs, keep_empty, out_slabs, reserved_free_pages);
    }

    // Allocation-free pre-mutation validation for distributed shrink Vote 1.
    bool validate_shrink_slabs(const std::vector<int32_t>& slabs) const noexcept {
        if (!initialized_) return false;
        if (slabs.empty()) return true;
        if (slabs.size() > static_cast<size_t>(num_slabs_)) return false;
        std::fill(seen_slabs_.begin(), seen_slabs_.end(), 0u);
        for (int32_t sid : slabs) {
            if (sid < 0 || sid >= num_slabs_) return false;
            const size_t u = static_cast<size_t>(sid);
            if (slab_mapped_[u] == 0u || slab_live_pages_[u] != 0 || seen_slabs_[u] != 0u) return false;
            int p0 = 0, p1 = 0;
            slab_page_range(sid, p0, p1);
            if (!free_bm_.range_all_free(p0, p1)) return false;
            seen_slabs_[u] = 1u;
        }
        return true;
    }

    // Allocation-free 3-phase transactional slab mapping:
    //   Phase 1: Map ALL new granules (zero async GPU writes queued yet).
    //   Phase 2: Queue zero-fill for ALL new granules + `backend.sync_stream()`.
    //   Phase 3: Publish slabs into `free_bm_` and `slab_mapped_`.
    // Returns kOk on full commit, kRejectedClean iff completely rolled back, or kFatal if
    // stream sync or physical rollback failed.
    // No page is asked for after `until`; what is mapped by then is rolled back (kRejectedClean).
    MapResult map_slabs(const std::vector<int32_t>& slabs, VmmBackend& backend,
                        std::chrono::steady_clock::time_point until = std::chrono::steady_clock::time_point::max()) noexcept {
        if (!initialized_) return MapResult::kRejectedClean;
        if (slabs.empty()) return MapResult::kOk;
        if (slabs.size() > static_cast<size_t>(num_slabs_)) return MapResult::kRejectedClean;

        std::fill(seen_slabs_.begin(), seen_slabs_.end(), 0u);
        for (int32_t sid : slabs) {
            if (sid < 0 || sid >= num_slabs_) return MapResult::kRejectedClean;
            const size_t u = static_cast<size_t>(sid);
            if (slab_mapped_[u] != 0u || seen_slabs_[u] != 0u) return MapResult::kRejectedClean;
            seen_slabs_[u] = 1u;
        }

        tx_newly_mapped_.clear();
        tx_bumped_.clear();

        auto rollback_unmapped_phase = [&](bool must_sync_first, bool force_fatal = false) noexcept -> MapResult {
            if (must_sync_first) {
                if (!backend.sync_stream()) {
                    // Stream is faulted; cannot safely unmap granules with unknown in-flight writes!
                    gpu_sync_lost_ = true;
                    quarantined_ = true;
                    return MapResult::kFatal;
                }
            }
            bool cleanup_ok = !force_fatal;
            for (auto it = tx_bumped_.rbegin(); it != tx_bumped_.rend(); ++it) {
                --granule_refs_[static_cast<size_t>(it->first)][it->second];
            }
            for (auto it = tx_newly_mapped_.rbegin(); it != tx_newly_mapped_.rend(); ++it) {
                if (backend.unmap_granule(it->first, it->second, gran_bytes_)) {
                    physical_mapped_bytes_ -= gran_bytes_;
                } else {
                    quarantined_ = true;
                    cleanup_ok = false;
                }
            }
            tx_bumped_.clear();
            tx_newly_mapped_.clear();
            return cleanup_ok ? MapResult::kRejectedClean : MapResult::kFatal;
        };

        // Phase 1: Physical mapping ONLY (no async CUDA writes queued!)
        for (int32_t sid : slabs) {
            for (int b = 0; b < num_bufs_; ++b) {
                size_t g0 = 0u, g1 = 0u;
                slab_granule_range(b, sid, g0, g1);
                auto& refs = granule_refs_[static_cast<size_t>(b)];
                for (size_t g = g0; g < g1; ++g) {
                    if (refs[g] == std::numeric_limits<uint16_t>::max()) {
                        return rollback_unmapped_phase(/*must_sync_first=*/false);
                    }
                    if (refs[g] == 0u) {
                        if (tx_newly_mapped_.size() >= tx_newly_mapped_.capacity() || std::chrono::steady_clock::now() >= until) {
                            return rollback_unmapped_phase(/*must_sync_first=*/false);
                        }
                        const GranuleOpResult gr = backend.map_granule(b, g, gran_bytes_);
                        if (gr == GranuleOpResult::kFailedClean) {
                            return rollback_unmapped_phase(/*must_sync_first=*/false);
                        }
                        if (gr == GranuleOpResult::kFailedFatalClean) {
                            // Terminal non-capacity CUDA/driver error with clean local rollback:
                            // roll back prior granules in this batch WITHOUT falsely accounting an unowned handle!
                            return rollback_unmapped_phase(/*must_sync_first=*/false, /*force_fatal=*/true);
                        }
                        if (gr == GranuleOpResult::kFailedDirty) {
                            // Dirty failure: backend retains partial handle/mapping -> account it and quarantine!
                            physical_mapped_bytes_ += gran_bytes_;
                            quarantined_ = true;
                            return rollback_unmapped_phase(/*must_sync_first=*/false, /*force_fatal=*/true);
                        }
                        tx_newly_mapped_.emplace_back(b, g);
                        physical_mapped_bytes_ += gran_bytes_;
                    }
                    if (tx_bumped_.size() >= tx_bumped_.capacity()) {
                        return rollback_unmapped_phase(/*must_sync_first=*/false);
                    }
                    ++refs[g];
                    tx_bumped_.emplace_back(b, g);
                }
            }
        }

        // Phase 2: Queue zero-fill for every newly mapped granule, then synchronize stream!
        if (!tx_newly_mapped_.empty()) {
            bool any_zero_queued = false;
            for (const auto& bg : tx_newly_mapped_) {
                if (!backend.zero_granule(bg.first, bg.second, gran_bytes_)) {
                    // Memset failure on an already-mapped granule is a terminal CUDA/stream error,
                    // never a recoverable capacity rejection!
                    return rollback_unmapped_phase(/*must_sync_first=*/any_zero_queued, /*force_fatal=*/true);
                }
                any_zero_queued = true;
            }
            if (!backend.sync_stream()) {
                // Stream failed after queueing writes -> terminal fault (never unmap under live writes!)
                gpu_sync_lost_ = true;
                quarantined_ = true;
                return MapResult::kFatal;
            }
        }

        // Phase 3: Publish into free_bm_ & slab_mapped_ (cannot fail: validated above).
        for (int32_t sid : slabs) {
            int p0 = 0, p1 = 0;
            slab_page_range(sid, p0, p1);
            if (!free_bm_.enable_range(p0, p1)) {
                return MapResult::kFatal;
            }
            slab_mapped_[static_cast<size_t>(sid)] = 1u;
            ++mapped_slabs_;
            mapped_pages_ += (p1 - p0);
        }
        tx_bumped_.clear();
        tx_newly_mapped_.clear();
        return MapResult::kOk;
    }

    // Strict allocation-free unmap of empty cold slabs. Refuses (zero mutations) if ANY slab
    // fails `validate_shrink_slabs`. Only decrements `physical_mapped_bytes_` when backend
    // confirms `unmap_granule` succeeded. Caller MUST ensure GPU work is synced first.
    bool unmap_slabs(const std::vector<int32_t>& slabs, VmmBackend& backend) noexcept {
        if (!validate_shrink_slabs(slabs)) return false;
        if (slabs.empty()) return true;

        bool all_ok = true;
        for (int32_t sid : slabs) {
            int p0 = 0, p1 = 0;
            slab_page_range(sid, p0, p1);
            if (!free_bm_.disable_range(p0, p1)) {
                all_ok = false;
                continue;
            }
            slab_mapped_[static_cast<size_t>(sid)] = 0u;
            --mapped_slabs_;
            mapped_pages_ -= (p1 - p0);

            for (int b = 0; b < num_bufs_; ++b) {
                size_t g0 = 0u, g1 = 0u;
                slab_granule_range(b, sid, g0, g1);
                auto& refs = granule_refs_[static_cast<size_t>(b)];
                for (size_t g = g0; g < g1; ++g) {
                    if (refs[g] == 0u) {
                        all_ok = false;
                        continue;
                    }
                    --refs[g];
                    if (refs[g] == 0u) {
                        if (backend.unmap_granule(b, g, gran_bytes_)) {
                            physical_mapped_bytes_ -= gran_bytes_;
                        } else {
                            quarantined_ = true;
                            all_ok = false;
                        }
                    }
                }
            }
        }
        return all_ok;
    }

    int32_t alloc_page() noexcept {
        if (!initialized_) return -1;
        const int32_t pg = free_bm_.alloc_lowest();
        if (pg < 0) return -1;
        const int sid = pg / slab_pages_;
        ++slab_live_pages_[static_cast<size_t>(sid)];
        ++used_pages_;
        return pg;
    }

    bool free_page(int32_t pg) noexcept {
        if (!initialized_ || pg < 0 || pg >= total_pages_) return false;
        const int sid = pg / slab_pages_;
        if (!slab_mapped_[static_cast<size_t>(sid)] || slab_live_pages_[static_cast<size_t>(sid)] <= 0) {
            return false;
        }
        if (!free_bm_.free_page(pg)) return false;
        --slab_live_pages_[static_cast<size_t>(sid)];
        --used_pages_;
        return true;
    }

    bool page_is_live(int32_t pg) const noexcept {
        if (!initialized_ || pg < 0 || pg >= total_pages_) return false;
        const int sid = pg / slab_pages_;
        return slab_mapped_[static_cast<size_t>(sid)] != 0u && !free_bm_.is_free(pg);
    }

    bool granule_is_mapped(int buf_idx, size_t g) const noexcept {
        if (!initialized_ || buf_idx < 0 || buf_idx >= num_bufs_ ||
            g >= num_granules_[static_cast<size_t>(buf_idx)]) {
            return false;
        }
        return granule_refs_[static_cast<size_t>(buf_idx)][g] > 0u;
    }

    uint16_t granule_refcount(int buf_idx, size_t g) const noexcept {
        if (!initialized_ || buf_idx < 0 || buf_idx >= num_bufs_ ||
            g >= num_granules_[static_cast<size_t>(buf_idx)]) {
            return 0u;
        }
        return granule_refs_[static_cast<size_t>(buf_idx)][g];
    }

private:
    bool initialized_ = false;
    int total_pages_ = 0;
    int slab_pages_ = 0;
    int num_slabs_ = 0;
    size_t gran_bytes_ = 0u;
    int num_bufs_ = 0;
    int mapped_pages_ = 0;
    int mapped_slabs_ = 0;
    int used_pages_ = 0;
    size_t reserved_va_bytes_ = 0u;
    size_t physical_mapped_bytes_ = 0u;
    std::array<size_t, kMaxVmmBufs> page_bytes_{};
    std::array<size_t, kMaxVmmBufs> num_granules_{};
    std::array<std::vector<uint16_t>, kMaxVmmBufs> granule_refs_{};
    std::vector<uint8_t> slab_mapped_;
    std::vector<int32_t> slab_live_pages_;
    LowestFreeBitmap free_bm_;

    // Preallocated transaction scratch (zero heap alloc during grow/shrink/validate/estimate!)
    mutable std::vector<uint8_t> seen_slabs_;
    mutable std::vector<std::pair<size_t, size_t>> est_ranges_;
    std::vector<std::pair<int, size_t>> tx_newly_mapped_;
    std::vector<std::pair<int, size_t>> tx_bumped_;
    bool gpu_sync_lost_ = false;
    bool quarantined_ = false;
};

// ============================================================================
// Fail-Stop Rank-0 Coordinated Transaction Protocol (Grow, Shrink, Probe, Evict)
//
// Eliminates asymmetric hypercube split-brain completely:
//   - Every transaction carries a monotonic `tx_id`.
//   - Rank 0 collects explicit Phase 1 results (+ worker pressure flag) from ALL
//     workers over deadline-bounded TCP, computes ONE authoritative decision,
//     broadcasts Phase 2 decision to ALL workers, and waits for explicit Phase 3
//     completion/rollback ACKs from ALL workers before permitting any subsequent
//     command (and broadcasts Phase 4 finality on rollback/shrink!).
//   - Any transport error, mismatch, or deadline expiry fails closed (`kFatal`)
//     and poisons the mesh + engine.
// ============================================================================
struct WireVmmMsg {
    uint32_t magic    = kVmmMsgMagic;
    uint32_t tx_id    = 0u;
    uint8_t  phase    = 0u;
    uint8_t  ok       = 0u;
    uint8_t  pressure = 0u;
    uint8_t  reserved = 0u;
};
static_assert(sizeof(WireVmmMsg) == 12u && std::is_trivially_copyable<WireVmmMsg>::value);

enum class GrowVoteOutcome : uint8_t {
    kCommitted = 0, // Every rank mapped + verified floor + sent Phase 3 commit ACK
    kRejected  = 1, // At least one rank refused; EVERY rank confirmed clean rollback (Phase 3/4)
    kFatal     = 2, // Transport failure, timeout, stream fault, or incomplete rollback on any rank
};

enum class ShrinkVoteOutcome : uint8_t {
    kCommitted = 0, // All ranks validated (Phase 1), synced & unmapped, and confirmed (Phase 3/4)
    kRejected  = 1, // Pre-mutation Phase 1 rejected: ZERO ranks mutated; all workers ACKed (Phase 3)
    kFatal     = 2, // Transport failure, timeout, or physical unmap/sync failure on any rank
};

// Coordinator (Rank 0) Grow Transaction.
//   send_worker(int w, const WireVmmMsg& m) -> bool
//   recv_worker(int w, WireVmmMsg& m) -> bool
//   local_map() -> MapResult
//   rollback() -> bool
template<class LocalMapFn, class RollbackFn, class SendWorkerFn, class RecvWorkerFn>
inline GrowVoteOutcome run_coord_grow_transaction(
    uint32_t tx_id,
    int num_workers,
    uint8_t local_pressure,
    LocalMapFn&& local_map,
    RollbackFn&& rollback,
    SendWorkerFn&& send_worker,
    RecvWorkerFn&& recv_worker,
    bool* any_worker_pressure_out = nullptr
) noexcept {
    if (any_worker_pressure_out) *any_worker_pressure_out = false;
    const MapResult mr = local_map();
    const bool local_ok = (mr == MapResult::kOk);

    if (num_workers <= 0) {
        if (mr == MapResult::kOk) return GrowVoteOutcome::kCommitted;
        if (mr == MapResult::kRejectedClean) return GrowVoteOutcome::kRejected;
        return GrowVoteOutcome::kFatal;
    }

    // Phase 1: Collect result from EVERY worker (strict binary ok in {0, 1})
    bool all_ok = local_ok;
    bool worker_pressure = false;
    for (int w = 0; w < num_workers; ++w) {
        WireVmmMsg rep{};
        if (!recv_worker(w, rep) || rep.magic != kVmmMsgMagic || rep.tx_id != tx_id ||
            rep.phase != 1u || rep.ok > 1u) {
            if (local_ok) (void)rollback();
            return GrowVoteOutcome::kFatal;
        }
        if (rep.ok == 0u) all_ok = false;
        if (rep.pressure != 0u) worker_pressure = true;
    }
    if (any_worker_pressure_out) *any_worker_pressure_out = worker_pressure;

    // Phase 2: Broadcast authoritative decision to EVERY worker
    const WireVmmMsg dec{kVmmMsgMagic, tx_id, 2u, all_ok ? uint8_t{1} : uint8_t{0}, local_pressure, 0u};
    for (int w = 0; w < num_workers; ++w) {
        if (!send_worker(w, dec)) {
            if (local_ok && !all_ok) (void)rollback();
            return GrowVoteOutcome::kFatal;
        }
    }

    if (all_ok) {
        // Phase 3: Collect explicit commit ACK (ok == 1) from EVERY worker before proceeding!
        for (int w = 0; w < num_workers; ++w) {
            WireVmmMsg ack{};
            if (!recv_worker(w, ack) || ack.magic != kVmmMsgMagic || ack.tx_id != tx_id ||
                ack.phase != 3u || ack.ok != 1u) {
                return GrowVoteOutcome::kFatal;
            }
        }
        return GrowVoteOutcome::kCommitted;
    }

    // Decision == ABORT: roll back locally if mapped, collect Phase 3 rollback confirmation from all workers
    bool my_clean = (mr == MapResult::kRejectedClean);
    if (local_ok) {
        my_clean = static_cast<bool>(rollback());
    }
    bool all_clean = my_clean;
    for (int w = 0; w < num_workers; ++w) {
        WireVmmMsg ack{};
        if (!recv_worker(w, ack) || ack.magic != kVmmMsgMagic || ack.tx_id != tx_id ||
            ack.phase != 3u || ack.ok > 1u) {
            return GrowVoteOutcome::kFatal;
        }
        if (ack.ok == 0u) all_clean = false;
    }

    // Phase 4: Broadcast rollback finality to EVERY worker so workers agree on kRejected vs kFatal!
    const WireVmmMsg fin{kVmmMsgMagic, tx_id, 4u, all_clean ? uint8_t{1} : uint8_t{0}, local_pressure, 0u};
    bool send_fin_ok = true;
    for (int w = 0; w < num_workers; ++w) {
        if (!send_worker(w, fin)) send_fin_ok = false;
    }
    if (!all_clean || !send_fin_ok) return GrowVoteOutcome::kFatal;
    return GrowVoteOutcome::kRejected;
}

// Worker Grow Transaction.
template<class LocalMapFn, class RollbackFn, class SendCoordFn, class RecvCoordFn>
inline GrowVoteOutcome run_worker_grow_transaction(
    uint32_t tx_id,
    bool already_faulted,
    uint8_t local_pressure,
    LocalMapFn&& local_map,
    RollbackFn&& rollback,
    SendCoordFn&& send_coord,
    RecvCoordFn&& recv_coord
) noexcept {
    const MapResult mr = already_faulted ? MapResult::kFatal : local_map();
    const bool local_ok = (!already_faulted && mr == MapResult::kOk);

    // Phase 1: Send local result + pressure to coordinator
    const WireVmmMsg p1{kVmmMsgMagic, tx_id, 1u, local_ok ? uint8_t{1} : uint8_t{0}, local_pressure, 0u};
    if (!send_coord(p1)) {
        if (local_ok) (void)rollback();
        return GrowVoteOutcome::kFatal;
    }

    // Phase 2: Receive authoritative decision from coordinator (strict binary ok in {0, 1})
    WireVmmMsg dec{};
    if (!recv_coord(dec) || dec.magic != kVmmMsgMagic || dec.tx_id != tx_id ||
        dec.phase != 2u || dec.ok > 1u) {
        if (local_ok) (void)rollback();
        return GrowVoteOutcome::kFatal;
    }
    if (dec.ok == 1u) {
        if (!local_ok) return GrowVoteOutcome::kFatal; // protocol violation: coord committed despite our NO
        const WireVmmMsg ack{kVmmMsgMagic, tx_id, 3u, 1u, local_pressure, 0u};
        if (!send_coord(ack)) return GrowVoteOutcome::kFatal;
        return GrowVoteOutcome::kCommitted;
    }

    // Decision == ABORT: roll back if mapped, send Phase 3 clean status, wait for Phase 4 finality
    bool my_clean = (!already_faulted && mr == MapResult::kRejectedClean);
    if (local_ok) {
        my_clean = static_cast<bool>(rollback());
    }
    const WireVmmMsg p3{kVmmMsgMagic, tx_id, 3u, my_clean ? uint8_t{1} : uint8_t{0}, local_pressure, 0u};
    if (!send_coord(p3)) return GrowVoteOutcome::kFatal;

    WireVmmMsg fin{};
    if (!recv_coord(fin) || fin.magic != kVmmMsgMagic || fin.tx_id != tx_id ||
        fin.phase != 4u || fin.ok != 1u || !my_clean) {
        return GrowVoteOutcome::kFatal;
    }
    return GrowVoteOutcome::kRejected;
}

enum class ShrinkValResult : uint8_t {
    kValid       = 0, // Slabs validated empty & mapped on this rank
    kRejectClean = 1, // Clean pre-mutation rejection (e.g. live page / active fork)
    kFatal       = 2, // Terminal local GPU/VMM fault observed during validation!
};

// Coordinator (Rank 0) Shrink Transaction.
// Wire `ok` encoding for Phase 1 & Phase 2: 1 = valid/commit, 0 = clean reject, 2 = terminal fatal.
template<class ValidateFn, class UnmapFn, class SendWorkerFn, class RecvWorkerFn>
inline ShrinkVoteOutcome run_coord_shrink_transaction(
    uint32_t tx_id,
    int num_workers,
    uint8_t local_pressure,
    ValidateFn&& validate,
    UnmapFn&& unmap,
    SendWorkerFn&& send_worker,
    RecvWorkerFn&& recv_worker,
    bool* any_worker_pressure_out = nullptr
) noexcept {
    if (any_worker_pressure_out) *any_worker_pressure_out = false;
    const ShrinkValResult vr = validate();

    if (num_workers <= 0) {
        if (vr == ShrinkValResult::kFatal) return ShrinkVoteOutcome::kFatal;
        if (vr == ShrinkValResult::kRejectClean) return ShrinkVoteOutcome::kRejected;
        return static_cast<bool>(unmap()) ? ShrinkVoteOutcome::kCommitted : ShrinkVoteOutcome::kFatal;
    }

    // Phase 1: Collect pre-mutation validation from EVERY worker (distinguishing clean reject vs fatal!)
    bool any_fatal = (vr == ShrinkValResult::kFatal);
    bool all_valid = (vr == ShrinkValResult::kValid);
    bool worker_pressure = false;
    for (int w = 0; w < num_workers; ++w) {
        WireVmmMsg rep{};
        if (!recv_worker(w, rep) || rep.magic != kVmmMsgMagic || rep.tx_id != tx_id || rep.phase != 1u) {
            return ShrinkVoteOutcome::kFatal;
        }
        if (rep.ok == 2u) {
            any_fatal = true;
            all_valid = false;
        } else if (rep.ok == 0u) {
            all_valid = false;
        } else if (rep.ok != 1u) {
            return ShrinkVoteOutcome::kFatal;
        }
        if (rep.pressure != 0u) worker_pressure = true;
    }
    if (any_worker_pressure_out) *any_worker_pressure_out = worker_pressure;

    // Phase 2: Broadcast validation decision (2 = fatal, 1 = commit unmap, 0 = clean reject)
    const uint8_t dec_code = any_fatal ? uint8_t{2} : (all_valid ? uint8_t{1} : uint8_t{0});
    const WireVmmMsg dec{kVmmMsgMagic, tx_id, 2u, dec_code, local_pressure, 0u};
    bool send_dec_ok = true;
    for (int w = 0; w < num_workers; ++w) {
        if (!send_worker(w, dec)) send_dec_ok = false;
    }
    if (any_fatal || !send_dec_ok) return ShrinkVoteOutcome::kFatal;

    if (!all_valid) {
        // Phase 3: Collect pre-mutation clean-reject ACK from EVERY worker
        for (int w = 0; w < num_workers; ++w) {
            WireVmmMsg ack{};
            if (!recv_worker(w, ack) || ack.magic != kVmmMsgMagic || ack.tx_id != tx_id ||
                ack.phase != 3u || ack.ok != 1u) {
                return ShrinkVoteOutcome::kFatal;
            }
        }
        return ShrinkVoteOutcome::kRejected;
    }

    // Physical sync + unmap on Rank 0, then collect Phase 3 unmap completion (ok in {0, 1}) from ALL workers
    const bool unmap_ok = static_cast<bool>(unmap());
    bool all_unmap_ok = unmap_ok;
    for (int w = 0; w < num_workers; ++w) {
        WireVmmMsg ack{};
        if (!recv_worker(w, ack) || ack.magic != kVmmMsgMagic || ack.tx_id != tx_id ||
            ack.phase != 3u || ack.ok > 1u) {
            return ShrinkVoteOutcome::kFatal;
        }
        if (ack.ok == 0u) all_unmap_ok = false;
        if (ack.pressure != 0u) worker_pressure = true;
    }
    if (any_worker_pressure_out) *any_worker_pressure_out = worker_pressure;

    // Phase 4: Broadcast completion finality to ALL workers
    const WireVmmMsg fin{kVmmMsgMagic, tx_id, 4u, all_unmap_ok ? uint8_t{1} : uint8_t{0}, local_pressure, 0u};
    bool send_fin_ok = true;
    for (int w = 0; w < num_workers; ++w) {
        if (!send_worker(w, fin)) send_fin_ok = false;
    }
    if (!all_unmap_ok || !send_fin_ok) return ShrinkVoteOutcome::kFatal;
    return ShrinkVoteOutcome::kCommitted;
}

// Worker Shrink Transaction.
template<class ValidateFn, class UnmapFn, class SendCoordFn, class RecvCoordFn>
inline ShrinkVoteOutcome run_worker_shrink_transaction(
    uint32_t tx_id,
    bool already_faulted,
    uint8_t local_pressure,
    ValidateFn&& validate,
    UnmapFn&& unmap,
    SendCoordFn&& send_coord,
    RecvCoordFn&& recv_coord
) noexcept {
    const ShrinkValResult vr = already_faulted ? ShrinkValResult::kFatal : validate();
    const uint8_t p1_code = (vr == ShrinkValResult::kValid)
        ? uint8_t{1}
        : ((vr == ShrinkValResult::kRejectClean) ? uint8_t{0} : uint8_t{2});
    const WireVmmMsg p1{kVmmMsgMagic, tx_id, 1u, p1_code, local_pressure, 0u};
    if (!send_coord(p1)) return ShrinkVoteOutcome::kFatal;

    WireVmmMsg dec{};
    if (!recv_coord(dec) || dec.magic != kVmmMsgMagic || dec.tx_id != tx_id || dec.phase != 2u) {
        return ShrinkVoteOutcome::kFatal;
    }
    if (dec.ok == 2u) {
        return ShrinkVoteOutcome::kFatal;
    }
    if (dec.ok == 0u) {
        const bool clean = (vr != ShrinkValResult::kFatal);
        const WireVmmMsg ack{kVmmMsgMagic, tx_id, 3u, clean ? uint8_t{1} : uint8_t{0}, local_pressure, 0u};
        if (!send_coord(ack)) return ShrinkVoteOutcome::kFatal;
        return clean ? ShrinkVoteOutcome::kRejected : ShrinkVoteOutcome::kFatal;
    }
    if (dec.ok != 1u || vr != ShrinkValResult::kValid) return ShrinkVoteOutcome::kFatal; // protocol violation

    const bool unmap_ok = static_cast<bool>(unmap());
    const WireVmmMsg p3{kVmmMsgMagic, tx_id, 3u, unmap_ok ? uint8_t{1} : uint8_t{0}, local_pressure, 0u};
    if (!send_coord(p3)) return ShrinkVoteOutcome::kFatal;

    WireVmmMsg fin{};
    if (!recv_coord(fin) || fin.magic != kVmmMsgMagic || fin.tx_id != tx_id ||
        fin.phase != 4u || fin.ok != 1u || !unmap_ok) {
        return ShrinkVoteOutcome::kFatal;
    }
    return ShrinkVoteOutcome::kCommitted;
}

// Coordinator/Worker 1-round confirmed barrier (used for worker pressure probe and VMM eviction ACK).
template<class SendWorkerFn, class RecvWorkerFn>
inline bool run_coord_ack_barrier(
    uint32_t tx_id,
    int num_workers,
    bool local_ok,
    uint8_t local_pressure,
    SendWorkerFn&& send_worker,
    RecvWorkerFn&& recv_worker,
    bool* any_worker_pressure_out = nullptr
) noexcept {
    if (any_worker_pressure_out) *any_worker_pressure_out = false;
    if (num_workers <= 0) return local_ok;
    bool all_ok = local_ok;
    bool worker_pressure = false;
    for (int w = 0; w < num_workers; ++w) {
        WireVmmMsg rep{};
        if (!recv_worker(w, rep) || rep.magic != kVmmMsgMagic || rep.tx_id != tx_id ||
            rep.phase != 1u || rep.ok > 1u) {
            return false;
        }
        if (rep.ok == 0u) all_ok = false;
        if (rep.pressure != 0u) worker_pressure = true;
    }
    if (any_worker_pressure_out) *any_worker_pressure_out = worker_pressure;
    const WireVmmMsg fin{kVmmMsgMagic, tx_id, 2u, all_ok ? uint8_t{1} : uint8_t{0}, local_pressure, 0u};
    bool send_ok = true;
    for (int w = 0; w < num_workers; ++w) {
        if (!send_worker(w, fin)) send_ok = false;
    }
    return all_ok && send_ok;
}

template<class SendCoordFn, class RecvCoordFn>
inline bool run_worker_ack_barrier(
    uint32_t tx_id,
    bool local_ok,
    uint8_t local_pressure,
    SendCoordFn&& send_coord,
    RecvCoordFn&& recv_coord
) noexcept {
    const WireVmmMsg p1{kVmmMsgMagic, tx_id, 1u, local_ok ? uint8_t{1} : uint8_t{0}, local_pressure, 0u};
    if (!send_coord(p1)) return false;
    WireVmmMsg fin{};
    if (!recv_coord(fin) || fin.magic != kVmmMsgMagic || fin.tx_id != tx_id ||
        fin.phase != 2u || fin.ok != 1u || !local_ok) {
        return false;
    }
    return true;
}

// The pressure probe while a request runs. DS41_PEERS may be a Wi-Fi network, where one lost TCP packet holds the
// decode step for 200 ms or more, so the ranks vote on the ring instead. `vote(ok, &all_ok)` is a vote of all ranks
// and returns false if the transport failed. Every rank sees the same first vote, so all of them stop or go on.
template<class VoteFn>
inline bool run_ring_probe(bool local_ok, bool local_pressure, VoteFn&& vote, bool* any_pressure_out = nullptr) noexcept {
    if (any_pressure_out) *any_pressure_out = false;
    bool all_ok = false;
    if (!vote(local_ok, &all_ok) || !all_ok) return false;
    bool none_pressed = false;
    if (!vote(!local_pressure, &none_pressed)) return false;
    if (any_pressure_out) *any_pressure_out = !none_pressed;
    return true;
}

// Teardown quarantine decision shared between Ds41KvPool::vmm_destroy_() and host tests.
// Whenever a prior GPU fence was lost or teardown stream synchronization fails, BOTH the VMM
// backing handles/VA AND non-VMM transfer buffers (d_page_tables_, h_page_tables_, d_slot_swa_src_,
// h_slot_swa_src_, etc.) must be preserved (never cudaFree/cudaFreeHost while DMA may be in flight).
struct TeardownDecision {
    bool quarantine_vmm = false;
    bool preserve_transfer_buffers = false;
};

template<class StreamSyncFn, class ReleaseVmmFn>
inline TeardownDecision resolve_vmm_teardown(
    bool has_vmm_cuda,
    bool prior_gpu_sync_lost,
    StreamSyncFn&& sync_stream,
    ReleaseVmmFn&& release_all
) noexcept {
    if (prior_gpu_sync_lost) {
        return TeardownDecision{has_vmm_cuda, true};
    }
    if (!static_cast<bool>(sync_stream())) {
        return TeardownDecision{has_vmm_cuda, true};
    }
    if (has_vmm_cuda && !static_cast<bool>(release_all())) {
        return TeardownDecision{true, false};
    }
    return TeardownDecision{false, false};
}

// Production-shared VMM-guarded two-vote admission wrapper used identically by
// consuming_adopt_apply_and_vote_locked, prefix_resume_apply_and_vote_locked, and
// prefix_share_apply_and_vote_locked (src/engine/10_step_common.cuh).
// Guarantees that ANY terminal VMM GPU fence loss during apply() refuses rollback page
// recycling (returning false from rollback -> NO vote in round 2 -> kFatal on ALL ranks)
// and latches fatal status on every rank!
template<class IsFaultedFn, class ApplyFn, class VoteFn, class ResetFn, class LatchFatalFn>
inline bool run_vmm_guarded_admission(
    bool vmm_enabled,
    IsFaultedFn&& is_faulted,
    ApplyFn&& apply,
    VoteFn&& vote,
    ResetFn&& reset,
    LatchFatalFn&& latch_fatal,
    bool* committed
) {
    if (committed) *committed = false;
    const auto outcome = ds41::prefix_resume::run_resume_admission(
        [&]() {
            if (vmm_enabled && is_faulted()) return false;
            return static_cast<bool>(apply());
        },
        std::forward<VoteFn>(vote),
        [&]() {
            if (vmm_enabled && is_faulted()) return false;
            return static_cast<bool>(reset());
        });
    if (vmm_enabled && is_faulted()) {
        latch_fatal();
        return false;
    }
    switch (outcome) {
        case ds41::prefix_resume::ResumeAdmission::kCommitted:
            if (committed) *committed = true;
            return true;
        case ds41::prefix_resume::ResumeAdmission::kRolledBack:
            return true;
        case ds41::prefix_resume::ResumeAdmission::kFatal:
        default:
            if (vmm_enabled) latch_fatal();
            return false;
    }
}

} // namespace ds41::kv_vmm
