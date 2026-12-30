#pragma once

// ============================================================================
// ds41_csa2_cert_tracker.hpp: which CSA2 page certificates are still valid.
//
// A certificate (quantized centroid + two ball radii, ds41_csa2_prefill_prune.cuh)
// is a pure function of the 64 keys of one full page. Prefill only appends keys, so
// after a chunk the certificates of all earlier full pages can be kept, and only the
// pages from the first incomplete one on have to be built.
//
// The tracker holds one entry per compressed KV source: the slot whose certificates
// are in that source's workspace, and the number of leading pages that are valid.
// Everything that can change a key below that mark lowers it:
//   note_write()      keys from entry `first_entry` on are (re)written,
//   rewind_slot()     the slot's sequence was cut to `seq_len` positions,
//   invalidate_slot() the slot was reset, or got its pages from another slot,
//   reset()           the workspace or the whole pool is gone.
// A call for another slot, or for a shorter context, is handled by plan() itself.
//
// begin_cert_launch() is the bookkeeping of one launch of the page-pruned indexer. The runtime and the
// tests both go through it.
//
// Host state only, in stream order: call it where the matching GPU work is enqueued.
// ============================================================================

#include "ds41_config.h"

#include <algorithm>
#include <array>
#include <cstdint>

namespace ds41::csa2_prune {

inline constexpr int kCertPageKeys   = 64; // keys per PackedIndexPage
inline constexpr int kCertSuperPages = 64; // page centroids per super-page
inline constexpr int kCertLruWays    = 4;  // multi-slot LRU ways per KV source in runtime workspace

// Pages [first_page, end_page) that must be built before the indexer runs. The range always
// reaches the end of the last super-page: pages past the context need their +INF radius.
struct CertBuildRange {
    int first_page = 0;
    int end_page   = 0;
    constexpr int pages() const noexcept { return end_page - first_page; }
};

class CertTracker {
public:
    explicit CertTracker(int ways = 1) noexcept : ways_(std::clamp(ways, 1, kCertLruWays)) {}

    void set_ways(int ways) noexcept {
        ways_ = std::clamp(ways, 1, kCertLruWays);
        reset();
    }

    int ways() const noexcept { return ways_; }

    void reset() noexcept {
        for (auto& src_ways : entries_) src_ways.fill(Entry{});
        lru_clock_ = 0;
    }

    void invalidate_slot(int slot) noexcept {
        for (auto& src_ways : entries_) {
            for (int w = 0; w < ways_; ++w) {
                if (src_ways[static_cast<size_t>(w)].slot == slot) {
                    src_ways[static_cast<size_t>(w)] = Entry{};
                }
            }
        }
    }

    void rewind_slot(int slot, int seq_len) noexcept {
        for (int src = 0; src < kNumKvSources; ++src) {
            note_write(slot, src, std::max(seq_len, 0) / kKvCompressRatios[src]);
        }
    }

    void note_write(int slot, int src, int first_entry) noexcept {
        if (!valid_source(src)) return;
        const int cap_pages = std::max(first_entry, 0) / kCertPageKeys;
        auto& src_ways = entries_[static_cast<size_t>(src)];
        for (int w = 0; w < ways_; ++w) {
            Entry& e = src_ways[static_cast<size_t>(w)];
            if (e.slot == slot) e.pages = std::min(e.pages, cap_pages);
        }
    }

    // What to build for `max_entries` visible keys of (slot, src). Does not change the state.
    CertBuildRange plan(int slot, int src, int max_entries) const noexcept {
        const int entries = std::max(max_entries, 0);
        const int pages = (entries + kCertPageKeys - 1) / kCertPageKeys;
        CertBuildRange r;
        r.end_page = (pages + kCertSuperPages - 1) / kCertSuperPages * kCertSuperPages;
        // A page that is not full at this length carries +INF, also when it was full before.
        r.first_page = std::min(valid_pages(slot, src), entries / kCertPageKeys);
        return r;
    }

    // The range of plan() with the same arguments was enqueued. Returns the assigned way [0, ways_).
    int commit(int slot, int src, int max_entries) noexcept {
        if (!valid_source(src) || slot < 0) return 0;
        const int way = select_way(slot, src);
        entries_[static_cast<size_t>(src)][static_cast<size_t>(way)] =
            Entry{slot, std::max(max_entries, 0) / kCertPageKeys, ++lru_clock_};
        return way;
    }

    int valid_pages(int slot, int src) const noexcept {
        const int way = find_way(slot, src);
        return (way >= 0) ? entries_[static_cast<size_t>(src)][static_cast<size_t>(way)].pages : 0;
    }

    int find_way(int slot, int src) const noexcept {
        if (!valid_source(src) || slot < 0) return -1;
        const auto& src_ways = entries_[static_cast<size_t>(src)];
        for (int w = 0; w < ways_; ++w) {
            if (src_ways[static_cast<size_t>(w)].slot == slot) return w;
        }
        return -1;
    }

private:
    struct Entry {
        int      slot     = -1;
        int      pages    = 0;
        uint64_t lru_tick = 0;
    };

    static constexpr bool valid_source(int src) noexcept { return src >= 0 && src < kNumKvSources; }

    int select_way(int slot, int src) const noexcept {
        const auto& src_ways = entries_[static_cast<size_t>(src)];
        int empty_way = -1;
        int victim_way = 0;
        uint64_t oldest_tick = UINT64_MAX;
        for (int w = 0; w < ways_; ++w) {
            const Entry& e = src_ways[static_cast<size_t>(w)];
            if (e.slot == slot) return w;
            if (e.slot < 0) {
                if (empty_way < 0) empty_way = w;
            } else if (e.lru_tick < oldest_tick) {
                oldest_tick = e.lru_tick;
                victim_way = w;
            }
        }
        return (empty_way >= 0) ? empty_way : victim_way;
    }

    int ways_ = 1;
    uint64_t lru_clock_ = 0;
    std::array<std::array<Entry, kCertLruWays>, kNumKvSources> entries_{};
};

// Certificates of one launch: `build` is what to certify before the indexer runs, in the part of the
// workspace that starts at page `first_page`.
struct CertLaunch {
    int            first_page = 0;
    CertBuildRange build;
};

// The workspace has `certs.ways()` LRU ways of `kNumKvSources * pages_per_source` pages each.
// A Q8 launch uses the (way, src) area and keeps the certificates for the next chunk across up to
// `certs.ways()` concurrent slots. A Q4 launch certifies its whole context at the start of the
// workspace, where (way 0, src 0) lives, so nothing kept there may be trusted afterwards.
// Call reset() if the build is not enqueued.
inline CertLaunch begin_cert_launch(CertTracker& certs, bool q8, int slot, int src, int max_entries,
                                    int pages_per_source) noexcept {
    if (!q8) {
        certs.reset();
        return CertLaunch{0, CertTracker{}.plan(slot, src, max_entries)};
    }
    const CertBuildRange build = certs.plan(slot, src, max_entries);
    const int way = certs.commit(slot, src, max_entries);
    const int area_idx = way * kNumKvSources + src;
    return CertLaunch{area_idx * pages_per_source, build};
}

} // namespace ds41::csa2_prune
