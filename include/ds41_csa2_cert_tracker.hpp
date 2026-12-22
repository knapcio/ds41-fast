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

namespace ds41::csa2_prune {

inline constexpr int kCertPageKeys   = 64; // keys per PackedIndexPage
inline constexpr int kCertSuperPages = 64; // page centroids per super-page

// Pages [first_page, end_page) that must be built before the indexer runs. The range always
// reaches the end of the last super-page: pages past the context need their +INF radius.
struct CertBuildRange {
    int first_page = 0;
    int end_page   = 0;
    constexpr int pages() const noexcept { return end_page - first_page; }
};

class CertTracker {
public:
    void reset() noexcept { entries_.fill(Entry{}); }

    void invalidate_slot(int slot) noexcept {
        for (auto& e : entries_) {
            if (e.slot == slot) e = Entry{};
        }
    }

    void rewind_slot(int slot, int seq_len) noexcept {
        for (int src = 0; src < kNumKvSources; ++src) {
            note_write(slot, src, std::max(seq_len, 0) / kKvCompressRatios[src]);
        }
    }

    void note_write(int slot, int src, int first_entry) noexcept {
        if (!valid_source(src)) return;
        Entry& e = entries_[static_cast<size_t>(src)];
        if (e.slot == slot) e.pages = std::min(e.pages, std::max(first_entry, 0) / kCertPageKeys);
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

    // The range of plan() with the same arguments was enqueued.
    void commit(int slot, int src, int max_entries) noexcept {
        if (!valid_source(src) || slot < 0) return;
        entries_[static_cast<size_t>(src)] = Entry{slot, std::max(max_entries, 0) / kCertPageKeys};
    }

    int valid_pages(int slot, int src) const noexcept {
        if (!valid_source(src) || slot < 0) return 0;
        const Entry& e = entries_[static_cast<size_t>(src)];
        return e.slot == slot ? e.pages : 0;
    }

private:
    struct Entry {
        int slot  = -1;
        int pages = 0;
    };
    static constexpr bool valid_source(int src) noexcept { return src >= 0 && src < kNumKvSources; }
    std::array<Entry, kNumKvSources> entries_{};
};

// Certificates of one launch: `build` is what to certify before the indexer runs, in the part of the
// workspace that starts at page `first_page`.
struct CertLaunch {
    int            first_page = 0;
    CertBuildRange build;
};

// The workspace has one area of `pages_per_source` pages per KV source. A Q8 launch uses the area of its
// source and keeps the certificates for the next chunk. A Q4 launch certifies its whole context at the
// start of the workspace, where the area of source 0 is, so nothing kept there may be trusted afterwards.
// Call reset() if the build is not enqueued.
inline CertLaunch begin_cert_launch(CertTracker& certs, bool q8, int slot, int src, int max_entries,
                                    int pages_per_source) noexcept {
    if (!q8) {
        certs.reset();
        return CertLaunch{0, CertTracker{}.plan(slot, src, max_entries)};
    }
    const CertLaunch l{src * pages_per_source, certs.plan(slot, src, max_entries)};
    certs.commit(slot, src, max_entries);
    return l;
}

} // namespace ds41::csa2_prune
