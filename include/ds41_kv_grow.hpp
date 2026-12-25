#pragma once
// Growth of the context memory when Linux has no free 2 MiB pages (rank 0 decides, one or two nodes repeat slow tries).

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ds41::kv_vmm {

// A transaction that misses its deadline (kDefaultTxTimeoutMs) stops the server. Without free 2 MiB pages the kernel
// compacts memory for each one, 0.1 to 3.7 s measured, and a slab has 22 of them. So a rank that has not mapped its slabs
// after `limit_ms` (2 to 46 ms with free pages) takes no more pages, rolls back and says no. One more page still fits
// before the deadline. The rank keeps the pages it got for the next try, which gets further.
struct GrowPolicy {
    int64_t limit_ms;
    bool    repeat; // slow tries, up to kMaxSlowGrows in a row without progress
};

// Three and four nodes: one try as always. No experts take the last free pages there.
inline constexpr GrowPolicy grow_policy(uint32_t world_size) noexcept {
    return world_size <= 2u ? GrowPolicy{5000, true} : GrowPolicy{10000, false};
}

inline constexpr int     kMaxSlowGrows  = 12;
inline constexpr int64_t kMaxGrowWaitMs = 90000; // all growths of one admission together

// The growths of one admission. A request that is submitted again inside the engine goes on with the same one.
struct SlowGrows {
    int     left       = kMaxSlowGrows;
    size_t  kept       = 0u;    // the most pages that rank 0 kept after a refused try
    int64_t spent_ms   = 0;     // in all growths
    bool    given_up   = false; // no growth any more in this admission
    bool    no_extra   = false; // nor an optional one
    bool    pages_kept = false; // some rank may keep pages for the next try
};

enum class GrowTry { kNothing, kCommitted, kRefused, kFatal };
enum class Ensure { kOk, kShort, kFatal };

// After a refused try: is it repeated? A rank without memory says no at once, and that is not repeated. A try with more
// pages than ever before starts the count again. Rank 0 only knows its own pages. The 100 ms are for clocks that differ.
inline bool retry_slow_grow(const GrowPolicy& policy, int64_t took_ms, size_t kept, SlowGrows& g) noexcept {
    if (took_ms + 100 < policy.limit_ms) return false;
    g.pages_kept = true;
    g.left = kept > g.kept ? kMaxSlowGrows : std::max(0, g.left - 1);
    g.kept = std::max(g.kept, kept);
    return policy.repeat && g.left > 0;
}

// Rank 0: maps slabs until `hard` pages are free, if possible `reserve` more and `headroom` slabs on top.
//   free_mapped() -> int                                free pages in mapped slabs
//   free_total() -> int                                 the same with the slabs that are not mapped
//   grow(int pages, int slabs, int64_t& ms) -> GrowTry  one transaction and how long it took
//   kept_pages() -> size_t                              what rank 0 kept after it
//   evict() -> int                                      1: a parked prompt went, 0: none to drop, -1: fatal
//   release() -> bool                                   every rank gives back what it kept
// No rank keeps pages after the return, whatever the result: they would be missing for pictures and prompts.
// No growth starts that could end after kMaxGrowWaitMs, so all of them take that long at most, plus one last page.
template<class Ops>
Ensure ensure_free_pages(Ops& ops, SlowGrows& g, const GrowPolicy& policy, int hard, int reserve, int headroom) {
    const auto soft = [&] { return std::min(hard + reserve, std::max(0, ops.free_total())); };
    // False: the server has to stop.
    const auto grow = [&](int pages, int slabs, bool needed, bool& grew) {
        GrowTry r;
        int64_t ms = 0;
        do {
            if (g.spent_ms + policy.limit_ms > kMaxGrowWaitMs) g.given_up = true;
            if (g.given_up) return true;
            ms = 0;
            r = ops.grow(pages, slabs, ms);
            g.spent_ms += ms;
        } while (r == GrowTry::kRefused && retry_slow_grow(policy, ms, ops.kept_pages(), g) && needed);
        if (r == GrowTry::kCommitted) { // leaves no kept pages
            g.left = kMaxSlowGrows;
            g.kept = 0u;
            g.pages_kept = false;
            grew = true;
        }
        return r != GrowTry::kFatal;
    };
    const auto run = [&]() -> Ensure {
        while (ops.free_mapped() < hard) {
            const int want = soft();
            bool grew = false;
            if (!grow(want, headroom, true, grew)) return Ensure::kFatal;
            if (!grew && headroom > 0 && !grow(want, 0, true, grew)) return Ensure::kFatal;
            if (!grew && hard < want && !grow(hard, 0, true, grew)) return Ensure::kFatal;
            if (grew) continue;
            g.given_up = g.given_up || g.pages_kept; // slow and still not enough: a parked prompt has to go
            const int e = ops.evict();
            if (e <= 0) return e < 0 ? Ensure::kFatal : Ensure::kShort;
        }
        // The small reserve for forks and tails and the warm headroom are optional: one try each.
        if (!g.no_extra && ops.free_mapped() < soft()) {
            bool grew = false;
            if (!grow(soft(), headroom, false, grew)) return Ensure::kFatal;
            if (!grew && headroom > 0 && !grow(soft(), 0, false, grew)) return Ensure::kFatal;
            g.no_extra = g.pages_kept;
        }
        return Ensure::kOk;
    };
    const Ensure r = run();
    if (r == Ensure::kFatal || !g.pages_kept) return r;
    g.left = kMaxSlowGrows;
    g.kept = 0u;
    g.pages_kept = false;
    return ops.release() ? r : Ensure::kFatal;
}

} // namespace ds41::kv_vmm
