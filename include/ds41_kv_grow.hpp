#pragma once
// Growth of the context memory when Linux has no free 2 MiB pages (rank 0 decides, one or two nodes repeat slow tries).

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ds41::kv_vmm {

// A transaction that misses its deadline (kDefaultTxTimeoutMs) stops the server. Without free 2 MiB pages the kernel
// compacts memory for each one, 0.1 to 3.7 s measured, and a slab has 22 of them. So a rank that has not mapped its slabs
// after kGrowBudgetMs (2 to 46 ms with free pages) takes no more pages, rolls back and says no. It keeps the pages it got
// for the next try, which gets further. An admission gives up after kMaxSlowGrows tries in a row without progress, or once
// it has waited kMaxGrowWaitMs.
inline constexpr int64_t kGrowBudgetMs  = 5000;
inline constexpr int     kMaxSlowGrows  = 12;
inline constexpr int64_t kMaxGrowWaitMs = 90000;

// 0: one try with no limit but the deadline of the transaction. No experts take the last free pages of three or four nodes.
inline constexpr int64_t grow_budget_ms(uint32_t world_size) noexcept { return world_size <= 2u ? kGrowBudgetMs : 0; }

// The slow tries of one admission.
struct SlowGrows {
    int     left       = kMaxSlowGrows;
    size_t  kept       = 0u;    // the most pages that rank 0 kept after a refused try
    int64_t waited_ms  = 0;     // in refused tries
    bool    given_up   = false; // no growth any more in this admission
    bool    pages_kept = false; // some rank may keep pages for the next try
};

enum class GrowTry { kNothing, kCommitted, kRefused, kFatal };
enum class Ensure { kOk, kShort, kFatal };

// After a refused try: is it repeated? A rank without memory says no at once, and that is not repeated. A try with more
// pages than ever before starts the count again. Rank 0 only knows its own pages.
inline bool retry_slow_grow(int64_t budget_ms, int64_t took_ms, size_t kept, SlowGrows& g) noexcept {
    if (budget_ms <= 0) return false;
    g.pages_kept = true;
    if (took_ms < budget_ms) return false;
    g.waited_ms += took_ms;
    g.left = kept > g.kept ? kMaxSlowGrows : std::max(0, g.left - 1);
    g.kept = std::max(g.kept, kept);
    g.given_up = g.given_up || g.left == 0 || g.waited_ms >= kMaxGrowWaitMs;
    return !g.given_up;
}

// Rank 0: maps slabs until `hard` pages are free, if possible `reserve` more and `headroom` slabs on top.
//   free_mapped() -> int                                free pages in mapped slabs
//   free_total() -> int                                 the same with the slabs that are not mapped
//   grow(int pages, int slabs, int64_t& ms) -> GrowTry  one transaction and how long it took
//   kept_pages() -> size_t                              what rank 0 kept after it
//   evict() -> int                                      1: a parked prompt went, 0: none to drop, -1: fatal
//   release() -> bool                                   every rank gives back what it kept
// No rank keeps pages after the return, whatever the result: they would be missing for pictures and prompts.
template<class Ops>
Ensure ensure_free_pages(Ops& ops, SlowGrows& g, int64_t budget_ms, int hard, int reserve, int headroom) {
    const auto soft = [&] { return std::min(hard + reserve, std::max(0, ops.free_total())); };
    // False: the server has to stop.
    const auto grow = [&](int pages, int slabs, bool& grew) {
        int64_t ms = 0;
        GrowTry r;
        do r = ops.grow(pages, slabs, ms);
        while (r == GrowTry::kRefused && retry_slow_grow(budget_ms, ms, ops.kept_pages(), g));
        if ((grew = r == GrowTry::kCommitted)) { // a commit leaves no kept pages
            g.left = kMaxSlowGrows;
            g.kept = 0u;
            g.pages_kept = false;
        }
        return r != GrowTry::kFatal;
    };
    const auto run = [&]() -> Ensure {
        bool try_growth = !g.given_up;
        while (ops.free_mapped() < hard) {
            const int want = soft();
            bool grew = false;
            if (try_growth) {
                if (!grow(want, headroom, grew)) return Ensure::kFatal;
                if (!grew && headroom > 0 && !grow(want, 0, grew)) return Ensure::kFatal;
                if (!grew && hard < want && !grow(hard, 0, grew)) return Ensure::kFatal;
                if (grew) continue;
                try_growth = !g.given_up;
            }
            const int e = ops.evict();
            if (e <= 0) return e < 0 ? Ensure::kFatal : Ensure::kShort;
        }
        // The small reserve for forks and tails and the warm headroom are optional.
        if (!g.given_up && ops.free_mapped() < soft()) {
            bool grew = false;
            if (!grow(soft(), headroom, grew)) return Ensure::kFatal;
            if (!grew && headroom > 0 && !grow(soft(), 0, grew)) return Ensure::kFatal;
        }
        return Ensure::kOk;
    };
    const Ensure r = run();
    if (r == Ensure::kFatal || !g.pages_kept) return r;
    g.pages_kept = false;
    g.kept = 0u;
    return ops.release() ? r : Ensure::kFatal;
}

} // namespace ds41::kv_vmm
