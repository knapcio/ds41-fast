#pragma once
// Growth of the context memory when Linux has no free 2 MiB pages (rank 0 decides, one or two nodes repeat slow tries).

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <utility>

namespace ds41::kv_vmm {

using GrowTime = std::chrono::steady_clock::duration;

// A transaction that misses its deadline (kDefaultTxTimeoutMs) stops the server. Without free 2 MiB pages the kernel
// compacts memory for each one, 0.1 to 3.7 s measured, and a slab has 22 of them. So a rank that has not mapped its slabs
// after `limit` (2 to 46 ms with free pages) takes no more pages, rolls back and says no. One more page, a late start of
// this rank and the votes still fit before the deadline. The rank keeps the pages it got for the next try, which gets
// further.
struct GrowPolicy {
    std::chrono::milliseconds limit;
    bool repeat; // slow tries, up to kMaxSlowGrows in a row without progress
};

// Three and four nodes: one try as always. No experts take the last free pages there.
inline constexpr GrowPolicy grow_policy(uint32_t world_size) noexcept {
    return world_size <= 2u ? GrowPolicy{std::chrono::milliseconds(5000), true}
                            : GrowPolicy{std::chrono::milliseconds(7000), false};
}

inline constexpr int kMaxSlowGrows = 12;
inline constexpr std::chrono::milliseconds kMaxGrowWait{90000}; // all growths of one admission together

// The growths of one admission. A request that is submitted again inside the engine goes on with the same one.
struct SlowGrows {
    GrowTime spent{};               // in all growths
    int      left = kMaxSlowGrows;  // tries without progress
    size_t   kept = 0u;             // the most pages that rank 0 kept after a refused try
    int      too_many = INT_MAX;    // slabs of a growth that was given up: only a smaller one is tried again
    bool     no_extra = false;      // after a slow growth only what is needed
    bool     pages_kept = false;    // some rank may keep pages for the next try

    // For another request that shares the time. Extras that were slow once must not take what is left of it.
    SlowGrows next_request() const {
        SlowGrows g;
        g.spent = spent;
        g.no_extra = no_extra;
        return g;
    }
};

enum class GrowTry { kCommitted, kRefused, kFatal };
enum class Ensure { kOk, kShort, kFatal };

// After a refused try: was it short of time, and not of memory? A rank without memory says no at once. A try with more
// pages than ever before starts the count again. Rank 0 only knows its own pages. The 100 ms are for clocks that differ.
inline bool note_slow_grow(const GrowPolicy& policy, GrowTime took, size_t kept, SlowGrows& g) noexcept {
    if (took + std::chrono::milliseconds(100) < policy.limit) return false;
    g.no_extra = true;
    g.pages_kept = true;
    g.left = kept > g.kept ? kMaxSlowGrows : std::max(0, g.left - 1);
    g.kept = std::max(g.kept, kept);
    return true;
}

// Rank 0: maps slabs until `hard` pages are free, if possible `reserve` more and `headroom` slabs on top.
//   free_mapped() -> int              free pages in mapped slabs
//   free_total() -> int               the same with the slabs that are not mapped
//   select(int pages, int slabs) -> int  picks the slabs for `pages` free ones and `slabs` more, and says how many
//   grow(GrowTime&) -> GrowTry        one transaction for them and how long it took
//   kept_pages() -> size_t            what rank 0 kept after it
//   evict() -> int                    1: a parked prompt went, 0: none to drop, -1: fatal
//   release() -> bool                 every rank gives back what it kept
// No rank keeps pages after the return, whatever the result: they would be missing for pictures and prompts.
// No growth starts that could end after kMaxGrowWait, so all of them take that long at most, plus one last page.
template<class Ops>
Ensure ensure_free_pages(Ops& ops, SlowGrows& g, const GrowPolicy& policy, int hard, int reserve, int headroom) {
    const auto soft = [&] { return std::min(hard + reserve, std::max(0, ops.free_total())); };
    // Tries the sizes one after the other until one is mapped. `need`: that many slabs are needed, more are optional and
    // get one try. False: the server has to stop.
    const auto grow = [&](std::initializer_list<std::pair<int, int>> sizes, int need, bool& grew) {
        int last = 0;
        for (const auto& [pages, extra] : sizes) {
            const int n = ops.select(pages, extra);
            if (n == 0 || n == last || (n <= need ? n >= g.too_many : g.no_extra)) continue;
            last = n;
            while (g.spent + policy.limit <= kMaxGrowWait) {
                GrowTime took{};
                const GrowTry r = ops.grow(took);
                g.spent += took;
                if (r == GrowTry::kFatal) return false;
                if (r == GrowTry::kCommitted) { // leaves no kept pages
                    g.left = kMaxSlowGrows;
                    g.kept = 0u;
                    g.pages_kept = false;
                    grew = true;
                    return true;
                }
                if (!note_slow_grow(policy, took, ops.kept_pages(), g) || n > need) break;
                if (!policy.repeat || g.left == 0) {
                    g.too_many = n;
                    g.left = kMaxSlowGrows;
                    break;
                }
            }
        }
        return true;
    };
    const auto run = [&]() -> Ensure {
        while (ops.free_mapped() < hard) {
            const int want = soft();
            bool grew = false;
            if (!grow({{want, headroom}, {want, 0}, {hard, 0}}, ops.select(hard, 0), grew)) return Ensure::kFatal;
            if (grew) continue;
            const int e = ops.evict();
            if (e <= 0) return e < 0 ? Ensure::kFatal : Ensure::kShort;
        }
        // The small reserve for forks and tails and the warm headroom.
        bool grew = false;
        if (ops.free_mapped() < soft() && !grow({{soft(), headroom}, {soft(), 0}}, 0, grew)) return Ensure::kFatal;
        return Ensure::kOk;
    };
    const Ensure r = run();
    if (r == Ensure::kFatal || !g.pages_kept) return r;
    g.kept = 0u;
    g.pages_kept = false;
    return ops.release() ? r : Ensure::kFatal;
}

} // namespace ds41::kv_vmm
