#pragma once
// Growth of the context memory on rank 0: which sizes it asks for, and what happens when they are refused.

#include "ds41_kv_vmm.hpp"

namespace ds41::kv_vmm {

enum class GrowTry { kNothing, kCommitted, kRefused, kFatal };
enum class Ensure { kOk, kShort, kFatal };

// Maps slabs until `hard` pages are free, if possible `reserve` more and `headroom` slabs on top.
//   now() -> GrowPace::TimePoint
//   free_mapped() -> int                    free pages in mapped slabs
//   free_total() -> int                     the same with the slabs that are not mapped
//   grow(int pages, int slabs) -> GrowTry   one transaction: slabs for `pages` free ones and `slabs` more
//   slow_refusal(GrowPace::TimePoint t0)    for the log: the try that began at t0
//   evict() -> int                          1: a parked prompt went, 0: none to drop, -1: fatal
//   release() -> bool                       every rank gives back what it kept
// Without free 2 MiB pages Linux compacts memory for each one, 0.1 to 3.7 s measured, and a slab has 22 of them. A rank
// that is out of time (kGrowMapMs) keeps the pages it got, so the second try, for what is needed, gets further. No rank
// keeps pages after the return, whatever the result: they would be missing for pictures and prompts.
template<class Ops>
Ensure ensure_free_pages(Ops& ops, GrowPace& pace, int hard, int reserve, int headroom) {
    bool kept = false; // some rank may keep pages
    pace.slow = false;
    const auto soft = [&] { return std::min(hard + reserve, std::max(0, ops.free_total())); };
    const auto try_grow = [&](int pages, int slabs, bool& grew) {
        grew = false;
        const auto t0 = ops.now();
        const GrowTry r = ops.grow(pages, slabs);
        if (r == GrowTry::kNothing || r == GrowTry::kFatal) return r == GrowTry::kNothing;
        const auto t1 = ops.now();
        grew = r == GrowTry::kCommitted;
        pace.note(grew, t0, t1);
        kept = !grew && (kept || t1 - t0 >= std::chrono::milliseconds(kSlowGrowMs));
        if (!grew && pace.slow) ops.slow_refusal(t0);
        return true;
    };
    const auto run = [&]() -> Ensure {
        bool grew = false;
        while (ops.free_mapped() < hard) {
            if (!grow_by_size(pace, ops.now(), soft(), hard, headroom, try_grow, grew)) return Ensure::kFatal;
            if (grew) continue;
            const int e = ops.evict();
            if (e <= 0) return e < 0 ? Ensure::kFatal : Ensure::kShort;
        }
        // The small reserve for forks and tails and the warm headroom.
        if (ops.free_mapped() < soft() && ops.now() >= pace.extras_after) {
            if (!try_grow(soft(), headroom, grew)) return Ensure::kFatal;
            if (!grew && !pace.slow && headroom > 0 && !try_grow(soft(), 0, grew)) return Ensure::kFatal;
        }
        return Ensure::kOk;
    };
    const Ensure r = run();
    if (r == Ensure::kFatal || !kept) return r;
    return ops.release() ? r : Ensure::kFatal;
}

} // namespace ds41::kv_vmm
