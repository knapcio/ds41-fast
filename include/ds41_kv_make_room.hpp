#pragma once
// ds41_kv_make_room.hpp: frees RAM on an idle server by dropping parked prompts.

#include <cstdint>

namespace ds41::kv_vmm {

enum class MakeRoom { kFatal, kShort, kEnough };

// Rank 0, no request active. Unmaps empty KV slabs, then drops parked prompts one by one, least recently used first,
// until `need_mib` + `spare_mib` of RAM are free. The spare is for KV that the request maps itself. Drops nothing when
// `reclaimable_mib`, all KV that can be unmapped, would not free `need_mib`.
//   avail(uint64_t&) -> bool   reads MemAvailable; false: unknown
//   shrink() -> bool           unmaps the empty slabs on all ranks; false: fatal
//   evict_lru() -> int         1: dropped one parked prompt, 0: none left, -1: fatal
// kEnough: `need_mib` are free.
template <typename AvailFn, typename ShrinkFn, typename EvictFn>
MakeRoom make_room_idle(uint64_t need_mib, uint64_t spare_mib, uint64_t reclaimable_mib,
                        AvailFn&& avail, ShrinkFn&& shrink, EvictFn&& evict_lru) {
    uint64_t mib = 0u;
    if (!avail(mib) || mib + reclaimable_mib < need_mib) return MakeRoom::kShort;
    while (mib < need_mib + spare_mib) {
        if (!shrink()) return MakeRoom::kFatal;
        if (!avail(mib)) return MakeRoom::kShort;
        if (mib >= need_mib + spare_mib) break;
        const int evicted = evict_lru();
        if (evicted < 0) return MakeRoom::kFatal;
        if (evicted == 0) break;
    }
    return mib >= need_mib ? MakeRoom::kEnough : MakeRoom::kShort;
}

} // namespace ds41::kv_vmm
