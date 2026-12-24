#pragma once
// ds41_kv_make_room.hpp: frees RAM on an idle server by dropping parked prompts.

#include <cstdint>

namespace ds41::kv_vmm {

// Rank 0, no request active. Unmaps empty KV slabs, then drops parked prompts one by one, least recently used first,
// until `want_mib` of RAM are free. Drops nothing when even an empty KV pool would not free enough.
//   avail(uint64_t&) -> bool   reads MemAvailable; false: unknown
//   shrink() -> bool           unmaps the empty slabs on all ranks; false: fatal
//   evict_lru() -> int         1: dropped one parked prompt, 0: none left, -1: fatal
// Returns false only after a fatal step.
template <typename AvailFn, typename ShrinkFn, typename EvictFn>
bool make_room_idle(uint64_t want_mib, uint64_t mapped_mib, AvailFn&& avail, ShrinkFn&& shrink, EvictFn&& evict_lru) {
    uint64_t mib = 0u;
    if (!avail(mib) || mib >= want_mib || mib + mapped_mib < want_mib) return true;
    for (;;) {
        if (!shrink()) return false;
        if (!avail(mib) || mib >= want_mib) return true;
        const int evicted = evict_lru();
        if (evicted <= 0) return evicted == 0;
    }
}

} // namespace ds41::kv_vmm
