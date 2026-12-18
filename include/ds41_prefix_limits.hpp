#pragma once
// ============================================================================
// include/ds41_prefix_limits.hpp — bounds on parked prefix state (rank 0 decides, evictions are
// broadcast as usual):
//   DS41_PREFIX_CHAIN_MAX (default 4): parked slots per lineage (slots connected by share links:
//     DS41_PREFIX_SHARE chains of one conversation, resume children). Oldest members go first.
//   DS41_PREFIX_CKPT_HOST_MIB (default 256): host bytes of checkpoint snapshots (copied ckpt 0/1,
//     about 5.4 MB each: 40 x 128 x 512 BF16 SWA rings plus carries, taps, last hidden, DSpark
//     window). Above it, least recently used lineages are evicted and buffers of slots that hold
//     no valid snapshot are released (every rank releases its own on reset/evict/checkpoint).
// Pure C++17, host-tested (tests/test_prefix_share_host.cpp).
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41::prefix_limits {

inline int32_t chain_max_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_CHAIN_MAX");
    if (!e || !*e) return 4;
    const long v = std::strtol(e, nullptr, 10);
    return v <= 0 ? 0 : static_cast<int32_t>(v > 64 ? 64 : v); // 0 = no lineage cap
}

inline uint64_t ckpt_host_budget_from_env() noexcept {
    const char* e = std::getenv("DS41_PREFIX_CKPT_HOST_MIB");
    long v = 256;
    if (e && *e) v = std::strtol(e, nullptr, 10);
    if (v < 16) v = 16;
    return static_cast<uint64_t>(v) << 20;
}

// Host bytes a checkpoint snapshot keeps allocated (vector capacities, valid or not).
template <class Snap>
inline uint64_t snapshot_host_bytes(const Snap& s) noexcept {
    return static_cast<uint64_t>(s.win_ring_bf16.capacity()) * 2u +
           static_cast<uint64_t>(s.carry_ckv.capacity()) * 4u +
           static_cast<uint64_t>(s.carry_cscore.capacity()) * 4u +
           static_cast<uint64_t>(s.taps_bf16.capacity()) * 2u +
           static_cast<uint64_t>(s.last_hidden_bf16.capacity()) * 2u +
           static_cast<uint64_t>(s.dspark_win_kv_bf16.capacity()) * 2u;
}

template <class V>
inline void free_vector(V& v) { V().swap(v); } // assignment of {} keeps the capacity

template <class Snap>
inline void release_snapshot_buffers(Snap& s) {
    free_vector(s.win_ring_bf16);
    free_vector(s.carry_ckv);
    free_vector(s.carry_cscore);
    free_vector(s.taps_bf16);
    free_vector(s.last_hidden_bf16);
    free_vector(s.dspark_win_kv_bf16);
}

// Evict until `over()` is false or no victim is left. `pick(keep)` returns the next victim
// (or -1), `evict(v)` evicts it (false = fatal). Returns false only on a fatal eviction.
template <class Over, class Pick, class Evict>
inline bool evict_while(Over&& over, Pick&& pick, Evict&& evict, int32_t keep, int max_rounds = 128) {
    for (int i = 0; i < max_rounds && over(); ++i) {
        const int32_t v = pick(keep);
        if (v < 0) break;
        if (!evict(v)) return false;
    }
    return true;
}

} // namespace ds41::prefix_limits
