#pragma once

#include "ds41_c1_decode.hpp"
#include <array>

namespace ds41::p36a {

#ifdef __CUDACC__
// Captured as a normal kernel node so timestamps are refreshed on every
// replay. No CUDA event synchronization is needed.
static __global__ void stamp_kernel(uint64_t* stamp) {
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    *stamp = ns;
}

#endif

inline bool profile_enabled(const char* value, int rank) noexcept {
    return rank == 0 && c1::opt_in(value);
}

// Independent endpoints at segment boundaries exclude the host Engram gap.
// Each interval is main-stream elapsed time, including exposed dependencies.
enum Edge : int {
    AttnMhc, AttnQkv, AttnKvIdxFlash, AttnWoAr, FfnMhc, RouterShared,
    RoutedMoe, MoeAr, LayerEnd, Stride
};
inline constexpr int offset(int layer, Edge edge) { return layer * Stride + edge; }
inline constexpr int Head = kNumLayers * Stride;
inline constexpr int StampCount = Head + 2;
inline constexpr size_t StampBytes = StampCount * sizeof(uint64_t);

struct Timings {
    std::array<uint64_t, LayerEnd> ns{};
    uint64_t head_ns = 0;
    bool valid = false;
    double us(Edge edge) const { return ns[edge] * 0.001; }
};

inline Timings summarize(const uint64_t* stamps, int first, int end) noexcept {
    Timings t;
    if (!stamps || first < 0 || first >= end || end > kNumLayers) return t;
    uint64_t prev = 0;
    for (int l = first; l < end; ++l) {
        const auto* row = stamps + offset(l, AttnMhc);
        if (!row[0] || row[0] < prev) return {};
        for (int i = 0; i < LayerEnd; ++i) {
            if (row[i + 1] < row[i]) return {};
            t.ns[i] += row[i + 1] - row[i];
        }
        prev = row[LayerEnd];
    }
    if (stamps[Head] < prev || stamps[Head + 1] < stamps[Head]) return {};
    t.head_ns = stamps[Head + 1] - stamps[Head];
    t.valid = true;
    return t;
}

// Only the final contiguous short prompt gets the extended automatic policy.
// The normal decode gate, including larger multi-slot batches, stays intact.
inline constexpr bool prompt_lpt(int rows, bool binv, bool contiguous, bool last_only,
                                 uint32_t prompt_len, int last_position) noexcept {
    return binv && contiguous && last_only && rows >= 33 && rows <= 96 &&
           prompt_len >= static_cast<uint32_t>(rows) && last_position >= 0 &&
           static_cast<uint32_t>(last_position) + 1u == prompt_len;
}

// All ranks must opt in together. Keep native W2 if the extended prompt
// policy or the runtime's LPT prerequisites (including scratch) failed.
inline constexpr bool prefer_prompt_lpt_pair(bool extended, bool lpt_ready, bool opt_in) noexcept {
    return extended && lpt_ready && opt_in;
}

// Match both host hypercube hops, even for unordered scores and signed
// zeros. The second peer supplies its own first-hop winner.
template<class Candidate>
inline Candidate prompt_winner(const Candidate* gathered, int rank, int world_size = 4) noexcept {
    auto pick = [](Candidate local, Candidate remote) {
        return remote.score > local.score ||
               (remote.score == local.score && remote.token_id < local.token_id)
            ? remote : local;
    };
    if (world_size == 6) {
        // Match the 3-hop K_6 perfect-matching order of hypercube_allreduce_argmax:
        //   Hop 0: {0,1}, {2,3}, {4,5}
        //   Hop 1: {0,2}, {1,4}, {3,5}
        //   Hop 2: {0,4}, {2,5}, {1,3}
        const Candidate g0 = pick(gathered[0], gathered[1]);
        const Candidate g1 = pick(gathered[2], gathered[3]);
        const Candidate g2 = pick(gathered[4], gathered[5]);
        if (rank == 0 || rank == 4) return pick(pick(g0, g1), pick(g0, g2));
        if (rank == 2 || rank == 5) return pick(pick(g0, g1), pick(g1, g2));
        return pick(pick(g0, g2), pick(g1, g2));
    }
    return pick(pick(gathered[rank], gathered[rank ^ 1]),
                pick(gathered[rank ^ 2], gathered[rank ^ 3]));
}

inline constexpr bool compact_mtp2(bool pruned, int batch) noexcept {
    return pruned && batch > 1;
}

// Top-6 selection removes each winner. An expert can therefore appear
// at most once per token. Its CSR rank is the number of earlier set bits.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr uint32_t earlier_mask(int row) noexcept {
    return (uint32_t{1} << (row & 31)) - 1u;
}

} // namespace ds41::p36a
