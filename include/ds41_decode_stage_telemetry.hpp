#pragma once

#include "ds41_c1_decode.hpp"
#include "ds41_numeric_guard.hpp"
#include "ds41_tp_layout.hpp"
#include <array>
#include <cstdlib>
#include <cstring>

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

// DS41_PROFILE_RANK: the rank that takes and prints stage profiles, -1 for every rank. Rank 0 when unset
// or not one of -1..3.
inline int profile_rank(const char* value) noexcept {
    if (!value) return 0;
    if (std::strcmp(value, "-1") == 0) return -1;
    return value[0] >= '0' && value[0] < '0' + kWorldSize && value[1] == '\0' ? value[0] - '0' : 0;
}

inline bool profile_enabled(const char* value, int rank) noexcept {
    const int want = profile_rank(std::getenv("DS41_PROFILE_RANK"));
    return (want < 0 || want == rank) && c1::opt_in(value);
}

// Some rank profiles. Rank 0 plans the commands of all ranks, so it asks this and not profile_enabled(value, 0).
inline bool profile_requested(const char* value) noexcept { return c1::opt_in(value); }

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

// Match both host hypercube hops with NaN-safe fail-closed merging and optional per-rank
// vocab shard enforcement (`vocab_size > 0`). Raw NaN or an out-of-shard finite token_id is
// promoted to fault_score() (+inf) so all ranks agree fail-closed regardless of merge order.
// Three ranks have no hypercube: they compare in rank order, like rt_lm_head_reduce4_argmax_kernel<3>.
template<class Candidate>
inline Candidate prompt_winner(const Candidate* gathered, int rank, int world = 4, int32_t vocab_size = 0) noexcept {
    auto load = [&](int r) noexcept -> Candidate {
        if (vocab_size > 0) {
            const ds41::tp::Range rng = ds41::tp::split_blocks(vocab_size, ds41::tp::kScaleBlock, r, world);
            return ds41::numeric_guard::sanitize_argmax_cand(
                gathered[r], static_cast<int32_t>(rng.begin()), static_cast<int32_t>(rng.end()));
        }
        return ds41::numeric_guard::sanitize_argmax_cand(gathered[r]);
    };
    auto pick = [](Candidate local, Candidate remote) noexcept -> Candidate {
        return ds41::numeric_guard::merge_argmax_cand(local, remote);
    };
    if (world == 2) return pick(load(0), load(1));
    if (world == 3) return pick(pick(load(0), load(1)), load(2));
    return pick(pick(load(rank), load(rank ^ 1)),
                pick(load(rank ^ 2), load(rank ^ 3)));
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
