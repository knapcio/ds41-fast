#pragma once

#include "ds41_config.h"
#include "ds41_decode_m32_fast.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ds41::c1 {

inline bool opt_in(const char* value) noexcept {
    return value && value[0] == '1' && value[1] == '\0';
}

enum PdlRedAsyncControlFlags : uint32_t {
    kPdlCtrlNone               = 0u,
    kPdlCtrlC1W1W3             = 1u << 0,
    kPdlCtrlC1W2               = 1u << 1,
    kPdlCtrlSplitSharedOverlap = 1u << 2,
    kPdlCtrlWideSh             = 1u << 3,
    kPdlCtrlDecodePdl          = 1u << 4,
};

inline constexpr uint32_t pack_pdl_redasync_control_flags(
    bool c1_w1w3,
    bool c1_w2,
    bool split_shared_overlap,
    bool wide_sh,
    bool decode_pdl
) noexcept {
    uint32_t f = kPdlCtrlNone;
    if (c1_w1w3)              f |= kPdlCtrlC1W1W3;
    if (c1_w2)                f |= kPdlCtrlC1W2;
    if (split_shared_overlap) f |= kPdlCtrlSplitSharedOverlap;
    if (wide_sh)              f |= kPdlCtrlWideSh;
    if (decode_pdl)           f |= kPdlCtrlDecodePdl;
    return f;
}

inline constexpr uint64_t pdl_redasync_startup_tag(bool enabled, uint32_t ctrl_flags = 0u) noexcept {
    uint64_t h = 0x50444C5245444133ULL; // "PDLREDA3" (unconditionally folds frozen C1 dispatch controls)
    const uint64_t word = (static_cast<uint64_t>(ctrl_flags) << 1) | (enabled ? 1ULL : 0ULL);
    for (unsigned i = 0u; i < 8u; ++i) {
        h ^= (word >> (i * 8u)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h ? h : 0x50444C5245444133ULL;
}

inline bool default_on(const char* value) noexcept {
    if (!value || !*value) return true;
    return value[0] == '1' && value[1] == '\0';
}

// C1 verification only. The draft producer retains ownership of available K.
// Scale the Golden Teacher same-request union increments to the 21.8-expert
// six-row prose anchor, extending its last marginal to rows seven and eight.
// Every rank reads its slice of every chosen expert, so the count is the same
// for any number of nodes.
// A sibling shares the parent KV and uses the separate 1.46-expert prior.
struct ExpertTreeCost {
    static constexpr int max_k = 7;
    static constexpr double ms_per_expert = 0.735;
    static constexpr double sibling = 1.46;
    static constexpr double union_size(int k) noexcept {
        constexpr double contiguous[] = {6., 10.5, 14.2, 17.5, 20.5, 23., 25.5, 28.};
        return 6. + (contiguous[k] - 6.) * ((21.8 - 6.) / (23. - 6.));
    }
    // Subtract the MoE component already present in the six-row step price.
    static constexpr double chain_ms(int k, double six_row_ms) noexcept {
        const double fixed = six_row_ms - ms_per_expert * union_size(5);
        return (fixed > 0. ? fixed : 0.) + ms_per_expert * union_size(k);
    }
};

// Host planning capacity. A fork consumes one row, plus any continuation
// rows on branch zero. Execution must also intersect with free KV slots and
// the wire capacity.
struct TreeBudget {
    static constexpr int max_rows = ExpertTreeCost::max_k + 1;
    static constexpr int max_forks = 4;
    int rows = max_rows;
    int forks = 2;
    int min_k = 1;

    constexpr TreeBudget bounded(int available) const noexcept {
        const int m = rows < 1 ? 1 : (rows > max_rows ? max_rows : rows);
        const int k = available < 0 ? 0 : (available >= m ? m - 1 : available);
        return {m, forks < 0 ? 0 : (forks > max_forks ? max_forks : forks),
                min_k < 0 ? 0 : (min_k > k ? k : min_k)};
    }
};

struct Options {
    bool w1w3;
    bool w2;
    bool tile8 = false; // M = 9..32: these tiles for experts with at most eight rows
    bool redasync = false; // M = 9..32: overlap the general W1/W3 and W2 tiles per expert
    bool redasync64 = false; // the same for M = 33..64 (DS41_DECODE_M64_FAST)
    unsigned redasync_fast_m8 = 0u; // M = 9..64 RedAsync: fast m_cnt <= 8 path (DS41_MOE_REDASYNC_FAST_M8; default 3 via options())
    constexpr bool any() const noexcept { return w1w3 || w2; }
};

inline Options options() noexcept {
    static const Options flags{default_on(std::getenv("DS41_C1_W1W3")),
                               default_on(std::getenv("DS41_C1_W2")),
                               (m32_fast::mask() & m32_fast::kMoeTile8) != 0u,
                               (m32_fast::mask() & m32_fast::kMoeRedAsync) != 0u,
                               m32_fast::moe_two_wave64_on(m32_fast::mask(), m32_fast::kMinM64),
                               m32_fast::moe_redasync_fast_m8_mask()};
    return flags;
}

// Expert widths with these tiles: 576 (four ranks) and 768 (three).
inline constexpr bool supports_width(int intermediate) noexcept {
    return intermediate == kMoeInterPerRank || intermediate == kMoeInterSize / 3;
}

inline constexpr bool supports(int rows, int hidden, int intermediate, bool split,
                               int mode, int sink) noexcept {
    return rows >= 1 && rows <= 8 && hidden == kHiddenSize && supports_width(intermediate) &&
           split && mode == 0 && (sink == 0 || sink == 1);
}

// ldmatrix.x2 uses lanes 0..7 and 8..15 for the two K halves.
// The .x4 baseline loads each half twice because its two M octets alias.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int a_half(int lane) noexcept { return (lane >> 3) & 1; }

#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr int pair_col(int tid) noexcept { return (tid >> 5) * 8 + (tid & 3) * 2; }

inline bool profile_enabled(const char* steps, const char* experts, int rank) noexcept {
    return rank == 0 && steps && std::atoi(steps) != 0 && opt_in(experts);
}

// Append to the existing pinned Tetris transfer. When Tetris is disabled
// only the counts travel, at the same offset in the device and host buffers.
inline constexpr size_t kCountBytes = kNumLayers * sizeof(int32_t);
struct Transfer {
    size_t offset;
    size_t bytes;
};

inline constexpr Transfer transfer(size_t taps_bytes, bool taps, bool counts) noexcept {
    return {taps ? 0u : taps_bytes, (taps ? taps_bytes : 0u) + (counts ? kCountBytes : 0u)};
}

inline constexpr size_t kExpertWeightBytes =
    3ull * kHiddenSize * kMoeInterPerRank / 2; // MXFP4 payload, excluding scales

struct ExpertStats {
    int total = 0;
    int layers = 0;
    double mean() const { return layers ? static_cast<double>(total) / layers : 0.0; }
    double weight_ms_245() const { return total * static_cast<double>(kExpertWeightBytes) / 245000000.0; }
};

inline ExpertStats summarize(const int32_t* counts, int first, int end, int rows) noexcept {
    ExpertStats s;
    if (!counts || first < 0 || end > kNumLayers || rows < 1) return s;
    for (int l = first; l < end; ++l) {
        if (counts[l] < kTopK || counts[l] > kNumRoutedExperts || counts[l] > rows * kTopK)
            return {};
        s.total += counts[l];
        ++s.layers;
    }
    return s;
}

} // namespace ds41::c1
