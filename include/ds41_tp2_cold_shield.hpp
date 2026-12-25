#pragma once

// ============================================================================
// include/ds41_tp2_cold_shield.hpp — Stop reading experts for draft rows that will hardly be accepted
//
// NVMe expert offload (W <= 2), one stream, a verify pass of M > 1 rows. Row r of the pass only counts if the drafts of
// the rows before it are all accepted. Its survival S_r is the product of their draft confidences. In every layer the
// split kernel counts the cold experts that row r adds to those of rows 0..r-1, and at the first row with
//
//     c_new[r] > 0   and   S_r < tau(layer) * c_new[r]
//
// it ends the live prefix of the pass, before it rings the doorbell. Experts that only cut rows use are then neither read
// nor computed, in this layer and in all later ones. The engine accepts drafts inside the live prefix only and rolls the
// cut rows back like rejected drafts.
//
// Why the output stays the same. Attention is causal, so a live row never reads a cut one. Every expert of a live row is
// kept, so its MoE sum has the same bits. With greedy and shared-Gumbel verification the target token of a live row
// depends on its context, the seed and the position alone, so a shorter pass emits a prefix of what the full pass emits,
// and the next pass goes on from there. This does NOT hold for exact `token` and `block` verification: the cut looks at
// the experts of the draft tokens, and there the output depends on how many drafts were tested. The engine never arms
// the shield for them.
//
//   DS41_TP2_COLD_SHIELD      1 = on, 0 = off (default: it saved reads but did not make decoding faster). Ignored at W >= 3.
//   DS41_TP2_COLD_SHIELD_TAU  threshold per new cold expert at layer 0. Default 0.32; it falls to 41.5 % at the last layer
// Both nodes need the same values (startup agreement).
// ============================================================================

#include "ds41_config.h"
#include "ds41_nvme_offload_spec.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef __CUDACC__
#define DS41_COLD_SHIELD_HD __host__ __device__
#else
#define DS41_COLD_SHIELD_HD
#endif

namespace ds41::cold_shield {

inline constexpr int   kMaxRows    = 14; // rows of the stream itself; `Rows` is one cache line then
inline constexpr float kDefaultTau = 0.32f;

// The kernel looks at the experts of one block of 256 threads.
inline constexpr int kMaxPassRows = 256 / kTopK;

struct Config {
    bool  enabled = false;
    float tau     = kDefaultTau;

    // An expert that is read late in the pass has fewer layers left to save, so a row needs less survival to stay.
    constexpr float tau_at(int layer) const noexcept {
        return tau * (0.4f + 0.6f * static_cast<float>(kNumLayers - layer) / static_cast<float>(kNumLayers));
    }

    // Both nodes must cut alike, or their expert caches drift apart. 0 = off, nothing to agree on.
    uint64_t startup_tag() const noexcept {
        if (!enabled) return 0ULL;
        uint32_t bits = 0u;
        std::memcpy(&bits, &tau, sizeof(bits));
        return (0x434F4C44ULL << 32) | bits; // "COLD"
    }
};

inline Config resolve_config(int world_size, const char* on, const char* tau) noexcept {
    Config c{};
    if (!ds41::tp::uses_nvme_offload(world_size)) return c;
    c.enabled = (on != nullptr && on[0] != '\0') ? std::atoi(on) != 0 : false;
    if (tau != nullptr && tau[0] != '\0') {
        char* end = nullptr;
        const float v = std::strtof(tau, &end);
        if (*end == '\0' && std::isfinite(v) && v >= 0.0f) c.tau = v;
    }
    return c;
}

inline Config config_from_env(int world_size) noexcept {
    return resolve_config(world_size, std::getenv("DS41_TP2_COLD_SHIELD"), std::getenv("DS41_TP2_COLD_SHIELD_TAU"));
}

// One pass, on the host and on the GPU. All zero = no shield: no row is ever cut.
struct Rows {
    int32_t rows = 0; // rows 0..rows-1 are the last token and its drafts; rows behind them (fork siblings) stay
    int32_t live = 0; // rows 0..live-1 are valid. Starts at `rows`, only falls, never below 1
    float   surv[kMaxRows]{}; // surv[0] = 1

    constexpr bool armed() const noexcept { return rows > 1; }
    // For a value from another rank.
    constexpr bool valid(int pass_rows) const noexcept {
        return armed() && rows <= kMaxRows && rows <= pass_rows && live == rows;
    }
};
static_assert(sizeof(Rows) == 64);

// The row whose survival decides about an expert that `row` needs. A fork sibling replaces a rejected draft, so the
// confidences say nothing against it: it counts as row 0.
DS41_COLD_SHIELD_HD constexpr int deciding_row(int row, int rows) noexcept { return row < rows ? row : 0; }

DS41_COLD_SHIELD_HD constexpr bool is_cut(int row, int rows, int live) noexcept { return row >= live && row < rows; }

// The new live prefix. `new_cold[r]`: cold experts whose first deciding row is r.
DS41_COLD_SHIELD_HD constexpr int live_prefix(
    int live, const float* surv, const uint32_t* new_cold, float tau
) noexcept {
    for (int r = 1; r < live; ++r) {
        if (new_cold[r] > 0u && surv[r] < tau * static_cast<float>(new_cold[r])) return r;
    }
    return live;
}

// `conf[j]` = chance that draft j is accepted if the ones before it are. `rows` = drafts + 1. Drafts without a confidence
// (a copied tail behind the neural ones) keep the survival of the last neural one. Not armed if a confidence is missing.
inline Rows arm(int rows, const float* conf, int num_conf) noexcept {
    Rows s{};
    if (rows < 2 || rows > kMaxRows || conf == nullptr || num_conf < 1) return s;
    float surv = 1.0f;
    s.surv[0]  = surv;
    for (int r = 1; r < rows; ++r) {
        if (r <= num_conf) {
            const float p = conf[r - 1];
            if (!(p >= 0.0f)) return Rows{};
            surv *= p < 1.0f ? p : 1.0f;
        }
        s.surv[r] = surv;
    }
    s.rows = s.live = rows;
    return s;
}

// The acceptance walk of one stream. `live` = INT32_MAX without a shield.
struct Accept {
    int32_t accepted = 0; // drafts to commit; the token of row `accepted` follows them
    int32_t checked  = 0; // drafts that a live row has checked: all that acceptance statistics may learn from
    int32_t hits     = 0; // of these, the ones that hold. One more than `accepted` if the cut row is the next one
};

// `matches(j)`: the target token of row j is draft j.
template <class Matches>
Accept walk(int32_t drafts, int32_t live, Matches&& matches) {
    Accept a{};
    a.checked = drafts < live ? drafts : live;
    while (a.hits < a.checked && matches(a.hits)) ++a.hits;
    a.accepted = a.hits < live ? a.hits : live - 1;
    return a;
}

struct Stats {
    uint64_t passes = 0u, cut_passes = 0u, rows = 0u, cut_rows = 0u;

    void add(const Rows& s) noexcept {
        ++passes;
        cut_passes += s.live < s.rows;
        rows += static_cast<uint64_t>(s.rows);
        cut_rows += static_cast<uint64_t>(s.rows - s.live);
    }
};

} // namespace ds41::cold_shield

#undef DS41_COLD_SHIELD_HD
