#pragma once

// ============================================================================
// include/ds41_nvme_router_pred.hpp — Which cold experts will the next layer read?
//
// NVMe expert offload (W <= 2). While layer L waits for its own cold experts, the GPU puts the normalized FFN input
// of layer L through the real router of layer L+1. The hidden state changes little from one layer to the next, so
// the top 6 of that guess mostly are the top 6 that layer L+1 will pick. The best guesses that are not in RAM go to
// the proxy thread, which reads their W13 bytes once the drive has nothing else to do.
//
// A guess is a hint to the drive and nothing more. Routing, weights, the expert cache directory and the output are
// the same with the predictor on, off, right or wrong.
//
// This header holds the rules that the kernel (`ds41_nvme_router_pred.cuh`) and its host twin share.
//
//   DS41_OFFLOAD_ROUTER_PRED       1 = on, 0 = off. Default: on at W=1, off at W=2. No effect at W >= 3.
//   DS41_OFFLOAD_ROUTER_PRED_K     experts per layer to read ahead, 1..6. Default: 5 at W=1, 3 at W=2
//   DS41_OFFLOAD_ROUTER_PRED_SKIP  layers that do not predict, as "a-b,c" (default "0-1,15-16")
//   DS41_OFFLOAD_ROUTER_PRED_REACH 1 = the next layer only. 2 = the places of K that it leaves free go to guesses for the
//                                  layer after it, made with the router of that one. Default: 1
//   DS41_OFFLOAD_ROUTER_PRED_W2    1 = once W13 of all guesses for the next layer is read, read their W2 too.
//                                  Default: 1 at W=1, 0 at W=2
//
//   DS41_OFFLOAD_DOORBELL_FIRST    see doorbell_first_from() below
//
// Reads go in the order W13 of the next layer, its W2, W13 of the layer after. The drive has room for them: in half of
// the layers it had read all guesses and stood idle until the next request.
// ============================================================================

#include "ds41_config.h"
#include "ds41_nvme_offload_spec.hpp"
#include "ds41_tp2_cold_shield.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

#ifdef __CUDACC__
#define DS41_ROUTER_PRED_HD __host__ __device__
#else
#define DS41_ROUTER_PRED_HD
#endif

namespace ds41::router_pred {

inline constexpr int      kMaxRows       = 16; // decode passes; wider ones have no idle drive to use
inline constexpr uint32_t kMaxCandidates = 6u;
inline constexpr int      kLastLayer     = kNumLayers - 2; // the last layer with a next one

// One node holds about half as many experts in RAM as each of two nodes, so more of a guess is cold there.
constexpr uint32_t default_candidates(int world_size) noexcept { return world_size == 1 ? 5u : 3u; }

struct Config {
    bool     enabled        = false;
    uint32_t max_candidates = 0u;
    uint64_t layers         = 0ULL; // bit L: layer L predicts layer L+1
    bool     two_layers     = false; // ... and L+2, if layer L+1 predicts as well
    bool     whole          = false; // read W2 ahead too

    constexpr bool predicts(int layer, int rows) const noexcept {
        return enabled && rows >= 1 && rows <= kMaxRows && layer >= 0 && layer <= kLastLayer &&
               ((layers >> layer) & 1ULL) != 0ULL;
    }
    constexpr bool predicts_second(int layer, int rows) const noexcept {
        return two_layers && predicts(layer, rows) && predicts(layer + 1, rows);
    }
};

// "0-1,15-16" -> bits 0, 1, 15 and 16. Returns false and leaves `out` alone if the text is anything else.
inline bool parse_layer_list(const char* text, uint64_t& out) noexcept {
    uint64_t mask = 0ULL;
    const char* p = text;
    const auto number = [&p](long& v) noexcept {
        if (*p < '0' || *p > '9') return false;
        char* end = nullptr;
        v = std::strtol(p, &end, 10);
        p = end;
        return v < kNumLayers;
    };
    while (*p != '\0') {
        long lo = 0, hi = 0;
        if (!number(lo)) return false;
        hi = lo;
        if (*p == '-') {
            ++p;
            if (!number(hi) || hi < lo) return false;
        }
        for (long l = lo; l <= hi; ++l) mask |= 1ULL << l;
        if (*p == ',') {
            ++p;
            if (*p == '\0') return false;
        } else if (*p != '\0') {
            return false;
        }
    }
    out = mask;
    return true;
}

// Layers 0, 1, 15 and 16 do not predict by default: the first two, and the two behind the second Engram layer (14).
inline constexpr uint64_t kDefaultSkip = (1ULL << 0) | (1ULL << 1) | (1ULL << 15) | (1ULL << 16);

inline Config resolve_config(int world_size, const char* on, const char* k, const char* skip,
                             const char* reach = nullptr, const char* w2 = nullptr) noexcept {
    Config c{};
    if (!ds41::tp::uses_nvme_offload(world_size)) return c;
    c.enabled = (on != nullptr && on[0] != '\0') ? std::atoi(on) != 0 : world_size == 1;
    c.max_candidates = default_candidates(world_size);
    if (k != nullptr && k[0] >= '1' && k[0] <= static_cast<char>('0' + kMaxCandidates) && k[1] == '\0') {
        c.max_candidates = static_cast<uint32_t>(k[0] - '0');
    }
    uint64_t skipped = kDefaultSkip;
    if (skip != nullptr) (void)parse_layer_list(skip, skipped); // "" = skip none
    c.layers     = ((1ULL << (kLastLayer + 1)) - 1ULL) & ~skipped;
    c.two_layers = reach != nullptr && reach[0] == '2' && reach[1] == '\0';
    c.whole      = (w2 != nullptr && w2[0] != '\0') ? w2[0] == '1' && w2[1] == '\0' : world_size == 1;
    return c;
}

// DS41_OFFLOAD_DOORBELL_FIRST, a sum. 1: a decode pass asks for its cold experts before its shared expert runs. The
// router then runs alone and not in one grid with W1/W3 of the shared expert, which held the request back until all of
// that grid was done. The shared expert follows on the side stream, beside the resident experts and the wait for the
// drive. 2: it starts behind the router scores already. 4: the scores for the guess do.
// The kernels and their inputs are the same, and so are the bits. No effect at W >= 3.
inline constexpr unsigned kDoorbellFirst = 1u, kDoorbellSharedEarly = 2u, kDoorbellScoresEarly = 4u;

inline unsigned doorbell_first_from(int world_size, const char* v) noexcept {
    if (!ds41::tp::uses_nvme_offload(world_size)) return 0u;
    if (v == nullptr || v[0] == '\0') return 0u;
    const unsigned mask = (v[0] >= '0' && v[0] <= '7' && v[1] == '\0') ? static_cast<unsigned>(v[0] - '0') : 0u;
    return (mask & kDoorbellFirst) != 0u ? mask : 0u;
}

inline Config config_from_env(int world_size) noexcept {
    return resolve_config(world_size, std::getenv("DS41_OFFLOAD_ROUTER_PRED"),
                          std::getenv("DS41_OFFLOAD_ROUTER_PRED_K"), std::getenv("DS41_OFFLOAD_ROUTER_PRED_SKIP"),
                          std::getenv("DS41_OFFLOAD_ROUTER_PRED_REACH"), std::getenv("DS41_OFFLOAD_ROUTER_PRED_W2"));
}

// The order of the canonical router: higher biased score first, then the lower expert id.
DS41_ROUTER_PRED_HD constexpr bool ranks_before(float score_a, int32_t id_a, float score_b, int32_t id_b) noexcept {
    return score_a > score_b || (score_a == score_b && id_a < id_b);
}

// What a guess is worth by its place in the predicted top 6: -100 * log2(1 - hit rate). Offline the places hit
// 96, 90, 80 and 68 % of the time; 52 and 40 % for the last two follow from 71 % over all six. The sum over the rows
// of a pass is then the chance that at least one row needs the expert, and integers make it independent of the order.
DS41_ROUTER_PRED_HD constexpr uint32_t place_value(int place) noexcept {
    switch (place) {
        case 0:  return 464u;
        case 1:  return 332u;
        case 2:  return 232u;
        case 3:  return 164u;
        case 4:  return 106u;
        case 5:  return 74u;
        default: return 0u;
    }
}

// One number to compare experts by: larger value first, then the lower expert id. 0 means "no candidate".
DS41_ROUTER_PRED_HD constexpr uint32_t pack_key(uint32_t value, int32_t eid) noexcept {
    return value == 0u ? 0u : (value << 9) | static_cast<uint32_t>(kNumRoutedExperts - 1 - eid);
}
DS41_ROUTER_PRED_HD constexpr uint32_t key_eid(uint32_t key) noexcept {
    return static_cast<uint32_t>(kNumRoutedExperts - 1) - (key & 511u);
}
static_assert(kNumRoutedExperts <= 512 && uint64_t(kMaxRows) * place_value(0) < (1ULL << 23));

// ---------------------------------------------------------------------------
// Host twin of `rt_nvme_predict_next_layer_cold_kernel`
// ---------------------------------------------------------------------------
struct Prediction {
    uint32_t count = 0u;
    uint32_t eids[kMaxCandidates]{}; // cold experts of the next layer, best guess first
};

// Top 6 of one row in rank order; the same set as the canonical router gives for these scores. -1 = no valid score.
inline void row_top6(const float* raw, const float* bias, int32_t (&top)[kTopK]) noexcept {
    bool used[kNumRoutedExperts]{};
    for (int32_t& slot : top) {
        float   best = -1e30f;
        int32_t id   = 1 << 29;
        for (int32_t e = 0; e < kNumRoutedExperts; ++e) {
            const float s = raw[e] + (bias != nullptr ? bias[e] : 0.0f);
            if (!used[e] && ranks_before(s, e, best, id)) {
                best = s;
                id   = e;
            }
        }
        slot = id < kNumRoutedExperts ? id : -1;
        if (slot >= 0) used[slot] = true;
    }
}

// `raw` = [rows, 384] router scores of layer L+1 on the state of layer L. `resident(eid)` = in RAM at layer L+1.
template <class Resident>
Prediction predict_host(const float* raw, const float* bias, int rows, uint32_t max_candidates, Resident&& resident,
                        const ds41::cold_shield::Rows& shield = {}) {
    uint32_t value[kNumRoutedExperts]{};
    for (int m = 0; m < rows && m < kMaxRows; ++m) {
        if (ds41::cold_shield::is_cut(m, shield.rows, shield.live)) continue;
        int32_t top[kTopK];
        row_top6(raw + static_cast<size_t>(m) * kNumRoutedExperts, bias, top);
        for (int k = 0; k < kTopK; ++k) {
            if (top[k] >= 0) value[top[k]] += place_value(k);
        }
    }
    Prediction p{};
    while (p.count < max_candidates && p.count < kMaxCandidates) {
        uint32_t best = 0u;
        for (int32_t e = 0; e < kNumRoutedExperts; ++e) {
            const uint32_t key = pack_key(value[e], e);
            if (key > best && !resident(static_cast<uint16_t>(e))) best = key;
        }
        if (best == 0u) break;
        p.eids[p.count++] = key_eid(best);
        value[key_eid(best)] = 0u;
    }
    return p;
}

// The hint of one layer: guesses for L+1, then those for L+2 in the places that are left. `kLayer2` marks the latter
// (kTp2DoorbellLookaheadLayer2). Returns the number of entries.
inline uint32_t merge_hint(const Prediction& next, const Prediction& second, uint32_t max_candidates, uint32_t kLayer2,
                           uint32_t (&out)[kMaxCandidates]) noexcept {
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < next.count && n < max_candidates; ++i) out[n++] = next.eids[i];
    for (uint32_t i = 0u; i < second.count && n < max_candidates; ++i) out[n++] = second.eids[i] | kLayer2;
    return n;
}

} // namespace ds41::router_pred

#undef DS41_ROUTER_PRED_HD
