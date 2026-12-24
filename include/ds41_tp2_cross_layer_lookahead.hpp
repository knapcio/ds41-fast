#pragma once

// ============================================================================
// include/ds41_tp2_cross_layer_lookahead.hpp — next-layer expert prediction from
//   past requests for the NVMe proxy (`DS41_TP2_LOOKAHEAD_MAX`).
//
// After the proxy has served layer L it asks this predictor which experts layer
// L+1 is likely to miss, and reads the W1/W3 half of those into probation memory
// while the drive is idle. A right guess removes that half from the critical
// path of L+1; a wrong one costs a read (6 MiB on two nodes) that nobody waits for.
//
// The reads go through the one read-ahead lane of the proxy. The real router of
// L+1 (`ds41_nvme_router_pred.hpp`) is its other source of guesses. Only one of the
// two is on.
//
// Why a guess has to earn its read: replayed on recorded routes at the default
// capacity, "always read the best four" is right 4-6% of the time and would add
// about 20 MiB of useless reads per layer. The confident tail of the same guesses
// is right 30-70% of the time. So every guess is scored against the next request
// whether or not it was read, and a guess is read only while guesses of the same
// confidence have been right often enough (`kMinPrecision`).
//
// Determinism: predictions are a pure integer function of the served requests, so
// both ranks predict the same experts. They only decide what is read early. The
// cache directory is `const` here: admission, eviction and LFU state never see a
// prediction, and neither do the computed values.
// ============================================================================

#include "ds41_tp2_expert_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::tp2 {

inline constexpr uint32_t kLookaheadMaxExperts     = 4u; // Reads per layer planned from history
inline constexpr uint32_t kLookaheadDefaultExperts = 4u;

// Slots for that many guesses per layer: the GPU may still read those of layer L while the ones for L+1 come in.
constexpr uint32_t probation_slots_for(uint32_t max_guesses) noexcept { return 2u * max_guesses; }

// `DS41_TP2_LOOKAHEAD_MAX`: most experts read ahead per layer, 0 = off. Mode A only: Mode B reads straight into the
// resident slots. One node guesses with the real router by default, so there this source is opt-in.
inline uint32_t resolve_lookahead_max(const char* env, bool is_mode_a, int world_size) noexcept {
    if (!is_mode_a) return 0u;
    const uint32_t fallback = world_size == 2 ? kLookaheadDefaultExperts : 0u;
    if (!env || env[0] == '\0') return fallback;
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v < 0L) return fallback;
    return static_cast<uint32_t>(std::min<long>(v, static_cast<long>(kLookaheadMaxExperts)));
}

// ============================================================================
// Next-layer edges: for every (layer, expert), up to four experts of the next
// layer with an estimate of P(edge target active | expert active), in 1/128.
// ============================================================================
struct alignas(64) NextLayerEdges {
    static constexpr uint32_t kPerExpert   = 4u;
    static constexpr uint16_t kEmpty       = 0xFFFFu;
    static constexpr uint32_t kWeightShift = 9u;     // Low 9 bits: expert id
    static constexpr uint32_t kWeightMax   = 127u;
    static constexpr uint32_t kWeightNew   = 16u;    // First estimate of a new edge: 1/8
    static constexpr uint32_t kWeightWeak  = 13u;    // Below 1/10 an edge gives way to a new one

    uint16_t edge[kNumLayers][kNumExperts][kPerExpert];

    static constexpr uint16_t pack(uint16_t eid, uint32_t weight) noexcept {
        return static_cast<uint16_t>((std::min<uint32_t>(weight, kWeightMax) << kWeightShift) | eid);
    }
    static constexpr uint16_t eid_of(uint16_t e) noexcept { return static_cast<uint16_t>(e & 0x1FFu); }
    static constexpr uint32_t weight_of(uint16_t e) noexcept { return static_cast<uint32_t>(e) >> kWeightShift; }

    void clear() noexcept { std::memset(edge, 0xFF, sizeof(edge)); }

    // `src` was active in `layer`; `active` / `cold` are the next layer's active experts and the misses among them.
    // Only misses open an edge (an expert that is always resident needs no prediction), but every use counts.
    void learn(uint32_t layer, uint16_t src, const uint64_t active[kBitmapWords],
               const uint16_t* cold, uint32_t num_cold) noexcept {
        uint16_t* row = edge[layer][src];
        for (uint32_t k = 0u; k < kPerExpert; ++k) {
            if (row[k] == kEmpty) continue;
            const uint16_t e = eid_of(row[k]);
            const uint32_t w = weight_of(row[k]);
            const bool used  = ((active[e >> 6u] >> (e & 63u)) & 1ULL) != 0ULL;
            row[k] = pack(e, used ? w + (kWeightMax - w + 8u) / 16u : w - (w + 15u) / 16u);
        }
        for (uint32_t c = 0u; c < num_cold; ++c) {
            uint32_t weakest = 0u;
            bool known = false;
            for (uint32_t k = 0u; k < kPerExpert && !known; ++k) {
                known = row[k] != kEmpty && eid_of(row[k]) == cold[c];
                if (strength(row[k]) < strength(row[weakest])) weakest = k;
            }
            if (!known && strength(row[weakest]) <= kWeightWeak) row[weakest] = pack(cold[c], kWeightNew);
        }
    }

private:
    static constexpr uint32_t strength(uint16_t e) noexcept { return e == kEmpty ? 0u : weight_of(e) + 1u; }
};

static_assert(kNumExperts <= 0x1FFu, "Edge entries hold 9-bit expert ids");
static_assert(sizeof(NextLayerEdges) == 122880u);

// What the proxy reads ahead for one layer, from either source.
struct LookaheadPlan {
    static constexpr uint32_t kCapacity = 6u; // The widest doorbell hint
    uint32_t layer = 0u;
    uint32_t count = 0u;
    std::array<uint16_t, kCapacity> eids{};  // Most confident first
    std::array<uint8_t, kCapacity>  later{}; // 1 = the expert is of `layer` + 1; those come last
};
static_assert(kLookaheadMaxExperts <= LookaheadPlan::kCapacity);

struct LookaheadPredictorStats {
    uint64_t guesses       = 0ULL; // Every scored guess, read or not
    uint64_t guesses_right = 0ULL;
    uint64_t planned       = 0ULL; // Guesses good enough to read
    uint64_t planned_right = 0ULL;
};

// Owned by the proxy thread; not thread-safe.
class Tp2NextLayerPredictor {
public:
    static constexpr uint32_t kConfidenceBins = 16u;
    static constexpr uint32_t kOne            = 1u << 16u;
    // A needed W1/W3 read saves about 0.55 ms. A useless one costs about a fifth of that: the wait for a read
    // in flight when the next request comes, plus the memory bandwidth it takes from the GPU. Both are
    // estimates from drive bandwidth, not measurements.
    static constexpr uint32_t kMinPrecision   = kOne / 5u;
    static constexpr uint32_t kRateShift      = 6u; // Hit rate per confidence bin: average over about 64 guesses

    Tp2NextLayerPredictor() { reset(); }

    void reset() noexcept {
        edges_.clear();
        hit_rate_.fill(0u); // Nothing is read until guesses have proved themselves
        num_guesses_ = 0u;
        num_prev_    = 0u;
        prev_layer_  = kNumLayers;
        stats_       = LookaheadPredictorStats{};
    }

    // One served request: `active` are the experts of `layer`, `cold` those that were not resident when it came.
    // Scores the last guesses, learns, and returns what to read ahead for `layer + 1` (possibly nothing).
    LookaheadPlan on_request(uint32_t layer, const uint64_t active[kBitmapWords],
                             const uint16_t* cold, uint32_t num_cold,
                             const Tp2ExpertCacheDir& cache, uint32_t max_experts) noexcept {
        LookaheadPlan plan{};
        if (layer >= kNumLayers) return plan;
        if (prev_layer_ + 1u == layer) {
            score_guesses(cold, num_cold);
            for (uint32_t i = 0u; i < num_prev_; ++i) edges_.learn(prev_layer_, prev_[i], active, cold, num_cold);
        }
        num_guesses_ = 0u;
        prev_layer_  = layer;
        num_prev_    = 0u;
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            if (((active[e >> 6u] >> (e & 63u)) & 1ULL) != 0ULL) prev_[num_prev_++] = static_cast<uint16_t>(e);
        }
        if (layer + 1u >= kNumLayers) return plan;

        guess_next_layer(layer, cache);
        plan.layer = layer + 1u;
        const uint32_t cap = std::min<uint32_t>(max_experts, kLookaheadMaxExperts);
        for (uint32_t i = 0u; i < num_guesses_; ++i) {
            guesses_[i].planned = plan.count < cap && hit_rate_[bin_of(guesses_[i].confidence)] >= kMinPrecision;
            if (guesses_[i].planned) plan.eids[plan.count++] = guesses_[i].eid;
        }
        return plan;
    }

    const LookaheadPredictorStats& stats() const noexcept { return stats_; }

private:
    struct Guess {
        uint16_t eid        = kInvalidExpert;
        uint32_t confidence = 0u; // In 1/65536
        bool     planned    = false;
    };

    static constexpr uint32_t bin_of(uint32_t confidence) noexcept {
        return std::min<uint32_t>(confidence / (kOne / kConfidenceBins), kConfidenceBins - 1u);
    }

    void score_guesses(const uint16_t* cold, uint32_t num_cold) noexcept {
        for (uint32_t i = 0u; i < num_guesses_; ++i) {
            const Guess& g   = guesses_[i];
            const bool right = std::find(cold, cold + num_cold, g.eid) != cold + num_cold;
            uint32_t& rate   = hit_rate_[bin_of(g.confidence)];
            if (right) rate += (kOne - rate) >> kRateShift;
            else       rate -= rate >> kRateShift;
            ++stats_.guesses;
            stats_.guesses_right += right ? 1u : 0u;
            stats_.planned       += g.planned ? 1u : 0u;
            stats_.planned_right += (g.planned && right) ? 1u : 0u;
        }
    }

    // Confidence of target e: 1 - product over active experts of (1 - edge weight). Keeps the best
    // `kLookaheadMaxExperts` non-resident targets, most confident first, ties to the lower expert id.
    void guess_next_layer(uint32_t layer, const Tp2ExpertCacheDir& cache) noexcept {
        std::array<uint32_t, kNumExperts> miss;
        miss.fill(kOne);
        for (uint32_t i = 0u; i < num_prev_; ++i) {
            for (const uint16_t e : edges_.edge[layer][prev_[i]]) {
                if (e == NextLayerEdges::kEmpty) continue;
                uint32_t& m = miss[NextLayerEdges::eid_of(e)];
                m = (m * (128u - NextLayerEdges::weight_of(e))) >> 7u;
            }
        }
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const uint32_t confidence = kOne - miss[e];
            if (confidence == 0u || cache.is_expert_resident(layer + 1u, static_cast<uint16_t>(e))) continue;
            uint32_t pos = num_guesses_;
            while (pos > 0u && guesses_[pos - 1u].confidence < confidence) --pos;
            if (pos >= kLookaheadMaxExperts) continue;
            num_guesses_ = std::min<uint32_t>(num_guesses_ + 1u, kLookaheadMaxExperts);
            for (uint32_t k = num_guesses_ - 1u; k > pos; --k) guesses_[k] = guesses_[k - 1u];
            guesses_[pos] = Guess{static_cast<uint16_t>(e), confidence, false};
        }
    }

    NextLayerEdges                          edges_;
    std::array<uint32_t, kConfidenceBins>   hit_rate_{};
    std::array<Guess, kLookaheadMaxExperts> guesses_{};
    std::array<uint16_t, kNumExperts>       prev_{}; // Active experts of `prev_layer_`
    uint32_t                                num_guesses_ = 0u;
    uint32_t                                num_prev_    = 0u;
    uint32_t                                prev_layer_  = kNumLayers;
    LookaheadPredictorStats                 stats_{};
};

} // namespace ds41::tp2
