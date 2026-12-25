#pragma once
// DS41_TP2_IDLE_LOAD: experts that short prompts usually need, read while no request runs (one node).
//
// A short prompt waits for the drive: at 150 tokens about half of the experts that it needs are not in RAM. What is in
// RAM is what the last answer used. While the server has nothing to do, a few slots per layer go to the experts that
// recent short prompts had in common. Only those experts leave that the eviction rule would drop next anyway, so an
// answer that goes on with the same text finds nearly all of its experts where they were.
//
// Residency decides where the bytes of an expert are read from, never what they are.
//
// Plain C++17: src/runtime/26d_tp2_idle_load.cuh and the host tests run the same plan.

#include "ds41_tp2_expert_cache.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <vector>

namespace ds41::tp2_idle {

inline constexpr uint32_t kPerLayer   = 16u;   // experts per layer and pause: 11 GB in all, about a second
inline constexpr uint32_t kLimit      = 64u;
inline constexpr uint32_t kPiece      = 8u;    // experts per call, about 12 ms of reading (an estimate, not a limit)
inline constexpr uint32_t kWorstTimes = 3u;    // only the kWorstTimes * per_layer experts that would go next may leave
inline constexpr uint32_t kPauseMs    = 1000u; // without any pass before the first read
inline constexpr int      kMaxRows    = 1024;  // a longer prompt uses nearly all experts and says nothing about short ones

// 0 off, 1 on with kPerLayer (default), 2 to kLimit sets the number. One node only: two would have to decide alike.
inline constexpr uint32_t kPerLayerDefault = kPerLayer;

inline uint32_t parse_per_layer(const char* v, int world_size) noexcept {
    if (world_size != 1) return 0u;
    if (!v || v[0] == '\0') return kPerLayerDefault;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (*end != '\0' || n < 0) return kPerLayerDefault;
    return n == 1 ? kPerLayer : static_cast<uint32_t>(std::min<long>(n, static_cast<long>(kLimit)));
}

class IdleLoad {
public:
    using Values = std::array<uint32_t, tp2::kNumExperts>;

    // `stream_slots`: a piece is read as a whole before any copy, so it has to fit into the stream.
    void init(uint32_t per_layer, uint32_t stream_slots = kPiece) noexcept {
        *this = IdleLoad{};
        per_layer_ = per_layer;
        piece_     = std::max(1u, std::min(kPiece, stream_slots));
    }
    bool     on() const noexcept { return per_layer_ > 0u; }
    uint32_t per_layer() const noexcept { return per_layer_; }

    // One layer of a prompt pass. The value of an expert is the share of the recent short prompts that used it: a
    // prompt counts half after twelve others.
    void note_prompt(uint32_t layer, const bool* active, int rows) noexcept {
        if (!on() || layer >= tp2::kNumLayers || rows > kMaxRows) return;
        for (uint32_t e = 0u; e < tp2::kNumExperts; ++e) {
            uint32_t& v = values_[layer][e];
            v = v - ((v * kLoss) >> 10u) + (active[e] ? kLoss * 64u : 0u);
        }
        seen_ = true;
    }
    const Values& values(uint32_t layer) const noexcept { return values_[layer]; }

    // A new request waits until the call that runs has ended. A read that hangs ends at the timeout of the ring, 15 s.
    //
    // Milliseconds until the next call, 0 = load now. `passes` changes with every forward pass, so each pause loads once.
    uint32_t wait_ms(uint64_t passes, uint64_t now_ns) noexcept {
        if (passes != passes_) {
            passes_ = passes;
            since_  = now_ns;
            layer_  = seen_ ? 0u : tp2::kNumLayers;
            left_   = per_layer_;
        }
        if (done()) return kPauseMs;
        const uint64_t ms = (now_ns - since_) / 1000000ULL;
        return ms >= kPauseMs ? 0u : kPauseMs - static_cast<uint32_t>(ms);
    }

    bool     done() const noexcept { return layer_ >= tp2::kNumLayers; }
    uint32_t layer() const noexcept { return layer_; }
    uint32_t piece() const noexcept { return std::min(piece_, left_); }
    uint32_t worst() const noexcept { return kWorstTimes * per_layer_; }

    // The current piece had `n` experts. Fewer than piece() means that the layer has no more.
    void loaded(uint32_t n) noexcept {
        const bool more = n >= piece() && n < left_;
        left_ = more ? left_ - n : per_layer_;
        if (!more) ++layer_;
    }

private:
    static constexpr uint32_t kLoss = 57u; // of 1024 per prompt

    std::array<Values, tp2::kNumLayers> values_{};
    uint32_t per_layer_ = 0u;
    uint32_t piece_     = kPiece;
    uint32_t layer_     = tp2::kNumLayers;
    uint32_t left_      = 0u;
    uint64_t passes_    = 0ULL;
    uint64_t since_     = 0ULL;
    bool     seen_      = false; // a short prompt has run
};

// The next piece of this pause: experts of one layer, in ascending order, `need` the same as numbers. Nothing if the
// pause has no more. False if there is no memory for the plan. Nothing has moved then.
template <typename Proxy>
bool plan_piece(Proxy& proxy, IdleLoad& load, uint32_t& layer, std::vector<tp2::PrefillAdmitEntry>& plan,
                std::vector<uint16_t>& need) {
    plan.clear();
    need.clear();
    try {
        for (; plan.empty() && !load.done(); load.loaded(static_cast<uint32_t>(plan.size()))) {
            layer = load.layer();
            proxy.plan_idle_load(layer, load.values(layer), load.worst(), load.piece(), plan);
        }
        std::sort(plan.begin(), plan.end(), [](const auto& a, const auto& b) noexcept { return a.expert_id < b.expert_id; });
        for (const auto& p : plan) need.push_back(p.expert_id);
    } catch (const std::bad_alloc&) {
        plan.clear();
        return false;
    }
    return true;
}

} // namespace ds41::tp2_idle
