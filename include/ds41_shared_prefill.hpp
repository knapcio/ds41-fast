#pragma once
// One or two offloading ranks: prefill chunks of several waiting prompts with one pass over the experts.
//
// One after the other, every prompt reads the same cold experts of L0..L39 from the NVMe again. Here every chunk (a
// part) is an ordinary forward_tokens() on its own stack that stops in front of the routed experts of each layer. When
// all parts stand in front of the same layer, one wave sweep (Ds41Tp4Runtime::run_tp2_prefill_wave_sweep) computes the
// routed experts of all of them, and the parts go on. A part keeps its rows, its kernels, its place in the order and its
// own buffers, so its bits are those of a run on its own.
//
// The buffers that a part needs while the others run are borrowed from the resident expert slots of L20..L39, as for
// the layer-major encoder of one rank (ds41_tp1_layer_major.hpp).
//
// Plain C++17: the engine, the runtime and tests/test_shared_prefill_host.cpp use the same plan and the same order.

#include "ds41_sched.hpp"
#include "ds41_tp1_layer_major.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41::shared_prefill {

inline constexpr int kMaxParts = tp1_lm::kMaxSubchunks;
// Shorter chunks run the kernels for up to 1,024 rows. Such prompts already go together in one batch.
inline constexpr int kMinRows = 1025;
// The first layer that lends resident slots. The encoder has the reads that the pass saves, so it keeps its slots.
inline constexpr int kFirstLender = kNumEncoderLayers;
// The lowest bit of a cut mask, prefill_slice::kMinCutLayer.
inline constexpr int kMinCut = 2;

// DS41_PREFILL_SHARED: the most chunks of one pass, 2..8, 0 = off. Unset: 4 on one rank, where a prompt waits for the
// drive most of the time. Two ranks keep twice the experts in memory, and there the first tokens came later on average.
// Three and four ranks hold all experts in memory.
inline int max_parts(int world_size, const char* v) noexcept {
    if (world_size < 1 || world_size > 2) return 0;
    if (!v || v[0] == '\0') return world_size == 1 ? 4 : 0;
    const int n = std::atoi(v);
    return n < 2 ? 0 : std::min(n, kMaxParts);
}
inline int max_parts_from_env(int world_size) noexcept {
    return max_parts(world_size, std::getenv("DS41_PREFILL_SHARED"));
}

// ---------------------------------------------------------------------------------------------------------------------
// Which prompts run together

// `leader`, the long prompt that the scheduler has chosen, then those that it would choose after it, at most
// `max_parts`. Each gives its next chunk, which ends where the prompt alone ends it, because the kernels depend on the
// row count. Nobody overtakes: the first prompt with too few rows or !can_share(request_id) ends the list.
template <class CanShare>
std::vector<uint64_t> pick_prompts(std::vector<PrefillQueueItem> queue, uint64_t leader, int max_parts, int chunk_rows,
                                   int short_rows, PrefillFairness fairness, const PrefillOrder& order,
                                   CanShare&& can_share) {
    std::vector<uint64_t> picked;
    bool picked_ultralong = false;
    // Short prompts take turns with the long ones, in a batch of their own.
    queue.erase(std::remove_if(queue.begin(), queue.end(), [&](const PrefillQueueItem& q) {
        return q.total_tokens <= short_rows;
    }), queue.end());
    for (uint64_t id = leader;;) {
        const auto at = std::find_if(queue.begin(), queue.end(), [id](const auto& q) { return q.request_id == id; });
        if (at == queue.end() || at->remaining_tokens < kMinRows || !can_share(id)) break;
        const bool is_ul = ultralong::is_ultralong(at->total_tokens);
        // Preserve the 1-active->256K cap across shared-pass iterations: erasing the leader must not
        // pull peer >256K prompts into the same shared pass.
        if (is_ul && picked_ultralong) break;
        if (is_ul) picked_ultralong = true;
        queue.erase(at);
        picked.push_back(id);
        if (static_cast<int>(picked.size()) >= max_parts) break;
        const auto plan = plan_interleaved_prefill(queue, chunk_rows, short_rows, /*max_short=*/0, &fairness, order);
        if (plan.empty()) break;
        id = plan.back().request_id;
    }
    return picked;
}

// ---------------------------------------------------------------------------------------------------------------------
// When a running reply gets its turn

// The stop `layers` layers behind `layer`, as one bit of a cut mask, 0 = none before the end. In front of the encoder
// layers bit l is layer l. From the stop at L20 on bit l is layer 20 + l: the decoder tails of the `tails` prompts that end
// in this pass.
inline uint32_t cut_at(int layer, int layers, int tails) noexcept {
    const bool in_tail = layer >= kNumEncoderLayers;
    const int  to = std::max(kMinCut, (in_tail ? layer - kNumEncoderLayers : layer) + std::max(1, layers));
    if (to < kNumEncoderLayers) return 1u << to;
    return in_tail || tails == 0 ? 0u : 1u << kNumEncoderLayers;
}

// The next stop of a pass that stands in front of `layer`.
// `chunk_layers` is the number of layers that one full chunk alone computes between two stops, so that a piece of a pass
// has no more work than a piece today, and less to read. The tail of one prompt has always been one piece.
inline uint32_t next_cut(int layer, int rows, int tails, int full_chunk_rows, int chunk_layers) noexcept {
    if (rows <= 0) return 0u;
    return cut_at(layer, layer >= kNumEncoderLayers
                             ? (kNumLayers - kNumEncoderLayers) / std::max(1, tails)
                             : static_cast<int>(static_cast<int64_t>(chunk_layers) * full_chunk_rows / rows), tails);
}

// ---------------------------------------------------------------------------------------------------------------------
// The loan

enum class LoanResult {
    Taken,
    Declined, // nothing has changed on any rank: the chunks run one after the other
    Failed,   // the ranks may differ now, stop
};

// Lending evicts experts, and both ranks must keep the same ones. So a rank only plans at first, then all of them compare
// `tag` (tp1_lm::agreement_tag, with the slots of every layer), and nobody lends before all have the same plan.
//   vote(bool planned, uint64_t tag)   .transport_ok, .accepted = all ranks have planned the same
//   bool lend()                        false: nothing has changed on this rank
template <class Vote, class Lend>
LoanResult take_loan(int ranks, bool planned, uint64_t tag, Vote&& vote, Lend&& lend) {
    const auto all = vote(planned, tag);
    if (!all.transport_ok) return LoanResult::Failed;
    if (!planned || !all.accepted) return LoanResult::Declined;
    if (lend()) return LoanResult::Taken;
    return ranks > 1 ? LoanResult::Failed : LoanResult::Declined; // another rank has lent its slots
}

// The way back: the `n` chunks one after the other, each with bool run(int s). The cut mask in `cuts` belongs to the pass.
// A chunk alone would stop at it too, but the check that its live rows can be parked was never made for it. So it is empty
// until all chunks have run.
// A chunk with stops creates its events when it has none, and then asks the other rank whether it could too. One rank may
// have created them for this pass and the other not, so void drop_events() first leaves both without.
template <class DropEvents, class Run>
bool one_by_one(const uint32_t*& cuts, int n, DropEvents&& drop_events, Run&& run) {
    static constexpr uint32_t kNoCuts = 0u;
    struct Restore {
        const uint32_t*& at;
        const uint32_t*  was;
        ~Restore() { at = was; }
    } restore{cuts, cuts};
    if (cuts != nullptr) cuts = &kNoCuts;
    drop_events();
    for (int s = 0; s < n; ++s) {
        if (!run(s)) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Order of the launches
//
// Ops: rows live in the caller.
//   bool run(int s)               part s up to the routed experts of its next layer, or to its end
//   int  layer(int s)             the layer whose routed experts part s waits for, INT_MAX when it has finished
//   bool sweep(int l, const std::vector<int>& parts)   the routed experts of layer l for these parts
//   bool between(int l)           all parts that still run have the experts of the layers below l
template <class Ops>
bool run_pass(Ops& ops, int n) {
    for (int s = 0; s < n; ++s) {
        if (!ops.run(s)) return false;
    }
    for (;;) {
        int l = INT_MAX;
        for (int s = 0; s < n; ++s) l = std::min(l, ops.layer(s));
        if (l == INT_MAX) return true;
        std::vector<int> parts;
        for (int s = 0; s < n; ++s) {
            if (ops.layer(s) == l) parts.push_back(s);
        }
        if (!ops.sweep(l, parts) || !ops.between(l + 1)) return false;
        for (const int s : parts) {
            if (!ops.run(s)) return false;
        }
    }
}

} // namespace ds41::shared_prefill
