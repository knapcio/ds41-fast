#pragma once
// When will the prompts in the prefill queue have their first tokens?
//
// The same planner, batches and shared passes as the step of the engine (rank 0), with the time that one offloading rank needs for
// natural text (decode_share::LayerClock). It answers questions of the kind "together or one after the other", so only
// the order of the results counts: on two ranks everything is several times faster, and a short chunk costs less next to a long
// one than here. Nobody knows what arrives later, so the queue is taken as complete.
//
// Pure C++17 (no CUDA). Used by DS41_PREFIX_SPLIT (include/ds41_prefix_split.hpp).

#include "ds41_decode_share.hpp"
#include "ds41_sched.hpp"
#include "ds41_shared_prefill.hpp"
#include "ds41_tp1_layer_major.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ds41::prefill_forecast {

struct Shape {
    int chunk      = 16384; // rows of a full chunk
    int prompts    = 0;     // chunks of several prompts in one pass, below 2: none
    int own        = 0;     // chunks of one prompt in one pass, below 2: none
    bool own_tail  = false; // a short last chunk goes along (tp1_lm::plan_group)
    int short_rows = 512;   // prompts up to this length go in batches of their own
    int batch_rows = 512;   // rows of such a batch
    int max_short  = 16;    // short prompts of one turn
    PrefillOrder order;
    PrefillFairness fairness;
};

struct Prompt {
    PrefillQueueItem item;
    bool alone = false;       // its next chunk shares nothing, as behind a checkpoint
    int32_t first_chunk = 0;  // rows of that chunk if it ends earlier, as in a resumed prompt
};

// Milliseconds of a pass.
inline double pass_ms(const decode_share::PassRows& rows) noexcept {
    using Clock = decode_share::LayerClock;
    return kNumEncoderLayers * Clock::expected_ms(rows.all) +
           (rows.tail > 0 ? (kNumLayers - kNumEncoderLayers) * Clock::expected_ms(rows.tail) : 0.0);
}
// One short chunk alone, up to the first token.
inline double short_ms(int rows) noexcept {
    decode_share::PassRows p;
    p.add(rows, 0);
    return pass_ms(p);
}

class Queue {
public:
    Queue(const Shape& shape, std::vector<Prompt> prompts) : s_(shape), q_(std::move(prompts)) {}

    // on_token(id, ms): this prompt has its first token. It may call add().
    template <class OnToken>
    void run(OnToken&& on_token) {
        while (!q_.empty()) {
            std::vector<PrefillQueueItem> items;
            for (const Prompt& p : q_) items.push_back(p.item);
            const auto plan = plan_interleaved_prefill(items, s_.chunk, s_.short_rows, s_.max_short, &s_.fairness, s_.order);
            if (plan.empty()) return;
            for (Prompt& p : q_) ++p.item.wait_turns;
            if (plan[0].is_short) {
                std::vector<uint8_t> solo;
                for (const auto& sl : plan) solo.push_back(at(sl.request_id)->alone ? 1u : 0u);
                for (const auto& g : group_prefill_slices(plan, s_.chunk, true, s_.batch_rows, s_.short_rows, &solo)) {
                    std::vector<uint64_t> ids;
                    for (size_t i = g.start_idx; i < g.start_idx + g.count; ++i) ids.push_back(plan[i].request_id);
                    pass(ids, on_token);
                }
                continue;
            }
            const uint64_t id = plan[0].request_id;
            auto together = s_.prompts < 2 ? std::vector<uint64_t>{}
                : shared_prefill::pick_prompts(items, id, s_.prompts, s_.chunk, s_.short_rows, s_.fairness, s_.order,
                                               [&](uint64_t i) { return !at(i)->alone; });
            const Prompt& p = *at(id);
            const int left = p.item.remaining_tokens, chunks = (left + s_.chunk - 1) / s_.chunk;
            if (static_cast<int>(together.size()) > std::max(1, std::min(chunks, s_.own))) {
                pass(together, on_token);
            } else {
                const int own = p.alone ? 0 : tp1_lm::plan_group(left, s_.chunk, s_.own, s_.own_tail).rows();
                pass({id}, on_token, own > 0 ? own : plan[0].chunk_tokens);
            }
        }
    }
    // `p` goes on with its last `rows` rows, behind something cached.
    void add(Prompt p, int32_t rows, int32_t first_chunk) {
        p.item.remaining_tokens = rows;
        p.alone = true;
        p.first_chunk = first_chunk;
        q_.push_back(p);
    }
    double now_ms() const noexcept { return now_; }

private:
    std::vector<Prompt>::iterator at(uint64_t id) {
        return std::find_if(q_.begin(), q_.end(), [id](const Prompt& p) { return p.item.request_id == id; });
    }
    // One pass with the next chunk of each of these prompts, or with `rows` rows of the only one.
    template <class OnToken>
    void pass(const std::vector<uint64_t>& ids, OnToken&& on_token, int rows = 0) {
        decode_share::PassRows sum;
        std::vector<uint64_t> done;
        for (const uint64_t id : ids) {
            Prompt& p = *at(id);
            const int n = std::min(p.item.remaining_tokens, p.first_chunk > 0 ? p.first_chunk : rows > 0 ? rows : s_.chunk);
            p.item.remaining_tokens -= n;
            if (p.item.place_tokens > 0) p.item.place_tokens -= n;
            if (p.item.unblock_tokens > 0) p.item.unblock_tokens = std::max(1, p.item.unblock_tokens - n);
            p.item.wait_turns = 0;
            p.alone = false;
            p.first_chunk = 0;
            sum.add(n, p.item.remaining_tokens);
            if (p.item.remaining_tokens == 0) done.push_back(id);
        }
        now_ += pass_ms(sum);
        for (const uint64_t id : done) q_.erase(at(id));
        for (const uint64_t id : done) on_token(id, now_);
    }

    Shape s_;
    std::vector<Prompt> q_;
    double now_ = 0.0;
};

} // namespace ds41::prefill_forecast
