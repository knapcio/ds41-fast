#pragma once
// ============================================================================
// include/ds41_prefix_split.hpp: one checkpoint for the shared beginning of new conversations
// (DS41_PREFIX_SPLIT, default 0; one or two ranks).
//
// A cached prompt has exact state only at its own end. A new conversation with the same system prompt and tools
// leaves it before that end, so it can use the cached KV only through DS41_PREFIX_RESUME, which computes at least
// 5,100 rows again. A shared beginning of 1K tokens gives nothing at all.
//
// With 1, the second prompt that shares such a beginning makes the engine prefill the beginning as a prompt of its
// own: an internal request, admitted right before the real one. When its prefill ends, its slot is parked with an
// ordinary prompt-end checkpoint. The real request holds until then, and continues from the checkpoint like a
// follow-up turn, and so does every later conversation. Nothing else is new: no kernel, no command between the
// ranks, no exactness rule. The continuation has to pass checkpoint_gate() (include/ds41_prefix_resume.hpp).
//
// The price is one more short forward for the request that triggers it. So the beginning must be long enough, the
// rest short enough, and a text whose checkpoint was evicted unused does not get another one soon (Ledger).
//
// Pure C++17 (no CUDA). Rank 0 only: workers see an ordinary prompt and an ordinary adoption.
// ============================================================================

#include "ds41_prefill_forecast.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_sched.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ds41::prefix_split {

inline constexpr int32_t kUserTurnToken = 128803; // starts a user turn in the prompt format of the model

// DS41_PREFIX_SPLIT: only "1" turns it on, and only on one or two ranks.
inline bool enabled_from_env(int world) noexcept {
    const char* e = std::getenv("DS41_PREFIX_SPLIT");
    return world >= 1 && world <= 2 && e != nullptr && std::strcmp(e, "1") == 0;
}

// Shortest beginning worth its own prefill: a prompt end below 512 tokens gets no copied checkpoint. From there on it pays. The
// first token of a prompt behind 600 stored tokens takes 0.16 instead of 1.1 s on two nodes and 0.7 instead of 7.3 s on one.
// The conversation that has it computed pays about 0.5 s on two nodes.
inline constexpr int32_t kCheckpointMinTokens = 512;
// Longest rest: one short chunk (DS41_PREFIX_MICRO_CONT), or as long as the beginning. A longer chunk behind a cached
// beginning runs alone. So where cold prompts share a pass over the experts, only the short one is sure to be faster.
inline constexpr int32_t max_rest(int32_t cut, bool short_only = false) noexcept {
    return short_only ? ds41::prefix_resume::kBinvSmallMaxM : std::max(cut, ds41::prefix_resume::kBinvSmallMaxM);
}

// Internal requests have ids that no client can use: submit refuses them from outside.
inline constexpr uint64_t kInternalIdBase = 0xD541ULL << 48;
inline constexpr bool is_internal(uint64_t request_id) noexcept { return (request_id >> 48) == (kInternalIdBase >> 48); }

// Where to cut a prompt of `len` tokens that shares its first `common` tokens with another one. The first words of two
// questions are often the same, and a checkpoint behind them would serve nobody else. So the cut is the start of the
// last user turn in the common part, or its end if no user turn starts there. 0: no cut.
inline int32_t cut_point(const int32_t* prompt, int32_t len, int32_t common, int32_t min_len) noexcept {
    const int32_t limit = std::min(common, len - 1);
    if (prompt == nullptr || limit < min_len) return 0;
    for (int32_t i = limit - 1; i > 0; --i) {
        if (prompt[i] == kUserTurnToken) return i >= min_len ? i : 0;
    }
    return limit;
}

// Is a checkpoint at `cut` better than what the request can reuse now (`reuse` tokens from the start)?
inline constexpr bool worth(int32_t cut, int32_t len, int32_t reuse, int32_t min_len, bool short_only = false) noexcept {
    return cut >= std::max(min_len, kCheckpointMinTokens) && len > cut && len - cut <= max_rest(cut, short_only) &&
           cut - std::max(0, reuse) >= min_len;
}

// May a prompt of `len` tokens continue from the end of its own first `cut` tokens, prefilled alone?
inline bool continuation_allowed(int32_t cut, int32_t len, int32_t chunk, const ds41::prefix_resume::DispatchThresholds& th) noexcept {
    if (chunk <= 0) return false;
    ds41::prefix_resume::Provenance prov;
    for (int32_t pos = 0; pos < cut; pos += chunk) {
        prov.observe_prefill_chunk(pos, std::min(chunk, cut - pos), cut, chunk, th, true);
    }
    return ds41::prefix_resume::checkpoint_gate(0, cut, len, chunk, prov, th, true).allowed();
}

// Identity of a beginning, for the ledger only: a collision costs time, never a wrong reuse.
inline uint64_t key_of(const int32_t* tokens, int32_t n, uint64_t namespace_id, uint64_t salt_id) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&h](uint64_t v) { h = (h ^ v) * 0x100000001b3ULL; h ^= h >> 29; };
    mix(namespace_id);
    mix(salt_id);
    mix(static_cast<uint64_t>(n));
    for (int32_t i = 0; i < n; ++i) mix(static_cast<uint32_t>(tokens[i]));
    return h != 0u ? h : 1u;
}

// Beginnings that got a checkpoint. If it is gone, the same text gets another one if later requests used the last one, or
// after some requests went without. Otherwise a full cache would compute it again for each of them.
class Ledger {
public:
    static constexpr int kUsesToRepeat = 2;
    static constexpr int kSkipsToRetry = 8;
    static constexpr size_t kMaxEntries = 256;

    // Asked once per request that would use a new checkpoint.
    bool ask(uint64_t key) noexcept {
        Entry* e = find(key);
        return e == nullptr || e->uses >= kUsesToRepeat || e->skips++ >= kSkipsToRetry;
    }
    // The request that asked for the checkpoint uses it too, and that does not count.
    void created(uint64_t key) {
        if (Entry* e = find(key)) { *e = {key, -1, 0}; return; }
        if (entries_.size() >= kMaxEntries) entries_.erase(entries_.begin()); // the oldest
        entries_.push_back({key, -1, 0});
    }
    void used(uint64_t key) noexcept {
        if (Entry* e = find(key)) ++e->uses;
    }
    // Its prefill was given up because nobody waited for it any more: that says nothing about the text.
    void forget(uint64_t key) noexcept {
        entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [key](const Entry& e) { return e.key == key; }),
                       entries_.end());
    }
    size_t size() const noexcept { return entries_.size(); }

private:
    struct Entry { uint64_t key; int uses; int skips; };
    const Entry* find(uint64_t key) const noexcept {
        for (const Entry& e : entries_) if (e.key == key) return &e;
        return nullptr;
    }
    Entry* find(uint64_t key) noexcept { return const_cast<Entry*>(static_cast<const Ledger*>(this)->find(key)); }
    std::vector<Entry> entries_;
};

// The internal request `id` with this prompt, as a leader for the request `prompt`. It has to be a strict beginning of it.
struct Leader {
    uint64_t request_id = 0;
    uint64_t serial = 0;
    const int32_t* tokens = nullptr;
    int32_t len = 0;
    int32_t prefill_done = 0;
    int32_t slot_id = -1;
    bool    usable = false; // same namespace and salt, and it will leave a checkpoint
};
// The longest usable leader that is worth waiting for, or -1.
inline int pick_leader(const std::vector<Leader>& leaders, const int32_t* prompt, int32_t len, int32_t reuse, int32_t min_len,
                       bool short_only = false) noexcept {
    int best = -1;
    for (size_t i = 0; i < leaders.size(); ++i) {
        const Leader& l = leaders[i];
        if (!l.usable || !worth(l.len, len, reuse, min_len, short_only) || !std::equal(l.tokens, l.tokens + l.len, prompt)) continue;
        if (best < 0 || l.len > leaders[static_cast<size_t>(best)].len) best = static_cast<int>(i);
    }
    return best;
}

// ---------------------------------------------------------------------------------------------------------------------
// Waiting for a shared beginning

// A request as these rules see it.
struct Party {
    uint64_t serial = 0;    // admission
    uint64_t leader = 0;    // the internal request that it waits for, 0 = none
    bool internal = false;
    bool cancelled = false;
    bool faulted = false;
    bool suspended = false; // its chunk stands between two layers and still owns the slot
};
inline bool waits_for(const Party& q, uint64_t leader) noexcept {
    return q.leader == leader && !q.cancelled && !q.faulted;
}
// May a prompt that is queued already wait for a new internal request? Not if it has computed something.
inline bool may_start_waiting(const Party& q, int32_t prefill_done) noexcept {
    return !q.internal && q.leader == 0u && !q.cancelled && !q.faulted && !q.suspended && prefill_done == 0;
}
// An internal request can wait for a running prompt too (DS41_PREFIX_INFLIGHT_SHARE), but only for one that has computed
// something: the others wait for the internal request.
inline bool may_lead_internal(int32_t prefill_done, bool suspended) noexcept { return prefill_done > 0 || suspended; }

// Would `id` wait for itself if it waited for `leader`? next(x) replaces x by the request that x waits for, false = by nobody.
// A chain that does not end is a circle as well. Nobody may begin to wait then: such requests would never run.
template <class Next>
bool closes_circle(uint64_t id, uint64_t leader, Next&& next) {
    for (int i = 0; i < 1024; ++i) {
        if (leader == id) return true;
        if (!next(leader)) return false;
    }
    return true;
}

// Would the new prompt wait for the rows of a prompt in prefill without this switch (DS41_PREFIX_INFLIGHT_SHARE)? `common`: tokens that
// both share. If the other one cannot wait with it, a new beginning gains nothing now. The next conversation gets it.
inline bool shares_running(int32_t common) noexcept { return common >= ds41::prefix_resume::kMinInflightShareTokens; }

// The last resort for an error in these rules: requests wait, and for kIdleSteps steps and kIdleMs nothing has moved (`state`,
// a sum over the progress of all requests). Then they compute their prompts.
struct HoldWatch {
    static constexpr int kIdleSteps = 64;
    static constexpr double kIdleMs = 2000;
    uint64_t state = 0;
    int steps = 0;
    double since_ms = 0;
    bool stuck(bool waiting, uint64_t new_state, double now_ms) noexcept {
        if (!waiting || new_state != state) {
            state = new_state;
            steps = 0;
            since_ms = now_ms;
            return false;
        }
        return ++steps >= kIdleSteps && now_ms - since_ms >= kIdleMs;
    }
};

// An internal request that nobody waits for any more is cancelled. awaited(serial): does somebody wait for it? The step looks at
// the requests in the order of their ids, so the clients, whose ids are smaller, come first.
template <class Awaited>
bool given_up(const Party& q, Awaited&& awaited) {
    return q.internal && !q.cancelled && !awaited(q.serial);
}
// A cancelled request leaves at once. But the client stops stepping the engine when its last request has left, and a suspended
// chunk needs more steps. So the last one that waited for such an internal request, which is given up, leaves after it.
template <class Awaited>
bool stays_with_leader(const Party& q, const Party& leader, Awaited&& awaited) {
    return q.cancelled && q.leader != 0u && q.leader == leader.serial && leader.suspended && !awaited(leader.serial);
}
// An internal request stands in the prefill queue where the first prompt that waits for it would stand without it, with `rows`
// left behind what the internal request has computed. Then it delays nobody whom that prompt would not delay.
inline void take_place(PrefillQueueItem& q, int32_t rows, uint32_t wait_turns, uint64_t arrival) noexcept {
    q.place_tokens = q.place_tokens > 0 ? std::min(q.place_tokens, rows) : rows;
    q.wait_turns = std::max(q.wait_turns, wait_turns);
    q.arrival = std::min(q.arrival, arrival);
}

// ---------------------------------------------------------------------------------------------------------------------
// Does waiting pay?

// The prefill queue with a new prompt in it, and the shared beginnings that some of the prompts wait for.
struct Line {
    struct Prompt {
        prefill_forecast::Prompt cold; // as it is without waiting
        int beginning = -1;            // the one that it waits for, -1 = none
    };
    struct Beginning {
        int32_t len = 0;
        int32_t reuse = 0; // so many rows of it come from the cache
    };
    std::vector<Prompt> prompts;
    std::vector<Beginning> beginnings; // the internal requests that have not begun, oldest first
    // Some prompts wait for the rows of a running one already (DS41_PREFIX_INFLIGHT_SHARE), or lost their beginning and are planned
    // again in the next step. What a new beginning costs them cannot be told from here: not now.
    bool others_share = false;

    int32_t rest(const Prompt& p) const noexcept { return p.cold.item.total_tokens - beginnings[static_cast<size_t>(p.beginning)].len; }
    // One more beginning. waits(id): would this prompt wait for it, if it waits for nothing yet? `reuse`: where the prompt that asks for it
    // would start without it. The internal request finds the same cached rows, so both are counted from there.
    template <class Waits>
    void add_beginning(int32_t cut, int32_t reuse, Waits&& waits) {
        for (Prompt& p : prompts) {
            if (p.beginning < 0 && waits(p.cold.item.request_id)) p.beginning = static_cast<int>(beginnings.size());
        }
        beginnings.push_back({cut, std::max(0, reuse)});
    }
    void drop_last_beginning() {
        beginnings.pop_back();
        for (Prompt& p : prompts) if (p.beginning == static_cast<int>(beginnings.size())) p.beginning = -1;
    }
};

// First tokens of the prompts in the line, compared to those of a line in which nobody waits.
struct Forecast {
    double later = 0;       // ms, the most that anybody loses
    double sum = 0;         // what all of them lose together
    double chunk = 0;       // the longest short chunk behind a beginning
    bool last_later = false; // several prompts wait for one beginning, and the last of them loses
    bool pays() const noexcept { return later <= chunk && sum <= chunk && !last_later; }
};
// Cold prompts may share one pass over the experts, while the continuations run one after the other. So prompts wait only if
//   * the last one that waits for a beginning has its first token no later than it would have without waiting, and
//   * nobody in the line is later by more than one short chunk, and all together lose no more than that: somebody has to pay the
//     first one. A prompt that waits alone always does, for the conversations that come later, but not while others stand behind it.
//
// `level`, `disp`: without the switch, a long beginning is shared too: the other prompts wait for the first one and compute only the
// last rows of the beginning again (DS41_PREFIX_INFLIGHT_SHARE). 0 = they do not.
inline Forecast forecast(const prefill_forecast::Shape& shape, const Line& line, int32_t level = 0,
                         const ds41::prefix_resume::DispatchThresholds& disp = {}) {
    namespace pr = ds41::prefix_resume;
    const size_t n = line.prompts.size();
    std::vector<const Line::Prompt*> first(line.beginnings.size(), nullptr); // it computes the beginning if nobody waits
    std::vector<PrefillQueueItem> helper(line.beginnings.size());
    for (size_t b = 0; b < helper.size(); ++b) {
        helper[b].request_id = kInternalIdBase + b;
        helper[b].total_tokens = line.beginnings[b].len;
        helper[b].remaining_tokens = line.beginnings[b].len - line.beginnings[b].reuse;
        helper[b].arrival = UINT64_MAX;
    }
    for (const Line::Prompt& p : line.prompts) {
        if (p.beginning < 0) continue;
        const size_t b = static_cast<size_t>(p.beginning);
        if (first[b] == nullptr || p.cold.item.arrival < first[b]->cold.item.arrival) first[b] = &p;
        helper[b].even_rows = p.cold.item.even_rows;
        take_place(helper[b], p.cold.item.remaining_tokens, p.cold.item.wait_turns, p.cold.item.arrival);
    }
    const auto resumed = [&](const Line::Prompt& p) {
        const Line::Prompt* donor = p.beginning < 0 ? nullptr : first[static_cast<size_t>(p.beginning)];
        pr::Inputs in;
        if (level <= 0 || donor == nullptr || donor == &p) return pr::Plan{};
        in.lcp = line.beginnings[static_cast<size_t>(p.beginning)].len;
        in.prompt_len = p.cold.item.total_tokens;
        in.donor_len = donor->cold.item.total_tokens;
        in.chunk = shape.chunk;
        in.prov = pr::predict_prompt_provenance({}, 0, 0, in.donor_len, shape.chunk, disp, false);
        in.disp = disp;
        const pr::Plan plan = in.lcp < pr::kMinInflightShareTokens ? pr::Plan{} : pr::plan_best(level, in);
        return plan.found && plan.keep_len >= pr::kMinInflightShareTokens ? plan : pr::Plan{};
    };
    std::vector<prefill_forecast::Prompt> cold, split;
    for (const Line::Prompt& p : line.prompts) {
        if (p.beginning < 0) split.push_back(p.cold);
        if (resumed(p).found) continue;
        cold.push_back(p.cold);
        int32_t& unblock = cold.back().item.unblock_tokens; // a prompt that others wait for goes first
        for (const Line::Prompt& w : line.prompts) {
            if (p.beginning < 0 || w.beginning != p.beginning || first[static_cast<size_t>(p.beginning)] != &p) continue;
            if (const pr::Plan plan = resumed(w); plan.found) unblock = unblock > 0 ? std::min(unblock, plan.keep_len) : plan.keep_len;
        }
    }
    // A short one runs in a batch of its own, like every internal request, and so does one behind cached rows. A long one goes along with
    // cold prompts.
    for (size_t b = 0; b < helper.size(); ++b) {
        if (first[b] != nullptr) split.push_back({helper[b], line.beginnings[b].len <= shape.short_rows || line.beginnings[b].reuse > 0});
    }

    std::vector<double> before(n), after(n);
    const auto index = [&](uint64_t id) {
        size_t i = 0;
        while (line.prompts[i].cold.item.request_id != id) ++i;
        return i;
    };
    prefill_forecast::Queue off(shape, std::move(cold)), on(shape, std::move(split));
    off.run([&](uint64_t id, double ms) {
        const size_t i = index(id);
        before[i] = ms;
        const int b = line.prompts[i].beginning;
        if (b < 0 || first[static_cast<size_t>(b)] != &line.prompts[i]) return;
        for (const Line::Prompt& p : line.prompts) {
            if (p.beginning != b) continue;
            if (const pr::Plan plan = resumed(p); plan.found) off.add(p.cold, plan.replay_rows(), plan.first_chunk);
        }
    });
    on.run([&](uint64_t id, double ms) {
        if (!is_internal(id)) {
            after[index(id)] = ms;
            return;
        }
        for (const Line::Prompt& p : line.prompts) {
            if (p.beginning == static_cast<int>(id - kInternalIdBase)) on.add(p.cold, line.rest(p), 0);
        }
    });

    Forecast f;
    for (size_t b = 0; b < helper.size(); ++b) {
        double last_before = 0, last_after = 0;
        int waiting = 0;
        for (size_t i = 0; i < n; ++i) {
            if (line.prompts[i].beginning != static_cast<int>(b)) continue;
            ++waiting;
            f.chunk = std::max(f.chunk, prefill_forecast::short_ms(line.rest(line.prompts[i])));
            last_before = std::max(last_before, before[i]);
            last_after = std::max(last_after, after[i]);
        }
        f.last_later |= waiting > 1 && last_after > last_before;
    }
    for (size_t i = 0; i < n; ++i) {
        f.later = std::max(f.later, after[i] - before[i]);
        f.sum += after[i] - before[i];
    }
    return f;
}
// Where cold prompts share passes, a prompt behind a long running one either goes along with others or uses its rows. Which of the two it
// will be depends on when the running one is through, so waiting has to pay against both.
inline bool waiting_pays(const prefill_forecast::Shape& shape, const Line& line, int32_t level = 0,
                         const ds41::prefix_resume::DispatchThresholds& disp = {}) {
    if (line.prompts.size() < 2) return true; // alone: it pays one short chunk for the conversations that come later, whatever the estimate
    return forecast(shape, line, level, disp).pays() && (level <= 0 || shape.prompts < 2 || forecast(shape, line, 0, disp).pays());
}

// A client's submit beside internal requests.
//   make()              the internal request that this submit asks for, 0 = none;
//   submit()            one try, returns a status;
//   withdraw(id, idle)  takes an internal request out, with idle only if no request waits for it. Returns true if it left;
//   next()              an internal request that may be in the way of the client, 0 = none.
// No room (`full`): they leave one at a time until the client fits, its own helper first. No memory: the client tries again
// without its helper. If the client fails for good, also by an exception, its helper must not stay behind: when no client is
// left, nobody steps the engine, and the helper would keep its slot.
template <class Status, class Make, class Submit, class Withdraw, class Next>
Status submit_beside(Make&& make, Status ok, Status full, Status no_memory, Submit&& submit, Withdraw&& withdraw, Next&& next) {
    struct Helper {
        Withdraw& withdraw;
        uint64_t id;
        ~Helper() {
            if (id == 0u) return;
            try {
                withdraw(id, /*idle=*/true);
            } catch (...) {}
        }
    } helper{withdraw, make()};
    for (;;) {
        const Status st = submit();
        if (st == ok) {
            helper.id = 0u;
            return st;
        }
        if (st != full && (st != no_memory || helper.id == 0u)) return st;
        if (helper.id != 0u) {
            const uint64_t id = helper.id;
            helper.id = 0u;
            const bool left = withdraw(id, /*idle=*/false);
            if (!left && st != full) return st;
            if (left) continue;
        }
        const uint64_t id = next();
        if (id == 0u || !withdraw(id, /*idle=*/false)) return st;
    }
}

} // namespace ds41::prefix_split
