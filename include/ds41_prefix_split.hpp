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

#include "ds41_prefix_resume.hpp"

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

// A client's submit beside internal requests. `helper` is the one that was made for this submit, 0 = none.
//   submit()            one try, returns a status;
//   withdraw(id, idle)  takes an internal request out, with idle only if no request waits for it. Returns true if it left;
//   next()              an internal request that may be in the way of the client, 0 = none.
// No room (`full`): they leave one at a time until the client fits, its own helper first. No memory: the client tries again
// without its helper. If the client fails for good, its helper must not stay behind: when no client is left, nobody steps
// the engine, and the helper would keep its slot.
template <class Status, class Submit, class Withdraw, class Next>
Status submit_beside(uint64_t helper, Status ok, Status full, Status no_memory, Submit&& submit, Withdraw&& withdraw, Next&& next) {
    for (;;) {
        const Status st = submit();
        if (st == ok) return st;
        const bool retry = st == full || (st == no_memory && helper != 0u);
        if (helper != 0u) {
            const uint64_t id = helper;
            helper = 0u;
            const bool left = withdraw(id, /*idle=*/!retry);
            if (!retry || (!left && st != full)) return st;
            if (left) continue;
        }
        const uint64_t id = retry ? next() : 0u;
        if (id == 0u || !withdraw(id, /*idle=*/false)) return st;
    }
}

} // namespace ds41::prefix_split
