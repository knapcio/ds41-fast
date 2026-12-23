// include/ds41_first_token.hpp — The first token leaves before the host bookkeeping it does not need
//
// A replayed prompt (exact prefix hit) runs no layer, yet its time to first token grew with the
// prompt. Rank 0 did work per prompt token before the sampled token could leave: the draft index of
// the last 65,536 tokens (in submit) and the training of the per-request TAGE predictor on the whole
// prompt (in the step). Both only steer later drafts. With DS41_FIRST_TOKEN_FIRST=1 (default):
//   - the draft index is built when the first token is committed, not at admission;
//   - the first token goes to the ds41_engine_step_early sink before both of them;
//   - a request that ends with its first token skips them, nothing would read the result;
//   - a due KV pool or NVMe tick does not hold back a step that carries a last token. It runs after
//     the next step or in the idle tick, at most kMaxMaintDeferMs later.
//
// Rank-0 host order only: every structure sees the same calls in the same order as before, no
// command, KV write or sample changes, and workers do not know about it (no startup agreement).
#ifndef DS41_FIRST_TOKEN_HPP
#define DS41_FIRST_TOKEN_HPP

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace ds41::first_token {

// Unset or empty: on. Otherwise on iff the integer value is non-zero.
inline bool parse_env(const char* e) noexcept {
    return (!e || e[0] == '\0') ? true : std::atoi(e) != 0;
}

// Prompt tokens the draft index looks back on.
inline constexpr size_t kIndexTailTokens = 65536u;

// Prompt part of a draft index that is still to be built. It must go in before the first committed
// token, so the owner flushes it at the top of its commit hook.
struct PendingPromptIndex {
    bool armed = false;

    // The index is a hint: if memory runs out it starts empty and drafts get rarer, while the
    // request goes on. (In submit the same failure refused the request before anything had run.)
    template <typename Index>
    void flush(Index& index, const std::vector<int32_t>& prompt) noexcept {
        if (!armed) return;
        armed = false;
        const size_t n = std::min(prompt.size(), kIndexTailTokens);
        if (n == 0u) return;
        try {
            index.append_tokens(prompt.data() + (prompt.size() - n), n);
        } catch (...) {
            index.reset();
        }
    }
};

inline constexpr int64_t kMaxMaintDeferMs = 250;

struct MaintInput {
    bool    enabled = true;        // DS41_FIRST_TOKEN_FIRST
    bool    due = false;           // at least one tick would do more than read the clock
    bool    carries_last_token = false;
    int64_t deferred_ms = 0;       // since the first step that skipped a due tick; 0 = none did
};

// True: return the tokens of this step now and leave the due ticks to the next step or idle tick.
inline bool defer_maintenance(const MaintInput& in) noexcept {
    return in.enabled && in.due && in.carries_last_token && in.deferred_ms < kMaxMaintDeferMs;
}

} // namespace ds41::first_token

#endif // DS41_FIRST_TOKEN_HPP
