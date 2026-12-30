#pragma once

// ============================================================================
// ds41_ultralong_isolation.hpp — Zero-flag, 0-ULP anti-starvation isolation
// for ultra-long context (>256K) prefills running alongside interactive chats
// (<=64K) and active decode streams.
//
// Service classes (by total prompt length):
//   - Short:       <= short_thresh (256..2,048 tokens; dedicated short turns)
//   - Interactive: <= 65,536 tokens (<=64K; preempts >256K between chunks)
//   - Medium long: 65,537..262,144 tokens (ordinary SRTF / RR aging)
//   - Ultra-long:  > 262,144 tokens (>256K; isolated against starving shorter
//                  chats and active decoders, with bounded anti-starvation)
//
// Invariants:
//   1. Solo >256K prefill (no other waiting prompts, no active decoders):
//      identical chunk schedule, full Paired-32K allowed, zero cadence holds.
//   2. <=256K prompts (no >256K prompt present):
//      100% identical to stock SRTF / round-robin scheduling.
//   3. Multi >256K concurrency cap = 1 (with bounded anti-starvation):
//      Once one >256K prompt is in-progress (0 < done < total), unstarted peer
//      >256K prompts (without blocked followers) stay in tier 2 while fresh
//      (wait_turns < max(32, order.max_wait_turns)) and shared passes never
//      pack more than one >256K prompt. An aged cold >256K prompt promotes to
//      tier 0 at wait_turns >= max(32, order.max_wait_turns), preventing
//      indefinite starvation behind repeated prefix-hit >256K continuations.
//   4. Interactive (<=64K) preemption over >256K between chunk boundaries:
//      Interactive prompts run ahead of >256K prompts in both SRTF and
//      round-robin until the >256K prompt reaches B = max(32, order.max_wait_turns)
//      waits (guaranteed service within B + 4*Q planning turns across Q long
//      entries), taking 1 single chunk (never Paired-32K) and yielding again.
//   5. Active-decoder interleave cadence (per decode batch):
//      Active decode streams are never deferred behind a >256K chunk or while
//      ultra-long decode debt is owed, and any whole unsliced pass containing
//      a >256K prompt guarantees 2 committed decode steps before the next
//      >256K chunk starts without blocking <=256K prefills.
//   6. Under DS41_BATCH_INVARIANT_EXACT=1, no numerical kernel changes and
//      outputs remain 0-ULP bit-identical.
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <limits>

namespace ds41::ultralong {

inline constexpr int32_t  kUltraLongMinTokens   = 262144; // >256K prompts enter ultra-long isolation
inline constexpr int32_t  kInteractiveMaxTokens = 65536;  // <=64K prompts preempt >256K between chunks
inline constexpr uint32_t kUltraLongWaitTurns   = 32u;    // bounded anti-starvation wait for >256K

inline constexpr uint32_t saturating_add_u32(uint32_t a, uint32_t b) noexcept {
    constexpr uint32_t kMax = std::numeric_limits<uint32_t>::max();
    return (kMax - a < b) ? kMax : (a + b);
}

inline constexpr bool is_ultralong(int32_t total_tokens) noexcept {
    return total_tokens > kUltraLongMinTokens;
}

inline constexpr bool is_interactive(int32_t total_tokens) noexcept {
    return total_tokens > 0 && total_tokens <= kInteractiveMaxTokens;
}

inline constexpr bool is_in_progress_ultralong(int32_t total_tokens, int32_t remaining_tokens) noexcept {
    return is_ultralong(total_tokens) && remaining_tokens > 0 && remaining_tokens < total_tokens;
}

// Strict-weak-ordering priority tier for long-queue items (0 = highest, 2 = lowest):
//   0: normal <=256K prompt, OR aged >256K prompt (wait_turns >= max(32, order_max_wait_turns)),
//      OR >256K prompt with followers waiting (unblock_tokens > 0), OR active >256K prompt when
//      no interactive <=64K waits.
//   1: >256K prompt yielding to waiting <=64K interactive prompts while fresh.
//   2: unstarted peer >256K prompt deferred while another >256K prompt is in-progress and fresh.
inline constexpr int priority_tier(
    int32_t  total_tokens,
    int32_t  remaining_tokens,
    uint32_t wait_turns,
    int32_t  unblock_tokens,
    bool     has_active_ultralong,
    bool     has_interactive,
    uint32_t order_max_wait_turns
) noexcept {
    if (!is_ultralong(total_tokens)) return 0;
    const uint32_t bound = (order_max_wait_turns > kUltraLongWaitTurns)
        ? order_max_wait_turns
        : kUltraLongWaitTurns;
    // Aged >256K prompts always promote to tier 0 so neither continuous interactive traffic
    // nor a stream of 1-chunk prefix-hit >256K continuations can starve a waiting cold >256K prompt.
    if (wait_turns >= bound || unblock_tokens > 0) {
        return 0;
    }
    const bool unstarted = (remaining_tokens >= total_tokens);
    if (has_active_ultralong && unstarted) {
        return 2;
    }
    return has_interactive ? 1 : 0;
}

// Rank-0-only decode interleave cadence tracker for whole (unsliced) >256K passes.
// When any whole unsliced pass containing a >256K prompt runs alongside eligible decoders,
// guarantees kInterleaveDecodeSteps committed decode steps (the step's own decode + 1
// ultra-long-held decode step) before the next >256K chunk starts.
// Never holds interactive <=256K prefills; immediately clears to 0 when no eligible
// decoders exist (zero overhead on solo >256K prefill).
struct DecodeCadence {
    static constexpr int kInterleaveDecodeSteps = 2;

    int pending_decode_steps = 0;

    void note_unsliced_ultralong_chunk(int32_t total_tokens, int active_decoders) noexcept {
        if (is_ultralong(total_tokens) && active_decoders > 0) {
            pending_decode_steps = kInterleaveDecodeSteps;
        }
    }

    // Must be called ONLY after a decode batch commits (never on pre-commit error unwind).
    void note_decode_step() noexcept {
        if (pending_decode_steps > 0) --pending_decode_steps;
    }

    bool hold_ultralong_for_decode(int active_decoders) noexcept {
        if (active_decoders <= 0) {
            pending_decode_steps = 0;
            return false;
        }
        return pending_decode_steps > 0;
    }

    void reset() noexcept { pending_decode_steps = 0; }
};

} // namespace ds41::ultralong
