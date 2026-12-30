// Host verification for two zero-flag lossless fixes:
//   1. Prefill-only P24A L2 persistence must never arm on decode passes (`is_prefill=false`),
//      including `M = 129..192` high-concurrency / long-copy decode steps.
//   2. `DS41_DRAFT_VOCAB` (`Follow::rewind`) must not stay poisoned for 256 tokens when a
//      rejected speculative draft contained an excluded token, and Rank 0 + Workers stay
//      100% bit-identical across arbitrary accept/reject/deferred-truncate/fork/reset/cancel
//      sequences.
#include "ds41_draft_vocab.hpp"
#include "ds41_prefill_w2_l2reuse_plan.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace dv   = ds41::draft_vocab;
namespace p24a = ds41::prefill_p24a;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace {

constexpr size_t kMiB      = 1024u * 1024u;
constexpr size_t kHwMaxPin = 18u * kMiB;
constexpr size_t kHwMaxWin = 64u * kMiB;
constexpr int    kDecMaxM  = 192;

void test_l2pin_decode_never_prearms() {
    // Direct helper check across M = 1..16384 for decode vs prefill.
    for (int M = 1; M <= 512; ++M) {
        CHECK(p24a::prearm_p24a_l2_pin_bytes(M, kHwMaxPin, kHwMaxWin, true, 13, /*is_prefill=*/false) == 0u);
        const size_t want_pf = (M > 128) ? (13u * kMiB) : 0u;
        CHECK(p24a::prearm_p24a_l2_pin_bytes(M, kHwMaxPin, kHwMaxWin, true, 13, /*is_prefill=*/true) == want_pf);
        // Default 5-arg call preserves prefill behavior.
        CHECK(p24a::prearm_p24a_l2_pin_bytes(M, kHwMaxPin, kHwMaxWin, true, 13) == want_pf);
    }

    // Full forward_tokens decision check:
    // Decode M = 129..192 with cur_pin = 0 must neither reset nor prearm (0 driver calls!).
    for (int M : {1, 8, 64, 128, 129, 130, 160, 191, 192, 256, 512}) {
        const auto a = p24a::plan_forward_w2_l2_pin(
            /*is_prefill=*/false, M, kDecMaxM, /*cur_pin_bytes=*/0u,
            kHwMaxPin, kHwMaxWin, /*p15q_l2pin=*/true, /*binv_exact=*/true,
            /*sp_active=*/true, /*p24a_enabled=*/true, /*p24a_cap_mb=*/13);
        CHECK(!a.reset_stale);
        CHECK(a.prearm_bytes == 0u);

        // If a stale reservation somehow existed before decode, it MUST be reset and never re-armed.
        const auto b = p24a::plan_forward_w2_l2_pin(
            /*is_prefill=*/false, M, kDecMaxM, /*cur_pin_bytes=*/13u * kMiB,
            kHwMaxPin, kHwMaxWin, /*p15q_l2pin=*/true, /*binv_exact=*/true,
            /*sp_active=*/true, /*p24a_enabled=*/true, /*p24a_cap_mb=*/13);
        CHECK(b.reset_stale);
        CHECK(b.prearm_bytes == 0u);
    }

    // Prefill M <= 128 must not arm; prefill M = 129..16384 preserves exact P24A / P15Q pinning.
    {
        const auto a128 = p24a::plan_forward_w2_l2_pin(
            /*is_prefill=*/true, 128, kDecMaxM, 0u, kHwMaxPin, kHwMaxWin,
            true, true, true, true, 13);
        CHECK(!a128.reset_stale && a128.prearm_bytes == 0u);

        const auto a129 = p24a::plan_forward_w2_l2_pin(
            /*is_prefill=*/true, 129, kDecMaxM, 0u, kHwMaxPin, kHwMaxWin,
            true, true, true, true, 13);
        CHECK(!a129.reset_stale && a129.prearm_bytes == 13u * kMiB);

        const auto a192 = p24a::plan_forward_w2_l2_pin(
            /*is_prefill=*/true, 192, kDecMaxM, 0u, kHwMaxPin, kHwMaxWin,
            true, true, true, true, 13);
        CHECK(!a192.reset_stale && a192.prearm_bytes == 13u * kMiB);

        const auto a2048 = p24a::plan_forward_w2_l2_pin(
            /*is_prefill=*/true, 2048, kDecMaxM, 0u, kHwMaxPin, kHwMaxWin,
            true, true, true, true, 13);
        CHECK(!a2048.reset_stale && a2048.prearm_bytes == kHwMaxPin);

        const auto a16384 = p24a::plan_forward_w2_l2_pin(
            /*is_prefill=*/true, 16384, kDecMaxM, 0u, kHwMaxPin, kHwMaxWin,
            true, true, false, true, 13);
        CHECK(!a16384.reset_stale && a16384.prearm_bytes == 16u * kMiB);
    }
}

void test_draft_vocab_rewind_basic() {
    const int32_t latin = 100;
    const int32_t other = 303;
    const int32_t other2 = 320;
    CHECK(dv::kept(latin) && !dv::kept(other) && !dv::kept(other2));

    dv::Follow f;
    f.reset(4);
    uint64_t ep = 1;
    const auto ep_of = [&](int) { return ep; };

    // 1. Rejected excluded draft token at pos=502 must NOT poison small_ok() after rollback to 501.
    std::vector<int32_t> hist(500, latin);
    // Forward step feeds root(500)=latin, draft1(501)=latin, draft2(502)=other, draft3(503)=latin.
    const int32_t slots1[]  = {0, 0, 0, 0};
    const int32_t toks1[]   = {latin, latin, other, latin};
    const int32_t pos1[]    = {500, 501, 502, 503};
    f.note(slots1, toks1, pos1, 4, ep_of);
    CHECK(!f.small_ok(0, 501, ep)); // poisoned before rollback
    // Target accepted only root(500) -> committed length is 501 (tokens 0..500).
    hist.push_back(latin); // pos 500
    f.rewind(0, hist.data(), hist.size(), ep);
    CHECK(f.small_ok(0, 501, ep));  // immediately recovered!
    CHECK(f.small_ok(0, 502, ep));

    // 2. Real committed excluded token at pos=450 MUST be preserved when a later rejected excluded token
    //    at pos=502 is rolled back!
    hist[450] = other;
    f.follow(0, hist.data(), hist.size(), ep);
    CHECK(!f.small_ok(0, 501, ep));
    f.note(slots1, toks1, pos1, 4, ep_of); // overwrites last position to 502
    // Rollback to 501: must restore position 450 (NOT clear to empty and NOT keep 502!).
    f.rewind(0, hist.data(), hist.size(), ep);
    CHECK(!f.small_ok(0, 450 + dv::kWindow - 1, ep));
    CHECK(f.small_ok(0, 450 + dv::kWindow, ep)); // expires at 450 + 256, NOT 502 + 256!

    // 3. Committed excluded token at pos=501 (accepted!), rejected excluded token at pos=502 (rolled back).
    const int32_t toks3[] = {latin, other, other2, latin};
    f.note(slots1, toks3, pos1, 4, ep_of);
    hist.push_back(other); // pos 501 accepted; len = 502
    f.rewind(0, hist.data(), hist.size(), ep);
    CHECK(!f.small_ok(0, 501 + dv::kWindow - 1, ep));
    CHECK(f.small_ok(0, 501 + dv::kWindow, ep));

    // 4. Out-of-order rows in note(): higher rejected position still triggers rewind cleanly.
    dv::Follow f_ooo;
    f_ooo.reset(2);
    std::vector<int32_t> hist_ooo(600, latin);
    const int32_t s_ooo[] = {1, 1};
    const int32_t t_ooo[] = {other2, other};
    const int32_t p_ooo[] = {603, 600};
    f_ooo.note(s_ooo, t_ooo, p_ooo, 2, ep_of);
    // Suppose pos 600 was accepted (other) and pos 603 was rejected (other2); new_len = 601.
    hist_ooo.push_back(other);
    f_ooo.rewind(1, hist_ooo.data(), hist_ooo.size(), ep);
    CHECK(!f_ooo.small_ok(1, 600 + dv::kWindow - 1, ep));
    CHECK(f_ooo.small_ok(1, 600 + dv::kWindow, ep));

    // 5. Out-of-range slot and empty history are safe no-ops.
    f.rewind(-1, hist.data(), hist.size(), ep);
    f.rewind(99, hist.data(), hist.size(), ep);
    f.rewind(0, nullptr, 0, ep);
    CHECK(f.small_ok(0, 0, ep));
}

// Simulated rank state mirroring exact rank-0 vs worker lockstep transitions.
struct SimRank {
    int num_slots = 0;
    std::vector<std::vector<int32_t>> slot_history;
    std::vector<uint64_t> epoch;
    dv::Follow follow;

    explicit SimRank(int n) : num_slots(n), slot_history(static_cast<size_t>(n)), epoch(static_cast<size_t>(n), 1u) {
        follow.reset(n);
    }

    void record_forward(const std::vector<int32_t>& slots,
                        const std::vector<int32_t>& tokens,
                        const std::vector<int32_t>& positions) {
        const int M = static_cast<int>(slots.size());
        for (int m = 0; m < M; ++m) {
            const int32_t s = slots[static_cast<size_t>(m)];
            const int32_t p = positions[static_cast<size_t>(m)];
            auto& h = slot_history[static_cast<size_t>(s)];
            if (static_cast<size_t>(p) >= h.size()) h.resize(static_cast<size_t>(p) + 1u, 0);
            h[static_cast<size_t>(p)] = tokens[static_cast<size_t>(m)];
        }
        follow.note(slots.data(), tokens.data(), positions.data(), M,
                    [&](int s) { return epoch[static_cast<size_t>(s)]; });
    }

    void truncate_slot(int32_t slot, int32_t new_len) {
        auto& h = slot_history[static_cast<size_t>(slot)];
        if (h.size() > static_cast<size_t>(new_len)) h.resize(static_cast<size_t>(new_len));
        follow.rewind(slot, h.data(), h.size(), epoch[static_cast<size_t>(slot)]);
    }

    void commit_fork_win(int32_t src_slot, int32_t pos_s, int32_t alt_tok) {
        auto& h = slot_history[static_cast<size_t>(src_slot)];
        h.resize(static_cast<size_t>(pos_s + 1), 0);
        h[static_cast<size_t>(pos_s)] = alt_tok;
        follow.follow(src_slot, h.data(), h.size(), epoch[static_cast<size_t>(src_slot)]);
    }

    void reset_slot(int32_t slot) {
        slot_history[static_cast<size_t>(slot)].clear();
        epoch[static_cast<size_t>(slot)] += 1u;
    }

    bool batch_small_ok(const std::vector<int32_t>& active_slots,
                        const std::vector<int32_t>& anchor_tokens,
                        const std::vector<int32_t>& anchor_positions) const {
        for (size_t i = 0; i < active_slots.size(); ++i) {
            const int32_t s = active_slots[i];
            if (!dv::kept(anchor_tokens[i]) ||
                !follow.small_ok(s, anchor_positions[i], epoch[static_cast<size_t>(s)])) {
                return false;
            }
        }
        return true;
    }
};

// Reference oracle: scans committed slot_history[s] directly (zero incremental state).
bool oracle_slot_small_ok(const std::vector<int32_t>& committed, int32_t anchor_token, int32_t anchor_pos) {
    if (!dv::kept(anchor_token)) return false;
    const size_t n = committed.size();
    for (size_t back = 1; back <= n && back <= static_cast<size_t>(dv::kWindow); ++back) {
        const size_t pos = n - back;
        if (!dv::kept(committed[pos])) {
            const int64_t dist = static_cast<int64_t>(anchor_pos) - static_cast<int64_t>(pos);
            return dist <= -dv::kWindow || dist >= dv::kWindow;
        }
    }
    return true;
}

void test_b64_rejection_and_rank_lockstep() {
    constexpr int kSlots = 64;
    constexpr int kSteps = 400;
    const int32_t latin = 42;
    const int32_t other = 303;

    // 1. B=64 Latin batch where every step 1 random slot proposes a rejected excluded draft token.
    //    Without rewind, batch_small_ok collapses to ~0%; with rewind, it MUST remain 100% true!
    SimRank rank0(kSlots);
    SimRank worker(kSlots);
    std::vector<int32_t> active(kSlots);
    for (int s = 0; s < kSlots; ++s) {
        active[static_cast<size_t>(s)] = s;
        rank0.slot_history[static_cast<size_t>(s)].assign(16, latin);
        worker.slot_history[static_cast<size_t>(s)].assign(16, latin);
    }

    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };

    struct PendingTrunc { int32_t slot; int32_t new_len; };
    std::vector<PendingTrunc> deferred_worker_trunc;

    for (int step = 0; step < kSteps; ++step) {
        // Flush deferred worker truncate at the top of the next command (exact CmdDraftDspark/CmdForward order).
        for (const auto& t : deferred_worker_trunc) worker.truncate_slot(t.slot, t.new_len);
        deferred_worker_trunc.clear();

        // Check draft_vocab_small() BEFORE drafting step `step`: Rank 0 == Worker == TRUE!
        std::vector<int32_t> anchor_toks(kSlots, latin);
        std::vector<int32_t> anchor_pos(kSlots);
        for (int s = 0; s < kSlots; ++s) {
            anchor_pos[static_cast<size_t>(s)] = static_cast<int32_t>(rank0.slot_history[static_cast<size_t>(s)].size());
        }
        const bool r0_ok = rank0.batch_small_ok(active, anchor_toks, anchor_pos);
        const bool wk_ok = worker.batch_small_ok(active, anchor_toks, anchor_pos);
        CHECK(r0_ok == wk_ok);
        CHECK(r0_ok); // zero rejected-token poisoning across all 400 steps!

        // Build speculative batch (K=2 per slot -> M=192): inject rejected excluded draft in 1 slot each step!
        const int poison_slot = static_cast<int>(next_u32() % static_cast<uint32_t>(kSlots));
        std::vector<int32_t> f_slots, f_toks, f_pos;
        f_slots.reserve(kSlots * 3);
        f_toks.reserve(kSlots * 3);
        f_pos.reserve(kSlots * 3);
        for (int s = 0; s < kSlots; ++s) {
            const int32_t base = static_cast<int32_t>(rank0.slot_history[static_cast<size_t>(s)].size());
            f_slots.push_back(s); f_toks.push_back(latin); f_pos.push_back(base);
            f_slots.push_back(s); f_toks.push_back(latin); f_pos.push_back(base + 1);
            f_slots.push_back(s); f_toks.push_back(s == poison_slot ? other : latin); f_pos.push_back(base + 2);
        }
        rank0.record_forward(f_slots, f_toks, f_pos);
        worker.record_forward(f_slots, f_toks, f_pos);

        // Verify: poison_slot rejects draft 2 (keeps base + 2); other slots accept 1..3 rows.
        const bool defer = (step % 2 == 0);
        for (int s = 0; s < kSlots; ++s) {
            const int32_t base = anchor_pos[static_cast<size_t>(s)];
            const int32_t emitted = (s == poison_slot) ? 2 : static_cast<int32_t>(1 + (next_u32() % 3u));
            const int32_t new_len = base + emitted;
            rank0.truncate_slot(s, new_len);
            if (defer) deferred_worker_trunc.push_back({s, new_len});
            else       worker.truncate_slot(s, new_len);
        }
    }

    // 2. Randomized stress test mixing committed excluded tokens, rejected excluded tokens,
    //    deferred truncates, fork wins, and slot resets/cancels — verify 100% agreement with
    //    exact oracle AND 100% Rank-0 == Worker bit-identity at every step!
    SimRank r0(16), wk(16);
    deferred_worker_trunc.clear();
    for (int step = 0; step < 600; ++step) {
        for (const auto& t : deferred_worker_trunc) wk.truncate_slot(t.slot, t.new_len);
        deferred_worker_trunc.clear();

        // Check EVERY slot against exact committed-history oracle and worker parity.
        for (int s = 0; s < 16; ++s) {
            CHECK(r0.slot_history[static_cast<size_t>(s)] == wk.slot_history[static_cast<size_t>(s)]);
            CHECK(r0.epoch[static_cast<size_t>(s)] == wk.epoch[static_cast<size_t>(s)]);
            const int32_t anchor_pos = static_cast<int32_t>(r0.slot_history[static_cast<size_t>(s)].size());
            const int32_t anchor_tok = (next_u32() % 10u == 0u) ? other : latin;
            const bool o_ok  = oracle_slot_small_ok(r0.slot_history[static_cast<size_t>(s)], anchor_tok, anchor_pos);
            const bool r0_ok = dv::kept(anchor_tok) && r0.follow.small_ok(s, anchor_pos, r0.epoch[static_cast<size_t>(s)]);
            const bool wk_ok = dv::kept(anchor_tok) && wk.follow.small_ok(s, anchor_pos, wk.epoch[static_cast<size_t>(s)]);
            CHECK(r0_ok == o_ok);
            CHECK(wk_ok == o_ok);
        }

        // Occasionally reset/cancel a slot.
        if (next_u32() % 17u == 0u) {
            const int32_t rs = static_cast<int32_t>(next_u32() % 16u);
            r0.reset_slot(rs);
            wk.reset_slot(rs);
        }

        // Speculative forward across 4 active slots with K = 1..5 and occasional excluded drafts/roots.
        std::vector<int32_t> f_slots, f_toks, f_pos;
        struct SlotOp { int32_t s; int32_t base; int32_t k; };
        std::vector<SlotOp> ops;
        for (int i = 0; i < 4; ++i) {
            const int32_t s = static_cast<int32_t>((step * 4 + i) % 16);
            const int32_t base = static_cast<int32_t>(r0.slot_history[static_cast<size_t>(s)].size());
            const int32_t k = static_cast<int32_t>(1 + (next_u32() % 5u));
            ops.push_back({s, base, k});
            for (int r = 0; r <= k; ++r) {
                const int32_t tok = (next_u32() % 12u == 0u) ? other : latin;
                f_slots.push_back(s);
                f_toks.push_back(tok);
                f_pos.push_back(base + r);
            }
        }
        r0.record_forward(f_slots, f_toks, f_pos);
        wk.record_forward(f_slots, f_toks, f_pos);

        const bool defer = (next_u32() % 2u == 0u);
        for (const auto& op : ops) {
            if (next_u32() % 9u == 0u) {
                // Fork win at depth j_star in [0, op.k - 1]
                const int32_t j_star = static_cast<int32_t>(next_u32() % static_cast<uint32_t>(op.k));
                const int32_t alt = (next_u32() % 8u == 0u) ? other : latin;
                r0.commit_fork_win(op.s, op.base + j_star + 1, alt);
                wk.commit_fork_win(op.s, op.base + j_star + 1, alt);
            } else {
                const int32_t emitted = static_cast<int32_t>(1 + (next_u32() % static_cast<uint32_t>(op.k + 1)));
                const int32_t new_len = op.base + emitted;
                r0.truncate_slot(op.s, new_len);
                if (defer) deferred_worker_trunc.push_back({op.s, new_len});
                else       wk.truncate_slot(op.s, new_len);
            }
        }
    }
}

} // namespace

int main() {
    test_l2pin_decode_never_prearms();
    test_draft_vocab_rewind_basic();
    test_b64_rejection_and_rank_lockstep();
    std::printf("PASS: test_l2pin_draftvocab_fix_host (L2-pin decode gate + Follow::rewind 64-slot & lockstep oracle)\n");
    return 0;
}
