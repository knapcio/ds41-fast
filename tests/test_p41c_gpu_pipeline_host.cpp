#include "c1_pipeline_cases.hpp"
#include "ds41_dspark_diet.hpp"
using namespace p41c_test;

// C1 commits verified taps through the padded P17F scatter. Each RoPE
// frequency must rotate the same adjacent BF16 pair as the eager seed.
static void test_queued_kv_rope() {
    float row[kHeadDim];
    for (int d = 0; d < kHeadDim; ++d) row[d] = float(d + 1);
    constexpr int start = kHeadDim - kQkRopeHeadDim;
    for (int lane = 0; lane < kQkRopeHeadDim / 2; ++lane) {
        // Rotate one pair at a time by a quarter turn to expose lane swaps.
        dspark_p17f::rotate_kv_pair(row, lane, 1.f, 0.f);
        const int d = start + 2 * lane;
        assert(row[d] == -float(d + 2) && row[d + 1] == float(d + 1));
    }
    for (int d = 0; d < start; ++d) assert(row[d] == float(d + 1));
}

static void test_modes() {
    assert(bypass_hfd(true, 1, false, true));
    assert(!bypass_hfd(false, 1, false, true));
    assert(!bypass_hfd(true, 2, false, true));
    assert(!bypass_hfd(true, 1, true, true));
    assert(!bypass_hfd(true, 1, false, false));
    // HFD off must not divert Shared-Gumbel to the greedy 1-AG rollout.
    const auto shortlist = [](bool top8, double coupling) {
        return dspark_diet_p20a::can_use_dspark_mk_shortlist_1ag(
            true, false, top8, false, false, false, true, true, coupling, 1, 5, 256, 32320);
    };
    assert(shortlist(false, 0) && !shortlist(true, 0) && !shortlist(true, 1));
}

static void test_stream() {
    static_assert(offsetof(Slot, drafted_steps) % 64 == 0);
    Slot slot{};
    engram_dpf::DsparkStreamMailbox mb{};
    const uint64_t seq = (1ULL << 43) + 5;
    DraftStream stream{&slot, seq, &mb};
    mb.arm_host(1, 1, kMaxDraft);
    auto publish = [&](uint64_t gen, int n) {
        __atomic_store_n(&slot.drafted_steps, (gen << 4) | uint64_t(n), __ATOMIC_RELEASE);
        stream.pump();
    };
    publish(seq - 2, kMaxDraft); // old occupant of the same ring slot
    assert(!mb.load_published_acquire());
    for (int j = 0; j < kMaxDraft; ++j) {
        auto& o = slot.proposals[j];
        o.primary_id = 20 + j;
        o.fork_alt_id = 40 + j;
        o.fork2_alt_id = j ? 60 + j : -1;
        if (j == 2) continue; // consumer misses a marker and catches up
        publish(seq, j + 1);
        assert(!slot.drafted && mb.load_published_acquire() == uint32_t(j + 1));
        for (int i = 0; i <= j; ++i) {
            assert(mb.tokens[i] == 20 + i && mb.alt_tokens[i] == 40 + i);
            assert(mb.alt2_tokens[i] == (i ? 60 + i : -1));
        }
    }
    mb.arm_host(2, 1, 2);
    stream.sequence += 2;
    stream.pump();
    assert(!mb.load_published_acquire());
    publish(seq + 2, 3); // invalid depth for this generation
    assert(!mb.load_published_acquire());
    publish(seq + 2, 1);
    assert(mb.load_published_acquire() == 1);
}

static void test_deferred_commit() {
    // All four ranks queued the same packet. Only rank zero sees the host
    // commit before deciding whether to send CMD_DRAFT_DSPARK.
    State ranks[4]{};
    int32_t slot = 2, pos = 19, row = 0;
    for (auto& s : ranks) {
        s.plan.slot = slot;
        s.plan.base = pos;
        s.plan.draft_k = s.eligible_k = 5;
        s.plan.valid_window = pos;
        s.awaiting_commit = true;
        auto& r = s.current().packet;
        r.emitted = 1;
        r.kv_len = pos + 1;
        r.tokens[0] = 1234;
    }
    const auto commit = [&](State& s) {
        assert(s.matches_commit(&slot, &row, &pos, 1));
        s.awaiting_commit = false;
        s.reusable = true;
    };
    commit(ranks[0]);
    for (int i = 0; i < 4; ++i) {
        auto& s = ranks[i];
        SampleParams sp{0, 0, 0, 0};
        assert(s.matches_draft(slot, 1234, pos, 5, 0, sp, 0, pos+1) == (i == 0));
        if (i == 0) {
            s.discard();
            s.reused = true;
        } else {
            commit(s); // inline with the next forward
        }
        State miss = s;
        miss.begin_fresh_draft(4); // explicit draft overrides any previous match
        assert(!miss.begin_forward() && miss.eligible_k == 4);
        assert(s.begin_forward() && s.eligible_k == 5);
        assert(!s.begin_forward() && !s.reusable && !s.awaiting_commit);
    }
}

int main() {
    test_queued_kv_rope();
    test_modes();
    test_deferred_commit();
    test_stream();
    unsetenv("DS41_C1_GPU_PIPELINE");
    assert(!flags(5, 100));
    setenv("DS41_C1_GPU_PIPELINE", "", 1);
    assert(!flags(5, 100));
    setenv("DS41_C1_GPU_PIPELINE", "0", 1);
    assert(!flags(5, 100));
    unsetenv("DS41_C1_PIPE_ALLOW_DYNK");
    assert(!allow_dyn_k());
    setenv("DS41_C1_PIPE_ALLOW_DYNK", "0", 1);
    assert(!allow_dyn_k());
    setenv("DS41_C1_PIPE_ALLOW_DYNK", "1x", 1);
    assert(!allow_dyn_k());
    setenv("DS41_C1_PIPE_ALLOW_DYNK", "1", 1);
    assert(allow_dyn_k());
    unsetenv("DS41_C1_PIPE_ALLOW_DYNK");
    setenv("DS41_C1_GPU_PIPELINE", "1x", 1);
    assert(!flags(5, 100));
    setenv("DS41_C1_GPU_PIPELINE", "1", 1);
    assert(!flags(0, 100) && !flags(9, 100) && !flags(5, 0));
    int32_t slots[]{0,0,1,1}, tokens[]{8,9,10,11}, pos[]{128,129,129,130};
    Plan invalid{};
    assert(invalid.build(flags(5, 10), slots, tokens, pos, 4, 128, {}));
    ++pos[3];
    assert(!invalid.build(flags(5, 10), slots, tokens, pos, 4, 128, {})); // skipped position
    assert(!invalid.build(flags(5, 10), slots, tokens, pos, 3, 0, {}));
    assert(!invalid.build(0, slots, tokens, pos, 2, 128, {}));
    State st{};
    arm(&st, flags(5, 100) | 0xfffu, 1.0);
    assert(st.command == flags(5, 100));
    Slab slab{};
    static KvImage initial, got, expected;
    initial.init();
    trajectories([&](const Case& c, int step) {
        const auto& p = c.plan;
        st.sequence = step;
        st.plan = p;
        auto& slot = st.current();
        slot.packet = verify(p, c.winners);
        const auto& r = slot.packet;
        seed(p, r, c.blk, kDsparkNoiseTokenId, slab);
        c.check(r, slab);
        {
            if (step%128 == 1) got = expected = initial;
            got.prepare(p);
            expected.prepare(p);
            auto kv = KvImage::view(&got, step%2);
            for (int block = 0; block < p.primary*kv.layers+3+kNumKvSources; ++block)
                for (int tid = 0; tid < 256; ++tid) assert(kv.apply(p, r, block, tid));
            expected.reference(c, step%2);
            assert(!std::memcmp(&got, &expected, sizeof(got)));
        }
        // Before host fork promotion, the primary history can still contain
        // rejected rows. The next root must see the actual committed prefix.
        for (int pos = r.kv_len - 3; pos < r.kv_len; ++pos) {
            const int i = pos - p.base;
            const int want = i < 0 ? 123 : (i ? c.expected.tokens[i-1] : p.input[0]);
            assert(history_token(p, r, pos, 123) == want);
        }
        st.awaiting_commit = true;
        assert(st.matches_commit(slab.commit_slots, slab.commit_rows, slab.commit_pos, r.emitted));
        ++slab.commit_rows[0];
        assert(!st.matches_commit(slab.commit_slots, slab.commit_rows, slab.commit_pos, r.emitted));
        st.epoch = 9;
        st.gcouple = 1;
        st.awaiting_commit = false;
        st.reusable = !r.reason;
        const int anchor = r.kv_len-1, tok = r.tokens[r.emitted-1], win = slab.win_count[0];
        auto match = [&](int token, int k, int epoch, SampleParams sp) {
            return st.matches_draft(p.slot, token, anchor, k, epoch, sp, 1, win);
        };
        assert(match(tok, p.draft_k, 9, c.sp) == !r.reason);
        assert(!st.matches_draft(p.slot+1, tok, anchor, p.draft_k, 9, c.sp, 1, win));
        assert(!st.matches_draft(p.slot, tok, anchor+1, p.draft_k, 9, c.sp, 1, win));
        assert(!st.matches_draft(p.slot, tok, anchor, p.draft_k, 9, c.sp, 0, win));
        assert(!st.matches_draft(p.slot, tok, anchor, p.draft_k, 9, c.sp, 1, win-1));
        auto other = c.sp;
        ++other.temperature;
        assert(!match(tok, p.draft_k, 9, other));
        other = c.sp;
        ++other.top_p;
        assert(!match(tok, p.draft_k, 9, other));
        other = c.sp;
        ++other.top_k;
        assert(!match(tok, p.draft_k, 9, other));
        other = c.sp;
        ++other.seed;
        assert(!match(tok, p.draft_k, 9, other));
        assert(!match(tok, p.draft_k+1, 9, c.sp) && !match(tok, p.draft_k, 10, c.sp));
        assert(!match(tok+1, p.draft_k, 9, c.sp));
        st.discard();
        assert(!match(tok, p.draft_k, 9, c.sp));
    });
}
