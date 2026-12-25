// tests/test_prefix_split_host.cpp: DS41_PREFIX_SPLIT, a checkpoint behind the shared beginning of new conversations
// (include/ds41_prefix_split.hpp).
//   - where the cut is, and when it is worth a prefill of its own;
//   - every cut that is taken passes the checkpoint rule of the engine, so the split never prefills a beginning that
//     nobody may continue from;
//   - the internal request, cancelled at its prompt end, parks as an ordinary checkpoint, and N later conversations find it;
//   - a beginning whose checkpoint is thrown out all the time is not computed all the time.
#include "ds41_prefix_cancel_park.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_prefix_split.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <utility>
#include <vector>

#define REQUIRE(cond)                                                                \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

namespace ps = ds41::prefix_split;
namespace pr = ds41::prefix_resume;
namespace cp = ds41::prefix_cancel_park;
static constexpr int32_t kU = ps::kUserTurnToken;

// `head` tokens of system prompt, a user turn, then text. `seed` changes the text behind the user turn.
static std::vector<int32_t> conversation(int32_t head, int32_t user, int seed, int32_t same_words = 0) {
    std::vector<int32_t> t(static_cast<size_t>(head));
    for (int32_t i = 0; i < head; ++i) t[static_cast<size_t>(i)] = 1000 + i % 5000;
    t.push_back(kU);
    for (int32_t i = 0; i < user; ++i) t.push_back(i < same_words ? 7 : 10000 + seed * 997 + i);
    return t;
}
static int32_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return pr::common_prefix_len(a.data(), a.size(), b.data(), b.size());
}
static int32_t cut(const std::vector<int32_t>& a, const std::vector<int32_t>& b, int32_t min_len = 768) {
    return ps::cut_point(b.data(), static_cast<int32_t>(b.size()), common(a, b), min_len);
}

static void test_switch() {
    unsetenv("DS41_PREFIX_SPLIT");
    for (int w = 1; w <= 4; ++w) REQUIRE(!ps::enabled_from_env(w)); // default off
    for (const char* v : {"", "0", "false", "2"}) {
        setenv("DS41_PREFIX_SPLIT", v, 1);
        for (int w = 1; w <= 4; ++w) REQUIRE(!ps::enabled_from_env(w));
    }
    setenv("DS41_PREFIX_SPLIT", "1", 1);
    REQUIRE(ps::enabled_from_env(1) && ps::enabled_from_env(2));
    REQUIRE(!ps::enabled_from_env(3) && !ps::enabled_from_env(4) && !ps::enabled_from_env(0));
    unsetenv("DS41_PREFIX_SPLIT");
}

static void test_cut_point() {
    // The user turn starts behind the system prompt; equal first words of two questions do not move the cut.
    REQUIRE(cut(conversation(1100, 40, 1), conversation(1100, 60, 2)) == 1100);
    REQUIRE(cut(conversation(1100, 40, 1, 12), conversation(1100, 60, 2, 12)) == 1100);
    // The system prompts differ near their end: no user turn in the common part, so its end.
    auto a = conversation(1100, 40, 1), b = conversation(1100, 40, 2);
    b[1000] = 5;
    REQUIRE(cut(a, b) == 1000);
    // Two turns in common (a branched conversation): the last one.
    auto c = conversation(1100, 40, 1);
    c.push_back(kU);
    auto d = c;
    for (int i = 0; i < 9; ++i) { c.push_back(50 + i); d.push_back(70 + i); }
    REQUIRE(cut(c, d) == 1141);
    // The last user turn starts too early: a cut inside the first question would serve nobody else.
    REQUIRE(cut(conversation(500, 400, 1, 390), conversation(500, 400, 2, 390)) == 0);
    // Too short, nothing in common, and the same prompt twice (one token has to be left).
    REQUIRE(cut(conversation(700, 40, 1), conversation(700, 40, 2)) == 0);
    REQUIRE(ps::cut_point(a.data(), static_cast<int32_t>(a.size()), 0, 768) == 0);
    REQUIRE(ps::cut_point(nullptr, 0, 0, 768) == 0);
    const std::vector<int32_t> plain(2000, 9);
    REQUIRE(ps::cut_point(plain.data(), 2000, 2000, 768) == 1999);
    // The prompt ends with the user turn token.
    std::vector<int32_t> e(1000, 9);
    e.push_back(kU);
    REQUIRE(ps::cut_point(e.data(), 1001, 1001, 768) == 1000);

    std::mt19937 rng(1);
    for (int i = 0; i < 20000; ++i) {
        const int32_t n = 1 + static_cast<int32_t>(rng() % 3000u);
        std::vector<int32_t> p(static_cast<size_t>(n));
        for (auto& t : p) t = rng() % 200u == 0u ? kU : 3;
        const int32_t common_len = static_cast<int32_t>(rng() % static_cast<uint32_t>(n + 1)), min_len = 512 + static_cast<int32_t>(rng() % 600u);
        const int32_t at = ps::cut_point(p.data(), n, common_len, min_len);
        REQUIRE(at == 0 || (at >= min_len && at <= common_len && at < n));
    }
}

static void test_worth() {
    REQUIRE(ps::worth(1100, 1150, 0, 768));
    REQUIRE(ps::worth(1100, 2200, 0, 768) && !ps::worth(1100, 2201, 0, 768));
    REQUIRE(ps::worth(800, 1824, 0, 768) && !ps::worth(800, 1825, 0, 768));
    REQUIRE(ps::worth(6000, 7024, 0, 768, true) && !ps::worth(6000, 7025, 0, 768, true)); // cold prompts share passes
    REQUIRE(!ps::worth(1100, 1100, 0, 768));       // nothing left to compute
    REQUIRE(!ps::worth(1100, 1150, 1100, 768));    // the checkpoint exists
    REQUIRE(!ps::worth(1100, 1150, 400, 768));     // most of the gain is there already
    REQUIRE(ps::worth(20000, 20100, 14900, 768));  // a replay leaves 5,100 rows
    REQUIRE(ps::worth(512, 550, 0, 100) && !ps::worth(511, 550, 0, 100)); // no checkpoint below 512
}

// Every beginning that is taken can be continued, for each class rule and chunk size of the engine.
static void test_gate() {
    std::mt19937 rng(2);
    int taken = 0, refused = 0;
    for (const auto& th : {pr::with_class_min({}, 1025), pr::DispatchThresholds{}}) {
        for (int i = 0; i < 40000; ++i) {
            const int32_t chunk = (rng() % 2u) != 0u ? 16384 : 8192;
            const int32_t c = 512 + static_cast<int32_t>(rng() % 60000u), P = c + 1 + static_cast<int32_t>(rng() % static_cast<uint32_t>(ps::max_rest(c)));
            if (!ps::continuation_allowed(c, P, chunk, th)) {
                REQUIRE(th.kernel_min_m != 1025 || P - c > pr::kBinvSmallMaxM); // the shipped class rule takes every short rest
                ++refused;
                continue;
            }
            ++taken;
            // As the engine runs it: the beginning alone, adopted by a child, then the rest.
            pr::Provenance pv;
            for (int32_t pos = 0; pos < c; pos += chunk) pv.observe_prefill_chunk(pos, std::min(chunk, c - pos), c, chunk, th, true);
            REQUIRE(pv.relaxed_end == c);
            pv.adopt_checkpoint(c);
            const auto g = pr::checkpoint_gate(0, c, P, chunk, pv, th, true);
            REQUIRE(g.allowed() && g.first_chunk >= 0 && g.first_chunk <= P - c);
        }
        std::printf("class from %d rows: %d taken, %d refused\n", th.kernel_min_m, taken, refused);
        REQUIRE(taken > 15000);
        taken = refused = 0;
    }
    REQUIRE(!ps::continuation_allowed(2000, 2100, 0, {}));
}

static void test_ids() {
    REQUIRE(ps::is_internal(ps::kInternalIdBase) && ps::is_internal(ps::kInternalIdBase | 0xFFFFFFFFFFFFULL));
    for (uint64_t id : {0ULL, 1ULL, 1000ULL, 1ULL << 47, ~0ULL}) REQUIRE(!ps::is_internal(id));
    // Requests are looked at in id order: a client's request always comes before the internal one it waits for.
    REQUIRE(ps::kInternalIdBase > (1ULL << 62));
}

static void test_leader() {
    const auto p = conversation(1100, 40, 1);
    const int32_t P = static_cast<int32_t>(p.size());
    std::vector<int32_t> other(p.begin(), p.begin() + 1100);
    other[3] = 1;
    std::vector<ps::Leader> l{
        {1, 1, p.data(), 900, 0, 0, true}, {2, 2, p.data(), 1100, 0, 1, true}, {3, 3, other.data(), 1100, 0, 2, true}};
    REQUIRE(ps::pick_leader(l, p.data(), P, 0, 768) == 1); // the longest that is a beginning
    l[1].usable = false;
    REQUIRE(ps::pick_leader(l, p.data(), P, 0, 768) == 0);
    REQUIRE(ps::pick_leader(l, p.data(), P, 890, 768) == -1); // the cache has nearly as much
    REQUIRE(ps::pick_leader(l, p.data(), 800, 0, 768) == -1); // longer than the prompt
    REQUIRE(ps::pick_leader({}, p.data(), P, 0, 768) == -1);
}

// The internal request ends as a cancelled one at its prompt end. Then four conversations use its checkpoint, and no
// limit for conversation lineages counts them.
static void test_park_and_reuse() {
    const auto r = conversation(1100, 40, 0);
    cp::Inputs in{};
    in.park_enabled = true;
    in.resume_enabled = true;
    in.cur_seq = in.history_len = in.prompt_ckpt_len = 1100;
    in.min_prefix = 256;
    in.snap[0] = {true, false, 1100};
    in.prov.observe_prefill_chunk(0, 1100, 1100, 16384, {}, true);
    const auto dec = cp::decide(in);
    REQUIRE(dec.mode == cp::Mode::kCheckpoints && dec.ckpts.size() == 1u);
    REQUIRE(dec.ckpts[0].ckpt_id == 0 && dec.ckpts[0].seq_len == 1100);

    ds41::ParkedSlotPrefixManager m;
    REQUIRE(m.split_key(3) == 0u && m.split_key(-1) == 0u);
    REQUIRE(m.park_slot_in_namespace(3, std::vector<int32_t>(r.begin(), r.begin() + 1100), dec.ckpts, 5, 6, false, {}));
    m.set_split_key(3, 77);
    REQUIRE(m.split_key(3) == 77u);
    for (int i = 1; i <= 4; ++i) {
        const auto q = conversation(1100, 30 + i, i);
        const auto hit = m.find_longest_match_if_in_namespace(q.data(), q.size(), 5, 6, [](const auto&) { return true; });
        REQUIRE(hit.found && hit.slot_id == 3 && hit.ckpt_id == 0 && hit.hit_len == 1100 && !hit.exact_full_prompt);
        REQUIRE(!m.find_longest_match_if_in_namespace(q.data(), q.size(), 5, 7, [](const auto&) { return true; }).found); // salt
        const int slot = 3 + i;
        REQUIRE(m.park_slot_in_namespace(slot, q, {{0, static_cast<int32_t>(q.size())}}, 5, 6, false,
                                         {3, m.parked_serial(3), 0}));
        m.touch(3);
        REQUIRE(m.lineage_cap_victims(slot, 1).empty());
        REQUIRE(m.select_lru_evict_slot(-1) != 3); // as recent as its last conversation
    }
    REQUIRE(m.evict_slot(3) && m.split_key(3) == 0u);
    REQUIRE(m.park_slot_in_namespace(3, r, {{0, static_cast<int32_t>(r.size())}}, 5, 6, false, {}));
    REQUIRE(m.split_key(3) == 0u); // the mark does not survive the slot
}

static void test_ledger() {
    ps::Ledger l;
    const auto p = conversation(1100, 1, 0);
    const uint64_t k = ps::key_of(p.data(), 1100, 1, 2);
    REQUIRE(k != 0u && k == ps::key_of(p.data(), 1100, 1, 2));
    REQUIRE(k != ps::key_of(p.data(), 1099, 1, 2) && k != ps::key_of(p.data(), 1100, 2, 2) && k != ps::key_of(p.data(), 1100, 1, 3));
    REQUIRE(l.ask(k));
    l.created(k);
    REQUIRE(!l.ask(k));
    l.used(k); // by the request that asked for it
    l.used(k);
    REQUIRE(!l.ask(k));
    l.used(k);
    REQUIRE(l.ask(k)); // it paid: again at once
    l.created(k);
    l.used(k);
    // Thrown out before anyone else used it, every time: one prefill per kSkipsToRetry + 1 requests.
    int made = 0;
    for (int i = 0; i < 900; ++i) {
        if (!l.ask(k)) continue;
        l.created(k);
        l.used(k);
        ++made;
    }
    REQUIRE(made == 900 / (ps::Ledger::kSkipsToRetry + 1));
    l.forget(k);
    REQUIRE(l.ask(k) && l.size() == 0u);
    for (uint64_t i = 1; i <= 1000; ++i) l.created(i);
    REQUIRE(l.size() == ps::Ledger::kMaxEntries && l.ask(1) && !l.ask(1000));
}

// A client's submit beside internal requests: no failure leaves its helper behind, and no more of them go than it takes.
static void test_submit_beside() {
    enum St { ok, full, no_memory, invalid, fatal };
    struct World {
        std::vector<uint64_t> in;     // internal requests that hold a slot, newest last
        std::vector<uint64_t> waited; // somebody waits for these
        int free = 0;                 // slots
        int tries = 0;
        std::vector<uint64_t> gone;
    };
    const auto world = [](std::vector<uint64_t> in, std::vector<uint64_t> waited, int free) {
        World w;
        w.in = std::move(in);
        w.waited = std::move(waited);
        w.free = free;
        return w;
    };
    const auto run = [](World& w, uint64_t helper, auto&& result) {
        return ps::submit_beside(helper, ok, full, no_memory, [&] { ++w.tries; return result(w); },
            [&](uint64_t id, bool idle) {
                const auto it = std::find(w.in.begin(), w.in.end(), id);
                if (it == w.in.end()) return false;
                if (idle && std::count(w.waited.begin(), w.waited.end(), id) != 0) return false;
                w.in.erase(it);
                w.gone.push_back(id);
                ++w.free;
                return true;
            },
            [&]() -> uint64_t { return w.in.empty() ? 0u : w.in.back(); });
    };
    const auto needs = [](int slots) { return [slots](World& w) { return w.free >= slots ? ok : full; }; };
    using Ids = std::vector<uint64_t>;

    World a = world({1, 2, 3}, {}, 1);
    REQUIRE(run(a, 3, needs(1)) == ok && a.gone.empty() && a.tries == 1);
    // The table is full: one goes, the own one first, and the others stay.
    World b = world({1, 2, 3}, {1, 2, 3}, 0);
    REQUIRE(run(b, 2, needs(1)) == ok && b.gone == Ids{2} && b.in == (Ids{1, 3}));
    World c = world({1, 2, 3}, {}, 0);
    REQUIRE(run(c, 0, needs(1)) == ok && c.gone == Ids{3});
    World d = world({1, 2, 3}, {}, 0);
    REQUIRE(run(d, 1, needs(2)) == ok && d.gone == (Ids{1, 3}) && d.in == Ids{2});
    World e = world({1, 2}, {}, 0); // it does not fit at all
    REQUIRE(run(e, 1, needs(9)) == full && e.in.empty() && e.tries == 3);

    // The client is refused for good: its helper leaves, unless another request waits for it. Nothing else is touched.
    for (const St bad : {invalid, fatal}) {
        World f = world({1, 2}, {1}, 4);
        REQUIRE(run(f, 2, [&](World&) { return bad; }) == bad && f.gone == Ids{2} && f.tries == 1);
        World g = world({1, 2}, {2}, 4);
        REQUIRE(run(g, 2, [&](World&) { return bad; }) == bad && g.gone.empty() && g.tries == 1);
        World h = world({1, 2}, {}, 4);
        REQUIRE(run(h, 0, [&](World&) { return bad; }) == bad && h.gone.empty() && h.tries == 1);
    }
    // No memory: once more without the helper, and only then the refusal. Without a helper it is refused at once.
    World m = world({1, 2}, {2}, 4);
    REQUIRE(run(m, 2, [](World& w) { return w.in.size() < 2 ? ok : no_memory; }) == ok && m.gone == Ids{2} && m.tries == 2);
    World n = world({1, 2}, {}, 4);
    REQUIRE(run(n, 2, [](World&) { return no_memory; }) == no_memory && n.gone == Ids{2} && n.tries == 2);
    World o = world({1, 2}, {}, 4);
    REQUIRE(run(o, 0, [](World&) { return no_memory; }) == no_memory && o.gone.empty() && o.tries == 1);

    // Any order of answers: it ends, and a refused client never leaves an own helper that nobody waits for.
    std::mt19937 rng(5);
    for (int i = 0; i < 50000; ++i) {
        World w;
        const int k = static_cast<int>(rng() % 6u);
        for (int j = 1; j <= k; ++j) {
            w.in.push_back(static_cast<uint64_t>(j));
            if (rng() % 2u) w.waited.push_back(static_cast<uint64_t>(j));
        }
        const uint64_t helper = k > 0 ? rng() % static_cast<uint32_t>(k + 1) : 0u;
        const St st = run(w, helper, [&](World&) { return static_cast<St>(rng() % 5u); });
        REQUIRE(w.tries <= k + 2);
        const bool stays = std::count(w.in.begin(), w.in.end(), helper) != 0;
        REQUIRE(st == ok || helper == 0 || !stays || std::count(w.waited.begin(), w.waited.end(), helper) != 0);
    }
}

int main() {
    test_switch();
    test_cut_point();
    test_worth();
    test_gate();
    test_ids();
    test_leader();
    test_park_and_reuse();
    test_ledger();
    test_submit_beside();
    std::printf("test_prefix_split_host: PASS\n");
    return 0;
}
