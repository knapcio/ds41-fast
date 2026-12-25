// tests/test_prefix_split_host.cpp: DS41_PREFIX_SPLIT, a checkpoint behind the shared beginning of new conversations
// (include/ds41_prefix_split.hpp).
//   - where the cut is, and when it is worth a prefill of its own;
//   - every cut that is taken passes the checkpoint rule of the engine, so the split never prefills a beginning that
//     nobody may continue from;
//   - the internal request, cancelled at its prompt end, parks as an ordinary checkpoint, and N later conversations find it;
//   - a beginning whose checkpoint is thrown out all the time is not computed all the time;
//   - whatever happens to a client or to the internal request, every client is served, nothing stays behind the last one, and
//     nobody waits longer than without the switch, except for the short chunks behind the beginning (and the rows of one
//     more prompt in a shared pass).
#include "ds41_prefix_cancel_park.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_prefix_split.hpp"
#include "ds41_reuse_cost.hpp"
#include "ds41_sched.hpp"
#include "ds41_shared_prefill.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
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
namespace rc = ds41::reuse_cost;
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

// The step of the engine around internal requests, with its own rules, planner, shared passes and running donors
// (DS41_PREFIX_INFLIGHT_SHARE). A pass of cold prompts takes 7 s and its rows, as with the experts on the drive, and a short chunk
// behind a checkpoint half a second.
struct Engine {
    enum St { ok, full, no_memory, invalid };
    enum Guard : unsigned { kRule = 1, kCircle = 2, kWatch = 4 };
    static constexpr int32_t kChunk = 16384, kShortRows = 512;
    struct Req {
        std::vector<int32_t> prompt;
        uint64_t serial = 0;
        pr::InflightHold hold;
        pr::Provenance prov;
        int32_t done = 0, first_chunk = 0;
        uint32_t wait_turns = 0;
        bool internal = false, cancelled = false, faulted = false, micro = false;
        int32_t len() const { return static_cast<int32_t>(prompt.size()); }
    };
    static constexpr double kShort = 0.5;
    bool split = true;
    int parts = 1;
    size_t slots = 16;
    uint32_t pieces = 1;                     // a pass is suspended up to pieces - 1 times
    std::mt19937 rng{1};
    std::map<uint64_t, Req> reqs;
    std::vector<std::vector<int32_t>> cached; // prompts of finished conversations
    std::vector<std::vector<int32_t>> stored; // shared beginnings with their checkpoint
    std::vector<uint64_t> pass;               // suspended
    uint32_t left = 0;
    ps::Ledger ledger;
    ps::HoldWatch watch;
    unsigned guards = kRule | kCircle | kWatch; // against requests that wait for each other
    int given_up = 0;                           // holds that a guard dropped
    ds41::PrefillFairness fairness;
    uint64_t serials = 0, internals = 0, steps = 0;
    double now = 0;
    int waited = 0, faults_of_internal = 0;
    std::map<uint64_t, double> first;         // first token of each client, -1 = cancelled or faulted

    bool in_pass(uint64_t id) const { return std::count(pass.begin(), pass.end(), id) != 0; }
    ps::Party party(uint64_t id, const Req& q) const { return {q.serial, q.hold.split ? q.hold.leader_serial : 0u, q.internal, q.cancelled, q.faulted, in_pass(id)}; }
    bool awaited(uint64_t serial) const {
        return std::any_of(reqs.begin(), reqs.end(), [&](const auto& kv) { return ps::waits_for(party(kv.first, kv.second), serial); });
    }
    bool clients() const { return std::any_of(reqs.begin(), reqs.end(), [](const auto& kv) { return !kv.second.internal; }); }
    static bool starts_with(const std::vector<int32_t>& p, const std::vector<int32_t>& b) {
        return b.size() < p.size() && std::equal(b.begin(), b.end(), p.begin());
    }
    int32_t stored_len(const std::vector<int32_t>& p) const {
        size_t best = 0;
        for (const auto& b : stored) if (starts_with(p, b)) best = std::max(best, b.size());
        return static_cast<int32_t>(best);
    }
    static pr::DispatchThresholds disp() { return pr::with_class_min({}, 1025); }
    rc::Passes passes() const {
        rc::Passes p;
        if (parts < 2) return p;
        p.chunk = kChunk;
        p.own = 2;
        p.own_tail = true;
        p.prompts = parts;
        p.short_rows = kShortRows;
        for (const auto& [id, q] : reqs) {
            if (!q.hold.active() && !q.cancelled && !q.faulted && !in_pass(id)) p.note_waiting(q.len(), q.len() - q.done, can_share(q));
        }
        return p;
    }
    static bool can_share(const Req& q) { return !q.micro && q.first_chunk == 0; }
    bool next_leader(uint64_t& id) const {
        const auto it = reqs.find(id);
        if (it == reqs.end() || !it->second.hold.active()) return false;
        const auto lead = reqs.find(it->second.hold.leader_id);
        if (lead == reqs.end() || lead->second.serial != it->second.hold.leader_serial) return false;
        id = lead->first;
        return true;
    }
    bool circle(uint64_t id, uint64_t leader) const {
        return (guards & kCircle) != 0u && split && ps::closes_circle(id, leader, [&](uint64_t& x) { return next_leader(x); });
    }
    // A running prompt that has the beginning, or will have it.
    pr::InflightChoice running_donor(const Req& q) const {
        std::vector<pr::LiveDonor> donors;
        for (const auto& [id, d] : reqs) {
            pr::LiveDonor x;
            x.slot_id = static_cast<int32_t>(d.serial);
            x.request_id = id;
            x.serial = d.serial;
            x.tokens = d.prompt.data();
            x.prompt_len = d.len();
            x.prefill_done = x.seq_len = d.done;
            x.first_chunk = d.first_chunk;
            x.cancelled = d.cancelled;
            x.faulted = d.faulted;
            x.waiting = d.hold.active();
            x.no_reuse = (guards & kRule) != 0u && q.internal && !ps::may_lead_internal(d.done, in_pass(id));
            x.prov = d.prov;
            donors.push_back(x);
        }
        std::sort(donors.begin(), donors.end(), [](const auto& l, const auto& r) { return l.serial < r.serial; });
        pr::InflightRequest rq;
        rq.prompt = q.prompt.data();
        rq.prompt_len = q.len();
        rq.level = 2;
        rq.chunk = kChunk;
        rq.disp = disp();
        auto c = pr::choose_live_donor(rq, donors, [](const pr::LiveDonor&, int32_t lcp) { return lcp; });
        if (c.action != pr::InflightAction::kNone && !rc::pays(q.len(), c.plan.replay_start, c.plan.first_chunk, passes())) c = {};
        return c;
    }
    void hold(Req& q, const pr::InflightChoice& c) { q.hold = {c.request_id, c.serial, c.donor_done, c.plan.keep_len, c.split}; }
    void attach(Req& q, const pr::InflightChoice& c) {
        q.hold = {};
        q.done = c.plan.replay_start;
        q.first_chunk = c.plan.first_chunk;
    }
    void wait_for_leader(uint64_t id, Req& q) {
        std::vector<ps::Leader> ls;
        for (const auto& [h, l] : reqs) {
            if (l.internal) ls.push_back({h, l.serial, l.prompt.data(), l.len(), l.done, 0, !l.faulted && (!l.cancelled || l.done >= l.len())});
        }
        const int i = ps::pick_leader(ls, q.prompt.data(), q.len(), stored_len(q.prompt), ps::kCheckpointMinTokens, parts > 1);
        if (i < 0 || circle(id, ls[static_cast<size_t>(i)].request_id)) return;
        const auto& l = ls[static_cast<size_t>(i)];
        q.hold = {l.request_id, l.serial, l.prefill_done, l.len, true};
    }
    void admit(uint64_t id, Req& q) { // behind a shared beginning, a running prompt, or cold
        if (split && !q.internal) wait_for_leader(id, q);
        if (q.hold.active()) return;
        const auto c = running_donor(q);
        if (stored_len(q.prompt) > 0 && !q.internal) start(q);
        else if (c.action == pr::InflightAction::kHold) hold(q, c);
        else if (c.action == pr::InflightAction::kAttach) attach(q, c);
    }
    void start(Req& q) { // cold, or behind a checkpoint
        q.hold = {};
        q.done = split ? stored_len(q.prompt) : 0;
        q.micro = q.done > 0;
        waited += q.micro ? 1 : 0;
    }
    uint64_t helper_for(const std::vector<int32_t>& p) {
        if (2 * reqs.size() + 2 > slots) return 0;
        int32_t common_len = 0;
        for (const auto& c : cached) common_len = std::max(common_len, common(c, p));
        for (const auto& [_, q] : reqs) if (!q.internal && !q.cancelled && !q.faulted) common_len = std::max(common_len, common(q.prompt, p));
        const int32_t P = static_cast<int32_t>(p.size()), reuse = stored_len(p);
        const int32_t c = ps::cut_point(p.data(), P, common_len, ps::kCheckpointMinTokens);
        if (!ps::worth(c, P, reuse, ps::kCheckpointMinTokens, parts > 1)) return 0;
        Req probe;
        probe.prompt = p;
        wait_for_leader(0, probe);
        if (probe.hold.active()) return 0;
        const uint64_t key = ps::key_of(p.data(), c, 0, 0);
        if (!ledger.ask(key)) return 0;
        ledger.created(key);
        const uint64_t id = ps::kInternalIdBase | ++internals;
        Req h;
        h.prompt.assign(p.begin(), p.begin() + c);
        h.serial = ++serials;
        h.internal = true;
        admit(id, h);
        reqs[id] = std::move(h);
        for (auto& [qid, q] : reqs) {
            if (!q.hold.active() && ps::may_start_waiting(party(qid, q), q.done)) wait_for_leader(qid, q);
        }
        return id;
    }
    // `refuse`: what the engine says to this client for a reason of its own.
    St submit(uint64_t id, const std::vector<int32_t>& p, St refuse = ok) {
        const uint64_t helper = split ? helper_for(p) : 0;
        return ps::submit_beside(helper, ok, full, no_memory, [&] {
            if (refuse != ok) return refuse;
            if (reqs.size() >= slots) return full;
            Req q;
            q.prompt = p;
            q.serial = ++serials;
            admit(id, q);
            reqs[id] = std::move(q);
            return ok;
        }, [&](uint64_t h, bool idle) {
            const auto it = reqs.find(h);
            if (it == reqs.end() || in_pass(h) || (idle && awaited(it->second.serial))) return false;
            reqs.erase(it);
            return true;
        }, [&]() -> uint64_t {
            uint64_t best = 0;
            for (const auto& [h, q] : reqs) {
                if (q.internal && !in_pass(h) && (best == 0 || !awaited(q.serial) || awaited(reqs[best].serial))) best = h;
            }
            return best;
        });
    }
    static int32_t next_rows(const Req& q) { return q.first_chunk > 0 ? q.first_chunk : std::min(kChunk, q.len() - q.done); }
    void resolve_holds() {
        std::vector<std::pair<uint64_t, uint64_t>> held;
        for (const auto& [id, q] : reqs) if (q.hold.active() && !q.cancelled && !q.faulted) held.push_back({q.serial, id});
        std::sort(held.begin(), held.end());
        uint64_t state = 0;
        for (const auto& serial_id : held) {
            const uint64_t id = serial_id.second;
            Req& q = reqs.at(id);
            const auto lead = reqs.find(q.hold.leader_id);
            const bool found = lead != reqs.end();
            if (q.hold.split) {
                if (!found || lead->second.serial != q.hold.leader_serial) start(q);
                continue;
            }
            const bool needs = pr::hold_needs_plan(q.hold, found, found ? lead->second.serial : 0u,
                                                   found && (lead->second.cancelled || lead->second.faulted),
                                                   found && in_pass(lead->first), found ? lead->second.done : 0);
            pr::resolve_hold(needs, [&] {
                auto c = running_donor(q);
                if (c.action == pr::InflightAction::kHold && circle(id, c.request_id)) c = {};
                return c;
            }, [&](const pr::InflightChoice& c) { hold(q, c); }, [&](const pr::InflightChoice& c, bool* done) {
                attach(q, c);
                return *done = true;
            }, [&] { q.hold = {}; });
        }
        for (const auto& [_, q] : reqs) state += static_cast<uint64_t>(q.done) + 1u;
        const bool stuck = watch.stuck(!held.empty(), state + left, 100.0 * ++steps) && (guards & kWatch) != 0u;
        for (const auto& [_, id] : held) {
            Req& q = reqs.at(id);
            if (!q.hold.active() || !split || (!stuck && !circle(id, q.hold.leader_id))) continue;
            q.hold = {};
            ++given_up;
        }
    }
    void step(uint32_t fault_1_in = 0) {
        std::vector<uint64_t> ids;
        for (const auto& kv : reqs) ids.push_back(kv.first);
        const auto is_awaited = [&](uint64_t s) { return awaited(s); };
        for (const uint64_t id : ids) {
            if (in_pass(id)) continue;
            Req& q = reqs.at(id);
            const ps::Party self = party(id, q);
            if (ps::given_up(self, is_awaited)) q.cancelled = true;
            const auto lead = self.leader != 0 ? reqs.find(q.hold.leader_id) : reqs.end();
            if (lead != reqs.end() && ps::stays_with_leader(self, party(lead->first, lead->second), is_awaited)) {
                lead->second.cancelled = true;
                continue;
            }
            if (!q.cancelled && !q.faulted) continue;
            if (!q.internal) first[id] = -1;
            else if (!q.faulted && q.done >= q.len()) stored.push_back(q.prompt);
            reqs.erase(id);
        }
        resolve_holds();
        if (pass.empty()) {
            std::vector<ds41::PrefillQueueItem> queue;
            for (const auto& [id, q] : reqs) {
                if (q.hold.active() || q.cancelled || q.faulted) continue;
                ds41::PrefillQueueItem item{id, q.len() - q.done, q.len(), q.wait_turns, 0, q.serial};
                for (const auto& [_, w] : reqs) {
                    if (w.hold.leader_serial != q.serial || w.cancelled || w.faulted) continue;
                    if (w.hold.split) ps::take_place(item, w.len() - q.done, w.wait_turns, w.serial);
                    else item.unblock_tokens = w.hold.rows_left(q.done);
                }
                queue.push_back(item);
            }
            ds41::PrefillOrder order;
            order.srtf = order.one_group = true;
            const auto plan = ds41::plan_interleaved_prefill(queue, kChunk, kShortRows, 1, &fairness, order);
            if (plan.empty()) return;
            if (parts > 1 && !plan[0].is_short) {
                pass = ds41::shared_prefill::pick_prompts(queue, plan[0].request_id, parts, kChunk, kShortRows, fairness, order,
                                                          [&](uint64_t id) { return can_share(reqs.at(id)); });
            }
            if (pass.empty()) pass = {plan[0].request_id};
            double cost = reqs.at(pass[0]).micro ? kShort : 7;
            for (const uint64_t id : pass) cost += reqs.at(id).micro ? 0 : next_rows(reqs.at(id)) / 2500.0;
            now += cost;
            for (const auto& item : queue) if (!in_pass(item.request_id)) ++reqs.at(item.request_id).wait_turns;
            left = rng() % pieces;
        } else {
            --left;
        }
        if (left > 0) return;
        for (const uint64_t id : pass) {
            Req& q = reqs.at(id);
            const int32_t rows = next_rows(q);
            q.prov.observe_prefill_chunk(q.done, rows, q.len(), kChunk, disp(), true);
            q.done += rows;
            q.first_chunk = 0;
            q.micro = false;
            if (q.done < q.len()) continue;
            if (fault_1_in != 0 && rng() % fault_1_in == 0) {
                q.faulted = true;
                faults_of_internal += q.internal ? 1 : 0;
            } else if (q.internal) {
                q.cancelled = true; // it parks in the next step
            } else if (!q.cancelled) {
                first[id] = now;
                cached.push_back(q.prompt);
                reqs.erase(id);
            }
        }
        pass.clear();
    }
    // The front end steps only while it has a client. Returns false if they are not served.
    bool finishes(uint32_t fault_1_in = 0) {
        for (int i = 0; clients(); ++i) {
            if (i >= 2000) return false;
            step(fault_1_in);
        }
        REQUIRE(reqs.empty() && pass.empty());
        return true;
    }
    void run(uint32_t fault_1_in = 0) { REQUIRE(finishes(fault_1_in) && given_up == 0); }
};

// Several conversations with one beginning arrive at once, and something happens to the internal request or to a client.
static void test_waiting_prompts() {
    const auto prompt = [](int i, int32_t head = 6000) { return conversation(head, 30 + 7 * i, i); };
    for (const int parts : {1, 4}) {
        for (const uint32_t pieces : {1u, 4u}) {
            const auto fresh = [&] {
                Engine e;
                e.parts = parts;
                e.pieces = pieces;
                for (uint64_t i = 1; i <= 4; ++i) REQUIRE(e.submit(i, prompt(static_cast<int>(i))) == Engine::ok);
                REQUIRE(e.internals == 1 && e.reqs.size() == 5); // one prefill of the beginning, and all four wait for it
                for (uint64_t i = 1; i <= 4; ++i) REQUIRE(e.reqs.at(i).hold.split);
                return e;
            };
            Engine e = fresh();
            e.run();
            REQUIRE(e.stored.size() == 1 && e.waited == 4 && e.now < 7 + 6000 / 2500.0 + 4 * Engine::kShort + 0.01);
            // A later conversation finds it.
            REQUIRE(e.submit(9, prompt(9)) == Engine::ok && e.reqs.size() == 1 && e.reqs.at(9).done == 6000);
            e.run();

            // The internal request has a numerical fault: no checkpoint, everybody computes the prompt.
            e = fresh();
            e.step();
            while (!e.pass.empty()) e.step();
            e.reqs.at(ps::kInternalIdBase | 1).cancelled = false;
            e.reqs.at(ps::kInternalIdBase | 1).faulted = true;
            e.run();
            REQUIRE(e.stored.empty() && e.waited == 0);
            for (uint64_t i = 1; i <= 4; ++i) REQUIRE(e.first.at(i) > 0);

            // It is withdrawn because the table is full: the client that needs the slot gets it.
            e = fresh();
            e.slots = 5;
            REQUIRE(e.submit(9, conversation(900, 30, 9)) == Engine::ok && e.reqs.size() == 5);
            e.run();
            REQUIRE(e.stored.empty());
            for (const uint64_t i : {1, 2, 3, 4, 9}) REQUIRE(e.first.at(i) > 0);

            // Clients leave, the one that asked for it too: the others keep it. All leave, in any step: nothing stays.
            e = fresh();
            e.reqs.at(1).cancelled = e.reqs.at(2).cancelled = true;
            e.run();
            REQUIRE(e.stored.size() == 1 && e.first.at(1) < 0 && e.first.at(2) < 0 && e.first.at(3) > 0 && e.first.at(4) > 0);
            for (int steps = 0; steps < 12; ++steps) {
                e = fresh();
                for (int i = 0; i < steps && e.clients(); ++i) e.step();
                for (auto& [_, q] : e.reqs) if (!q.internal) q.cancelled = true;
                e.run();
            }
        }
    }
    // The client is refused behind its helper.
    for (const auto st : {Engine::full, Engine::no_memory, Engine::invalid}) {
        Engine e;
        e.cached.push_back(prompt(1));
        REQUIRE(e.submit(2, prompt(2), st) == st && e.internals == 1 && e.reqs.empty());
        // Another prompt was queued and waits for it by now: it stays for that one, unless its slot or memory is needed.
        Engine f;
        REQUIRE(f.submit(1, prompt(1)) == Engine::ok && f.submit(2, prompt(2), st) == st && f.internals == 1);
        REQUIRE(f.reqs.size() == (st == Engine::invalid ? 2u : 1u));
        f.run();
        REQUIRE(f.first.at(1) > 0 && f.stored.size() == (st == Engine::invalid ? 1u : 0u));
    }
}

// Two or three prompts with the same beginning in one batch, before the engine takes a step. From 8,192 tokens on a running prompt
// is a donor as well: the internal request waited for the first prompt, and that one for the internal request.
static void test_arrive_together() {
    int hangs[2] = {0, 0}, cases = 0;
    double sum_on = 0, sum_off = 0;
    for (const int parts : {4, 1}) { // one node, two nodes
        for (const int32_t head : {600, 5000, 10000, 15000, 25000, 50000}) {
            for (const int n : {2, 3}) {
                std::vector<int> order = {0, 1, 2};
                order.resize(static_cast<size_t>(n));
                do {
                    const auto batch = [&](bool split, unsigned guards, uint32_t pieces) {
                        Engine e;
                        e.parts = parts;
                        e.split = split;
                        e.guards = guards;
                        e.pieces = pieces;
                        const int32_t rest[3] = {30, 300, 900};
                        for (int i = 0; i < n; ++i) {
                            REQUIRE(e.submit(static_cast<uint64_t>(i + 1), conversation(head, rest[order[static_cast<size_t>(i)]], i)) == Engine::ok);
                        }
                        return e;
                    };
                    Engine off = batch(false, 0, 1), on = batch(true, 7, 1);
                    off.run();
                    on.run();
                    REQUIRE(on.internals == 1 && on.waited == n);
                    for (const auto& [id, s] : on.first) {
                        REQUIRE(s > 0 && s <= off.first.at(id) + n * Engine::kShort + 0.01);
                        sum_on += s;
                        sum_off += off.first.at(id);
                    }
                    // Without the guards the prompts hang, and each guard alone is enough.
                    Engine bare = batch(true, 0, 1);
                    if (!bare.finishes()) ++hangs[parts == 1];
                    for (const unsigned g : {Engine::kRule, Engine::kCircle, Engine::kWatch}) {
                        Engine e = batch(true, g, 1);
                        REQUIRE(e.finishes());
                        for (const auto& kv : e.first) REQUIRE(kv.second > 0);
                    }
                    // Each party is cancelled, before any of the first steps.
                    for (const unsigned g : {7u, 1u, 2u, 4u}) {
                        for (int who = 0; who <= n; ++who) {
                            for (int when = 0; when < 6; ++when) {
                                Engine e = batch(true, g, 1 + static_cast<uint32_t>(when % 3));
                                for (int i = 0; i < when && e.clients(); ++i) e.step();
                                const uint64_t id = who == n ? ps::kInternalIdBase | 1u : static_cast<uint64_t>(who + 1);
                                const auto it = e.reqs.find(id);
                                if (it != e.reqs.end()) it->second.cancelled = true;
                                REQUIRE(e.finishes() && (g != 7u || e.given_up == 0));
                                for (int i = 1; i <= n; ++i) REQUIRE(static_cast<uint64_t>(i) == id || e.first.at(static_cast<uint64_t>(i)) > 0);
                                ++cases;
                            }
                        }
                    }
                } while (std::next_permutation(order.begin(), order.end()));
            }
        }
    }
    std::printf("  together: %d cancelled cases, first tokens %.0f instead of %.0f s in all; without the guards %d + %d batches hang\n",
                cases, sum_on, sum_off, hangs[0], hangs[1]);
    REQUIRE(hangs[0] > 0 && hangs[1] > 0);

    // The watch: only without any progress, for some steps and some time.
    ps::HoldWatch w;
    for (int i = 0; i < 1000; ++i) REQUIRE(!w.stuck(true, static_cast<uint64_t>(i / 50), i * 1000.0) && !w.stuck(false, 0, i * 1000.0));
    int steps = 0;
    while (!w.stuck(true, 5, 100.0 * ++steps)) REQUIRE(steps < 1000);
    REQUIRE(steps > ps::HoldWatch::kIdleSteps);
    ps::HoldWatch fast;
    for (int i = 0; i < 1000; ++i) REQUIRE(!fast.stuck(true, 5, i * 0.001)); // the steps of an idle engine take no time
}

static void test_waiting_prompts_random() {
    std::mt19937 rng(11);
    int attached = 0, faults = 0, refused = 0;
    for (int round = 0; round < 3000; ++round) {
        Engine e;
        e.parts = rng() % 2u ? 4 : 1;
        e.pieces = 1u + rng() % 4u;
        e.slots = 3u + rng() % 14u;
        e.rng.seed(static_cast<uint32_t>(round));
        uint64_t id = 0;
        for (int i = 0; i < 40; ++i) {
            if (rng() % 2u) {
                // One of three beginnings, each a start of the next one, or a text of its own.
                const int32_t head = (round % 2 ? 600 : 9000) * (1 + static_cast<int32_t>(rng() % 4u));
                auto p = conversation(head, 1 + static_cast<int32_t>(rng() % 900u), static_cast<int>(rng() % 50u));
                if (head % 2400 == 0) p[0] = static_cast<int32_t>(++id);
                const auto st = e.submit(++id, p, rng() % 6u ? Engine::ok : static_cast<Engine::St>(1u + rng() % 3u));
                refused += st != Engine::ok ? 1 : 0;
                if (!e.clients()) REQUIRE(e.reqs.empty());
            }
            for (auto& [_, q] : e.reqs) if (!q.internal && rng() % 12u == 0) q.cancelled = true;
            if (e.clients()) e.step(20);
            if (!e.clients()) REQUIRE(e.reqs.empty() && e.pass.empty());
        }
        e.run(20);
        attached += e.waited;
        faults += e.faults_of_internal;
    }
    std::printf("  random clients: %d continued from a shared beginning, %d internal faults, %d refused\n", attached, faults, refused);
    REQUIRE(attached > 1000 && faults > 100 && refused > 1000);
}

// Nobody waits a pass longer than without the switch: the internal request stands where the first prompt that waits for it would
// stand, and shares the pass of the others. What remains are the short chunks behind the beginning.
static void test_nobody_waits_longer() {
    { // The four prompts of 6K from the live test. The first one was the last to answer, after 7.7 instead of 2.3 s.
        Engine e;
        for (int i = 0; i < 4; ++i) REQUIRE(e.submit(static_cast<uint64_t>(i + 1), conversation(6000, 43 + 30 * i, i)) == Engine::ok);
        e.run();
        for (const auto& [_, t] : e.first) REQUIRE(t <= 7 + 6000 / 2500.0 + 4 * Engine::kShort + 0.01);
    }
    std::mt19937 rng(12);
    double gain = 0, most = 0;
    for (int round = 0; round < 4000; ++round) {
        Engine on, off;
        off.split = false;
        on.parts = off.parts = rng() % 2u ? 4 : 1;
        const int n = 2 + static_cast<int>(rng() % 6u);
        for (int i = 0; i < n; ++i) {
            // Beginnings of more than 1,024 tokens: a shorter chunk shares no pass.
            auto p = conversation(1100 * (1 + static_cast<int32_t>(rng() % 3u)), 10 + static_cast<int32_t>(rng() % 4000u), i);
            if (rng() % 3u == 0) p[0] = 90000 + i; // a text of its own
            REQUIRE(on.submit(static_cast<uint64_t>(i + 1), p) == Engine::ok && off.submit(static_cast<uint64_t>(i + 1), p) == Engine::ok);
        }
        on.run();
        off.run();
        for (const auto& [id, t] : off.first) {
            const double later = on.first.at(id) - t;
            most = std::max(most, later);
            gain -= later;
            // The beginning takes one place in a shared pass instead of several, so one more prompt may join it with its rows.
            // Never a pass more.
            REQUIRE(on.parts == 1 ? later <= on.waited * Engine::kShort + 0.01 : later < 7);
        }
    }
    std::printf("  prompts at the same moment: %.0f s less waiting in all, nobody more than %.1f s longer\n", gain, most);
    REQUIRE(gain > 0);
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
    test_waiting_prompts();
    test_arrive_together();
    test_waiting_prompts_random();
    test_nobody_waits_longer();
    std::printf("test_prefix_split_host: PASS\n");
    return 0;
}
