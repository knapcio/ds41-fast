// Host tests for DS41_PREFILL_SHARED (ds41_shared_prefill.hpp): which prompts share a pass over the experts, where a
// running reply gets its turn, the loan of the memory for the parts on two ranks (their caches must stay equal, also if
// one rank can lend less), and the order of the launches. The last part runs a small
// model on the shipping coroutines: every prompt must give the bits of a run on its own, with and without stops.
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700 // ucontext, in ds41_prefill_slice.hpp
#define _DARWIN_C_SOURCE 1
#endif
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_slice.hpp"
#include "ds41_shared_prefill.hpp"
#include "ds41_decode_share.hpp"
#include "ds41_tp2_expert_cache.hpp"

#include <array>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <vector>

#define CHECK(c) do { ++checks; if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace sp = ds41::shared_prefill;
namespace ps = ds41::prefill_slice;
using ds41::PrefillFairness;
using ds41::PrefillOrder;
using ds41::PrefillQueueItem;

static long checks = 0;
constexpr int kChunk = 16384;
constexpr int kShort = 512;

static void test_switch() {
    CHECK(sp::max_parts(1, nullptr) == 4 && sp::max_parts(1, "") == 4 && sp::max_parts(1, "0") == 0 && sp::max_parts(1, "1") == 0);
    CHECK(sp::max_parts(2, nullptr) == 0 && sp::max_parts(3, nullptr) == 0 && sp::max_parts(4, nullptr) == 0);
    CHECK(sp::max_parts(1, "2") == 2 && sp::max_parts(2, "4") == 4 && sp::max_parts(1, "99") == sp::kMaxParts);
    CHECK(sp::max_parts(3, "4") == 0 && sp::max_parts(4, "4") == 0); // all experts are in memory
}

static void test_pick() {
    const auto all = [](uint64_t) { return true; };
    const PrefillOrder srtf{true}, rr{false};
    const std::vector<PrefillQueueItem> q = {{1, 30000, 30000, 0}, {2, 15000, 15000, 0}, {3, 300, 300, 0},
                                             {4, 15500, 15500, 0}, {5, 900, 20000, 0}, {6, 16000, 16000, 0}};
    using V = std::vector<uint64_t>;
    // Shortest first. Prompt 5 has too few rows left, so nobody behind it takes part.
    CHECK((sp::pick_prompts(q, 2, 8, kChunk, kShort, {}, srtf, all) == V{2}));
    auto q2 = q;
    q2.erase(q2.begin() + 4);
    CHECK((sp::pick_prompts(q2, 2, 8, kChunk, kShort, {}, srtf, all) == V{2, 4, 6, 1}));
    CHECK((sp::pick_prompts(q2, 2, 3, kChunk, kShort, {}, srtf, all) == V{2, 4, 6}));
    CHECK((sp::pick_prompts(q2, 2, 8, kChunk, kShort, {}, srtf, [](uint64_t id) { return id != 6; }) == V{2, 4}));
    CHECK((sp::pick_prompts(q2, 2, 8, kChunk, kShort, {}, srtf, [](uint64_t id) { return id != 2; }).empty()));
    CHECK((sp::pick_prompts(q2, 3, 8, kChunk, kShort, {}, srtf, all).empty())); // a short prompt never leads
    // Round-robin: the longest wait first.
    auto q3 = q2;
    q3[4].wait_turns = 3; // 6
    q3[0].wait_turns = 2; // 1
    CHECK((sp::pick_prompts(q3, 6, 8, kChunk, kShort, {}, rr, all) == V{6, 1, 2, 4}));

    // The order is the one in which the scheduler takes the prompts one by one.
    std::mt19937 rng(7);
    for (int round = 0; round < 2000; ++round) {
        std::vector<PrefillQueueItem> queue;
        const int n = 1 + static_cast<int>(rng() % 9u);
        for (int i = 0; i < n; ++i) {
            const int32_t rows = sp::kMinRows + static_cast<int32_t>(rng() % 60000u);
            queue.push_back({static_cast<uint64_t>(i + 1), rows, rows, static_cast<uint32_t>(rng() % 4u)});
        }
        const PrefillOrder order{(rng() & 1u) != 0u};
        std::vector<uint64_t> one_by_one;
        PrefillFairness fairness{};
        for (auto rest = queue; !rest.empty();) {
            const auto plan = ds41::plan_interleaved_prefill(rest, kChunk, kShort, 16, &fairness, order);
            CHECK(plan.size() == 1u && !plan[0].is_short);
            one_by_one.push_back(plan[0].request_id);
            rest.erase(std::find_if(rest.begin(), rest.end(), [&](const auto& x) { return x.request_id == plan[0].request_id; }));
        }
        CHECK(sp::pick_prompts(queue, one_by_one[0], 16, kChunk, kShort, {}, order, all) == one_by_one);
    }
}

// The stops of a whole pass, as absolute layers.
static std::vector<int> stops(int rows, int tails, int chunk_layers) {
    std::vector<int> at;
    for (int layer = 0;;) {
        const uint32_t cut = sp::next_cut(layer, rows, tails, kChunk, chunk_layers);
        if (cut == 0u) return at;
        CHECK((cut & (cut - 1u)) == 0u && ps::valid_mask(cut));
        const int base = layer >= ds41::kNumEncoderLayers ? ds41::kNumEncoderLayers : 0;
        int l = base;
        while (!ps::cut_before(cut, l - base)) ++l;
        CHECK(l > layer && l < ds41::kNumLayers);
        at.push_back(layer = l);
    }
}

static void test_cuts() {
    using V = std::vector<int>;
    CHECK((stops(4 * kChunk, 4, 20) == V{5, 10, 15, 20, 25, 30, 35}));
    CHECK((stops(2 * kChunk, 2, 20) == V{10, 20, 30}));
    CHECK((stops(2 * kChunk, 0, 20) == V{10})); // no decoder tail behind L20
    CHECK((stops(2 * kChunk, 2, 2) == V{2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 30}));
    for (int parts = 2; parts <= sp::kMaxParts; ++parts) {
        for (int tails = 0; tails <= parts; ++tails) {
            for (const int rows : {sp::kMinRows, 5000, 15500, kChunk}) {
                for (const int chunk_layers : {2, 20}) {
                    int from = 0;
                    auto at = stops(parts * rows, tails, chunk_layers);
                    const bool tail_stop = std::find(at.begin(), at.end(), ds41::kNumEncoderLayers) != at.end();
                    CHECK(tail_stop == (tails > 0));
                    at.push_back(tails > 0 ? ds41::kNumLayers : ds41::kNumEncoderLayers);
                    for (const int l : at) { // no piece has more work than today's
                        const int layers = l - from;
                        if (from >= ds41::kNumEncoderLayers) CHECK(layers * tails <= 20 || layers <= ps::kMinCutLayer);
                        else CHECK(layers * parts * rows <= chunk_layers * kChunk || layers <= (from == 0 ? ps::kMinCutLayer : 1));
                        from = l;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// A small model. A "forward" reads and writes its own rows, shared scratch and the experts of its layer.

struct Model {
    static constexpr int kExperts = 12;
    std::array<uint64_t, 16> scratch{};   // of whichever part runs
    std::vector<uint64_t>    own;         // the bound part's streams, swapped like the runtime's pointers
    long                     reads = 0;   // cold experts

    static uint64_t mix(uint64_t x) { x ^= x >> 31; x *= 0x9E3779B97F4A7C15ULL; return x ^ (x >> 29); }
    static uint64_t expert(int layer, int e) { return mix(static_cast<uint64_t>(layer) * 1000u + static_cast<uint64_t>(e) + 1u); }
};

struct Toy {
    Model&                m;
    ps::Coroutine         co;
    int                   rows, last, layer = INT_MAX;
    std::vector<uint64_t> state, act, out;
    bool                  waits;

    Toy(Model& model, int seed, int n, int end, bool shared) : m(model), rows(n), last(end), waits(shared) {
        for (int i = 0; i < n; ++i) state.push_back(Model::mix(static_cast<uint64_t>(seed * 100000 + i)));
        act.resize(state.size());
        out.resize(state.size());
    }
    static void experts(int l, const std::vector<Toy*>& parts) {
        std::set<int> cold;
        for (Toy* t : parts) {
            for (size_t i = 0; i < t->act.size(); ++i) {
                const int e = static_cast<int>(t->act[i] % Model::kExperts);
                cold.insert(e);
                t->out[i] = t->act[i] * Model::expert(l, e);
            }
        }
        parts[0]->m.reads += static_cast<long>(cold.size());
    }
    bool forward() {
        for (int l = 0; l < last; ++l) {
            for (size_t i = 0; i < m.own.size(); ++i) { // attention: scratch is only valid until the wait
                m.scratch[i % m.scratch.size()] = Model::mix(m.own[i] + static_cast<uint64_t>(l));
                act[i] = m.scratch[i % m.scratch.size()] ^ (i ? m.own[i - 1] : 0u);
            }
            if (waits) {
                layer = l;
                if (!co.yield()) return false;
            } else {
                experts(l, {this});
            }
            for (size_t i = 0; i < m.own.size(); ++i) m.own[i] ^= Model::mix(out[i]);
        }
        return true;
    }
};

struct ToyOps {
    Model&                            m;
    std::vector<std::unique_ptr<Toy>> parts;
    std::vector<int>                  sweeps;
    const uint32_t*                   cuts = nullptr;
    ps::Coroutine*                    outer = nullptr;
    int*                              stop_layer = nullptr;
    bool                              tails = false;
    int                               fail_at = INT_MAX;

    int layer(int s) const { return parts[static_cast<size_t>(s)]->layer; }
    bool run(int s) {
        Toy& t = *parts[static_cast<size_t>(s)];
        m.scratch.fill(0x7F7F7F7F7F7F7F7FULL);
        m.own.swap(t.state);
        const auto st = t.co.suspended() ? t.co.resume() : t.co.start([&t] { return t.forward(); });
        m.own.swap(t.state);
        if (st == ps::Coroutine::State::Done) t.layer = INT_MAX;
        return st != ps::Coroutine::State::Done || t.co.result();
    }
    bool sweep(int l, const std::vector<int>& ids) {
        if (static_cast<int>(sweeps.size()) == fail_at) return false;
        std::vector<Toy*> now;
        for (const int s : ids) now.push_back(parts[static_cast<size_t>(s)].get());
        Toy::experts(l, now);
        sweeps.push_back(l);
        return true;
    }
    bool between(int l) {
        if (!cuts || !ps::cut_before(*cuts, tails ? l - ds41::kNumEncoderLayers : l)) return true;
        tails = l >= ds41::kNumEncoderLayers;
        *stop_layer = l;
        return outer->yield();
    }
};

static void test_pass() {
    std::mt19937 rng(11);
    int most_time_stops = 0;
    for (int round = 0; round < 300; ++round) {
        const int n = 1 + static_cast<int>(rng() % 8u); // one chunk alone: DS41_DECODE_SHARE
        std::vector<int> rows, last;
        int tails = 0, total = 0;
        ds41::decode_share::PassRows pass;
        for (int s = 0; s < n; ++s) {
            rows.push_back(1 + static_cast<int>(rng() % 40u));
            const bool final_chunk = (rng() % 3u) != 0u;
            last.push_back(final_chunk ? ds41::kNumLayers : ds41::kNumEncoderLayers);
            tails += final_chunk ? 1 : 0;
            total += rows.back();
            pass.add(rows.back(), final_chunk ? 0 : 100000);
        }
        Model alone_model;
        std::vector<std::vector<uint64_t>> want;
        for (int s = 0; s < n; ++s) {
            Toy t(alone_model, round * 10 + s, rows[static_cast<size_t>(s)], last[static_cast<size_t>(s)], false);
            alone_model.own = t.state;
            CHECK(t.forward());
            want.push_back(alone_model.own);
        }
        ds41::decode_share::LayerClock clock; // of a drive with any speed
        clock.note(20, false, 1, 20.0 + rng() % 9000u);
        clock.note(20, true, 1, 20.0 + rng() % 9000u);
        enum Stops { kNone, kByRows, kByTime };
        for (const Stops stops : {kNone, kByRows, kByTime}) {
            Model m;
            ToyOps ops{m, {}, {}};
            for (int s = 0; s < n; ++s) {
                ops.parts.push_back(std::make_unique<Toy>(m, round * 10 + s, rows[static_cast<size_t>(s)],
                                                          last[static_cast<size_t>(s)], true));
            }
            uint32_t cuts = 0u;
            int layer = 0, stopped = 0;
            ps::Coroutine outer;
            ops.cuts = &cuts;
            ops.outer = &outer;
            ops.stop_layer = &layer;
            const auto plan = [&] {
                cuts = stops == kByRows   ? sp::next_cut(layer, total, tails, 40, 20)
                       : stops == kByTime ? ds41::decode_share::next_cut(layer, pass, clock) : 0u;
            };
            plan();
            auto st = outer.start([&] { return sp::run_pass(ops, n); });
            while (st == ps::Coroutine::State::Suspended) {
                ++stopped;
                m.scratch.fill(rng()); // a decode step
                plan();
                st = outer.resume();
            }
            CHECK(outer.result());
            if (stops != kByTime) CHECK((stopped > 0) == (stops == kByRows && (tails > 0 || total > 40)));
            most_time_stops = std::max(most_time_stops, stops == kByTime ? stopped : 0);
            const int end = tails > 0 ? ds41::kNumLayers : ds41::kNumEncoderLayers;
            CHECK(static_cast<int>(ops.sweeps.size()) == end); // one per layer
            for (int l = 0; l < end; ++l) CHECK(ops.sweeps[static_cast<size_t>(l)] == l);
            for (int s = 0; s < n; ++s) CHECK(ops.parts[static_cast<size_t>(s)]->state == want[static_cast<size_t>(s)]);
            CHECK(m.reads <= alone_model.reads);
        }
        // A sweep that fails ends the pass, and the parts can be stopped where they wait.
        Model m;
        ToyOps ops{m, {}, {}};
        for (int s = 0; s < n; ++s) ops.parts.push_back(std::make_unique<Toy>(m, s, 3, ds41::kNumLayers, true));
        ops.fail_at = static_cast<int>(rng() % 40u);
        CHECK(!sp::run_pass(ops, n));
        for (const auto& t : ops.parts) {
            CHECK(t->co.suspended());
            t->co.abort();
            CHECK(!t->co.suspended());
        }
    }
    CHECK(most_time_stops > 5);
}

// ----- the loan on two ranks -----

// The vote of cluster_vote_ranks(): every rank gives its tag, 0 if it declines, and sees all of them.
struct TwoRanks {
    std::mutex              mu;
    std::condition_variable cv;
    uint64_t                tag[2] = {0u, 0u};
    int                     arrived = 0;
    bool                    broken = false;

    ds41::paired_32k::ClusterVoteResult vote(int rank, bool ok, uint64_t mine) {
        std::unique_lock<std::mutex> lk(mu);
        tag[rank] = ok ? mine : 0u;
        ++arrived;
        cv.notify_all();
        cv.wait(lk, [&] { return arrived == 2; });
        return ds41::paired_32k::evaluate_cluster_vote(tag, 2, ok, mine, !broken);
    }
};

struct LoanRank {
    static constexpr size_t kSlot = size_t{8} << 20;
    // On the heap: one directory takes 0.7 MB, and test_loan() has a dozen of them.
    std::unique_ptr<ds41::tp2::Tp2ExpertCacheDir> heap = std::make_unique<ds41::tp2::Tp2ExpertCacheDir>();
    ds41::tp2::Tp2ExpertCacheDir& dir = *heap;
    std::set<int>    cannot_lend; // layers whose slots are in the display carveout
    bool             refuse = false;
    std::vector<int> work{3, 16384, 1, 0, 16384, 2, 0, 9000, 5, 0};
    sp::LoanResult   result = sp::LoanResult::Failed;
    std::array<uint32_t, ds41::kNumLayers> slots{};

    LoanRank() {
        ds41::tp2::Tp2ExpertCacheConfig cfg{};
        cfg.avg_cap = 268u;
        CHECK(dir.init(cfg));
    }
    // As ShareOps::plan(), tag() and borrow().
    template <class Vote> void run(int ranks, Vote&& vote) {
        std::array<uint32_t, ds41::kNumLayers> lendable{};
        for (int l = sp::kFirstLender; l < ds41::kNumLayers; ++l) {
            const auto& d = dir.layer(static_cast<uint32_t>(l));
            if (cannot_lend.count(l) == 0u) {
                lendable[static_cast<size_t>(l)] = ds41::tp1_lm::lendable_slots(d.base_cap(), d.pin_count());
            }
        }
        const std::vector<size_t> bytes(60, 9 * kSlot + 4096); // 1,080 slots, 54 per layer
        std::vector<ds41::tp1_lm::Place> at;
        const bool planned = ds41::tp1_lm::place_ranges(bytes, kSlot, lendable, sp::kFirstLender, slots, at);
        result = sp::take_loan(ranks, planned, ds41::tp1_lm::agreement_tag(work, slots), vote, [&] {
            std::vector<ds41::tp2::EvictedLoanSlot> evicted;
            return !refuse && dir.lend_slots(slots, evicted);
        });
    }
    uint64_t digest() const { return dir.state_digest_u64(); }
};

static void test_loan() {
    using R = sp::LoanResult;
    const uint64_t before = LoanRank().digest();
    const auto run = [](LoanRank& a, LoanRank& b, bool broken = false) {
        TwoRanks link;
        link.broken = broken;
        LoanRank* rank[2] = {&a, &b};
        std::thread t[2];
        for (int r = 0; r < 2; ++r) {
            t[r] = std::thread([&, r] { rank[r]->run(2, [&](bool ok, uint64_t tag) { return link.vote(r, ok, tag); }); });
        }
        for (auto& x : t) x.join();
        CHECK(link.arrived == 2); // both vote once, whatever they have planned
    };
    {
        LoanRank a, b;
        run(a, b);
        CHECK(a.result == R::Taken && b.result == R::Taken && a.slots == b.slots);
        CHECK(a.digest() == b.digest() && a.digest() != before);
        a.dir.return_slots();
        b.dir.return_slots();
        CHECK(a.digest() == b.digest());
    }
    // One rank can lend fewer slots. With 2 layers less it finds another plan, with 19 less none. Both run the chunks one
    // after the other, and nobody has lost an expert.
    for (const int less : {2, 19}) {
        for (const bool second : {false, true}) {
            LoanRank a, b;
            for (int i = 0; i < less; ++i) (second ? b : a).cannot_lend.insert(ds41::kNumLayers - 1 - i);
            run(a, b);
            CHECK(a.slots != b.slots);
            CHECK(a.result == R::Declined && b.result == R::Declined);
            CHECK(a.digest() == before && b.digest() == before);
        }
    }
    {
        LoanRank a, b; // the same slots for other chunks
        b.work[1] = 16000;
        run(a, b);
        CHECK(a.slots == b.slots && a.result == R::Declined && b.result == R::Declined);
        CHECK(a.digest() == before && b.digest() == before);
    }
    {
        LoanRank a, b; // agreed, but one directory refuses: only a stop is safe
        b.refuse = true;
        run(a, b);
        CHECK(a.result == R::Taken && b.result == R::Failed && b.digest() == before);
    }
    {
        LoanRank a, b;
        run(a, b, /*broken=*/true);
        CHECK(a.result == R::Failed && b.result == R::Failed && a.digest() == before && b.digest() == before);
    }
    // One rank alone falls back.
    const auto alone = [](bool ok, uint64_t tag) { return ds41::paired_32k::evaluate_cluster_vote(&tag, 1, ok, tag, true); };
    LoanRank a, b;
    a.run(1, alone);
    CHECK(a.result == R::Taken);
    b.refuse = true;
    b.run(1, alone);
    CHECK(b.result == R::Declined && b.digest() == before);
}

int main() {
    test_switch();
    test_pick();
    test_cuts();
    test_pass();
    test_loan();
    std::printf("test_shared_prefill_host: %ld checks passed\n", checks);
    return 0;
}
