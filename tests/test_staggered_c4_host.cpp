// Host tests for two opt-in scheduler switches, both 0 by default and both about several prompts of
// at most 16K tokens that arrive close together (the staggered C4 benchmark):
//   DS41_PREFILL_SRTF_TIE_ROWS     prompts of nearly the same length run in arrival order
//   DS41_PREFILL_SLICE_MAX_GAP_MS  a prompt inside DS41_PREFILL_SLICE_GRACE_MS is cut into a few pieces
//
// The last part runs the shipping planners (plan_interleaved_prefill, in_grace, next_cut,
// hold_for_decode, plan_paired_32k) through a step loop shaped like step_locked_tp4. The durations are
// fitted to event times of live runs, and the model with both switches off has to reproduce those runs.
// Results with a switch on are predictions of this model, not measurements.
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE 1
#endif
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_slice.hpp"
#include "ds41_sched.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace ps = ds41::prefill_slice;
using ds41::PrefillFairness;
using ds41::PrefillOrder;
using ds41::PrefillQueueItem;

constexpr int kChunk = 16384;
constexpr int kShort = 512;
constexpr PrefillOrder kExact{true};
constexpr PrefillOrder kTie{true, PrefillOrder::kMaxWaitTurns, 1024};
constexpr uint32_t N = PrefillOrder::kMaxWaitTurns;

static uint64_t pick(const std::vector<PrefillQueueItem>& q, PrefillOrder o) {
    const auto p = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, nullptr, o);
    CHECK(p.size() == 1u && !p[0].is_short);
    return p[0].request_id;
}

// ---------------------------------------------------------------------------
// DS41_PREFILL_SRTF_TIE_ROWS
// ---------------------------------------------------------------------------
static void test_tie_env() {
    unsetenv("DS41_PREFILL_SRTF");
    unsetenv("DS41_PREFILL_SRTF_TIE_ROWS");
    CHECK(PrefillOrder::from_env().tie_rows == 0 && PrefillOrder{}.tie_rows == 0);
    const struct { const char* v; int32_t want; } cases[] = {
        {"", 0}, {"0", 0}, {"1024", 1024}, {"4096", 4096}, {"99999", PrefillOrder::kMaxTieRows}, {"-5", 0}, {"1k", 0}, {"x", 0}};
    for (const auto& c : cases) {
        setenv("DS41_PREFILL_SRTF_TIE_ROWS", c.v, 1);
        CHECK(PrefillOrder::from_env().tie_rows == c.want && PrefillOrder::from_env().srtf);
    }
    unsetenv("DS41_PREFILL_SRTF_TIE_ROWS");
}

static void test_tie_order() {
    // The live case: the later prompt is one token shorter.
    const std::vector<PrefillQueueItem> live{{12, 15460, 15460, 0, 0, 3}, {13, 15459, 15459, 0, 0, 4}};
    CHECK(pick(live, kExact) == 13 && pick(live, kTie) == 12);
    // Request ids say nothing about arrival.
    CHECK(pick({{90, 15460, 15460, 0, 0, 3}, {13, 15460, 15460, 0, 0, 4}}, kTie) == 90);
    // Exactly tie_rows apart still ties, one more row does not.
    CHECK(pick({{1, 9024, 9024, 0, 0, 1}, {2, 8000, 8000, 0, 0, 2}}, kTie) == 1);
    CHECK(pick({{1, 9025, 9025, 0, 0, 1}, {2, 8000, 8000, 0, 0, 2}}, kTie) == 2);
    // The distance counts from the shortest prompt, so a chain of near-ties does not reach further.
    CHECK(pick({{1, 9900, 9900, 0, 0, 1}, {2, 8900, 8900, 0, 0, 2}, {3, 8000, 8000, 0, 0, 3}}, kTie) == 2);
    // A really shorter prompt still passes, and so do aged prompts and ones that others wait for.
    CHECK(pick({{1, 131072, 131072, 5, 0, 1}, {9, 1500, 1500, 0, 0, 2}}, kTie) == 9);
    CHECK(pick({{1, 15460, 15460, 0, 0, 1}, {2, 15459, 15459, N, 0, 2}}, kTie) == 2);
    CHECK(pick({{1, 15460, 15460, 0, 0, 1}, {2, 15459, 15459, 0, 9000, 2}}, kTie) == 2);
    CHECK(pick({{1, 15460, 15460, 0, 0, 1}, {2, 60000, 60000, 0, 9000, 2}}, kTie) == 2);
    // Round-robin ignores the switch.
    const PrefillOrder rr{false, N, 1024};
    CHECK(pick({{1, 15460, 15460, 0, 0, 1}, {2, 15459, 15459, 2, 0, 2}}, rr) == 2);
}

// Random queues: 0 is the exact order whatever the arrivals are. With the switch on, the chosen prompt is
// at most tie_rows longer than the shortest, nobody earlier within that distance is passed over, and the
// order of the queue does not matter.
static void test_tie_random() {
    std::mt19937 rng(41u);
    int moved = 0;
    for (int trial = 0; trial < 20000; ++trial) {
        std::vector<PrefillQueueItem> q, plain;
        const int n = 1 + int(rng() % 7);
        const int32_t base = 600 + int32_t(rng() % 60000);
        for (int i = 0; i < n; ++i) {
            const int32_t left = base + int32_t(rng() % (rng() & 1 ? 2000 : 40000));
            q.push_back({uint64_t(i + 1), left, std::max(left, 600), uint32_t(rng() % 26), rng() % 5 ? 0 : 1 + int32_t(rng() % 9000),
                         uint64_t(1000 + rng() % 1000) * 8u + uint64_t(i)});
            plain.push_back(q.back());
            plain.back().arrival = 0;
        }
        CHECK(pick(q, kExact) == pick(plain, kExact));
        const uint64_t id = pick(q, kTie), exact = pick(q, kExact);
        std::shuffle(q.begin(), q.end(), rng);
        CHECK(pick(q, kTie) == id);
        auto at = [&](uint64_t want) { return *std::find_if(q.begin(), q.end(), [&](const auto& e) { return e.request_id == want; }); };
        const auto e = at(exact), t = at(id);
        moved += id != exact;
        if (id == exact) continue;
        CHECK(!kTie.aged(e) && e.unblock_tokens == 0 && !kTie.aged(t) && t.unblock_tokens == 0);
        CHECK(t.arrival < e.arrival && t.remaining_tokens - e.remaining_tokens <= kTie.tie_rows);
        for (const auto& o : q) CHECK(o.remaining_tokens - e.remaining_tokens > kTie.tie_rows || o.arrival >= t.arrival);
    }
    CHECK(moved > 1000);
}

// A prompt that has started keeps running: no two prompts take turns because of the tie rule. That is what
// prefill_must_yield_after_chunk relies on when it lets a prompt run two chunks as a pair.
static void test_tie_does_not_alternate() {
    std::mt19937 rng(43u);
    for (int32_t tie : {1, 1024, PrefillOrder::kMaxTieRows}) {
        const PrefillOrder o{true, UINT32_MAX, tie}; // age is the one reason to switch; leave it out
        for (int trial = 0; trial < 3000; ++trial) {
            std::vector<PrefillQueueItem> q;
            const int n = 2 + int(rng() % 5);
            const int32_t base = 600 + int32_t(rng() % 90000);
            for (int i = 0; i < n; ++i) {
                const int32_t left = base + int32_t(rng() % 20000);
                q.push_back({uint64_t(i + 1), left, left, 0, 0, uint64_t(rng() % 100000) * 8u + uint64_t(i)});
            }
            uint64_t running = 0;
            while (!q.empty()) {
                const auto p = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, nullptr, o);
                CHECK(p.size() == 1u && (running == 0 || p[0].request_id == running));
                auto it = std::find_if(q.begin(), q.end(), [&](const auto& e) { return e.request_id == p[0].request_id; });
                CHECK(p[0].chunk_tokens == std::min(kChunk, it->remaining_tokens)); // boundaries as alone
                it->remaining_tokens -= p[0].chunk_tokens;
                running = it->remaining_tokens > 0 ? it->request_id : 0;
                if (!running) q.erase(it);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// DS41_PREFILL_SLICE_MAX_GAP_MS
// ---------------------------------------------------------------------------
static void test_gap_env() {
    unsetenv("DS41_PREFILL_SLICE_MAX_GAP_MS");
    CHECK(ps::Config::from_env(3).max_gap_ms == 0 && ps::Config::from_env(4).max_gap_ms == 0 && ps::Config{}.max_gap_ms == 0);
    const struct { const char* v; int want; } cases[] = {
        {"0", 0}, {"-1", 0}, {"x", 0}, {"1", ps::kMinMaxGapMs}, {"1100", 1100}, {"90000", 5000}};
    for (const auto& c : cases) {
        setenv("DS41_PREFILL_SLICE_MAX_GAP_MS", c.v, 1);
        CHECK(ps::Config::from_env(3).max_gap_ms == c.want);
    }
    unsetenv("DS41_PREFILL_SLICE_MAX_GAP_MS");
}

static int bit(uint32_t mask) {
    CHECK(mask != 0u && (mask & (mask - 1u)) == 0u && ps::valid_mask(mask) && (mask & ps::kEngramNoYieldMask) == 0u);
    int l = 0;
    while (!((mask >> l) & 1u)) ++l;
    return l;
}

// Off, next_cut is the expression it replaced, for every input and whatever state the hold is in.
static void test_gap_off_is_legacy() {
    std::mt19937 rng(5u);
    for (int trial = 0; trial < 200000; ++trial) {
        ps::Config cfg{};
        cfg.enabled = rng() % 8 != 0;
        cfg.adaptive = cfg.enabled && rng() % 4 != 0;
        cfg.grace_ms = rng() % 5 ? ps::default_grace_ms(rng() & 1 ? 3 : 4) : 0;
        if (rng() % 16 == 0) cfg.force_mask = rng() & ps::kCutMaskAll;
        ps::CostModel cost{};
        cost.layer_ms_16k = 20.0 + double(rng() % 100);
        const bool last = rng() & 1;
        const ps::Chunk k{1 + int(rng() % kChunk), (rng() & 1) != 0, last, last ? 0 : 1 + int(rng() % 40000)};
        const int layer = rng() % 3 ? 2 + int(rng() % 19) : 0;
        const double since = double(rng() % 2500), slack = double(rng() % 2500) - 200.0;
        const int decoders = int(rng() % 4);
        const bool queued = rng() & 1;
        ps::GraceHold hold{};
        const uint32_t want = cfg.force_mask == 0u && ps::in_grace(cfg, cost, layer, k, since)
            ? 0u : ps::plan_cut(cfg, cost, layer, k, decoders, slack, queued);
        CHECK(ps::next_cut(cfg, cost, hold, rng() % 3, layer, k, since, decoders, slack, queued) == want);
        CHECK(!hold.active);
    }
}

static void test_gap_cuts() {
    ps::Config cfg{};
    cfg.enabled = cfg.adaptive = true;
    for (double layer_ms : {40.0, 55.0, 75.0, 90.0}) for (int gap : {300, 600, 750, 1100, 1500}) for (int rows : {2048, 5000, 9000, 15460, kChunk}) {
        cfg.max_gap_ms = gap;
        ps::CostModel cost{};
        cost.layer_ms_16k = layer_ms;
        const ps::Chunk k{rows, true, true, 0};
        const double total = ps::remaining_ms(cost, 0, k);
        const double limit = std::max(ps::prefill_budget_ms(cost, gap), 0.25 * gap);
        CHECK(ps::plan_grace_cut(cfg, cost, 0, k, 0) == 0u); // nobody waits for a decode step
        std::vector<double> pieces;
        for (int layer = 0;;) {
            const uint32_t m = ps::plan_grace_cut(cfg, cost, layer, k, 2);
            const int to = m ? bit(m) : ps::kMaxCutLayer;
            CHECK(!m || to > layer);
            pieces.push_back(ps::remaining_ms(cost, layer, k) - (m ? ps::remaining_ms(cost, to, k) : 0.0));
            if (!m) break;
            layer = to;
        }
        // As few pieces as the gap allows; cuts sit on layers, so one more can be needed at the end, and no
        // piece is more than a layer (two at an Engram layer) over the limit.
        const int want = std::max(1, int(std::ceil(total / limit)));
        CHECK(int(pieces.size()) >= want && int(pieces.size()) <= want + 1);
        for (double ms : pieces) CHECK(ms <= limit + 2.0 * cost.layer_ms(rows) || ms <= cost.tail_ms + 1e-9);
        if (want == 1) CHECK(pieces.size() == 1u); // a short prompt is left whole
    }
    // The balance does not depend on the scale of the estimates: with the built-in ones, which are 40% short on
    // three ranks, a 16K prompt is still cut near its middle.
    cfg.max_gap_ms = 1100;
    const ps::Chunk prompt{15460, true, true, 0};
    const int cut = bit(ps::plan_grace_cut(cfg, {}, 0, prompt, 1));
    CHECK(cut >= 9 && cut <= 13);
    // The chunk limits of plan_cut hold here too.
    CHECK(ps::plan_grace_cut(cfg, {}, 0, {2047, true, true, 0}, 1) == 0u);
    CHECK(ps::plan_grace_cut(cfg, {}, ps::kMaxCutLayer, prompt, 1) == 0u);
    cfg.enabled = false;
    CHECK(ps::plan_grace_cut(cfg, {}, 0, prompt, 1) == 0u);
}

static void test_gap_hold() {
    ps::Config cfg{};
    cfg.enabled = cfg.adaptive = true;
    cfg.max_gap_ms = 1100;
    ps::CostModel cost{};
    cost.layer_ms_16k = 72.0;
    cfg.grace_ms = int(ps::remaining_ms(cost, 0, {15460, true, true, 0})) + 20; // hardly covers the prompt
    const ps::Chunk k{15460, true, true, 0};
    ps::GraceHold hold{};
    const int cut = bit(ps::next_cut(cfg, cost, hold, 7, 0, k, 0.0, 2, 200.0, true));
    CHECK(hold.active && hold.request_id == 7);
    // Two decode steps later the clock says the grace is over. The prompt keeps it all the same.
    const double late = double(cfg.grace_ms);
    CHECK(!ps::in_grace(cfg, cost, cut, k, late) && ps::in_grace(cfg, cost, hold, 7, cut, k, late));
    CHECK(ps::next_cut(cfg, cost, hold, 7, cut, k, late, 2, 0.0, true) == 0u);
    CHECK(!ps::in_grace(cfg, cost, hold, 8, cut, k, late)); // another request does not inherit it
    // The estimates got too slow for the grace by themselves: a prompt of one chunk is cut near its middle anyway.
    cost.layer_ms_16k = 110.0;
    CHECK(!ps::in_grace(cfg, cost, 0, k, 0.0) && ps::in_grace(cfg, cost, ps::GraceHold{}, 7, 0, k, 0.0));
    ps::GraceHold fresh{};
    CHECK(bit(ps::next_cut(cfg, cost, fresh, 7, 0, k, 0.0, 2, 200.0, false)) >= 6 && fresh.active);
    cost.layer_ms_16k = 72.0;
    // A prompt too long for the grace takes the usual cuts and ends the hold, also when it reuses the id.
    const ps::Chunk big{kChunk, true, false, 50000};
    CHECK(ps::next_cut(cfg, cost, hold, 7, 0, big, 0.0, 2, 200.0, false) == ps::plan_cut(cfg, cost, 0, big, 2, 200.0, false));
    CHECK(!hold.active);
    // DS41_PREFILL_SLICE_GRACE_MS=0: no prompt is inside the grace, so the switch does nothing.
    cfg.grace_ms = 0;
    CHECK(ps::next_cut(cfg, cost, hold, 7, 0, k, 0.0, 2, 200.0, false) == ps::plan_cut(cfg, cost, 0, k, 2, 200.0, false));
}

// ---------------------------------------------------------------------------
// Step-loop model
// ---------------------------------------------------------------------------
// Durations of one cluster. Prefill: time from one first token to the next while prompts queue. Decode:
// median distance of visible tokens by the number of decoding streams. Rounds 1 to 3 of the
// SparkModelBench C4 receipts: three ranks at the TP3 stage 2 build, four ranks at v0.15.0.
struct World {
    int ranks;
    double start_ms, layer_ms_16k, tail_ms;
    std::array<double, 4> decode_ms; // 1..4 streams
    double cut_ms;                   // one suspension
};
constexpr World kTp3{3, 60.0, 77.0, 200.0, {35.0, 44.0, 56.0, 66.0}, 5.0};
constexpr World kTp4{4, 50.0, 46.0, 150.0, {27.0, 36.0, 42.0, 52.0}, 5.0};

struct Job { double at; int32_t prompt; int32_t gen; double tokens_per_step; };
struct Policy { int32_t tie_rows = 0; int max_gap_ms = 0; };
struct Result {
    std::vector<double> ttft, finish, gap; // seconds, by job
    double wall = 0.0;
    int cuts = 0;
    double mean_ttft() const { double s = 0; for (double t : ttft) s += t; return s / double(ttft.size()); }
    double max_ttft() const { return *std::max_element(ttft.begin(), ttft.end()); }
    double max_gap() const { return *std::max_element(gap.begin(), gap.end()); }
    bool operator==(const Result& o) const { return ttft == o.ttft && finish == o.finish && gap == o.gap && wall == o.wall; }
};

// `cost`: the engine's estimates. They outlive the prompts and are trained here as advance_slice does.
static Result simulate(const World& w, const std::vector<Job>& jobs, const Policy& pol, uint32_t seed, ps::CostModel& cost) {
    struct Req {
        int32_t left = 0; uint32_t wait = 0; int32_t gen = 0; bool here = false, prefilled = false; double last_tok = 0;
        std::mt19937 rng; // the n-th decode step of a stream accepts the same drafts under every schedule
    };
    ps::Config cfg{};
    cfg.enabled = cfg.adaptive = true;
    cfg.grace_ms = ps::default_grace_ms(w.ranks);
    cfg.max_gap_ms = pol.max_gap_ms;
    const PrefillOrder order{true, N, pol.tie_rows};
    std::vector<Req> r;
    for (size_t i = 0; i < jobs.size(); ++i) {
        Req q{};
        q.left = jobs[i].prompt;
        q.rng.seed(seed * 977u + uint32_t(i));
        r.push_back(q);
    }
    Result out;
    out.ttft.assign(jobs.size(), 0.0);
    out.finish = out.gap = out.ttft;
    double t = 0.0, last_decode = -1e9, prompt_t0 = 0.0;
    PrefillFairness fair;
    ps::GraceHold hold{};
    int owner = -1, last_owner = -1, layer = 0, held = 0;
    ps::Chunk chunk{};
    auto true_layer = [&](int rows) { return w.layer_ms_16k * double(rows) / 16384.0; };
    for (int guard = 0;; ++guard) {
        CHECK(guard < 2000000);
        int decoders = 0, open = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            r[i].here = r[i].here || jobs[i].at * 1e3 <= t;
            open += r[i].left > 0 || r[i].gen > 0;
            decoders += r[i].prefilled && r[i].gen > 0;
        }
        if (!open) break;
        const double slack = std::max(last_decode, t - cfg.gap_ms) + cfg.gap_ms - t;
        std::vector<PrefillQueueItem> q;
        for (size_t i = 0; i < r.size(); ++i)
            if (r[i].here && r[i].left > 0) q.push_back({i, r[i].left, jobs[i].prompt, r[i].wait, 0, i + 1});
        int just = -1;
        auto advance = [&]() {
            const bool queued = std::any_of(q.begin(), q.end(), [&](const auto& e) {
                return int(e.request_id) != owner && e.remaining_tokens >= cfg.min_rows; });
            const uint32_t m = ps::next_cut(cfg, cost, hold, uint64_t(owner), layer, chunk, t - prompt_t0, decoders, slack, queued);
            const int from = layer, to = m ? bit(m) : ps::kMaxCutLayer;
            double ms = double(to - from) * true_layer(chunk.rows) + (from == 0 && chunk.first ? w.start_ms : 0.0);
            if (!m && ps::has_decoder_tail(chunk)) ms += w.tail_ms;
            const bool sliced = m || from > 0;
            if (sliced) {
                if (from == 0 && chunk.first) cost.note_start(ms - to * cost.layer_ms(chunk.rows));
                else if (m || !ps::has_decoder_tail(chunk)) cost.note_slice(chunk.rows, to - from, ms);
                else if (chunk.last && from >= ps::kMaxCutLayer) cost.note_tail(ms);
                else if (chunk.last && cfg.max_gap_ms > 0) cost.note_rest(chunk.rows, ps::kMaxCutLayer - from, ms);
            }
            t += ms + (m ? w.cut_ms : 0.0);
            out.cuts += m != 0u;
            layer = to;
            if (m) return;
            Req& o = r[size_t(owner)];
            o.left -= chunk.rows;
            if (o.left <= 0) {
                o.prefilled = true;
                o.gen = jobs[size_t(owner)].gen - 1;
                o.last_tok = t;
                out.ttft[size_t(owner)] = t * 1e-3 - jobs[size_t(owner)].at;
                out.finish[size_t(owner)] = t * 1e-3;
                just = owner;
            }
            owner = -1;
        };
        bool worked = false;
        if (owner >= 0) {
            const bool grace = ps::in_grace(cfg, cost, hold, uint64_t(owner), layer, chunk, t - prompt_t0);
            const bool wait = decoders > 0 && !grace && ps::hold_for_decode(cfg, cost, layer, chunk, slack, held, false);
            held = wait ? held + 1 : 0;
            if (!wait) { advance(); worked = true; }
        } else if (!q.empty()) {
            const auto p = ds41::plan_interleaved_prefill(q, kChunk, kShort, 16, &fair, order);
            CHECK(p.size() == 1u && !p[0].is_short); // the jobs here are all long prompts
            for (const auto& e : q) ++r[e.request_id].wait;
            const int id = int(p[0].request_id);
            Req& o = r[size_t(id)];
            o.wait = 0;
            ds41::paired_32k::Paired32kPlanInput in{};
            in.feature_enabled = in.cluster_agreed_ready = true;
            in.resident_decoders = decoders;
            in.prefill_done = jobs[size_t(id)].prompt - o.left;
            in.prompt_len = jobs[size_t(id)].prompt;
            in.first_chunk_planned = p[0].chunk_tokens;
            in.other_prefill_queued = ds41::prefill_must_yield_after_chunk(q, p[0].request_id, kShort, order, p[0].chunk_tokens);
            const auto pair = ds41::paired_32k::plan_paired_32k(in);
            const int rows = pair.eligible ? pair.total_tokens : p[0].chunk_tokens;
            if (last_owner != id || in.prefill_done == 0) prompt_t0 = t;
            last_owner = owner = id;
            chunk = {rows, in.prefill_done == 0, rows == o.left, o.left - rows};
            layer = 0;
            advance();
            worked = true;
        }
        // One decode step for every stream except the one that got its first token in this step.
        int live = 0;
        for (size_t i = 0; i < r.size(); ++i) live += r[i].prefilled && r[i].gen > 0 && int(i) != just;
        if (live > 0) {
            const double ms = w.decode_ms[size_t(std::min(live, 4) - 1)];
            t += ms;
            last_decode = t;
            cost.note_decode(ms);
            for (size_t i = 0; i < r.size(); ++i) {
                Req& o = r[i];
                if (!o.prefilled || o.gen <= 0 || int(i) == just) continue;
                out.gap[i] = std::max(out.gap[i], (t - o.last_tok) * 1e-3);
                o.last_tok = t;
                std::binomial_distribution<int> accepted(7, (jobs[i].tokens_per_step - 1.0) / 7.0);
                o.gen -= std::min(o.gen, 1 + accepted(o.rng));
                if (o.gen <= 0) out.finish[i] = t * 1e-3;
            }
        } else if (!worked) {
            t += 1.0;
        }
    }
    out.wall = *std::max_element(out.finish.begin(), out.finish.end());
    return out;
}

static Result simulate(const World& w, const std::vector<Job>& jobs, const Policy& pol, uint32_t seed) {
    ps::CostModel cost{};
    return simulate(w, jobs, pol, seed, cost);
}

// Prompt lengths, arrivals and tokens per visible step of the receipts.
static std::vector<Job> c4() {
    return {{0.0, 15457, 400, 2.15}, {1.0, 15460, 400, 2.50}, {2.0, 15460, 400, 2.42}, {3.0, 15459, 400, 2.04}};
}

struct Mean { std::array<double, 4> ttft{}, gap{}; double wall = 0, max_ttft = 0, mean_ttft = 0, max_gap = 0, cuts = 0; };
static Mean average(const World& w, const std::vector<Job>& jobs, const Policy& pol, int seeds = 200) {
    Mean m;
    ps::CostModel cost{};
    for (int s = 0; s < 3; ++s) simulate(w, jobs, pol, 5000u + uint32_t(s), cost); // warm-up rounds
    for (int s = 0; s < seeds; ++s) {
        const Result x = simulate(w, jobs, pol, uint32_t(s + 1), cost);
        for (size_t i = 0; i < 4; ++i) { m.ttft[i] += x.ttft[i] / seeds; m.gap[i] += x.gap[i] / seeds; }
        m.wall += x.wall / seeds;
        m.max_ttft += x.max_ttft() / seeds;
        m.mean_ttft += x.mean_ttft() / seeds;
        m.max_gap += x.max_gap() / seeds;
        m.cuts += double(x.cuts) / seeds;
    }
    return m;
}
static void show(const char* what, const Mean& m) {
    std::printf("  %-28s wall %5.2f s | ttft %4.2f %4.2f %4.2f %4.2f, mean %4.2f, worst %4.2f s | longest pause %4.2f s | %.1f cuts\n",
                what, m.wall, m.ttft[0], m.ttft[1], m.ttft[2], m.ttft[3], m.mean_ttft, m.max_ttft, m.max_gap, m.cuts);
}
static bool near(double a, double b, double tol) { return std::abs(a - b) <= tol; }

static void test_c4() {
    const Mean tp3 = average(kTp3, c4(), {}), tp4 = average(kTp4, c4(), {});
    std::puts("three ranks:");
    show("default", tp3);
    // The receipts, both switches off: TTFT 1.72-1.80, 2.41-2.49, 5.01-5.08, 2.15-2.29 s, longest pause 1.87-1.95 s,
    // wall 18.8-19.6 s.
    CHECK(near(tp3.ttft[0], 1.75, 0.06) && near(tp3.ttft[1], 2.46, 0.08) && near(tp3.ttft[2], 5.05, 0.12) && near(tp3.ttft[3], 2.22, 0.10));
    CHECK(near(tp3.max_gap, 1.90, 0.12) && near(tp3.wall, 19.24, 0.60) && tp3.cuts == 0.0);
    const Mean tie3 = average(kTp3, c4(), {1024, 0}), gap3 = average(kTp3, c4(), {0, 1100}), both3 = average(kTp3, c4(), {1024, 1100}),
               two3 = average(kTp3, c4(), {1024, 750});
    show("TIE_ROWS=1024", tie3);
    show("MAX_GAP_MS=1100", gap3);
    show("both", both3);
    show("both, MAX_GAP_MS=750", two3);
    // The tie rule moves the wait from the third prompt to the fourth: worst TTFT about 1 s lower, same mean, same wall.
    CHECK(tie3.max_ttft < tp3.max_ttft - 0.9 && near(tie3.mean_ttft, tp3.mean_ttft, 0.05) && near(tie3.wall, tp3.wall, 0.10));
    CHECK(tie3.ttft[2] < tp3.ttft[2] - 1.6 && tie3.cuts == 0.0);
    // One cut in each of the three prompts that run beside decoders: half the pause.
    CHECK(near(both3.cuts, 3.0, 0.01) && both3.max_gap < 1.15 && both3.max_gap < 0.62 * tp3.max_gap);
    CHECK(both3.max_ttft < tp3.max_ttft - 0.7 && both3.wall < tp3.wall + 0.15);
    CHECK(two3.max_gap < 0.85 && two3.wall < tp3.wall + 0.25);

    std::puts("four ranks:");
    show("default", tp4);
    // The receipts: TTFT 1.07-1.09, 1.15-1.16, 1.25-1.28, 1.36-1.41 s, longest pause 1.17-1.19 s, wall 13.4-14.1 s.
    CHECK(near(tp4.ttft[0], 1.08, 0.05) && near(tp4.ttft[1], 1.15, 0.06) && near(tp4.ttft[2], 1.27, 0.07) && near(tp4.ttft[3], 1.39, 0.08));
    CHECK(near(tp4.max_gap, 1.17, 0.08) && near(tp4.wall, 13.69, 0.60) && tp4.cuts == 0.0);
    const Mean tie4 = average(kTp4, c4(), {1024, 0}), gap4 = average(kTp4, c4(), {0, 700});
    show("TIE_ROWS=1024", tie4);
    show("MAX_GAP_MS=700", gap4);
    CHECK(near(tie4.wall, tp4.wall, 1e-9) && tie4.ttft == tp4.ttft); // no two prompts wait at once here
    CHECK(gap4.max_gap < 0.75 && gap4.wall < tp4.wall + 0.15 && gap4.max_ttft < tp4.max_ttft + 0.20);
}

// No decoders, no difference: a prompt that runs alone takes the same time to the bit, whatever its length.
static void test_solo() {
    for (const World& w : {kTp3, kTp4}) for (int32_t prompt : {2500, 8192, 15460, 16384, 20000, 32768, 65536, 131072}) {
        const std::vector<Job> job{{0.0, prompt, 200, 2.3}};
        const Result a = simulate(w, job, {}, 1), b = simulate(w, job, {1024, 1100}, 1), c = simulate(w, job, {4096, 300}, 1);
        CHECK(a == b && a == c && a.cuts == 0 && b.cuts == 0 && c.cuts == 0);
    }
}

// Long prompts beside decoders keep their cuts: MAX_GAP_MS applies inside the grace only.
static void test_long_prompts_unchanged() {
    for (const World& w : {kTp3, kTp4}) for (int32_t prompt : {40000, 65536, 131072}) {
        const std::vector<Job> jobs{{0.0, prompt, 800, 2.3}, {0.5, prompt + 9000, 800, 2.3}};
        const Result a = simulate(w, jobs, {}, 3), b = simulate(w, jobs, {1024, 1100}, 3);
        CHECK(a.cuts > 10 && a == b && a.cuts == b.cuts);
    }
}

// Mixed traffic: 8 prompts of 2.5K to 60K tokens within a few seconds. The switches must not trade the mean
// for the worst case: averaged over many draws neither TTFT nor the wall gets noticeably worse.
static void test_mixed() {
    std::mt19937 rng(2026u);
    for (const World& w : {kTp3, kTp4}) {
        double mean[3] = {}, worst[3] = {}, wall[3] = {}, pause[3] = {};
        const int trials = 150;
        for (int s = 0; s < trials; ++s) {
            std::vector<Job> jobs;
            const int32_t agent = 6000 + int32_t(rng() % 10000); // prompts of one agent fleet are about equally long
            for (int i = 0; i < 8; ++i) {
                const int32_t prompt = i % 2 ? agent + int32_t(rng() % 600) : 2500 + int32_t(rng() % 57500);
                jobs.push_back({double(rng() % 6000) * 1e-3, prompt, 100 + int32_t(rng() % 500), 1.6 + double(rng() % 100) * 0.01});
            }
            std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.at < b.at; });
            const Policy pol[3] = {{0, 0}, {1024, 0}, {1024, w.ranks == 3 ? 1100 : 700}};
            for (int on = 0; on < 3; ++on) {
                const Result x = simulate(w, jobs, pol[on], uint32_t(s));
                mean[on] += x.mean_ttft() / trials; worst[on] += x.max_ttft() / trials; wall[on] += x.wall / trials; pause[on] += x.max_gap() / trials;
            }
        }
        std::printf("8 mixed prompts, %d ranks (default | TIE_ROWS | both):\n"
                    "  mean ttft %.2f | %.2f | %.2f, worst %.2f | %.2f | %.2f, wall %.2f | %.2f | %.2f, longest pause %.2f | %.2f | %.2f s\n",
                    w.ranks, mean[0], mean[1], mean[2], worst[0], worst[1], worst[2], wall[0], wall[1], wall[2], pause[0], pause[1], pause[2]);
        CHECK(mean[1] < mean[0] * 1.01 && worst[1] < worst[0] * 1.01 && wall[1] < wall[0] * 1.005);
        CHECK(mean[2] < mean[0] * 1.04 && worst[2] < worst[0] * 1.03 && wall[2] < wall[0] * 1.02 && pause[2] < 0.75 * pause[0]);
    }
}

int main() {
    test_tie_env();
    test_tie_order();
    test_tie_random();
    test_tie_does_not_alternate();
    test_gap_env();
    test_gap_off_is_legacy();
    test_gap_cuts();
    test_gap_hold();
    test_c4();
    test_solo();
    test_long_prompts_unchanged();
    test_mixed();
    std::puts("test_staggered_c4_host: OK");
    return 0;
}
