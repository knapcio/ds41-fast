// Host tests for DS41_DECODE_SHARE (ds41_decode_share.hpp): the share of the time that running answers get while prompts
// wait, and where a pass on one rank stops for them.
//
// The last part runs the shipping planners (plan_interleaved_prefill, group_prefill_slices, pick_prompts, plan_group, the
// cut planners and Meter) through a step loop shaped like step_locked_tp4, with a load like the one that found the problem:
// clients that send the next request when the last one is done. The durations are fitted to measurements of v0.19.0 on one
// and two Sparks, see Machine. With the switch off the model has to come near the live runs. What it says about the switch
// is a prediction, not a measurement.
//
//   build/test_decode_share_host sweep [runs]     table over several shares
#if defined(__APPLE__) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700 // ucontext, in ds41_prefill_slice.hpp
#define _DARWIN_C_SOURCE 1
#endif
#include "ds41_decode_share.hpp"
#include "ds41_prefill_slice.hpp"
#include "ds41_sched.hpp"
#include "ds41_shared_prefill.hpp"
#include "ds41_tp1_layer_major.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#define CHECK(c) do { ++checks; if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace ds = ds41::decode_share;
namespace lm = ds41::tp1_lm;
namespace ps = ds41::prefill_slice;
namespace sp = ds41::shared_prefill;

static long checks = 0;
constexpr int kChunk = 16384;

// ---------------------------------------------------------------------------------------------------------------------
// The rules

static void test_switch() {
    CHECK(ds::percent(1, nullptr) == ds::kDefaultPercent && ds::percent(1, "") == ds::kDefaultPercent);
    CHECK(ds::percent(2, nullptr) == 0 && ds::percent(2, "") == 0); // on two ranks only on request
    CHECK(ds::percent(3, nullptr) == 0 && ds::percent(4, nullptr) == 0 && ds::percent(4, "50") == 0 && ds::percent(0, "50") == 0);
    CHECK(ds::percent(1, "0") == 0 && ds::percent(1, "50") == 50 && ds::percent(2, "25") == 25);
    CHECK(ds::percent(1, "100") == ds::kMaxPercent && ds::percent(1, "-3") == 0 && ds::percent(1, "x") == 0);
}

static void test_meter() {
    ds::Meter off(0);
    off.note_prefill(30000.0);
    CHECK(!off.on() && !off.hold(3) && off.owed_ms() == 0.0);

    ds::Meter m(33);
    CHECK(m.on() && !m.hold(1));
    m.note_prefill(6700.0); // owes 3,300 ms
    int steps = 0;
    while (m.hold(1)) { m.note_decode(131.0); ++steps; }
    CHECK(steps == 26 && m.owed_ms() == 0.0);
    m.note_prefill(6700.0);
    CHECK(m.hold(2) && !m.hold(0) && !m.hold(2)); // the last answer has ended, and a new one starts without a debt
    m.note_prefill(-5.0);
    CHECK(!m.hold(1));
    m.note_prefill(1000.0);
    for (steps = 0; m.hold(1); ++steps) m.note_decode(0.0); // a debt always ends
    CHECK(steps >= 400 && steps <= 600);

    // Over a long time answers get their share and prompts the rest, for any lengths of the two.
    std::mt19937 rng(3);
    for (const int percent : {1, 20, 33, 50, 90}) {
        ds::Meter meter(percent);
        double prefill = 0.0, decode = 0.0, longest = 0.0;
        for (int i = 0; i < 20000; ++i) {
            double now = 0.0;
            while (meter.hold(1)) {
                const double d = 60.0 + rng() % 400u;
                meter.note_decode(d);
                now += d;
            }
            longest = std::max(longest, now);
            decode += now;
            const double p = 100.0 + rng() % 9000u;
            meter.note_prefill(p);
            prefill += p;
        }
        const double share = decode / (decode + prefill);
        CHECK(share >= percent / 100.0 - 0.002 && share <= percent / 100.0 + 0.05);
        CHECK(longest <= 9100.0 * percent / (100.0 - percent) + 460.0); // the longest wait of a prompt for one unit
    }
}

// The stops of a whole pass, as absolute layers.
static std::vector<int> stops(const ds::PassRows& rows, const ds::LayerClock& clock) {
    std::vector<int> at;
    for (int layer = 0;;) {
        const uint32_t cut = ds::next_cut(layer, rows, clock);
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
    const auto pass = [](std::vector<int> parts, bool last_is_final) {
        ds::PassRows r;
        int left = std::accumulate(parts.begin(), parts.end(), last_is_final ? 0 : 100000);
        for (const int rows : parts) r.add(rows, left -= rows);
        return r;
    };
    const ds::LayerClock fresh;
    CHECK(stops(pass({60}, true), fresh).empty());      // 40 layers of 0.12 s
    CHECK((stops(pass({1200}, true), fresh) == V{10, 20, 30})); // 40 layers of 0.26 s
    CHECK((stops(pass({kChunk}, false), fresh) == V{7, 14}));
    CHECK((stops(pass({kChunk}, true), fresh) == V{7, 14, 20, 30}));
    CHECK((stops(pass({kChunk, kChunk, kChunk, kChunk}, false), fresh) == V{3, 6, 9, 12, 15, 18}));

    // The last 2,541 rows of a prompt run in L20..L39, also those of the chunk before the last one.
    ds::PassRows one, both, none, all;
    one.add(kChunk, 1);
    CHECK(one.tails == 1 && one.tail == lm::kDecoderTailRows - 1 && !stops(one, fresh).empty() && stops(one, fresh).back() >= 20);
    both.add(kChunk, 500), both.add(500, 0);
    CHECK(both.all == kChunk + 500 && both.tails == 2 && both.tail == lm::kDecoderTailRows);
    none.add(kChunk, lm::kDecoderTailRows);
    CHECK(none.tails == 0 && none.tail == 0);
    all.add(kChunk, 100000, ps::decoder_window(/*ced_active=*/false, true)); // DS41_CED_PREFILL=0
    CHECK(all.tail == kChunk && all.tails == 1);
    for (const int left : {0, 1, 500, 2540, 2541, 2559, 2560, 100000}) {
        for (const bool ced : {false, true}) {
            for (const bool exact : {false, true}) {
                ds::PassRows r;
                r.add(kChunk, left, ps::decoder_window(ced, exact));
                CHECK((r.tails == 1) == ps::has_decoder_tail({kChunk, true, left == 0, left, ced, exact}));
            }
        }
    }

    // A short prompt that turns out to be fast is not cut again.
    ds::LayerClock fast;
    for (int i = 0; i < 8; ++i) fast.note(60, true, 40, 40 * 117.0), fast.note(60, false, 40, 40 * 117.0);
    CHECK(stops(pass({60}, true), fast).empty());

    // Cheap prompts, 2,048 rows with their experts in memory at a sixth of the usual time, do not make the next one run whole.
    ds::LayerClock cheap;
    for (int i = 0; i < 8; ++i) {
        for (const bool tail : {false, true}) cheap.note(2048, tail, 10, 10 * ds::LayerClock::expected_ms(2048) / 6.0);
    }
    for (const int rows : {600, 2048, kChunk}) CHECK(stops(pass({rows}, true), cheap) == stops(pass({rows}, true), fresh));
    // A slow drive does make the pieces shorter.
    ds::LayerClock slow;
    for (int i = 0; i < 8; ++i) slow.note(2048, false, 10, 20 * ds::LayerClock::expected_ms(2048));
    CHECK(stops(pass({kChunk}, false), slow).size() > stops(pass({kChunk}, false), fresh).size());

    // Every piece keeps to the limit, or is one layer (two at the start, where L0 and L1 stay together).
    std::mt19937 rng(11);
    for (int round = 0; round < 20000; ++round) {
        ds::LayerClock clock;
        for (int i = 0; i < 4; ++i) {
            clock.note(5000, (rng() & 1u) != 0u, 1 + static_cast<int>(rng() % 20u), 20.0 + rng() % 40000u);
        }
        ds::PassRows rows;
        const int n = 1 + static_cast<int>(rng() % sp::kMaxParts);
        for (int i = 0; i < n; ++i) rows.add(2 + static_cast<int>(rng() % kChunk), (rng() & 1u) != 0u ? 0 : static_cast<int>(rng() % 6000u));
        CHECK(rows.tail <= n * lm::kDecoderTailRows && rows.tails <= n);
        const double enc = clock.layer_ms(rows.all, false), tail = rows.tails > 0 ? clock.layer_ms(rows.tail, true) : 0.0;
        auto at = stops(rows, clock);
        at.push_back(rows.tails > 0 ? ds41::kNumLayers : ds41::kNumEncoderLayers);
        int from = 0;
        for (const int l : at) {
            const int e = std::min(l, 20) - std::min(from, 20), t = std::max(l, 20) - std::max(from, 20);
            CHECK(e * enc + t * tail <= ds::kPauseMs + 1e-6 || e + t == 1 || (from == 0 && l == 2) || (from == 20 && l == 22));
            from = l;
        }
    }

    ds::LayerClock clock;
    clock.note(1000, false, 0, 100.0);
    clock.note(0, false, 3, 100.0);
    clock.note(1000, false, 3, 0.0);
    CHECK(clock.layer_ms(kChunk, false) == ds::LayerClock::expected_ms(kChunk)); // nothing to learn from
}

// ---------------------------------------------------------------------------------------------------------------------
// The machine

struct Machine {
    int ranks;

    // ms of an encoder or decoder layer. `text` is 1 for natural text.
    //   One Spark, first token of a prompt alone (ms: 40 layers of a short prompt, else 20 layers and 20 of the tail):
    //     60 tokens 4.7 s, 1.0-1.4K 9.4, 2K 10.1, 8-11K 12.4, 15-18K 15.2; 31,470 tokens 25 s chunk by chunk, 20.2 s with
    //     two chunks in one pass.
    //   Two Sparks: 1.0-1.4K 1.7 s, 2K 1.9, 8-11K 2.7, 15-18K 3.7.
    double layer_ms(int rows, double text) const {
        const double few = std::min(1.0, 0.45 + 0.55 * rows / 1024.0); // few rows use few experts
        return text * (ranks == 1 ? 235.0 * few + 265.0 * rows / kChunk : 38.0 * few + 97.0 * rows / kChunk);
    }
    // ms of a decode step of `n` answers, from the sums of 1, 2, 4 and 8 requests: 19.8, 22.7, 28.9 and 43.3 tokens/s on
    // one Spark, 48, 73.9, 98.6 and 119.7 on two.
    double step_ms(int n) const {
        static constexpr double one[4] = {131.0, 229.0, 360.0, 480.0}, two[4] = {60.0, 78.0, 118.0, 194.0};
        const double* t = ranks == 1 ? one : two;
        if (n <= 2) return t[n - 1];
        if (n <= 4) return t[1] + (t[2] - t[1]) * (n - 2) / 2.0;
        return t[2] + (t[3] - t[2]) * (n - 4) / 4.0;
    }
    double tokens_per_step() const { return ranks == 1 ? 2.6 : 2.9; }
    // Assumed, not measured: a stop costs this much, and decoding next to prefill is slower, because a suspended pass keeps
    // the workspace and its loan of expert slots.
    double stop_ms    = ranks == 1 ? 200.0 : 10.0;
    double decode_tax = 1.15;
};

struct Job {
    std::string kind;
    int    prompt = 0, out = 0;
    double text = 1.0, draft = 1.0; // speed of the text for prefill, and of its drafts for decode
    double cancel_after = -1.0;     // s
    bool   whole = false;           // an image: its chunk cannot stop
};

// stress.py: the kinds of requests and their weights.
static Job draw(std::mt19937& rng, int client, int max_prompt) {
    const auto below = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
    const std::array<int, 6> weight = {30, 18, 14, 18, 18, client ? 2 : 8};
    int x = below(weight[0] + weight[1] + weight[2] + weight[3] + weight[4] + weight[5]), kind = 0;
    while (x >= weight[static_cast<size_t>(kind)]) x -= weight[static_cast<size_t>(kind++)];
    constexpr double kFiller = 0.7;
    switch (kind) {
        case 0: {
            static constexpr int k[7] = {1, 2, 4, 8, 16, 32, 48};
            return {"needle", std::min(k[below(7)] * 1000, max_prompt) + 40, 6, kFiller};
        }
        case 1: return {"json", 60, 240, 1.0, 1.4};
        case 2: return {"vision", 90 + 100 * below(3), 3, 1.0, 1.0, -1.0, true};
        case 3: {
            static constexpr int k[3] = {1, 8, 24};
            return {"cancel", k[below(3)] * 1000 + 30, 1500, kFiller, 1.0, 0.1 + below(890) / 100.0};
        }
        case 4: {
            static constexpr int k[3] = {200, 600, 1000};
            return {"chat", 40, k[below(3)]};
        }
        default: return {"huge", max_prompt + 40, 6, kFiller};
    }
}

struct Req : Job {
    uint64_t id = 0;
    int      client = 0;
    double   t0 = 0.0, first = -1.0, last = 0.0, end = 0.0, tokens = 0.0, gap = 0.0, at300 = -1.0;
    int      done = 0;
    uint32_t wait_turns = 0;
    bool     fresh = false; // its first token came in this step
};

struct Scenario {
    int    ranks = 1, share = 0, clients = 6, max_prompt = 60000;
    double seconds = 480.0;
    double stop_ms = -1.0, decode_tax = -1.0;   // -1: those of Machine
    std::vector<std::pair<double, Job>> script; // fixed arrivals instead of clients
};

struct Result {
    std::vector<Req> reqs;
    double end = 0.0, prefill_s = 0.0, decode_s = 0.0;
    long   prompt_tokens = 0, prompt_tokens_next = 0; // the second: computed while an answer was running
    double next_s = 0.0;                              // and the time with one

    std::vector<double> times(const char* kind) const {
        std::vector<double> t;
        for (const auto& r : reqs) if (r.kind == kind) t.push_back(r.end - r.t0);
        std::sort(t.begin(), t.end());
        return t;
    }
    // Seconds until an answer has 300 tokens at its own speed.
    std::vector<double> times300() const {
        std::vector<double> t;
        for (const auto& r : reqs) if (r.kind == "chat") t.push_back(r.first - r.t0 + 300.0 * (r.end - r.first) / r.out);
        std::sort(t.begin(), t.end());
        return t;
    }
    double at300() const { // when the last answer had 300 tokens
        double t = 0.0;
        for (const auto& r : reqs) t = std::max(t, r.at300);
        return t;
    }
    double longest_pause() const {
        double g = 0.0;
        for (const auto& r : reqs) g = std::max(g, r.gap);
        return g;
    }
    double first_token_sum() const { // of all prompts that were not cancelled
        double s = 0.0;
        for (const auto& r : reqs) if (r.kind != "cancel") s += r.first - r.t0;
        return s;
    }
};

class Sim {
public:
    Sim(const Scenario& scenario, unsigned seed) : sc_(scenario), machine_{scenario.ranks}, rng_(seed), meter_(scenario.share) {
        if (sc_.stop_ms >= 0.0) machine_.stop_ms = sc_.stop_ms;
        if (sc_.decode_tax >= 0.0) machine_.decode_tax = sc_.decode_tax;
        for (const auto& [at, job] : sc_.script) later_.push_back(make(job, 0, at));
        if (sc_.script.empty()) for (int c = 0; c < sc_.clients; ++c) later_.push_back(make(draw(rng_, c, sc_.max_prompt), c, 0.0));
    }

    Result run() {
        while (!later_.empty() || !live_.empty()) {
            arrive();
            if (live_.empty()) {
                now_ = later_.front().t0;
                continue;
            }
            step();
            CHECK(now_ < 50000.0);
        }
        out_.end = now_;
        return std::move(out_);
    }

private:
    struct Part { uint64_t id; int rows; bool final_chunk; };
    struct Pass {
        std::vector<Part> parts;
        ds::PassRows      rows;
        double            text  = 0.0;
        int               layer = 0;
        bool              stops = false; // through forward_tokens_shared(), or a chunk that two ranks can suspend
    };

    Req make(const Job& job, int client, double at) {
        Req r;
        static_cast<Job&>(r) = job;
        r.id     = ++ids_;
        r.client = client;
        r.t0     = at;
        return r;
    }
    void arrive() {
        for (size_t i = 0; i < later_.size();) {
            if (later_[i].t0 > now_) { ++i; continue; }
            live_.push_back(later_[i]);
            later_.erase(later_.begin() + static_cast<long>(i));
        }
        std::sort(live_.begin(), live_.end(), [](const Req& a, const Req& b) { return a.id < b.id; });
    }
    Req& get(uint64_t id) { return *std::find_if(live_.begin(), live_.end(), [id](const Req& r) { return r.id == id; }); }
    static bool answering(const Req& r) { return r.first >= 0.0 && r.tokens < r.out; }
    bool cancelled(const Req& r) const { return r.cancel_after >= 0.0 && now_ >= r.t0 + r.cancel_after; }
    bool in_pass(uint64_t id) const {
        return std::any_of(pass_.parts.begin(), pass_.parts.end(), [id](const Part& p) { return p.id == id; });
    }
    int answers(bool with_fresh) const {
        return static_cast<int>(std::count_if(live_.begin(), live_.end(), [&](const Req& r) {
            return answering(r) && !cancelled(r) && (with_fresh || !r.fresh);
        }));
    }
    void finish(const Req& r) {
        out_.reqs.push_back(r);
        out_.reqs.back().end = now_;
        if (sc_.script.empty() && now_ < sc_.seconds) later_.push_back(make(draw(rng_, r.client, sc_.max_prompt), r.client, now_));
        live_.erase(std::find_if(live_.begin(), live_.end(), [&](const Req& q) { return q.id == r.id; }));
    }

    // `layers` of the pass, or a slice of an image: the clock moves on.
    void prefill(double ms) {
        now_ += ms / 1000.0;
        out_.prefill_s += ms / 1000.0;
    }
    void complete(const Part& p) {
        Req& r = get(p.id);
        r.done += p.rows;
        out_.prompt_tokens += p.rows;
        if (answers(false) > 0) out_.prompt_tokens_next += p.rows;
        if (!p.final_chunk) return;
        r.first = r.last = now_;
        r.tokens = 1.0;
        r.fresh  = true;
    }
    double piece_ms(int from, int to) const {
        const int enc = std::min(to, 20) - std::min(from, 20), tail = std::max(to, 20) - std::max(from, 20);
        return enc * machine_.layer_ms(pass_.rows.all, pass_.text) + tail * machine_.layer_ms(pass_.rows.tail, pass_.text);
    }
    uint32_t cuts() {
        if (!pass_.stops || answers(true) == 0) return 0u;
        if (sc_.ranks == 2) {
            const int rows = pass_.rows.all;
            return ps::plan_dual_regime_prefill(dual_, 1, kChunk, pass_.layer, rows, pass_.rows.tails > 0).next_cut_mask;
        }
        if (meter_.on()) return ds::next_cut(pass_.layer, pass_.rows, clock_);
        return sp::next_cut(pass_.layer, pass_.rows.all, pass_.rows.tails, kChunk, ps::kMaxCutLayer);
    }
    void advance() {
        const uint32_t cut = cuts();
        const int from = pass_.layer, end = pass_.rows.tails > 0 ? 40 : 20;
        int to = end;
        if (cut != 0u) {
            const int base = from >= 20 ? 20 : 0;
            for (to = base; !ps::cut_before(cut, to - base);) ++to;
        }
        const double ms = piece_ms(from, to) + (cut != 0u || from > 0 ? machine_.stop_ms : 0.0);
        prefill(ms);
        if (to <= 20) clock_.note(pass_.rows.all, false, to - from, ms);
        else if (from >= 20) clock_.note(pass_.rows.tail, true, to - from, ms);
        pass_.layer = to;
        if (to < end) return;
        const Pass done = std::exchange(pass_, Pass{});
        for (const Part& p : done.parts) complete(p);
    }
    void add(uint64_t id, int rows, bool final_chunk) {
        const Req& r = get(id);
        pass_.text = (pass_.text * pass_.rows.all + r.text * rows) / (pass_.rows.all + rows);
        int left = r.prompt - r.done - rows;
        for (const Part& p : pass_.parts) left -= p.id == id ? p.rows : 0;
        pass_.parts.push_back({id, rows, final_chunk});
        pass_.rows.add(rows, left);
    }

    void start_prefill() {
        std::vector<ds41::PrefillQueueItem> queue;
        const int even = ds41::prefill_even_rows(nullptr, sc_.ranks);
        for (Req& r : live_) {
            if (r.done >= r.prompt || cancelled(r)) continue;
            queue.push_back({r.id, r.prompt - r.done, r.prompt, r.wait_turns, 0, r.id, r.whole ? 0 : even});
            ++r.wait_turns;
        }
        constexpr int kShort = 2048; // with NVMe offload (ds41_packed_short_prefill.hpp)
        ds41::PrefillOrder order{true};
        order.one_group = true;
        const auto plan = ds41::plan_interleaved_prefill(queue, kChunk, kShort, 16, &fair_, order);
        for (const auto& sl : plan) get(sl.request_id).wait_turns = 0;
        const bool image = std::any_of(plan.begin(), plan.end(), [&](const auto& sl) { return get(sl.request_id).whole; });
        bool first = true;
        const int batch = ds::batch_rows(ds41::kPrefillBatchMaxRows, sc_.ranks == 1 && meter_.on() && answers(true) > 0);
        for (const auto& grp : ds41::group_prefill_slices(plan, kChunk, !image, batch, kShort)) {
            if (!ds41::prefill_group_may_start(!pass_.parts.empty())) break;
            if (meter_.on() && !std::exchange(first, false) && answers(true) > 0) break; // the others wait for their next turn
            for (size_t i = grp.start_idx; i < grp.start_idx + grp.count; ++i) {
                const Req& r = get(plan[i].request_id);
                add(r.id, plan[i].chunk_tokens, r.done + plan[i].chunk_tokens >= r.prompt);
            }
            if (!grp.is_batched) choose_pass(queue, plan[grp.start_idx], order, kShort);
            advance();
        }
    }
    // The branches of step_locked_tp4 for one chunk of one prompt, which add() has put into the pass.
    void choose_pass(const std::vector<ds41::PrefillQueueItem>& queue, const ds41::PrefillSlicePlan& sl,
                     const ds41::PrefillOrder& order, int short_rows) {
        const Req& r = get(sl.request_id);
        const int chunk = sl.chunk_tokens, left = r.prompt - r.done;
        if (sc_.ranks == 2) {
            pass_.stops = !r.whole && chunk >= 2048;
            return;
        }
        const bool next_to_answer = meter_.on() && answers(true) > 0;
        if (!r.whole) {
            const auto ids = sp::pick_prompts(queue, r.id, 4, kChunk, short_rows, fair_, order, [&](uint64_t id) { return !get(id).whole; });
            const int own = std::min((left + chunk - 1) / chunk, chunk == kChunk ? 4 : 1);
            if (static_cast<int>(ids.size()) > std::max(1, own)) {
                pass_ = {};
                for (const uint64_t id : ids) {
                    Req& q = get(id);
                    const int rows = std::min(q.prompt - q.done, kChunk);
                    add(id, rows, q.done + rows >= q.prompt);
                    q.wait_turns = 0;
                }
                pass_.stops = true;
                return;
            }
        }
        const lm::Group g = chunk == kChunk && !r.whole && !ds41::prefill_must_yield_after_chunk(queue, r.id, 512, order, chunk)
                                ? lm::plan_group(left, chunk, 4, /*tail=*/true) : lm::Group{};
        if (g.count > 0) {
            const int done = r.done;
            pass_ = {};
            for (int s = 0; s < g.count; ++s) add(sl.request_id, g.size(s), done + g.first(s) + g.size(s) >= get(sl.request_id).prompt);
            pass_.stops = next_to_answer;
        } else {
            pass_.stops = next_to_answer && !r.whole && chunk > ds::kWholeRows;
        }
    }

    void step() {
        for (Req& r : live_) r.fresh = false;
        for (size_t i = 0; i < live_.size();) { // a cancelled prompt first finishes its pass
            if (cancelled(live_[i]) && !in_pass(live_[i].id)) finish(Req(live_[i]));
            else ++i;
        }
        const int waiting = answers(false);
        const double t0 = now_;
        const bool hold = meter_.hold(waiting);
        if (!hold && !pass_.parts.empty()) advance();
        else if (!hold) start_prefill();
        const double spent = now_ - t0;
        if (waiting > 0) {
            meter_.note_prefill(spent * 1000.0);
            out_.next_s += spent;
        }
        const int n = answers(false);
        if (n > 0) {
            const double ms = machine_.step_ms(std::min(n, 8)) * (spent > 0.0 || !pass_.parts.empty() || hold ? machine_.decode_tax : 1.0);
            now_ += ms / 1000.0;
            out_.decode_s += ms / 1000.0;
            if (waiting > 0) out_.next_s += spent > 0.0 || hold ? ms / 1000.0 : 0.0;
            meter_.note_decode(ms);
            for (size_t i = 0; i < live_.size();) {
                Req& r = live_[i];
                if (!answering(r) || r.fresh || cancelled(r)) { ++i; continue; }
                r.gap    = std::max(r.gap, now_ - r.last);
                r.last   = now_;
                r.tokens += machine_.tokens_per_step() * r.draft;
                if (r.at300 < 0.0 && r.tokens >= 300.0) r.at300 = now_;
                if (r.tokens >= r.out) finish(Req(r));
                else ++i;
            }
        } else if (spent == 0.0) {
            now_ += 0.001; // only requests that end by a cancel are left
        }
        for (size_t i = 0; i < live_.size();) {
            if (live_[i].first >= 0.0 && live_[i].tokens >= live_[i].out) finish(Req(live_[i]));
            else ++i;
        }
    }

    Scenario            sc_;
    Machine             machine_;
    std::mt19937        rng_;
    ds::Meter           meter_;
    ds::LayerClock      clock_;
    ps::DualRegimeConfig dual_ = [] { ps::DualRegimeConfig c; c.enabled = true; return c; }();
    ds41::PrefillFairness fair_;
    std::vector<Req>    later_, live_;
    Pass                pass_;
    Result              out_;
    double              now_ = 0.0;
    uint64_t            ids_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------------
// The load, over several random streams of requests

struct Summary {
    double slowest = 0, median = 0, p300 = 0, p300_median = 0, json = 0, needle = 0, vision = 0, pause = 0;
    double tokens_s = 0, next_tokens_s = 0, first_mean = 0, all_s = 0;
    int    chats = 0, requests = 0;
};

static Summary load(const Scenario& sc, int seeds = 12) {
    Summary s;
    std::vector<double> chat, chat300;
    long tokens = 0, next = 0, prompts = 0;
    double next_s = 0.0, first = 0.0;
    for (int seed = 1; seed <= seeds; ++seed) {
        const Result r = Sim(sc, static_cast<unsigned>(seed)).run();
        const auto max_of = [&](const char* kind) { const auto t = r.times(kind); return t.empty() ? 0.0 : t.back(); };
        const auto c = r.times("chat"), c3 = r.times300();
        chat.insert(chat.end(), c.begin(), c.end());
        chat300.insert(chat300.end(), c3.begin(), c3.end());
        // The slowest one of a run, as in the live tests: the mean over the runs.
        s.slowest += max_of("chat") / seeds;
        s.p300 += (c3.empty() ? 0.0 : c3.back()) / seeds;
        s.json += max_of("json") / seeds;
        s.needle += max_of("needle") / seeds;
        s.vision += max_of("vision") / seeds;
        s.pause = std::max(s.pause, r.longest_pause());
        s.all_s += r.end / seeds;
        tokens += r.prompt_tokens;
        next += r.prompt_tokens_next;
        next_s += r.next_s;
        first += r.first_token_sum();
        prompts += std::count_if(r.reqs.begin(), r.reqs.end(), [](const Req& q) { return q.kind != "cancel"; });
        s.requests += static_cast<int>(r.reqs.size());
    }
    std::sort(chat.begin(), chat.end());
    std::sort(chat300.begin(), chat300.end());
    s.chats = static_cast<int>(chat.size());
    s.median = chat[chat.size() / 2];
    s.p300_median = chat300[chat300.size() / 2];
    s.tokens_s = tokens / (s.all_s * seeds);
    s.next_tokens_s = next / next_s;
    s.first_mean = first / prompts;
    s.requests /= seeds;
    return s;
}

static void print(const char* name, const Summary& s) {
    std::printf("%-22s | %5.0f %5.0f | %5.0f %5.0f | %5.0f %5.0f %5.0f | %5.1f | %6.0f %6.0f | %5.1f | %4.0f | %d\n", name, s.slowest, s.median,
                s.p300, s.p300_median, s.json, s.needle, s.vision, s.pause, s.tokens_s, s.next_tokens_s, s.first_mean, s.all_s, s.requests);
}
static void header() {
    std::printf("%-22s | chat slow/med | 300 slow/med | json needle image | pause | prompt tok/s, next to answers | TTFT | end | requests\n", "");
}

// The load of the live test on one Spark: 6 clients, prompts of up to 60K tokens. On two: 14 clients, up to 300K.
static Scenario live_load(int ranks, int share) {
    Scenario sc;
    sc.ranks = ranks;
    sc.share = share;
    if (ranks == 2) sc.clients = 14, sc.max_prompt = 300000, sc.seconds = 300.0;
    return sc;
}

// Four prompts of 15.5K tokens, one second apart, with 512 tokens of answer each.
static Scenario staggered_c4(int ranks, int share) {
    Scenario sc;
    sc.ranks = ranks;
    sc.share = share;
    for (int i = 0; i < 4; ++i) sc.script.push_back({i * 1.0, Job{"chat", 15460 - i, 512, 0.8}});
    return sc;
}

// An answer of 1,000 tokens, and ten prompts of 1K to 48K tokens (196K in all) that come right behind it.
static Scenario queue_behind_answer(int ranks, int share) {
    Scenario sc;
    sc.ranks = ranks;
    sc.share = share;
    sc.script.push_back({0.0, Job{"chat", 40, 1000}});
    double at = 6.0;
    for (const int k : {16, 48, 4, 32, 8, 1, 48, 2, 32, 5}) sc.script.push_back({at += 0.5, Job{"needle", k * 1000 + 40, 6, 0.7}});
    return sc;
}

// Short prompts keep coming next to an answer: a new one, with a smaller id, for every one that is done. Each step runs one
// group, and three steps follow it that only decode or go on with a suspended prompt. Every prompt gets its turn
// all the same. Without one_group the long one and the oldest short one never do.
static void test_queue(bool one_group) {
    ds41::PrefillFairness fair;
    ds41::PrefillOrder order{true};
    order.one_group = one_group;
    std::vector<ds41::PrefillQueueItem> queue;
    uint64_t arrival = 0, id = 1000000;
    const auto add = [&](int tokens) { queue.push_back({--id, tokens, tokens, 0, 0, ++arrival, 0}); };
    add(40000), add(2000), add(2000);
    const uint64_t oldest_long = queue[0].request_id, first = queue[1].request_id, second = queue[2].request_id;
    int long_turns = 0, first_at = -1, second_at = -1;
    for (int turn = 0; turn < 40; ++turn) {
        const auto plan = ds41::plan_interleaved_prefill(queue, kChunk, 2048, 16, &fair, order);
        const auto groups = ds41::group_prefill_slices(plan, kChunk, true, 1024, 2048);
        CHECK(!groups.empty() && groups[0].count == 1u); // too long for a batch
        const uint64_t ran = plan[groups[0].start_idx].request_id;
        if (ran == oldest_long) ++long_turns;
        if (ran == first) first_at = turn;
        if (ran == second) second_at = turn;
        if (ran != oldest_long) {
            queue.erase(std::find_if(queue.begin(), queue.end(), [&](const auto& q) { return q.request_id == ran; }));
            add(2000);
        }
        for (int held = 0; held < 3; ++held) CHECK(ds41::plan_interleaved_prefill({}, kChunk, 2048, 16, &fair, order).empty());
    }
    CHECK(long_turns == (one_group ? 10 : 0)); // one in four
    CHECK(first_at == (one_group ? 0 : -1) && second_at == (one_group ? 1 : 0));
}

// Admission while a cancelled prompt still has its suspended chunk to finish: it needs its pages until then.
struct ds41_engine_t {
    struct Req { bool cancelled; int slot_id; std::vector<int> prompt; struct { uint64_t max_tokens; } params; };
    struct Part { int first, rows; };
    std::unordered_map<uint64_t, Req> reqs;
    struct {
        bool suspended = false;
        std::vector<Part> parts;
        std::vector<int32_t> slot_ids, positions;
        bool active() const { return suspended; }
    } slice;
    bool kv_vmm_enabled = false;
    struct { uint32_t world_size = 1; } cfg;
};
namespace ds41::runtime {
struct Ds41KvPool {
    int total = 0, used = 0;
    std::map<std::pair<int, int>, int> len; // entries per slot and KV source
    int slot_comp_len(int slot, int src) const {
        const auto it = len.find({slot, src});
        return it == len.end() ? 0 : it->second;
    }
    int total_pages() const { return total; }
    int used_pages() const { return used; }
};
}
#include "kv_budget_host.inc"

static void test_budget() {
    ds41_engine_t e;
    const auto held = [&](uint32_t ranks, bool vmm) {
        e.cfg.world_size = ranks;
        e.kv_vmm_enabled = vmm;
        ds41::KvAdmissionBudget b;
        reserve_active_kv_budget_locked(&e, nullptr, b);
        return b.tokens;
    };
    e.reqs[1] = {false, 0, std::vector<int>(4000), {96}};      // an answer
    e.reqs[2] = {true, 1, std::vector<int>(40000), {500}};     // cancelled, in front of a layer with two chunks
    CHECK(held(1, false) == 4096 && held(2, false) == 4096);   // not suspended: gone with the next step
    e.slice.suspended = true;
    e.slice.parts = {{0, 16384}, {16384, 3616}};
    e.slice.slot_ids.assign(20000, 1);
    e.slice.positions.resize(20000);
    std::iota(e.slice.positions.begin(), e.slice.positions.end(), 0);
    for (const uint32_t ranks : {1u, 2u}) CHECK(held(ranks, false) == 4096 + 20000 && held(ranks, true) == 4096 + 20000);
    for (const uint32_t ranks : {3u, 4u}) CHECK(held(ranks, false) == 4096 && held(ranks, true) == 4096 + 20000); // as before
    e.reqs[2].cancelled = false; // still wanted: its whole life counts, once
    CHECK(held(1, false) == 4096 + 40500 && held(4, false) == 4096 + 40500);
    e.reqs.erase(2);             // gone, but its chunk is not
    CHECK(held(1, false) == 4096 + 20000);
    e.reqs[3] = {false, 1, std::vector<int>(100), {10}}; // two prompts in one pass, the first slot belongs to a live request
    e.slice.slot_ids.assign(20000, 2);
    std::fill_n(e.slice.slot_ids.begin(), 16384, 1);
    std::iota(e.slice.positions.begin() + 16384, e.slice.positions.end(), 0);
    CHECK(held(2, false) == 4096 + 110 + 3616);

    // A pool of 32K tokens. The answer has all of its 4,096 tokens, the cancelled prompt stopped behind its first KV source.
    ds41::runtime::Ds41KvPool pool;
    const auto pages = [](int end) { return ds41::kv_growth_pages(ds41::runtime::Ds41KvPool{}, -1, end); };
    e.reqs = {{1, {false, 0, std::vector<int>(4000), {96}}}, {2, {true, 1, std::vector<int>(16384), {500}}}};
    e.slice.parts = {{0, 16384}};
    e.slice.slot_ids.assign(16384, 1);
    e.slice.positions.resize(16384);
    std::iota(e.slice.positions.begin(), e.slice.positions.end(), 0);
    for (int src = 0; src < ds41::kNumKvSources; ++src) pool.len[{0, src}] = 4096 / ds41::kKvCompressRatios[src];
    pool.len[{1, 0}] = 16384 / ds41::kKvCompressRatios[0];
    pool.total = pages(32768);
    pool.used = pages(4096) + ds41::kv_layout::kv_pages_for_entries(pool.len[{1, 0}]);
    e.kv_vmm_enabled = false;
    e.cfg.world_size = 1;
    const auto admits = [&](int prompt, int answer) {
        ds41::KvAdmissionBudget b;
        reserve_active_kv_budget_locked(&e, &pool, b);
        b.reserve(&pool, -1, prompt, answer);
        return b.fits(&pool, 32768, 0);
    };
    CHECK(!admits(24448, 128)); // would leave no room for the rest of the suspended chunk
    CHECK(admits(12000, 128));
    e.slice.suspended = false;  // the chunk is done and its slot released
    pool.used = pages(4096);
    CHECK(admits(24448, 128));
}

static void test_alone() { // without a running answer nothing changes
    for (const int ranks : {1, 2}) {
        for (const int prompt : {40, 900, 2048, 5000, 16384, 18000, 31470, 65536, 70000, 300000}) {
            Scenario sc;
            sc.ranks = ranks;
            sc.script.push_back({0.0, Job{"needle", prompt, 1, 1.0}});
            const Result off = Sim(sc, 1).run();
            sc.share = 33;
            const Result on = Sim(sc, 1).run();
            CHECK(off.reqs.size() == 1u && on.reqs.size() == 1u && on.reqs[0].first == off.reqs[0].first && on.end == off.end);
        }
    }
}

// Both as measured on one Spark, in seconds: the model is not far off.
static void test_model() {
    const auto first = [](int prompt) {
        Scenario sc;
        sc.script.push_back({0.0, Job{"needle", prompt, 1, 1.0}});
        return Sim(sc, 1).run().reqs[0].first;
    };
    const auto near = [](double got, double want) { return got > 0.85 * want && got < 1.15 * want; };
    CHECK(near(first(60), 4.7) && near(first(1200), 9.4) && near(first(2000), 10.1) && near(first(9500), 12.4) && near(first(16000), 15.2));
    CHECK(near(first(31470), 20.2));

    const Summary one = load(live_load(1, 0)), two = load(live_load(2, 0));
    CHECK(one.slowest > 315.0 && one.slowest < 493.0); // live: 316 to 493 s
    CHECK(one.json > 96.0 && one.json < 153.0);        // 96 to 152
    CHECK(one.needle > 42.0 && one.needle < 60.0);     // 42 to 53
    CHECK(one.vision > 23.0 && one.vision < 35.0);     // 23 to 34
    CHECK(two.slowest > 160.0 && two.slowest < 235.0); // 202 to 233
}

static void test_load() {
    const Summary off = load(live_load(1, 0)), on = load(live_load(1, ds::kDefaultPercent));
    CHECK(off.pause > 25.0 && on.pause < 8.0);
    CHECK(on.p300 < 0.75 * off.p300 && on.p300_median < off.p300_median);
    CHECK(on.slowest < 0.9 * off.slowest && on.json < 0.75 * off.json);
    CHECK(on.next_tokens_s > 0.62 * off.next_tokens_s && on.tokens_s > 0.85 * off.tokens_s);

    // No prompt starves, whatever the share.
    for (const int ranks : {1, 2}) {
        for (const int share : {0, 33, 90}) {
            const Result r = Sim(queue_behind_answer(ranks, share), 1).run();
            CHECK(r.reqs.size() == 11u);
            for (const Req& q : r.reqs) CHECK(q.done == q.prompt && q.tokens >= q.out);
        }
    }
    const Result before = Sim(queue_behind_answer(1, 0), 1).run(), after = Sim(queue_behind_answer(1, 33), 1).run();
    CHECK(after.at300() < 0.75 * before.at300());
    CHECK(after.end < 1.1 * before.end); // the work is the same
}

// Short prompts that come together next to an answer. In one batch they would run whole.
static void test_batches() {
    const auto pause = [](int share, std::vector<int> prompts) {
        Scenario sc;
        sc.share = share;
        sc.script.push_back({0.0, Job{"chat", 40, 1000}});
        for (const int rows : prompts) sc.script.push_back({8.0, Job{"needle", rows, 6, 1.0}});
        const Result res = Sim(sc, 1).run();
        CHECK(res.reqs.size() == prompts.size() + 1u);
        return res.longest_pause();
    };
    CHECK(pause(0, {600, 600}) > 9.0 && pause(33, {600, 600}) < 5.5);
    CHECK(pause(0, {21, 21, 1935}) > 9.0 && pause(33, {21, 21, 1935}) < 6.0);
    CHECK(pause(33, {100, 100, 100, 100}) < 7.5); // still one batch
    CHECK(ds::batch_rows(2048, false) == 2048 && ds::batch_rows(2048, true) == ds::kWholeRows && ds::batch_rows(256, true) == 256);
}

static void script_line(const char* name, const Scenario& sc) {
    const Result r = Sim(sc, 1).run();
    double prompts = 0.0;
    for (const Req& q : r.reqs) prompts = std::max(prompts, q.first);
    std::printf("  %-18s share %2d: all done after %6.1f s, last first token %6.1f, mean %5.1f, 300 tokens %6.1f, slowest answer %6.1f, pause %4.1f\n", name,
                sc.share, r.end, prompts, r.first_token_sum() / static_cast<double>(r.reqs.size()), r.at300(), r.times("chat").back(), r.longest_pause());
}

static void sweep(int seeds) {
    for (const int ranks : {1, 2}) {
        std::printf("\n%d rank%s\n", ranks, ranks > 1 ? "s" : "");
        header();
        for (const int share : {0, 20, 25, 33, 40, 50, 60}) {
            char name[64];
            std::snprintf(name, sizeof name, "share %d", share);
            print(name, load(live_load(ranks, share), seeds));
        }
        for (const int share : {0, 25, 33, 50}) script_line("staggered C4", staggered_c4(ranks, share));
        for (const int share : {0, 25, 33, 50}) script_line("answer + 10 prompts", queue_behind_answer(ranks, share));
    }
    std::printf("\none rank, cost of a stop and of decoding next to prefill\n");
    header();
    for (const double stop : {0.0, 200.0, 600.0}) {
        for (const double tax : {1.0, 1.5}) {
            for (const int share : {0, 33}) {
                Scenario sc = live_load(1, share);
                sc.stop_ms = stop;
                sc.decode_tax = tax;
                char name[64];
                std::snprintf(name, sizeof name, "%.0f ms, x%.1f, share %d", stop, tax, share);
                print(name, load(sc, seeds));
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "sweep") == 0) {
        sweep(argc > 2 ? std::atoi(argv[2]) : 12);
        return 0;
    }
    test_switch();
    test_meter();
    test_cuts();
    test_queue(true);
    test_queue(false);
    test_budget();
    test_alone();
    test_model();
    test_batches();
    test_load();
    std::printf("PASS test_decode_share_host: %ld checks\n", checks);
}
