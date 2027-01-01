// ============================================================================
// tests/test_vision_async_host.cpp: DS41_VISION_ASYNC, image encodes in slices between decode steps.
//
// Runs the shipped scheduler (include/ds41_vision_job.hpp) without CUDA: with a recording stand-in for the GPU,
// with a small ViT on the CPU, and inside the mock engine through the C API. The invariants of the design:
//
//   1. on by default, unless something else encodes the images. Off: same startup digest, no capability, no job API
//   2. ranks with different settings do not start
//   3. only rank 0 picks the units, and it says so in every ticket
//   4. a ticket that is not exactly the next unit of the open job never runs
//   5. a slice starts only after the early work of the decode step has been joined, and leaves nothing queued
//   6. rows become visible only after every unit ran and the stream was synced
//   7. memory is checked before anything is allocated; too little fails the job alone, but on an idle server parked
//      prompts go first
//   8. one running job, at most four in total
//   9. a job that goes away while the GPU may still use its buffers leaks them; otherwise all memory comes back
//  10. every job has a deadline, and a failed job is never retried
//
// The real attention kernel and the real encoder need a GPU: tests/test_vision_gpu.cu.
// ============================================================================

#include "ds41_fast.h"
#include "ds41_kv_make_room.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"
#include "ds41_startup_agree.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_vision_job.hpp"
#include "ds41_vision_tp.hpp"
#include "../vision/ds41_vision.hpp"
#include "../vision/ds41_vision_cpu_ref.hpp"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace vj = ds41::vision_job;
namespace ref = ds41::vision::cpu_ref;
using ds41::vision::VisionConfig1214;
using ds41::vision::VisionGrid1214;
using std::chrono::milliseconds;

namespace {

constexpr vj::MemoryView kPlenty{true, 1u << 20, 8192u};

void no_patches(uint16_t* p, size_t n) { std::fill(p, p + n, uint16_t{0}); }

uint64_t begin(vj::JobTable& t, uint32_t h, uint32_t w, vj::Clock::time_point now, uint8_t source = 0u, uint32_t deadline_ms = 0u) {
    vj::Request q{};
    q.source[0] = source;
    q.n_vit_h = h;
    q.n_vit_w = w;
    q.deadline_ms = deadline_ms;
    uint64_t id = 0u;
    assert(t.begin(q, kPlenty, now, no_patches, id) == DS41_OK && id != 0u);
    return id;
}

// ---- 1, 2: switches and startup agreement ---------------------------------------------------------------------

void test_switches() {
    using vj::Setting;
    for (const char* v : {"0", "true", "on", "2", " 1", "01"}) assert(vj::setting_from_str(v) == Setting::Off);
    assert(vj::setting_from_str(nullptr) == Setting::Auto && vj::setting_from_str("") == Setting::Auto);
    assert(vj::setting_from_str("1") == Setting::On);
    assert(vj::recognised(nullptr) && vj::recognised("") && vj::recognised("0") && vj::recognised("1") && !vj::recognised("on"));

    bool changed = false;
    const auto quantum = [&](const char* v) { return vj::quantum_ms_from_str(v, &changed); };
    assert(quantum(nullptr) == 40 && !changed);
    assert(quantum("") == 40 && !changed);
    assert(quantum("25") == 25 && !changed);
    assert(quantum("8") == 8 && quantum("100") == 100 && !changed);
    assert(quantum("0") == 8 && changed);
    assert(quantum("-5") == 8 && changed);
    assert(quantum("5000") == 100 && changed);
    assert(quantum("99999999999999999999999") == 100 && changed);
    assert(quantum("40ms") == 40 && changed);
    assert(quantum("fast") == 40 && changed);

    for (const bool vision : {false, true}) for (const bool tp : {false, true}) for (const bool dp : {false, true}) {
        const bool alone = vision && !tp;
        for (const int world : {1, 2, 3, 4}) {
            const bool def = ds41::tp::tp_feature_policy(world).picture_defaults;
            assert(def == (world == 2 || world == 4)); // three Sparks have not run it, one has too little free RAM for it
            assert(vj::effective(Setting::Auto, def, vision, tp, dp) == (def && alone && !dp));
            assert(vj::effective(Setting::On, def, vision, tp, dp) == alone);
            assert(!vj::effective(Setting::Off, def, vision, tp, dp));
        }
    }
    // DS41_VISION_TP=1 and --shard-vision packs start as before: only a "1" of its own is refused beside them.
    assert(vj::conflicts_with_tp(Setting::On, true) && !vj::conflicts_with_tp(Setting::On, false));
    assert(!vj::conflicts_with_tp(Setting::Auto, true) && !vj::conflicts_with_tp(Setting::Off, true));
    std::printf("[PASS] switches (on by default with two and four Sparks, not beside TP or DP; quantum clamped to 8..100 ms, TP conflict)\n");
}

void test_startup_agreement() {
    constexpr uint64_t base = 0x123456789ABCDEF0ULL;
    std::set<uint64_t> seen{base};
    for (int q = vj::kQuantumMinMs; q <= vj::kQuantumMaxMs; ++q) {
        assert(vj::fold_startup_agreement(base, false, q) == base); // off: the digest of a build without the feature
        assert(seen.insert(vj::fold_startup_agreement(base, true, q)).second);
    }
    static_assert(ds41::kStartupProtocolRev == 31ULL, "sliced vision sends nothing new between ranks");

    for (const int world : {3, 4}) {
        std::vector<ds41::StartupAgreement> ranks(static_cast<size_t>(world));
        for (auto& a : ranks) {
            std::memset(&a, 0, sizeof(a));
            a.abi_version = DS41_ABI_VERSION;
            a.world_size = static_cast<uint32_t>(world);
            a.max_slots = 64u;
            a.max_graph_m = 96u;
            a.max_model_len = a.kv_pool_tokens = 1048576u;
            a.flags = ds41::STARTUP_FLAG_EMBED_REPLICATED;
            a.engram_meta_digest = a.pack_digest_u64 = a.engram_digest_u64 = 0x5566778899AABBCCULL;
        }
        const auto agree = [&](const std::function<uint64_t(int)>& digest) {
            for (int r = 0; r < world; ++r) ranks[size_t(r)].binary_digest_u64 = digest(r);
            std::string err;
            return ds41::verify_cluster_agreement(ranks.data(), world, &err);
        };
        assert(agree([&](int) { return base; }));
        assert(agree([&](int) { return vj::fold_startup_agreement(base, true, 40); }));
        for (int odd = 0; odd < world; ++odd) {
            assert(!agree([&](int r) { return vj::fold_startup_agreement(base, r != odd, 40); }));
            assert(!agree([&](int r) { return vj::fold_startup_agreement(base, true, r == odd ? 20 : 40); }));
        }
    }
    std::printf("[PASS] startup agreement (off unchanged; one differing rank of 3 or 4 is rejected)\n");
}

// ---- 3, 4: units and tickets ----------------------------------------------------------------------------------

void test_unit_plans() {
    static_assert(vj::kUnitKinds == static_cast<size_t>(vj::UnitKind::Final) + 1u);
    for (uint32_t h = 0u; h <= 3100u; h += h < 200u ? 1u : 97u) {
        for (uint32_t w = 0u; w <= 3100u; w += w < 200u ? 1u : 97u) {
            assert(vj::valid_grid(h, w) == (VisionGrid1214{h, w}.valid()));
        }
    }
    const vj::CostModel cost;
    // 93x93 is the largest square, 1x3069 the longest strip, 39x39 the smallest picture the front end makes.
    for (const auto [h, w] : {std::pair{39u, 39u}, {93u, 93u}, {3u, 1500u}, {60u, 130u}, {1u, 1u}, {5u, 7u}, {63u, 141u}}) {
        assert(vj::valid_grid(h, w));
        const uint32_t L = h * w;
        for (const vj::UnitPlan& p : {vj::whole_plan(h, w), vj::sliced_plan(h, w, cost.attn_ns_per_pair()),
                                      vj::sliced_plan(h, w, 0.01), vj::sliced_plan(h, w, 1e6)}) {
            assert(p.valid() && p.at(0u).kind == vj::UnitKind::Embed && p.at(p.count() - 1u).kind == vj::UnitKind::Final);
            uint32_t i = 1u;
            for (uint32_t layer = 0u; layer < VisionConfig1214::kNumLayers; ++layer) {
                const auto next = [&](vj::UnitKind k) {
                    const vj::Unit u = p.at(i++);
                    assert(u.kind == k && u.layer == layer);
                    return u;
                };
                next(vj::UnitKind::AttnPre);
                uint32_t row = 0u;
                while (row < L) { // every query row exactly once, in order
                    const vj::Unit u = next(vj::UnitKind::AttnRows);
                    assert(u.q_begin == row && u.q_end > row && u.q_end <= L && u.q_begin % 4u == 0u);
                    row = u.q_end;
                }
                next(vj::UnitKind::AttnPost);
                next(vj::UnitKind::Mlp);
            }
            assert(i + 1u == p.count());
        }
        const vj::UnitPlan whole = vj::whole_plan(h, w), sliced = vj::sliced_plan(h, w, cost.attn_ns_per_pair());
        assert(whole.attn_units() == 1u && sliced.attn_rows % vj::kQueryAlign == 0u);
        for (uint32_t i = 0u; i < sliced.count(); ++i) {
            const vj::Unit u = sliced.at(i);
            if (u.kind == vj::UnitKind::AttnRows) assert(cost.predict_ms(sliced, u) <= vj::kUnitTargetMs + 1e-9);
        }
    }
    // The mission case: 1400x1400 pixels.
    const vj::UnitPlan big = vj::sliced_plan(93u, 93u, 3.5);
    assert(big.attn_units() >= 33u && big.attn_units() <= 40u);
    std::printf("[PASS] unit plans (every query row once, cuts on 128 rows, attention units <= 8 ms; 93x93: %u units)\n", big.count());
}

void test_tickets() {
    vj::Cursor c;
    vj::Job j;
    j.id = 7u;
    j.n_vit_h = 39u;
    j.n_vit_w = 39u;
    j.plan = vj::sliced_plan(39u, 39u, 3.5);
    assert(c.reject_reason(j.ticket()) != nullptr); // nothing open
    assert(!c.begin(0u, j.plan) && !c.begin(7u, vj::UnitPlan{}) && !c.active());
    assert(c.begin(7u, j.plan) && !c.begin(8u, j.plan)); // one job at a time
    for (j.next_unit = 0u; j.next_unit < j.plan.count(); ++j.next_unit, ++c.next) {
        assert(!c.complete() && c.reject_reason(j.ticket()) == nullptr);
        const auto refused = [&](const std::function<void(vj::Ticket&)>& change) {
            vj::Ticket t = j.ticket();
            change(t);
            return c.reject_reason(t) != nullptr;
        };
        assert(refused([](vj::Ticket& t) { ++t.seq; }));       // gap
        assert(refused([](vj::Ticket& t) { --t.seq; }));       // repeat
        assert(refused([](vj::Ticket& t) { t.job = 8u; }));
        assert(refused([](vj::Ticket& t) { t.n_vit_h = 40u; }));
        assert(refused([](vj::Ticket& t) { t.n_vit_w = 38u; }));
        assert(refused([](vj::Ticket& t) { t.attn_rows += 64u; }));
    }
    assert(c.complete() && c.reject_reason(j.ticket()) != nullptr);
    c.reset();
    assert(!c.active() && !c.complete());
    std::printf("[PASS] tickets (gap, repeat, other job, other grid, other split and extra units are refused)\n");
}

// ---- Time policy ----------------------------------------------------------------------------------------------

void test_quantum_turn_cost() {
    vj::Quantum q(40.0);
    assert(q.fits(1e9)); // the first unit always runs
    q.note(8.0);
    assert(q.fits(32.0) && !q.fits(32.1));
    q.note(500.0);
    assert(!q.fits(0.1) && q.units() == 2u);

    vj::Turn t;
    assert(!t.vision_next(false, false) && !t.vision_next(false, true) && t.vision_next(true, false));
    std::string order;
    for (int i = 0; i < 6; ++i) {
        const bool vision = t.vision_next(true, true);
        order += vision ? 'V' : 'P';
        if (vision) t.note_vision(); else t.note_prefill();
    }
    assert(order == "VPVPVP"); // neither starves

    // A faster attention kernel is learned from the running job and changes later cuts only.
    vj::CostModel cost;
    const vj::UnitPlan first = vj::sliced_plan(93u, 93u, cost.attn_ns_per_pair());
    for (uint32_t i = 0u; i < first.count(); ++i) {
        const vj::Unit u = first.at(i);
        if (u.kind == vj::UnitKind::AttnRows) cost.note(first, u, cost.predict_ms(first, u) / cost.attn_ns_per_pair() * 0.18);
    }
    assert(std::fabs(cost.attn_ns_per_pair() - 0.18) < 1e-3);
    assert(vj::sliced_plan(93u, 93u, cost.attn_ns_per_pair()).attn_units() <= 2u);
    const double before = cost.attn_ns_per_pair();
    for (const double bad : {0.0, -1.0, double(NAN), double(INFINITY)}) cost.note(first, first.at(2u), bad);
    assert(cost.attn_ns_per_pair() == before);
    cost.note(first, first.at(2u), 1e12); // one stall
    assert(cost.attn_ns_per_pair() <= before + 0.25 * 8.0 * 3.5);
    // The shipped kernel, 0.0894 ns per pair and 0.156 ms per unit, on every grid from 1,084 patches, the smallest that the
    // front end sends (a strip of 542x2). An image has at most two attention units per layer as the first and the second
    // one after a start, and the largest square after them at most three. From the scalar rate, full HD began with 33.
    const auto encode = [](vj::CostModel& c, uint32_t h, uint32_t w) {
        const vj::UnitPlan p = vj::sliced_plan(h, w, c.attn_ns_per_pair());
        for (uint32_t i = 0u; i < p.count(); ++i) {
            const vj::Unit u = p.at(i);
            if (u.kind != vj::UnitKind::AttnRows) continue;
            const double ms = 0.156 + 0.0894e-6 * (u.q_end - u.q_begin) * p.patches();
            assert(ms <= vj::kUnitTargetMs);
            c.note(p, u, ms);
        }
        return p.attn_units();
    };
    uint32_t sizes = 0u;
    for (uint32_t h = 1u; h <= 3069u; ++h) {
        for (uint32_t w = (1084u + h - 1u) / h; vj::valid_grid(h, w); ++w, ++sizes) {
            vj::CostModel c(vj::CostModel::kAttnTensor);
            assert(encode(c, h, w) <= 2u && encode(c, h, w) <= 2u && encode(c, 93u, 93u) <= 3u && encode(c, 93u, 93u) <= 2u);
        }
    }
    assert(sizes > 10000u);
    vj::CostModel tensor(vj::CostModel::kAttnTensor), scalar;
    assert(encode(tensor, 69u, 122u) == 1u && encode(scalar, 69u, 122u) == 33u);
    std::printf("[PASS] quantum, turns with prefill, learned unit cost, first image of %u sizes\n", sizes);
}

// Three and four nodes: images, short prompts and one long prompt wait all the time. An image step sees an empty queue.
// The long prompt gets one prefill turn in four all the same. Without no_turn it never does.
int long_turns(bool no_turn) {
    vj::Turn turn;
    ds41::PrefillFairness fairness;
    ds41::PrefillOrder order;
    order.srtf = true;
    int n = 0;
    for (uint64_t step = 0u; step < 80u; ++step) {
        std::vector<ds41::PrefillQueueItem> queue;
        order.no_turn = false;
        if (turn.vision_next(true, true)) {
            turn.note_vision();
            order.no_turn = no_turn;
        } else {
            turn.note_prefill();
            queue = {{1u, 100000, 100000}, {2u + step, 100, 100}};
        }
        const auto plan = ds41::plan_interleaved_prefill(queue, 16384, 512, 16, &fairness, order);
        assert(plan.empty() == queue.empty());
        n += !plan.empty() && !plan[0].is_short;
    }
    return n;
}

void test_images_keep_the_turn_of_a_long_prompt() {
    assert(long_turns(true) == 10 && long_turns(false) == 0);
    std::printf("[PASS] a long prompt keeps its turn between images and short prompts\n");
}

// ---- 7, 8, 10: job table --------------------------------------------------------------------------------------

void test_job_table() {
    const auto now = vj::Clock::now();
    const size_t mib = (vj::job_bytes(93u, 93u) + 1048575u) / 1048576u;
    assert(!vj::memory_fits({false, 1u << 20, 0u}, 1u)); // MemAvailable unknown = no memory
    // Twelve full HD images. One of them is known, but its rows are gone: the engine asks for it and looks at the memory first, with all
    // twelve missing. Without slices that look wants no more than the next one, which has all pixels.
    constexpr size_t rows = 12u * 968u * 10240u;
    static_assert(vj::rows_need_mib(rows, rows, false) == 518u && vj::rows_need_mib(rows, 0u, false) == 518u);
    static_assert(vj::rows_need_mib(rows, rows, true) == 632u && vj::rows_need_mib(0u, 0u, true) == vj::kHeadroomMib);
    assert(vj::memory_fits({true, 8192u + 64u + mib, 8192u}, vj::job_bytes(93u, 93u)));
    assert(!vj::memory_fits({true, 8192u + 63u + mib, 8192u}, vj::job_bytes(93u, 93u)));
    // A loaded encoder that has to grow by 164 MiB for this picture, and one whose buffers are large enough.
    assert(vj::growth_fits({true, 8192u + 164u, 8192u}, 164u << 20) && !vj::growth_fits({true, 8192u + 163u, 8192u}, 164u << 20));
    assert(!vj::growth_fits({false, 1u << 20, 0u}, 1u) && vj::growth_fits({true, 0u, 8192u}, 0u));

    vj::JobTable t;
    uint64_t id = 99u;
    bool filled = false;
    const auto fill = [&](uint16_t* p, size_t n) { filled = true; no_patches(p, n); };
    vj::Request q{};
    q.n_vit_h = q.n_vit_w = 93u;
    assert(t.begin(q, {true, 8192u + 10u, 8192u}, now, fill, id) == DS41_ERR_OOM_FLOOR && id == 0u);
    assert(t.begin(q, {false, 0u, 0u}, now, fill, id) == DS41_ERR_OOM_FLOOR);
    q.n_vit_h = 0u;
    assert(t.begin(q, kPlenty, now, fill, id) == DS41_ERR_INVALID_ARG);
    q.n_vit_h = q.n_vit_w = 3072u;
    assert(t.begin(q, kPlenty, now, fill, id) == DS41_ERR_INVALID_ARG);
    assert(!filled && t.size() == 0u && !t.waits()); // refused before any allocation

    // Four jobs; the same picture joins its job instead, also while the table is full.
    const uint64_t a = begin(t, 39u, 39u, now, 1u), b = begin(t, 39u, 39u, now, 2u);
    const uint64_t c = begin(t, 39u, 39u, now), d = begin(t, 39u, 39u, now); // unknown source: never shared
    assert(std::set<uint64_t>({a, b, c, d}).size() == 4u && t.size() == vj::kMaxJobs);
    q.n_vit_h = q.n_vit_w = 39u;
    assert(t.begin(q, kPlenty, now, fill, id) == DS41_ERR_ADMISSION && !filled);
    assert(begin(t, 39u, 39u, now, 1u) == a && t.find(a)->refs == 2u);
    q.source[0] = 1u;
    assert(t.same_picture(q) == t.find(a)); // asked before the memory check of the vision weights
    q.n_vit_w = 42u; // same source, other grid
    assert(t.same_picture(q) == nullptr && t.same_picture(vj::Request{}) == nullptr);
    assert(t.begin(q, kPlenty, now, fill, id) == DS41_ERR_ADMISSION);

    // Only one runs, the oldest first; a shared job lives until its last owner lets go.
    const vj::CostModel cost;
    assert(t.peek(now) == t.find(a) && t.find(a)->state == vj::State::Queued); // its size counts for the reload
    assert(t.next(kPlenty, cost, now) == t.find(a) && t.next(kPlenty, cost, now) == t.find(a));
    assert(t.find(a)->state == vj::State::Running && t.find(b)->state == vj::State::Queued);
    assert(t.peek(now) == t.find(a));
    assert(t.release(a) && t.find(a) != nullptr && t.release(a) && t.find(a) == nullptr && !t.release(a));

    // The next one needs memory for its rows when it starts. Too little: it fails alone, and nothing else runs either.
    assert(t.next({true, 8192u, 8192u}, cost, now) == nullptr);
    for (const uint64_t j : {b, c, d}) assert(t.find(j)->state == vj::State::Failed && t.find(j)->error == DS41_ERR_OOM_FLOOR);
    int results = 0;
    t.take_results([&](const vj::Job& j) { results += j.state == vj::State::Failed; });
    t.take_results([&](const vj::Job&) { results += 100; });
    assert(results == 3 && !t.waits());
    const uint64_t again = begin(t, 39u, 39u, now, 2u); // a failed job is not joined
    assert(again > d);
    t.clear();
    assert(t.size() == 0u && begin(t, 39u, 39u, now) > again); // ids are never reused

    // Deadlines, also of jobs that wait.
    t.clear();
    const uint64_t run = begin(t, 39u, 39u, now, 0u, 50u), wait = begin(t, 39u, 39u, now, 0u, 60u), slow = begin(t, 39u, 39u, now);
    assert(t.next(kPlenty, cost, now + milliseconds(49)) == t.find(run));
    assert(t.peek(now + milliseconds(60)) == t.find(slow) && t.find(slow)->state == vj::State::Queued);
    assert(t.next(kPlenty, cost, now + milliseconds(60)) == t.find(slow));
    assert(t.find(run)->error == DS41_ERR_ADMISSION && t.find(wait)->error == DS41_ERR_ADMISSION);
    assert(!t.find(run)->patches && !t.find(run)->rows);
    assert(t.peek(now + milliseconds(vj::kDefaultDeadlineMs)) == nullptr);
    assert(t.next(kPlenty, cost, now + milliseconds(vj::kDefaultDeadlineMs)) == nullptr);
    std::printf("[PASS] job table (memory first, four jobs, sharing, deadlines, no retry)\n");
}

// Parked prompts may hold all the memory above the floor, and one and two ranks load the encoder on demand. As a submit
// with images does, a job drops as many of them as it takes, if nothing runs. ds41_engine_vision_begin does the same.
void test_begin_drops_parked_prompts() {
    using ds41::kv_vmm::MakeRoom;
    constexpr uint64_t kFloor = 3584u, kEncoder = 1205u; // the weights, buffers and the headroom for a picture of 1,024 x 1,024
    const uint64_t job = (vj::job_bytes(74u, 74u) + 1048575u) / 1048576u;
    struct Box { uint64_t free; std::vector<uint64_t> parked; bool idle = true; uint64_t empty = 0u; };
    const auto run = [&](vj::JobTable& t, Box& b, uint8_t source, size_t encoder_mib) {
        const auto view = [&] { return vj::MemoryView{true, b.free, kFloor}; };
        vj::Request q{};
        q.source[0] = source;
        q.n_vit_h = q.n_vit_w = 74u;
        uint64_t id = 0u;
        const ds41_status_t st = t.begin(q, view(), vj::Clock::now(), no_patches, id, encoder_mib, [&](uint64_t need_mib) {
            uint64_t all = b.empty;
            for (const uint64_t p : b.parked) all += p;
            if (b.idle) {
                (void)ds41::kv_vmm::make_room_idle(
                    need_mib, 100u, all, [&](uint64_t& m) { m = b.free; return true; },
                    [&] { b.free += b.empty; b.empty = 0u; return true; },
                    [&] {
                        if (b.parked.empty()) return 0;
                        b.empty += b.parked.front();
                        b.parked.erase(b.parked.begin());
                        return 1;
                    });
            }
            return view();
        });
        assert((st == DS41_OK) == (id != 0u));
        return st;
    };
    vj::JobTable t;
    Box full{kFloor + 40u, {300u, 300u, 300u, 300u, 300u, 300u}};
    assert(run(t, full, 1u, kEncoder) == DS41_OK && full.parked.size() == 1u); // not more than it needs with the spare
    // The same picture again needs nothing, and a queue that is full costs no parked prompt.
    full.free = kFloor;
    assert(run(t, full, 1u, kEncoder) == DS41_OK && full.parked.size() == 1u);
    for (const uint8_t s : {2, 3, 4}) (void)begin(t, 74u, 74u, vj::Clock::now(), s);
    assert(run(t, full, 5u, kEncoder) == DS41_ERR_ADMISSION && full.parked.size() == 1u);
    // The encoder is loaded: only the job and the headroom are missing.
    t.clear();
    Box loaded{kFloor + 10u, {300u, 300u}};
    assert(run(t, loaded, 1u, 0u) == DS41_OK && loaded.parked.size() == 1u && loaded.free >= kFloor + job + vj::kHeadroomMib);
    // Nothing is dropped if it would not be enough, or while a request runs.
    t.clear();
    Box small{kFloor + 40u, {300u, 300u}}, busy{kFloor + 40u, {900u, 900u}, false};
    assert(run(t, small, 1u, kEncoder) == DS41_ERR_OOM_FLOOR && small.parked.size() == 2u);
    assert(run(t, busy, 1u, kEncoder) == DS41_ERR_OOM_FLOOR && busy.parked.size() == 2u && t.size() == 0u);
    std::printf("[PASS] a job on an idle server drops parked prompts, and only as many as it needs\n");
}

// Two chats bring a new image at nearly the same time. Room for one of them must not cost the prefix of the other.
void test_waiting_prefixes_stay() {
    using ds41::kv_vmm::MakeRoom;
    ds41::ParkedSlotPrefixManager parked;
    uint64_t free = 0u, empty = 0u;
    const auto setup = [&](int chats) {
        while (parked.parked_count() > 0u) parked.evict_slot(parked.select_lru_evict_slot());
        for (int32_t slot = 0; slot < chats; ++slot) {
            assert(parked.park_slot(slot, std::vector<int32_t>(200u, 1000 + slot), {}, true));
        }
        free = 100u;
        empty = 0u;
    };
    // Each chat holds 300 MiB.
    const auto room = [&](const vj::WaitingPrefixes& w, vj::Clock::time_point now, uint64_t need) {
        return vj::make_room_beside(
            w, now, need, 0u,
            [&](const std::vector<int32_t>& keep) { return empty + 300u * (parked.parked_count() - std::min<size_t>(keep.size(), 1u)); },
            [&](uint64_t& m) { m = free; return true; }, [&] { free += std::exchange(empty, 0u); return true; },
            [&](const std::vector<int32_t>& keep) {
                const int32_t v = parked.select_lru_evict_slot_if([&](int32_t s) { return std::find(keep.begin(), keep.end(), s) == keep.end(); });
                if (v < 0) return 0;
                assert(parked.evict_slot(v));
                empty += 300u;
                return 1;
            });
    };
    const auto now = vj::Clock::now();
    // A (oldest chat, needs its prefix) is asked first, then B. The job of A comes after that.
    vj::WaitingPrefixes w;
    setup(4);
    w.put(1u, 0, true, now);
    w.put(2u, 1, false, now);
    assert(room(w, now, 700u) == MakeRoom::kEnough && parked.is_parked(0) && parked.is_parked(1) && parked.parked_count() == 2u);
    // More is needed: the prefix of B goes, that of A never does.
    assert(room(w, now, 1000u) == MakeRoom::kEnough && parked.is_parked(0) && parked.parked_count() == 1u);
    assert(room(w, now, 1300u) == MakeRoom::kShort && parked.is_parked(0));
    // Nothing is dropped in vain when the prefix that stays is what is missing.
    setup(3);
    assert(room(w, now, 1000u) == MakeRoom::kShort && parked.parked_count() == 3u);
    // Opt-in Engram trim fallback after kShort rescues a small deficit without dropping protected waiting prefixes.
    {
        setup(1); // Only slot 0 is parked, and it is protected by w.
        bool trimmed = false;
        free = 900u;
        const MakeRoom r0 = room(w, now, 1000u);
        assert(r0 == MakeRoom::kShort && parked.parked_count() == 1u && parked.is_parked(0));
        const MakeRoom r1 = ds41::kv_vmm::try_engram_trim_fallback(
            1000u, [&](uint64_t& m) { m = free; return true; },
            [&](size_t gap_bytes) {
                if (trimmed || gap_bytes > (132ULL << 20)) return false;
                trimmed = true;
                free += 132u;
                return true;
            });
        assert(r1 == MakeRoom::kEnough && trimmed && free == 1032u && parked.parked_count() == 1u && parked.is_parked(0));
        setup(3);
    }
    // The last submit of A, or ten minutes without one, and its prefix is like any other.
    assert(room(w, now + vj::WaitingPrefixes::kLongest, 1000u) == MakeRoom::kEnough && parked.parked_count() == 0u);
    setup(3);
    w.drop(1u);
    assert(room(w, now, 1000u) == MakeRoom::kEnough && parked.parked_count() == 0u);
    // A request without a prefix, asked twice, more than the list holds.
    w.put(2u, -1, true, now);
    assert(w.slots(false, now).empty());
    w.put(3u, 5, true, now);
    w.put(3u, 6, false, now);
    assert(w.slots(false, now) == std::vector<int32_t>{6} && w.slots(true, now).empty());
    for (uint64_t r = 0u; r < vj::WaitingPrefixes::kMax; ++r) w.put(100u + r, static_cast<int32_t>(r), true, now);
    assert(w.slots(false, now).size() == vj::WaitingPrefixes::kMax && w.slots(false, now).front() == 0);
    // DS41_PREFIX_BRANCHES: a chat's last turn is short and came right behind another one, so it looks like a side question. While
    // a request with an image waits for it, a text request that needs a slot takes another state. Without the switch: no change.
    for (const bool on : {false, true}) {
        int32_t victim[2];
        for (const bool waits : {false, true}) {
            ds41::ParkedSlotPrefixManager m;
            m.set_branches(on);
            m.set_tree_max(8);
            const auto park = [&](int32_t slot, int32_t donor, int32_t tokens) {
                ds41::ParkedSlotPrefixManager::ShareLink l{};
                if (donor >= 0) l = {donor, m.parked_serial(donor), m.parked_slot_kv_tokens(donor)};
                assert(m.park_slot(slot, std::vector<int32_t>(static_cast<size_t>(tokens), 1), {{0, tokens}}, false, l));
            };
            park(0, -1, 2560);
            park(9, -1, 2560);
            park(1, 0, 5120);
            park(2, 1, 5376);
            assert(m.evict_slot(0));
            if (waits) m.expect_use(on ? 2 : 9);
            victim[waits] = m.select_lru_evict_slot(1);
        }
        assert(victim[0] == (on ? 2 : 9) && victim[1] == 9);
    }
    // With post-KV fallback (extra_reclaimable_mib = 264 MiB), waiting prefixes stay untouched:
    // (1) deficit=260, KV=250 (150 unprotected + 100 waiting), Engram=264 -> 0 evicted, waiting prefix kept!
    {
        vj::WaitingPrefixes w;
        const auto t0 = vj::Clock::now();
        w.put(/*request=*/1u, /*slot=*/1, /*needed=*/false, t0);
        uint64_t avail = 4527u;
        bool unprot_alive = true, wait_alive = true;
        auto reclaim = [&](const std::vector<int32_t>& keep) -> uint64_t {
            uint64_t r = unprot_alive ? 150u : 0u;
            if (wait_alive && std::find(keep.begin(), keep.end(), 1) == keep.end()) r += 100u;
            return r;
        };
        auto evict = [&](const std::vector<int32_t>& keep) -> int {
            if (unprot_alive) { unprot_alive = false; avail += 150u; return 1; }
            if (wait_alive && std::find(keep.begin(), keep.end(), 1) == keep.end()) {
                wait_alive = false; avail += 100u; return 1;
            }
            return 0;
        };
        const auto r = vj::make_room_beside(
            w, t0, /*need=*/4787u, /*spare=*/100u, reclaim,
            [&](uint64_t& m) { m = avail; return true; },
            [&] { return true; }, evict, /*extra_reclaimable_mib=*/264u);
        assert(r == ds41::kv_vmm::MakeRoom::kShort && unprot_alive && wait_alive && avail == 4527u);
    }
    // (2) deficit=380, KV=250 (150 unprotected + 100 waiting), Engram=264 -> evicts ONLY unprotected 150 MiB,
    //     stops before pass 2 so waiting prefix stays parked while Engram covers remaining 230 MiB!
    {
        vj::WaitingPrefixes w;
        const auto t0 = vj::Clock::now();
        w.put(/*request=*/1u, /*slot=*/1, /*needed=*/false, t0);
        uint64_t avail = 4407u;
        bool unprot_alive = true, wait_alive = true;
        auto reclaim = [&](const std::vector<int32_t>& keep) -> uint64_t {
            uint64_t r = unprot_alive ? 150u : 0u;
            if (wait_alive && std::find(keep.begin(), keep.end(), 1) == keep.end()) r += 100u;
            return r;
        };
        auto evict = [&](const std::vector<int32_t>& keep) -> int {
            if (unprot_alive) { unprot_alive = false; avail += 150u; return 1; }
            if (wait_alive && std::find(keep.begin(), keep.end(), 1) == keep.end()) {
                wait_alive = false; avail += 100u; return 1;
            }
            return 0;
        };
        const auto r = vj::make_room_beside(
            w, t0, /*need=*/4787u, /*spare=*/100u, reclaim,
            [&](uint64_t& m) { m = avail; return true; },
            [&] { return true; }, evict, /*extra_reclaimable_mib=*/264u);
        assert(r == ds41::kv_vmm::MakeRoom::kShort && !unprot_alive && wait_alive && avail == 4557u);
        assert(avail + 264u >= 4787u);
    }
    // (3) Declining Engram trim (e.g. kBusy): retrying make_room_beside with extra=0 falls back to
    //     KV-only pass 2 and still admits for both start_avail=4527 and start_avail=4407 (150 unprot + 300 waiting).
    for (uint64_t start_avail : {4527u, 4407u}) {
        vj::WaitingPrefixes w;
        const auto t0 = vj::Clock::now();
        w.put(/*request=*/1u, /*slot=*/1, /*needed=*/false, t0);
        uint64_t avail = start_avail;
        bool unprot_alive = true, wait_alive = true;
        auto run_kv = [&](uint64_t extra_mib) {
            auto reclaim = [&](const std::vector<int32_t>& keep) -> uint64_t {
                uint64_t r = unprot_alive ? 150u : 0u;
                if (wait_alive && std::find(keep.begin(), keep.end(), 1) == keep.end()) r += 300u;
                return r;
            };
            auto evict = [&](const std::vector<int32_t>& keep) -> int {
                if (unprot_alive) { unprot_alive = false; avail += 150u; return 1; }
                if (wait_alive && std::find(keep.begin(), keep.end(), 1) == keep.end()) {
                    wait_alive = false; avail += 300u; return 1;
                }
                return 0;
            };
            return vj::make_room_beside(
                w, t0, /*need=*/4787u, /*spare=*/100u, reclaim,
                [&](uint64_t& m) { m = avail; return true; },
                [&] { return true; }, evict, extra_mib);
        };
        auto r = run_kv(/*extra_mib=*/264u);
        assert(r == ds41::kv_vmm::MakeRoom::kShort);
        // Simulate declining trim (kBusy -> returns kShort without freeing RAM).
        const auto tr = ds41::kv_vmm::try_engram_trim_fallback(
            4787u, [&](uint64_t& m) { m = avail; return true; }, [](size_t) { return false; });
        assert(tr == ds41::kv_vmm::MakeRoom::kShort);
        // Retry KV-only with extra=0 -> admits via pass 2!
        r = run_kv(/*extra_mib=*/0u);
        assert(r == ds41::kv_vmm::MakeRoom::kEnough && avail >= 4787u);
    }
    std::printf("[PASS] the prefixes of waiting requests stay parked\n");
}

// ---- 5, 6, 9: one step, with a GPU that records what happens --------------------------------------------------

struct FakeGpu {
    vj::Cursor units{};
    vj::Clock::time_point clock = vj::Clock::now();
    std::string log;                // J join, O open, u unit, r rows, S sync, C close
    double unit_ms = 8.0;
    int queued = 0;                 // work the stream has not finished
    bool early_work_running = true; // what the last decode step left
    int fail_at = -1, lose_at = -1; // unit whose launch / sync fails
    bool join_fails = false;
    bool cannot_grow = false;       // no memory for the buffers of the next job
    int max_queued = 0;

    bool join() {
        log += 'J';
        if (join_fails) return false;
        early_work_running = false;
        return true;
    }
    bool open(vj::Job& j, std::string*) {
        assert(!early_work_running && queued == 0);
        log += 'O';
        if (cannot_grow) {
            vj::JobTable::fail(j, DS41_ERR_OOM_FLOOR);
            return false;
        }
        return units.begin(j.id, j.plan);
    }
    bool run(vj::Job& j, const vj::Ticket& t, std::string*) {
        assert(!early_work_running && queued == 0 && j.gpu_busy && j.patches);
        assert(j.state == vj::State::Running);
        if (units.reject_reason(t) != nullptr) return false;
        log += 'u';
        max_queued = std::max(max_queued, ++queued);
        if (int(t.seq) == fail_at) return false; // half of it is queued
        ++units.next;
        clock += std::chrono::microseconds(int64_t(unit_ms * 1000.0));
        return true;
    }
    bool copy_rows(vj::Job& j, std::string*) {
        assert(units.complete() && j.state == vj::State::Running && j.gpu_busy);
        log += 'r';
        const size_t n = vj::span_elems(j.n_vit_h, j.n_vit_w);
        for (size_t i = 0u; i < n; ++i) j.rows[i] = static_cast<uint16_t>(i * 7u + 1u);
        return true;
    }
    bool sync() {
        log += 'S';
        if (lose_at >= 0 && int(units.next) == lose_at + 1) return false;
        queued = 0;
        return true;
    }
    void close() {
        assert(queued == 0);
        log += 'C';
        units.reset();
    }
    vj::Clock::time_point now() const { return clock; }

    vj::Outcome step(vj::JobTable& t, vj::CostModel& cost, const vj::MemoryView& mem = kPlenty, int quantum_ms = 40) {
        early_work_running = true;
        log.clear();
        return vj::run_quantum(t, cost, mem, quantum_ms, *this);
    }
};

ds41_vision_job_status_t poll(vj::JobTable& t, uint64_t id, std::vector<uint16_t>* out = nullptr) {
    ds41_vision_job_status_t st{};
    assert(vj::read_job(*t.find(id), out ? out->data() : nullptr, out ? out->size() : 0u, st) == DS41_OK);
    return st;
}

void test_quanta() {
    FakeGpu gpu;
    vj::JobTable t;
    vj::CostModel cost;
    assert(gpu.step(t, cost) == vj::Outcome::Idle && gpu.log == "C");
    const uint64_t id = begin(t, 39u, 39u, gpu.now());
    const std::vector<uint16_t> untouched(vj::span_elems(39u, 39u), 0xABCDu);
    std::vector<uint16_t> rows = untouched;
    uint32_t steps = 0u;
    while (t.waits()) {
        const auto t0 = gpu.now();
        assert(gpu.step(t, cost) == vj::Outcome::Ran && gpu.queued == 0);
        ++steps;
        // Every unit is synced before the next is queued, and the join comes first.
        assert(gpu.log.substr(0, 1) == "J" && gpu.log.find("uu") == std::string::npos && gpu.max_queued == 1);
        assert(gpu.now() - t0 <= milliseconds(40));
        const auto st = poll(t, id, &rows);
        assert(st.quanta == steps);
        if (st.state != DS41_VISION_JOB_DONE) assert(st.state == DS41_VISION_JOB_RUNNING && rows == untouched);
    }
    const std::string end = "urSC"; // rows are copied with the last unit, then synced, then the encoder is free
    assert(gpu.log.size() >= end.size() && gpu.log.compare(gpu.log.size() - end.size(), end.size(), end) == 0);
    const auto st = poll(t, id);
    assert(st.state == DS41_VISION_JOB_DONE && st.error == DS41_OK && st.units_done == st.units_total && steps > 20u);
    for (size_t i = 0u; i < rows.size(); ++i) assert(rows[i] == static_cast<uint16_t>(i * 7u + 1u));
    ds41_vision_job_status_t bad{};
    assert(vj::read_job(*t.find(id), rows.data(), rows.size() - 1u, bad) == DS41_ERR_INVALID_ARG);
    assert(!t.find(id)->patches && gpu.step(t, cost) == vj::Outcome::Idle);

    // A unit longer than the quantum still runs, one per step.
    vj::JobTable t2;
    vj::CostModel slow_cost;
    gpu.unit_ms = 300.0;
    begin(t2, 39u, 39u, gpu.now());
    for (int i = 0; i < 5; ++i) assert(gpu.step(t2, slow_cost, kPlenty, 8) == vj::Outcome::Ran);
    assert(gpu.log == "JuS");
    std::printf("[PASS] quanta (join first, one unit in flight, <= 40 ms per step, rows only at the end; %u steps)\n", steps);
}

void test_interrupted_jobs() {
    const uint32_t units = vj::sliced_plan(5u, 7u, 3.5).count();
    assert(units == 2u + 32u * 4u);
    // Cancel, abort, deadline and failure after every possible unit. The next job must run to its end.
    enum class How { Cancel, AbortAll, Deadline, UnitFails, NoMemoryLater };
    for (const How how : {How::Cancel, How::AbortAll, How::Deadline, How::UnitFails, How::NoMemoryLater}) {
        for (uint32_t at = 0u; at < units; ++at) {
            FakeGpu gpu;
            vj::JobTable t;
            vj::CostModel cost;
            const uint64_t id = begin(t, 5u, 7u, gpu.now(), 1u, 100000u);
            if (how == How::UnitFails) gpu.fail_at = int(at);
            while (t.waits() && t.find(id)->next_unit < at) assert(gpu.step(t, cost, kPlenty, 8) == vj::Outcome::Ran);
            if (how == How::Cancel) {
                assert(t.release(id));
            } else if (how == How::AbortAll) {
                t.clear();
            } else if (how == How::Deadline) {
                gpu.clock += std::chrono::seconds(101);
            } else if (how == How::UnitFails) {
                while (t.waits()) assert(gpu.step(t, cost) == vj::Outcome::Ran);
                assert(t.find(id)->state == vj::State::Failed && t.find(id)->error == DS41_ERR_INTERNAL);
                assert(t.find(id)->next_unit == at && !t.find(id)->rows && gpu.queued == 0);
                gpu.fail_at = -1;
            }
            const vj::MemoryView mem = how == How::NoMemoryLater ? vj::MemoryView{true, 1u, 8192u} : kPlenty;
            if (how == How::NoMemoryLater) { // a running job has its memory; only new ones are refused
                while (t.waits() && at > 0u) assert(gpu.step(t, cost, mem) == vj::Outcome::Ran);
                assert(at == 0u || poll(t, id).state == DS41_VISION_JOB_DONE);
                if (at == 0u) {
                    assert(gpu.step(t, cost, mem) == vj::Outcome::Idle && t.find(id)->error == DS41_ERR_OOM_FLOOR);
                }
            }
            const uint64_t next = begin(t, 7u, 5u, gpu.now(), 1u, 100000u);
            assert(next != id);
            while (t.waits()) assert(gpu.step(t, cost) == vj::Outcome::Ran);
            assert(poll(t, next).state == DS41_VISION_JOB_DONE && !gpu.units.active());
            if (how == How::Deadline) assert(poll(t, id).state == DS41_VISION_JOB_FAILED && poll(t, id).error == DS41_ERR_ADMISSION);
        }
    }

    // The encoder cannot grow for one picture: that job fails with this reason, and the next one runs.
    {
        FakeGpu gpu;
        vj::JobTable t;
        vj::CostModel cost;
        const uint64_t large = begin(t, 93u, 93u, gpu.now()), small = begin(t, 5u, 7u, gpu.now());
        gpu.cannot_grow = true;
        assert(gpu.step(t, cost) == vj::Outcome::Ran && gpu.log == "JCOSC");
        assert(t.find(large)->state == vj::State::Failed && t.find(large)->error == DS41_ERR_OOM_FLOOR);
        assert(!t.find(large)->patches && !t.find(large)->rows && t.find(small)->state == vj::State::Queued);
        gpu.cannot_grow = false;
        while (t.waits()) assert(gpu.step(t, cost) == vj::Outcome::Ran);
        assert(poll(t, small).state == DS41_VISION_JOB_DONE);
    }

    // A lost GPU wait after any unit, or in the join: the engine must stop, and the buffers stay valid for the GPU.
    for (int at = -1; at < int(units); ++at) {
        FakeGpu gpu;
        vj::CostModel cost;
        uint16_t* patches = nullptr;
        uint16_t* rows = nullptr;
        {
            vj::JobTable t;
            const uint64_t id = begin(t, 5u, 7u, gpu.now());
            gpu.lose_at = at;
            gpu.join_fails = at < 0;
            vj::Outcome out = vj::Outcome::Ran;
            while (out == vj::Outcome::Ran) out = gpu.step(t, cost);
            assert(out == vj::Outcome::Lost && gpu.log.back() != 'C');
            t.mark_gpu_lost();
            const vj::Job& j = *t.find(id);
            assert(j.gpu_busy && poll(t, id).state == DS41_VISION_JOB_RUNNING);
            patches = j.patches.get();
            rows = j.rows.get();
            t.clear(); // abort_all
        }
        // Still allocated: the address sanitizer build stops here if not.
        std::memset(patches, 1, vj::patch_elems(5u, 7u) * sizeof(uint16_t));
        std::memset(rows, 1, vj::span_elems(5u, 7u) * sizeof(uint16_t));
        delete[] patches;
        delete[] rows;
    }

    // finish() refuses an incomplete job.
    vj::JobTable t;
    const uint64_t id = begin(t, 5u, 7u, vj::Clock::now());
    vj::Job* j = t.next(kPlenty, vj::CostModel{}, vj::Clock::now());
    assert(j == t.find(id) && !vj::JobTable::finish(*j));
    j->next_unit = j->plan.count();
    j->gpu_busy = true;
    assert(!vj::JobTable::finish(*j)); // no sync yet
    j->gpu_busy = false;
    assert(vj::JobTable::finish(*j) && j->state == vj::State::Done && !vj::JobTable::finish(*j));
    std::printf("[PASS] interrupted jobs (cancel, abort, deadline, failure, lost GPU at each of %u units)\n", units);
}

// ---- Same bytes: a small ViT on the CPU, whole and in slices ---------------------------------------------------

struct TinyVit {
    static constexpr uint32_t H = 16u, NH = 2u, HD = 8u, ROPE = 4u, INTER = 12u, TH = 8u;
    static std::vector<float> weights(size_t n, float scale, float phase) {
        std::vector<float> v(n);
        for (size_t i = 0u; i < n; ++i) v[i] = ref::r_bf16(scale * std::sin(static_cast<float>(i) * 0.037f + phase));
        return v;
    }
    const std::vector<float> norm1 = weights(H, 0.2f, 1.0f), qkv_w = weights(3u * H * H, 0.25f, 0.2f), qkv_b = weights(3u * H, 0.05f, 0.3f);
    const std::vector<float> wo_w = weights(H * H, 0.25f, 0.4f), wo_b = weights(H, 0.05f, 0.5f), norm2 = weights(H, 0.2f, 0.6f);
    const std::vector<float> w1 = weights(2u * INTER * H, 0.25f, 0.7f), w2 = weights(H * INTER, 0.25f, 0.8f), norm_f = weights(H, 0.2f, 0.9f);
    const std::vector<float> al1 = weights(TH * H * 9u, 0.08f, 1.1f), al2 = weights(TH * TH, 0.2f, 1.3f);
    const std::vector<float> al_b = weights(TH, 0.04f, 1.2f), st = weights(TH, 0.2f, 1.5f), nl = weights(TH, 0.2f, 1.6f), en = weights(TH, 0.2f, 1.7f);

    // What the encoder keeps in its workspace between two units.
    std::vector<float> x, h, q, k, v, attn, cos_t, sin_t, span;

    void run(const vj::Unit& u, uint32_t nh, uint32_t nw) {
        const uint32_t L = nh * nw;
        std::vector<float> a, b;
        const auto add = [&](const std::vector<float>& d) {
            for (size_t i = 0u; i < x.size(); ++i) x[i] = ref::r_bf16(x[i] + d[i]);
        };
        switch (u.kind) {
        case vj::UnitKind::Embed:
            x = weights(size_t(L) * H, 0.7f, 0.1f);
            ref::rope_cos_sin_2d(nh, nw, ROPE, 10000.0f, cos_t, sin_t);
            break;
        case vj::UnitKind::AttnPre:
            ref::rmsnorm(x, norm1, h, L, H);
            ref::linear_bf16(h, qkv_w, &qkv_b, a, L, 3u * H, H);
            for (auto* t : {&q, &k, &v}) t->resize(size_t(L) * H);
            for (uint32_t p = 0u; p < L; ++p) {
                std::copy_n(&a[p * 3u * H], H, &q[p * H]);
                std::copy_n(&a[p * 3u * H + H], H, &k[p * H]);
                std::copy_n(&a[p * 3u * H + 2u * H], H, &v[p * H]);
            }
            ref::apply_rotary_split_half(q, L, NH, HD, cos_t, sin_t);
            ref::apply_rotary_split_half(k, L, NH, HD, cos_t, sin_t);
            attn.assign(size_t(L) * H, NAN); // a row that no unit computes shows up in the result
            break;
        case vj::UnitKind::AttnRows:
            ref::sdpa_noncausal(q, k, v, attn, L, NH, HD, u.q_begin, u.q_end);
            break;
        case vj::UnitKind::AttnPost:
            ref::linear_bf16(attn, wo_w, &wo_b, a, L, H, H);
            add(a);
            break;
        case vj::UnitKind::Mlp:
            ref::rmsnorm(x, norm2, h, L, H);
            ref::linear_bf16(h, w1, nullptr, a, L, 2u * INTER, H);
            ref::swiglu(a, b, L, INTER);
            ref::linear_bf16(b, w2, nullptr, a, L, H, INTER);
            add(a);
            break;
        case vj::UnitKind::Final: {
            const VisionGrid1214 g{nh, nw};
            ref::rmsnorm(x, norm_f, h, L, H);
            ref::aligner_unfold(h, a, nh, nw, H);
            ref::linear_bf16(a, al1, &al_b, b, g.num_aligner_tokens(), TH, H * 9u);
            ref::gelu_erf_inplace(b);
            ref::linear_bf16(b, al2, &al_b, a, g.num_aligner_tokens(), TH, TH);
            ref::assemble_image_span(a, st, nl, en, span, g.n_llm_h(), g.n_llm_w(), TH);
            break;
        }
        }
    }
};

// The tiny ViT behind the scheduler: its rows are the first values of the span.
struct TinyGpu : FakeGpu {
    TinyVit vit;
    bool run(vj::Job& j, const vj::Ticket& t, std::string* err) {
        const vj::Unit u = j.plan.at(t.seq);
        if (!FakeGpu::run(j, t, err)) return false;
        vit.run(u, j.n_vit_h, j.n_vit_w);
        return true;
    }
    bool copy_rows(vj::Job& j, std::string*) {
        std::fill_n(j.rows.get(), vj::span_elems(j.n_vit_h, j.n_vit_w), uint16_t{0});
        for (size_t i = 0u; i < vit.span.size(); ++i) j.rows[i] = ref::f32_to_bf16_rn(vit.span[i]);
        return true;
    }
};

void test_slices_give_the_same_bytes() {
    for (const auto [h, w] : {std::pair{13u, 17u}, {1u, 5u}, {9u, 15u}}) {
        TinyVit whole;
        const vj::UnitPlan p = vj::whole_plan(h, w);
        for (uint32_t i = 0u; i < p.count(); ++i) whole.run(p.at(i), h, w);
        for (const float f : whole.span) assert(std::isfinite(f));

        for (const uint32_t rows : {4u, 64u, 100u}) {
            TinyVit sliced;
            const vj::UnitPlan s{h, w, rows};
            for (uint32_t i = 0u; i < s.count(); ++i) sliced.run(s.at(i), h, w);
            assert(sliced.span.size() == whole.span.size());
            assert(std::memcmp(sliced.span.data(), whole.span.data(), whole.span.size() * sizeof(float)) == 0);
        }
        // Through the scheduler, with a unit cost that forces the smallest cuts and different step sizes.
        for (const int quantum_ms : {8, 40, 100}) {
            TinyGpu gpu;
            vj::JobTable t;
            vj::CostModel cost;
            for (int i = 0; i < 40; ++i) cost.note(p, {vj::UnitKind::AttnRows, 0u, 0u, 4u}, 1e9);
            const uint64_t id = begin(t, h, w, gpu.now());
            while (t.waits()) {
                gpu.early_work_running = true;
                assert(vj::run_quantum(t, cost, kPlenty, quantum_ms, gpu) == vj::Outcome::Ran);
            }
            std::vector<uint16_t> out(vj::span_elems(h, w));
            assert(poll(t, id, &out).state == DS41_VISION_JOB_DONE);
            for (size_t i = 0u; i < whole.span.size(); ++i) assert(out[i] == ref::f32_to_bf16_rn(whole.span[i]));
        }
    }
    std::printf("[PASS] same bytes (CPU ViT whole and in slices, every cut and step size)\n");
}

// ---- The mock engine through the C API ------------------------------------------------------------------------

struct Engine {
    ds41_engine_t* e = nullptr;
    ds41_status_t rc = DS41_OK;
    explicit Engine(bool vision = true, uint32_t slots = 4u) {
        ds41_init_cfg_t c{};
        c.abi_version = DS41_ABI_VERSION;
        c.world_size = 4u;
        c.max_model_len = 65536u;
        c.kv_pool_tokens = 65536u;
        c.max_slots = slots;
        c.min_free_ram_mib = 8192u;
        c.reuse_exact = 1u;
        c.enable_vision = vision;
        rc = ds41_engine_create(&c, &e);
    }
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    ~Engine() { if (e) ds41_engine_destroy(e); }
    ds41_engine_info_t info() const {
        ds41_engine_info_t i{};
        assert(ds41_engine_info(e, &i) == DS41_OK);
        return i;
    }
    size_t step() {
        ds41_step_token_t out[64];
        size_t n = 0u;
        assert(ds41_engine_step(e, out, 64u, &n) == DS41_OK);
        return n;
    }
};

struct Env {
    const char* name;
    Env(const char* n, const char* v) : name(n) { ::setenv(n, v, 1); }
    ~Env() { ::unsetenv(name); }
};

ds41_req_params_t params(uint64_t id, int32_t max_tokens) {
    ds41_req_params_t p{};
    p.request_id = id;
    p.seed = 1u;
    p.top_p = 1.0f;
    p.max_tokens = max_tokens;
    return p;
}

void test_engine_api() {
    for (const char* n : {vj::kEnv, vj::kQuantumEnv, "DS41_VISION_TP"}) ::unsetenv(n);
    const uint32_t h = 39u, w = 39u;
    const std::vector<float> patches(vj::patch_elems(h, w), 0.5f);
    ds41_vision_job_req_t req{};
    req.patches_f32 = patches.data();
    std::memset(req.source_id, 5, sizeof(req.source_id));
    req.n_vit_h = h;
    req.n_vit_w = w;
    uint64_t job = 99u;
    ds41_vision_job_status_t st{};

    uint64_t off_digest = 0u;
    {
        Engine e;
        off_digest = e.info().startup_digest;
        assert((e.info().capabilities & DS41_CAP_VISION_ASYNC) == 0u);
        assert(ds41_engine_vision_begin(e.e, &req, &job) == DS41_ERR_INVALID_ARG && job == 0u);
        assert(ds41_engine_vision_poll(e.e, 1u, nullptr, 0u, &st) == DS41_ERR_NOT_FOUND);
    }
    for (const char* v : {"0", "", "yes"}) {
        const Env env(vj::kEnv, v), quantum(vj::kQuantumEnv, "16");
        Engine e;
        assert(e.info().startup_digest == off_digest && (e.info().capabilities & DS41_CAP_VISION_ASYNC) == 0u);
    }
    {
        const Env env(vj::kEnv, "1");
        Engine text(false);
        assert(text.rc == DS41_OK && (text.info().capabilities & DS41_CAP_VISION_ASYNC) == 0u);
        const Env tp("DS41_VISION_TP", "1");
        assert(Engine().rc == DS41_ERR_INVALID_ARG);
    }

    const Env env(vj::kEnv, "1");
    Engine e;
    assert(e.rc == DS41_OK && (e.info().capabilities & DS41_CAP_VISION_ASYNC) != 0u && e.info().startup_digest != off_digest);
    {
        const Env quantum(vj::kQuantumEnv, "16");
        assert(Engine().info().startup_digest != e.info().startup_digest);
    }
    auto bad = req;
    bad.reserved = 1u;
    assert(ds41_engine_vision_begin(e.e, &bad, &job) == DS41_ERR_INVALID_ARG);
    bad = req;
    bad.patches_f32 = nullptr;
    assert(ds41_engine_vision_begin(e.e, &bad, &job) == DS41_ERR_INVALID_ARG);
    bad = req;
    bad.n_vit_h = 0u;
    assert(ds41_engine_vision_begin(e.e, &bad, &job) == DS41_ERR_INVALID_ARG);

    // A text stream runs; an image request comes in.
    const std::vector<int32_t> text{0, 11, 12};
    const auto p1 = params(1u, 4000);
    assert(ds41_engine_submit(e.e, &p1, text.data(), text.size()) == DS41_OK);
    while (e.step() == 0u) {}

    ds41_image_ref_t img{};
    std::memcpy(img.source_id, req.source_id, sizeof(img.source_id));
    img.n_vit_h = h;
    img.n_vit_w = w;
    img.n_llm_h = VisionGrid1214{h, w}.n_llm_h();
    img.n_llm_w = VisionGrid1214{h, w}.n_llm_w();
    img.span_start = 1u;
    img.span_len = static_cast<uint32_t>(vj::span_rows(h, w));
    std::vector<int32_t> prompt(1u + img.span_len + 1u, ds41::kImageTokenId);
    prompt.front() = 0;
    prompt.back() = 20;
    const auto p2 = params(2u, 3);
    const auto submit = [&] { return ds41_engine_submit_images(e.e, &p2, prompt.data(), prompt.size(), &img, 1u); };
    assert(submit() == DS41_ERR_IMAGE_DATA && img.result == DS41_IMAGE_NEEDED);
    assert(ds41_engine_vision_begin(e.e, &req, &job) == DS41_OK);
    uint64_t twin = 0u;
    assert(ds41_engine_vision_begin(e.e, &req, &twin) == DS41_OK && twin == job); // same picture, same job
    assert(ds41_engine_vision_cancel(e.e, twin) == DS41_OK);

    std::vector<uint16_t> rows(vj::span_elems(h, w), 0u);
    uint32_t steps = 0u;
    bool refused = false;
    for (;;) {
        assert(ds41_engine_vision_poll(e.e, job, rows.data(), rows.size(), &st) == DS41_OK);
        if (st.state == DS41_VISION_JOB_DONE) break;
        assert(st.state != DS41_VISION_JOB_FAILED && std::all_of(rows.begin(), rows.end(), [](uint16_t r) { return r == 0u; }));
        if (st.units_done > 0u && !refused) { // the encoder is taken: no second encode inside a submit
            img.patches_f32 = patches.data();
            assert(submit() == DS41_ERR_ADMISSION);
            img.patches_f32 = nullptr;
            refused = true;
        }
        assert(e.step() >= 1u); // the text stream gets its tokens in every step
        ++steps;
    }
    assert(refused && steps >= 20u && st.quanta == steps);
    assert(ds41_engine_vision_cancel(e.e, job) == DS41_OK && ds41_engine_vision_cancel(e.e, job) == DS41_ERR_NOT_FOUND);
    img.features_bf16 = rows.data();
    assert(submit() == DS41_OK && img.result == DS41_IMAGE_CACHED); // the mock compares the rows with its own encoder
    img.features_bf16 = nullptr;

    // Without any request the steps still run the job. abort_all ends it.
    assert(ds41_engine_abort_all(e.e) == DS41_OK);
    req.source_id[0] = 6u;
    assert(ds41_engine_vision_begin(e.e, &req, &job) == DS41_OK);
    assert(e.step() == 0u && ds41_engine_vision_poll(e.e, job, nullptr, 0u, &st) == DS41_OK && st.units_done > 0u);
    assert(ds41_engine_abort_all(e.e) == DS41_OK);
    assert(ds41_engine_vision_poll(e.e, job, nullptr, 0u, &st) == DS41_ERR_NOT_FOUND);
    img.patches_f32 = patches.data();
    img.source_id[0] = 7u;
    assert(submit() == DS41_OK && img.result == DS41_IMAGE_ENCODED); // the encoder is free again

    // Destroy with a paused job.
    assert(ds41_engine_vision_begin(e.e, &req, &job) == DS41_OK);
    e.step();
    std::printf("[PASS] engine API (off unchanged, conflict refused, decode every step, abort_all; %u steps)\n", steps);
}

// ---- Order in the engine sources, which need CUDA to run -------------------------------------------------------

std::string source(const char* path) {
    std::ifstream f(path);
    assert(f && "run from the repository root");
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

void in_order(const std::string& text, std::initializer_list<const char*> parts) {
    size_t at = 0u;
    for (const char* p : parts) {
        const size_t next = text.find(p, at);
        if (next == std::string::npos) std::fprintf(stderr, "missing or out of order: %s\n", p);
        assert(next != std::string::npos);
        at = next + std::strlen(p);
    }
}

void test_engine_order() {
    in_order(source("src/engine/10c_vision_async.cuh"),
             {"bool join() { return engine->tp4_runtime.join_early_work(); }", "mark_gpu_lost()", "terminal_fault = true"});
    in_order(source("src/runtime/37_early_work.cuh"), {"join_early_work(", "stop_early_prefetch()", "s_early_", "stream_"});
    in_order(source("src/engine/12_step_tp4.cuh"),
             {"if (vision_step) {", "hold_prefill = true;", "pf_order.no_turn = true;", "publish_early_locked(engine", "run_vision_quantum_locked(engine)",
              "ds41::plan_interleaved_prefill(", "&engine->prefill_fairness,", "pf_order);"});
    const std::string api = source("src/engine/14_c_api.cuh");
    in_order(api, {"set_vit_mma(eng->vision_vit_mma)", "eng->vision_job_cost = VisionCost(eng->vision_vit_mma ? VisionCost::kAttnTensor : VisionCost::kAttnScalar)"});
    in_order(api, {"conflicts_with_tp(ds41::vision_job::env_setting(), ds41::vision_tp::env_vision_tp())", "DS41_ERR_INVALID_ARG"});
    in_order(api, {"conflicts_with_tp(vis_async_req, eng->vision_tp_enabled)", "--shard-vision", "fold_startup_agreement"});
    in_order(api, {"engine->vision_jobs.clear();", "engine->vision_encoder.release();"});
    in_order(api, {"const auto wait_with_prefix = [&] {", "engine->vision_waiting_prefixes.put(params->request_id, prefix_slot, !images_fit_from(0),",
                   "engine->parked_mgr.expect_use(prefix_slot);", "};"});
    assert(api.find("vision_waiting_prefixes.put(") == api.rfind("vision_waiting_prefixes.put("));
    // Both defaults follow the number of Sparks.
    in_order(api, {"ds41::vision_job::effective(", ".picture_defaults,", "eng->vision_enabled, eng->vision_tp_enabled, vis_dp_exclusive);", ".picture_defaults) {",
                   "eng->vision_row_limit_bytes = ds41::vision::vision_row_limit("});
    // Parked prompts make room for an image on any number of ranks.
    // What a refused image needed belongs to its request attempt: concurrent or later requests cannot clobber it.
    in_order(api, {"static ds41_status_t ds41_engine_submit_internal(", "uint64_t* out_vision_refused_need_mib = nullptr",
                   "if (out_vision_refused_need_mib) *out_vision_refused_need_mib = 0u;",
                   "ds41::vision::image_counts_toward_host_pixels(",
                   "ds41::vision::precheck_new_images(n, opts ? opts->vision_host_mib : 0u, max_new_rows)",
                   "return DS41_ERR_IMAGE_DATA;",
                   "if (out_vision_refused_need_mib) *out_vision_refused_need_mib = floor_mib + need_mib;", "submit_images_make_room("});
    // The prefix of a request is on the list from the ask to the last submit.
    const char* put = "wait_with_prefix();";
    // Images that cannot fit at once return DS41_ERR_IMAGE_DATA before the RAM check so parked chats are not dropped before a 400.
    // Otherwise images are asked for after the checks of the rows, so that nothing is encoded for a request that is refused then.
    in_order(api, {"ds41::vision::precheck_new_images(", "return DS41_ERR_IMAGE_DATA;",
                   "const auto admitted = [&]() -> ds41_status_t {", "if (have_data) return DS41_OK;", put, "return DS41_ERR_IMAGE_DATA;", "return admitted();",
                   "outstanding vision slabs", "rows_need_mib(vis_slab_bytes, have_data ? 0u : missing_vis_bytes(start), engine->vision_async_enabled);",
                   "if (out_vision_refused_need_mib) *out_vision_refused_need_mib = floor_mib + need_mib;", put,
                   "return DS41_ERR_OOM_FLOOR;", "return admitted();"});
    in_order(api, {"submit_images_make_room(", "uint64_t refused_need_mib = 0u;", "refused_need_mib = 0u;",
                   "&refused_need_mib, &refused_remote_rank1);", "engine->vision_waiting_prefixes.drop(params->request_id);", "std::exchange(refused_need_mib, 0u);",
                   "make_room_for_vision_locked(engine, need_mib, own_tokens, allow_local_trim);", "no_longer_waiting();", "ds41_status_t st = submit();", "round < 2;", "st = make_room(round == 0 ? 0u : ds41::kv_vmm::vmm_physical_target_end(", "st = submit();", "if (st != DS41_ERR_IMAGE_DATA) no_longer_waiting();"});
    in_order(api, {"ds41_status_t ds41_engine_vision_begin(", "vision_encoder_need_mib(engine, vgrid)", "engine->vision_jobs.begin(", "*out_job, encoder_mib,",
                   "room = make_room_for_vision_locked(engine, need_mib, 0u);", "MakeRoom::kFatal) return ds41::vision_job::MemoryView{};",
                   "MakeRoom::kFatal", "abort_cluster_fatal_locked(engine)", "return DS41_ERR_INTERNAL;"});
    std::printf("[PASS] engine order (join, publish, slice; conflicts; jobs before the encoder goes away)\n");
}

} // namespace

static void test_shared_feature_rows() {
    ds41_image_ref_t refs[4]{};
    uint16_t rows[4]{};
    assert(!vj::shares_feature_rows(nullptr, 0));
    assert(!vj::shares_feature_rows(refs, 4));
    for (int i = 0; i < 4; ++i) {
        refs[i].result = DS41_IMAGE_CACHED;
        refs[i].features_bf16 = &rows[i];
    }
    assert(!vj::shares_feature_rows(refs, 4));
    refs[2].features_bf16 = refs[0].features_bf16;
    refs[0].result = DS41_IMAGE_SKIPPED;
    assert(!vj::shares_feature_rows(refs, 4));
    refs[0].result = DS41_IMAGE_CACHED;
    assert(vj::shares_feature_rows(refs, 4));
    refs[2].result = DS41_IMAGE_ENCODED;
    assert(!vj::shares_feature_rows(refs, 4));
}

int main() {
    test_shared_feature_rows();
    test_switches();
    test_startup_agreement();
    test_unit_plans();
    test_tickets();
    test_quantum_turn_cost();
    test_images_keep_the_turn_of_a_long_prompt();
    test_job_table();
    test_begin_drops_parked_prompts();
    test_waiting_prefixes_stay();
    test_quanta();
    test_interrupted_jobs();
    test_slices_give_the_same_bytes();
    test_engine_api();
    test_engine_order();
    std::printf("All vision async host tests passed\n");
    return 0;
}
