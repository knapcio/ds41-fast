// tests/test_prefix_resume_host.cpp — host tests for DS41_PREFIX_RESUME
//   (include/ds41_prefix_resume.hpp): cone constants, a brute-force row/layer
//   exactness simulator of the replay, planner levels 1/2, provenance
//   bookkeeping and ParkedSlotPrefixManager::lcp_candidates.
#include "ds41_prefix_resume.hpp"
#include "ds41_spec.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <random>
#include <climits>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <set>
#include <vector>

#define REQUIRE(cond)                                                                \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

using namespace ds41;
namespace pr = ds41::prefix_resume;

// ---------------------------------------------------------------------------
// Exactness simulator. Rows [s, P) are recomputed with zeroed SWA rings at s.
// Compressed entries of position p (source ratio r: pair [r*k, r*k + r)) are
// exact if every position of the pair is < w (resident donor entry) or every
// row of the pair had an exact input at the source layer. A layer-l output of
// row r is exact iff its input is exact, every window row [r-127, r] is >= s
// with an exact layer-l input, and every compressed entry with a position < r
// of the layer's source is exact. Returns true iff everything a cold prefill
// hands to later work is exact:
//   - all compressed entries of all 4 sources for positions [0, P),
//   - the SWA window rows [P-128, P) of every layer (ring state),
//   - the final row's layer-39 output; DSpark taps are the layer-L INPUTS of
//     the last 128 rows at L in {37,38,39} (captured before the layer, see
//     29_decode_forward.cuh), covered by the ring check. With CED, decoder
//     layers only compute the trapezoid rows, a subset of the rows checked.
// ---------------------------------------------------------------------------
struct SimResult {
    bool exact = false;
    int  first_bad_layer = -1;
};

static int source_of_layer(int l) {
    if (l < 2) return -1;
    if (l < 8) return 0;
    if (l < 14) return 1;
    if (l < 20) return 2;
    return 3;
}

static SimResult simulate(int s, int w, int P) {
    SimResult res;
    const int n = P - s;
    if (n <= 0) return res;
    std::vector<uint8_t> in(static_cast<size_t>(n), 1u), out(static_cast<size_t>(n), 0u);
    std::vector<int> bad_pref(static_cast<size_t>(n) + 1u, 0);
    // first_bad_entry[src] = smallest position whose compressed entry is inexact (P if none)
    int first_bad_entry[4] = {P, P, P, P};
    for (int l = 0; l < kNumLayers; ++l) {
        const int src = source_of_layer(l);
        if (kKvSourceLayers[src < 0 ? 0 : src] == l && src >= 0) {
            const int ratio = kKvCompressRatios[src];
            int fb = P;
            for (int p0 = 0; p0 + ratio <= P && fb == P; p0 += ratio) {
                bool ok = (p0 + ratio <= w);
                if (!ok) {
                    ok = true;
                    for (int q = p0; q < p0 + ratio; ++q) {
                        if (q < s || !in[static_cast<size_t>(q - s)]) { ok = false; break; }
                    }
                }
                if (!ok) fb = p0;
            }
            first_bad_entry[src] = fb;
        }
        for (int i = 0; i < n; ++i) bad_pref[static_cast<size_t>(i) + 1u] = bad_pref[static_cast<size_t>(i)] + (in[static_cast<size_t>(i)] ? 0 : 1);
        for (int i = 0; i < n; ++i) {
            const int r = s + i;
            bool ok = in[static_cast<size_t>(i)] != 0u;
            const int lo = r - (kSwaWindow - 1);
            if (ok && lo < s) ok = false; // ring rows before s are zeroed garbage
            if (ok) ok = (bad_pref[static_cast<size_t>(i) + 1u] - bad_pref[static_cast<size_t>(lo - s)]) == 0;
            if (ok && src >= 0 && first_bad_entry[src] < r) ok = false;
            out[static_cast<size_t>(i)] = ok ? 1u : 0u;
        }
        // Ring state: window rows [P-128, P) need exact layer-l inputs.
        for (int r = std::max(s, P - kSwaWindow); r < P; ++r) {
            if (!in[static_cast<size_t>(r - s)]) { res.first_bad_layer = l; return res; }
        }
        if (P - kSwaWindow < s) { res.first_bad_layer = l; return res; }
        in.swap(out);
    }
    for (int src = 0; src < 4; ++src) {
        if (first_bad_entry[src] < P) { res.first_bad_layer = 100 + src; return res; }
    }
    if (!in[static_cast<size_t>(n - 1)]) { res.first_bad_layer = 99; return res; }
    res.exact = true;
    return res;
}

static void test_constants() {
    REQUIRE(pr::kEncoderCone == 2540);
    REQUIRE(pr::kCedExactTrapRows == 2541);
    REQUIRE(pr::kExactMinReplay == 5081);
    REQUIRE(pr::kMinReplay == 5100);
}

// The doc's derivation: with no restore floor issue (w large), the minimum
// exact replay is 5081 rows; 5080 must fail. The swa_cone header's 3072 fails.
static void test_cone_boundary() {
    const int P = 40000;
    const int d = 39000;
    // w just below the divergence, page aligned.
    const int w = (d / 128) * 128;
    REQUIRE(simulate(P - 5081, w, P).exact);
    REQUIRE(!simulate(P - 5080, w, P).exact);
    REQUIRE(!simulate(P - 4950, w, P).exact);  // the IDEAS-PREFILL negative control
    REQUIRE(!simulate(P - 3072, w, P).exact);  // ds41_swa_cone::min_replay_tokens()
    // Restore floor: w must reach s + 2540 even when the replay is long.
    const int s = 20000;
    REQUIRE(simulate(s, s + 2540, P).exact);
    REQUIRE(!simulate(s, s + 2538, P).exact); // pair (s+2538, s+2539) not exact at L20? -> must fail
    REQUIRE(!simulate(s, s + 2000, P).exact);
    // No restore at all (w = s) is never exact.
    REQUIRE(!simulate(s, s, P).exact);
}

static pr::Provenance cold_prov(int32_t P, int32_t C,
                                const pr::DispatchThresholds& th = pr::DispatchThresholds{}) {
    pr::Provenance pv;
    for (int32_t pos = 0; pos < P; pos += C) {
        const int32_t m = std::min(C, P - pos);
        pv.observe_prefill_chunk(pos, m, P, C, th);
    }
    return pv;
}

static void test_provenance() {
    const int32_t C = 16384;
    pr::Provenance a = cold_prov(131072, C);
    REQUIRE(a.strict_chunk == C);
    REQUIRE(a.strict_end == 7 * C);       // last full chunk ending <= 131072 - 2560
    REQUIRE(a.relaxed_end == 131072);
    pr::Provenance b = cold_prov(17001, C);
    REQUIRE(b.strict_end == 0);           // [0,16384) is a trapezoid chunk of a 17001 prompt
    REQUIRE(b.relaxed_end == 16384);      // final chunk M=617 is in the small-M regime
    pr::Provenance c = cold_prov(40000, C);
    REQUIRE(c.strict_end == 2 * C);       // 32768 + 2560 <= 40000
    REQUIRE(c.relaxed_end == 40000);
    // Checkpoint adoption freezes strict growth.
    pr::Provenance d = a;
    d.adopt_checkpoint(131072);
    REQUIRE(d.strict_end == 7 * C && d.strict_frozen);
    d.observe_prefill_chunk(131072, C, 300000, C); // continuation chunk
    REQUIRE(d.strict_end == 7 * C);
    d.adopt_checkpoint(50000);
    REQUIRE(d.strict_end == 3 * C && d.relaxed_end == 50000);
    // Non-contiguous chunk does not extend.
    pr::Provenance e;
    e.observe_prefill_chunk(C, C, 100000, C);
    REQUIRE(e.strict_end == 0 && e.relaxed_end == 0);
    // Different chunk size does not mix.
    pr::Provenance f = cold_prov(100000, 8192);
    REQUIRE(f.strict_chunk == 8192);
    pr::Plan none = pr::plan_strict({90000, 100000, 100000, C, f});
    REQUIRE(!none.found);
}

static void test_planner_examples() {
    const int32_t C = 16384;
    // 128K document with the last 200 tokens edited.
    {
        pr::Inputs in{131072 - 200, 131072, 131072, C, cold_prov(131072, C)};
        pr::Plan p1 = pr::plan_strict(in);
        REQUIRE(p1.found && p1.level == pr::kLevelStrict);
        REQUIRE(p1.replay_start == 6 * C && p1.keep_len == 7 * C);
        REQUIRE(p1.replay_rows() == 32768);
        REQUIRE(simulate(p1.replay_start, p1.keep_len, in.prompt_len).exact);
        pr::Plan p2 = pr::plan_cone(in);
        REQUIRE(p2.found && p2.level == pr::kLevelCone);
        REQUIRE(p2.replay_start == ((131072 - 5100) / 128) * 128);
        REQUIRE(p2.keep_len == ((131072 - 200) / 128) * 128);
        REQUIRE(p2.replay_rows() < 5300);
        REQUIRE(simulate(p2.replay_start, p2.keep_len, in.prompt_len).exact);
        REQUIRE(pr::plan_best(pr::kLevelCone, in).replay_start == p2.replay_start);
        REQUIRE(pr::plan_best(pr::kLevelStrict, in).replay_start == p1.replay_start);
        REQUIRE(!pr::plan_best(pr::kLevelOff, in).found);
    }
    // 17K document + a different 200-token question (prompt 17200).
    {
        pr::Inputs in{17000, 17200, 17001, C, cold_prov(17001, C)};
        REQUIRE(!pr::plan_strict(in).found);
        pr::Plan p2 = pr::plan_cone(in);
        REQUIRE(p2.found);
        REQUIRE(p2.keep_len == 16384); // relaxed provenance stops before the M=617 tail chunk
        REQUIRE(p2.replay_start == ((17200 - 5100) / 128) * 128); // trapezoid-bound
        REQUIRE(simulate(p2.replay_start, p2.keep_len, in.prompt_len).exact);
    }
    // Divergence mid-document: replay everything after the divergence.
    {
        pr::Inputs in{65000, 131072, 131072, C, cold_prov(131072, C)};
        pr::Plan p1 = pr::plan_strict(in);
        REQUIRE(p1.found && p1.replay_start == 3 * C && p1.keep_len == 64896);
        REQUIRE(simulate(p1.replay_start, p1.keep_len, in.prompt_len).exact);
        pr::Plan p2 = pr::plan_cone(in);
        REQUIRE(p2.found && p2.keep_len == 64896 && p2.replay_start == 65536 - 3584); // lead-in raised to the ping-pong class
        REQUIRE(simulate(p2.replay_start, p2.keep_len, in.prompt_len).exact);
    }
    // Too short a common prefix.
    {
        pr::Inputs in{2000, 40000, 40000, C, cold_prov(40000, C)};
        REQUIRE(!pr::plan_strict(in).found);
        REQUIRE(!pr::plan_cone(in).found);
    }
    // Chunk not a multiple of the 128 granule.
    {
        pr::Inputs in{60000, 70000, 70000, 16100, cold_prov(70000, 16100)};
        REQUIRE(!pr::plan_strict(in).found);
        REQUIRE(!pr::plan_cone(in).found);
    }
    // Small chunk (C = 4096): w - s must stay <= C.
    {
        pr::Inputs in{60000, 70000, 70000, 4096, cold_prov(70000, 4096)};
        pr::Plan p1 = pr::plan_strict(in);
        REQUIRE(p1.found && p1.keep_len - p1.replay_start <= 4096);
        REQUIRE(simulate(p1.replay_start, p1.keep_len, in.prompt_len).exact);
        pr::Plan p2 = pr::plan_cone(in);
        REQUIRE(p2.found && p2.keep_len - p2.replay_start <= 4096);
        REQUIRE(simulate(p2.replay_start, p2.keep_len, in.prompt_len).exact);
    }
    // Donor shorter than the new prompt's common prefix (lcp clamps to donor).
    {
        pr::Inputs in{50000, 60000, 50000, C, cold_prov(50000, C)};
        pr::Plan p2 = pr::plan_cone(in);
        REQUIRE(p2.found && p2.keep_len <= 50000);
        REQUIRE(simulate(p2.replay_start, p2.keep_len, in.prompt_len).exact);
    }
}

static void test_planner_fuzz() {
    std::mt19937 rng(1234567u);
    const int32_t chunks[] = {4096, 8192, 16384};
    int found1 = 0, found2 = 0;
    for (int it = 0; it < 200; ++it) {
        const int32_t C = chunks[rng() % 3];
        const int32_t donor = 3000 + static_cast<int32_t>(rng() % 45000);
        const int32_t P = 3000 + static_cast<int32_t>(rng() % 45000);
        const int32_t lcp = static_cast<int32_t>(rng() % (std::min(donor, P) + 1));
        pr::Provenance pv = cold_prov(donor, C);
        if (rng() % 4 == 0) pv.adopt_checkpoint(static_cast<int32_t>(rng() % (donor + 1)));
        pr::Inputs in{lcp, P, donor, C, pv};
        for (int lvl = 1; lvl <= 2; ++lvl) {
            pr::Plan p = pr::plan_best(lvl, in);
            REQUIRE(pr::plan_invariants_hold(p, in));
            if (!p.found) continue;
            (lvl == 1 ? found1 : found2)++;
            REQUIRE(p.keep_len <= pv.relaxed_end || p.level == pr::kLevelStrict);
            if (p.level == pr::kLevelStrict) {
                REQUIRE(p.replay_start % C == 0);
                REQUIRE(p.replay_start + C <= pv.strict_end);
                REQUIRE(p.replay_start + C + pr::kTrapRows <= P);
            }
            REQUIRE(simulate(p.replay_start, p.keep_len, P).exact);
            // One granule later is never allowed to be exact AND lie inside the plan's own
            // constraints: moving s past min(w - 2540, P - 5081) breaks exactness.
            const int32_t s_bad = std::min(p.keep_len - pr::kEncoderCone, P - pr::kExactMinReplay) + 1;
            if (s_bad < p.keep_len) REQUIRE(!simulate(s_bad, p.keep_len, P).exact);
        }
    }
    REQUIRE(found1 > 5 && found2 > 15);
    std::printf("  fuzz: strict plans %d, cone plans %d\n", found1, found2);
}

static void test_lcp_candidates() {
    ParkedSlotPrefixManager mgr(256);
    std::vector<int32_t> doc(3000);
    for (size_t i = 0; i < doc.size(); ++i) doc[i] = static_cast<int32_t>(1000 + i);
    std::vector<int32_t> a = doc, b = doc;
    a.resize(2500);
    b[1200] = 7;
    REQUIRE(mgr.park_slot(3, a, {{1, 2500}}));
    REQUIRE(mgr.park_slot(1, b, {{1, 3000}}));
    std::vector<int32_t> q = doc;
    q[2800] = 9;
    auto c = mgr.lcp_candidates(q.data(), q.size(), 1);
    REQUIRE(c.size() == 2u);
    REQUIRE(c[0].slot_id == 1 && c[0].lcp == 1200);
    REQUIRE(c[1].slot_id == 3 && c[1].lcp == 2500);
    // Checkpoint matching would find nothing for slot 1 (edited before 3000).
    auto m = mgr.find_longest_match(q.data(), q.size());
    REQUIRE(m.found && m.slot_id == 3 && m.hit_len == 2500);
    REQUIRE(mgr.lcp_candidates(q.data(), q.size(), 2000).size() == 1u);
    mgr.set_cache_namespace_id(77);
    REQUIRE(mgr.lcp_candidates(q.data(), q.size(), 1).empty());
    REQUIRE(pr::common_prefix_len(q.data(), q.size(), b.data(), b.size()) == 1200);
}

static void test_env() {
    unsetenv("DS41_PREFIX_RESUME");
    REQUIRE(pr::level_from_env() == pr::kLevelCone); // default
    setenv("DS41_PREFIX_RESUME", "", 1);
    REQUIRE(pr::level_from_env() == pr::kLevelCone);
    setenv("DS41_PREFIX_RESUME", "0", 1);
    REQUIRE(pr::level_from_env() == pr::kLevelOff);
    setenv("DS41_PREFIX_RESUME", "1", 1);
    REQUIRE(pr::level_from_env() == pr::kLevelStrict);
    setenv("DS41_PREFIX_RESUME", "2", 1);
    REQUIRE(pr::level_from_env() == pr::kLevelCone);
    setenv("DS41_PREFIX_RESUME", "yes", 1);
    REQUIRE(pr::level_from_env() == pr::kLevelOff);
    unsetenv("DS41_PREFIX_RESUME");
}

static void test_cost_model() {
    REQUIRE(pr::prefill_cost_rows(0) == 0);
    REQUIRE(pr::prefill_cost_rows(1) == 40);
    REQUIRE(pr::prefill_cost_rows(100000) == 20LL * 100000 + 26690); // 20*128 + 127*190
    // Exact full-prompt checkpoint always wins; no checkpoint -> resume.
    pr::Plan p;
    p.found = true; p.prompt_len = 131072; p.replay_start = 98304; p.keep_len = 114688;
    REQUIRE(!pr::resume_beats_checkpoint(p, true, 131072, true));
    REQUIRE(pr::resume_beats_checkpoint(p, false, 0, false));
    REQUIRE(pr::resume_beats_checkpoint(p, true, 65536, false));   // 32.8K rows < 65.5K rows
    REQUIRE(!pr::resume_beats_checkpoint(p, true, 98304, false));  // equal -> keep the checkpoint
    REQUIRE(!pr::resume_beats_checkpoint(p, true, 120000, false)); // checkpoint closer
    pr::Plan none;
    REQUIRE(!pr::resume_beats_checkpoint(none, false, 0, false));
    // Shared pages: ratio 2 sources hold len/2 entries, ratio 1 holds len (64 per page).
    REQUIRE(pr::shared_pages_for(114688) == 3 * (57344 / 64) + 114688 / 64);
    REQUIRE(pr::shared_pages_for(128) == 3 * 1 + 2);
}

// Host model of Ds41KvPool page ownership with the same PageShareCounts/release rule:
// tables per slot, a free list, share_prefix (whole pages), reset and tail truncation.
struct MiniPool {
    int total;
    std::vector<int32_t> free_pages;
    std::vector<std::vector<int32_t>> tables;
    pr::PageShareCounts shares;
    explicit MiniPool(int pages, int slots) : total(pages), tables(static_cast<size_t>(slots)) {
        for (int p = pages - 1; p >= 0; --p) free_pages.push_back(p);
    }
    bool grow(int slot, int n) {
        for (int i = 0; i < n; ++i) {
            if (free_pages.empty()) return false;
            tables[static_cast<size_t>(slot)].push_back(free_pages.back());
            free_pages.pop_back();
        }
        return true;
    }
    void release(int32_t pg) { if (shares.release(pg)) free_pages.push_back(pg); }
    void reset(int slot) {
        for (int32_t pg : tables[static_cast<size_t>(slot)]) release(pg);
        tables[static_cast<size_t>(slot)].clear();
    }
    void truncate(int slot, int keep) {
        auto& t = tables[static_cast<size_t>(slot)];
        while (static_cast<int>(t.size()) > keep) { release(t.back()); t.pop_back(); }
    }
    bool share(int dst, int src, int n) {
        auto& d = tables[static_cast<size_t>(dst)];
        const auto& sr = tables[static_cast<size_t>(src)];
        if (!d.empty() || n > static_cast<int>(sr.size())) return false;
        shares.init(total);
        d.assign(sr.begin(), sr.begin() + n);
        for (int32_t pg : d) shares.add(pg);
        return true;
    }
    int used() const { return total - static_cast<int>(free_pages.size()); }
    // Every page is either free exactly once or listed in some table; no page both.
    bool consistent() const {
        std::multiset<int32_t> fr(free_pages.begin(), free_pages.end());
        for (int32_t pg : free_pages) if (fr.count(pg) != 1) return false;
        std::vector<int> holders(static_cast<size_t>(total), 0);
        for (const auto& t : tables) for (int32_t pg : t) holders[static_cast<size_t>(pg)]++;
        for (int pg = 0; pg < total; ++pg) {
            const bool is_free = fr.count(pg) == 1;
            if (is_free && holders[static_cast<size_t>(pg)] != 0) return false;
            if (!is_free && holders[static_cast<size_t>(pg)] == 0) return false;
            if (!is_free && shares.refs(pg) != holders[static_cast<size_t>(pg)] - 1) return false;
        }
        return true;
    }
};

static void test_page_sharing_model() {
    // Fan-out: donor with 100 pages, 14 children share 80, each grows 10 private pages.
    MiniPool mp(400, 16);
    REQUIRE(mp.grow(0, 100));
    for (int c = 1; c <= 14; ++c) {
        REQUIRE(mp.share(c, 0, 80));
        REQUIRE(mp.grow(c, 10));
        REQUIRE(mp.consistent());
    }
    REQUIRE(mp.used() == 100 + 14 * 10); // shared pages are charged once
    // Donor evicted while children live: nothing shared is freed.
    mp.reset(0);
    REQUIRE(mp.consistent());
    REQUIRE(mp.used() == 80 + 14 * 10);
    // Children truncate their private tails and reset in shuffled order.
    std::vector<int> order;
    for (int c = 1; c <= 14; ++c) order.push_back(c);
    std::mt19937 rng(7u);
    std::shuffle(order.begin(), order.end(), rng);
    for (int c : order) {
        mp.truncate(c, 85);
        REQUIRE(mp.consistent());
        mp.reset(c);
        REQUIRE(mp.consistent());
    }
    REQUIRE(mp.used() == 0);
    // Alternation donor -> child -> (donor exact hit: no page change) -> grandchild of child.
    MiniPool m2(300, 8);
    REQUIRE(m2.grow(0, 120));
    REQUIRE(m2.share(1, 0, 100) && m2.grow(1, 15));
    REQUIRE(m2.share(2, 1, 110));          // nested: 100 donor pages + 10 child pages
    REQUIRE(m2.shares.refs(m2.tables[0][5]) == 2);
    REQUIRE(m2.consistent());
    m2.truncate(0, 120);                   // donor restore to its own checkpoint: no-op
    m2.reset(1);
    REQUIRE(m2.consistent());
    m2.reset(0);
    REQUIRE(m2.consistent());
    REQUIRE(m2.used() == 110);
    m2.reset(2);
    REQUIRE(m2.used() == 0 && m2.consistent());
    // Sharing more pages than the donor holds is refused.
    MiniPool m3(50, 4);
    REQUIRE(m3.grow(0, 10));
    REQUIRE(!m3.share(1, 0, 11));
    REQUIRE(m3.share(1, 0, 10));
    REQUIRE(!m3.share(1, 0, 5)); // destination must be empty
}

// The coordinator's TP4 sequence: donor, target(T=0), donor again, target again (T=1).
// With a non-consuming resume, both repeats are exact full-prompt checkpoint hits, and the
// planner never prefers a resume over them.
static void test_alternation_contract() {
    const int32_t C = 16384, P = 131072;
    std::vector<int32_t> donor(static_cast<size_t>(P)), target;
    for (int32_t i = 0; i < P; ++i) donor[static_cast<size_t>(i)] = 1000 + (i % 5000);
    target = donor;
    for (int32_t i = P - 200; i < P; ++i) target[static_cast<size_t>(i)] = 7;
    ParkedSlotPrefixManager mgr(256);
    std::vector<pr::Provenance> prov(4);
    prov[0] = cold_prov(P, C);
    REQUIRE(mgr.park_slot(0, donor, {{0, P}}));
    // Target: no checkpoint hit, resume from slot 0 into fresh slot 1.
    auto m = mgr.find_longest_match(target.data(), target.size());
    REQUIRE(!m.found);
    auto c = mgr.lcp_candidates(target.data(), target.size(), pr::kEncoderCone + pr::kGranule);
    REQUIRE(c.size() == 1u && c[0].slot_id == 0);
    pr::Plan p = pr::plan_best(pr::kLevelStrict, {c[0].lcp, P, c[0].kv_tokens, C, prov[0]});
    REQUIRE(pr::resume_beats_checkpoint(p, m.found, m.hit_len, m.exact_full_prompt));
    // The donor stays parked (not adopted); the child parks after finishing.
    REQUIRE(mgr.is_parked(0));
    REQUIRE(mgr.park_slot(1, target, {{0, P}}));
    // Donor again: exact full-prompt hit on slot 0; resume must not be chosen.
    m = mgr.find_longest_match(donor.data(), donor.size());
    REQUIRE(m.found && m.exact_full_prompt && m.slot_id == 0);
    REQUIRE(!pr::resume_beats_checkpoint(p, m.found, m.hit_len, m.exact_full_prompt));
    // Target again: exact full-prompt hit on its own park.
    m = mgr.find_longest_match(target.data(), target.size());
    REQUIRE(m.found && m.exact_full_prompt && m.slot_id == 1);
}

// ---------------------------------------------------------------------------
// Chunk-regime model (TP4 finding 2026-12-17). Every value the continuation reads must be
// produced by a chunk "compatible" with the cold run's chunk for the same row: identical
// (same start and M: identical kernels on identical inputs), or both in the BINV prefill
// regime (M > 1024; the level-2 M-invariance assumption). M <= 1024 runs other kernels.
// ---------------------------------------------------------------------------
struct Chunk { int start; int m; };
static Chunk chunk_of(int r, int origin, int first, int C, int end) {
    // Schedule: [origin, origin+first), then fixed C chunks, last one cut at `end`.
    if (r < origin + first) return {origin, std::min(first, end - origin)};
    const int k = (r - origin - first) / C;
    const int st = origin + first + k * C;
    return {st, std::min(C, end - st)};
}
// Compatible = identical chunk (same start and M) or same dispatch class in the prefill regime.
static bool compatible(Chunk a, Chunk b, const pr::DispatchThresholds& th) {
    return (a.start == b.start && a.m == b.m) ||
           (a.m > pr::kBinvSmallMaxM && b.m > pr::kBinvSmallMaxM &&
            pr::dispatch_class(a.m, th) == pr::dispatch_class(b.m, th));
}
// first_chunk <= 0 models the pre-fix behaviour: natural chunks of C starting at s.
static bool regime_ok(int s, int w, int first_chunk, int P, int C, int donor_len,
                      const pr::DispatchThresholds& th = pr::DispatchThresholds{}) {
    const int first = first_chunk > 0 ? first_chunk : C;
    for (int r = s; r < P; ++r) {
        if (!compatible(chunk_of(r, s, first, C, P), chunk_of(r, 0, C, C, P), th)) return false;
    }
    for (int r = 0; r < w; ++r) {
        if (!compatible(chunk_of(r, 0, C, C, donor_len), chunk_of(r, 0, C, C, P), th)) return false;
    }
    return true;
}

static void test_regime_doc17k_repro() {
    // The failing TP4 case: donor 17758 tokens (chunks 16384 + 1374), target P = 17032
    // (cold chunks 16384 + 648), lcp 17021, C = 16384.
    const int C = 16384, P = 17032, D = 17758, d = 17021;
    pr::Inputs in{d, P, D, C, cold_prov(D, C)};
    // The donor's 1374-row tail chunk is below the ping-pong threshold (other dispatch class).
    REQUIRE(in.prov.relaxed_end == 16384);
    // Pre-fix plan: s = 11904, w = 16896, one 5128-row replay chunk.
    const int s_old = ((std::min((d / 128) * 128 - pr::kEncoderCone, P - pr::kMinReplay)) / 128) * 128;
    REQUIRE(s_old == 11904);
    REQUIRE(simulate(s_old, (d / 128) * 128, P).exact);   // the cone itself was fine...
    REQUIRE(!regime_ok(s_old, (d / 128) * 128, 0, P, C, D)); // ...but rows 16384.. changed regime
    REQUIRE(!regime_ok(s_old, 16384, 0, P, C, D));        // also with the logged keep = 16384
    // Fixed plan: same s, first chunk stops at the cold boundary, keep clamped to it.
    pr::Plan p = pr::plan_cone(in);
    REQUIRE(p.found && p.replay_start == 11904 && p.first_chunk == 16384 - 11904 && p.keep_len == 16384);
    REQUIRE(simulate(p.replay_start, p.keep_len, P).exact);
    REQUIRE(regime_ok(p.replay_start, p.keep_len, p.first_chunk, P, C, D));
    // A start right below a boundary is moved down until the lead-in chunk is > 1024 rows.
    pr::Inputs in2{16380, 21000, 17000, C, cold_prov(17000, C)};
    pr::Plan q = pr::plan_cone(in2);
    REQUIRE(q.found && q.first_chunk > pr::kBinvSmallMaxM && q.keep_len <= q.replay_start + q.first_chunk);
    REQUIRE(regime_ok(q.replay_start, q.keep_len, q.first_chunk, 21000, C, 17000));
    REQUIRE(simulate(q.replay_start, q.keep_len, 21000).exact);
}

static void test_regime_fuzz() {
    std::mt19937 rng(98765u);
    const int32_t chunks[] = {4096, 8192, 16384};
    int checked = 0, old_bad = 0;
    for (int it = 0; it < 300; ++it) {
        const int32_t C = chunks[rng() % 3];
        const int32_t donor = 3000 + static_cast<int32_t>(rng() % 40000);
        const int32_t P = 3000 + static_cast<int32_t>(rng() % 40000);
        const int32_t lcp = static_cast<int32_t>(rng() % (std::min(donor, P) + 1));
        pr::Inputs in{lcp, P, donor, C, cold_prov(donor, C)};
        for (int lvl = 1; lvl <= 2; ++lvl) {
            const pr::Plan p = pr::plan_best(lvl, in);
            if (!p.found) continue;
            ++checked;
            REQUIRE(regime_ok(p.replay_start, p.keep_len, p.first_chunk, P, C, donor));
            REQUIRE(simulate(p.replay_start, p.keep_len, P).exact);
            if (!regime_ok(p.replay_start, p.keep_len, 0, P, C, donor)) ++old_bad;
        }
    }
    REQUIRE(checked > 100);
    std::printf("  regime fuzz: %d plans ok; %d would break with natural chunking\n", checked, old_bad);
}

// Review P2: M > 1024 alone does not make dispatch identical. With DS41_SP_MIN_M=8192 a
// 4,480-row lead-in would run without SP while the cold 16,384-row chunk runs with SP.
static void test_dispatch_class_gate() {
    const int C = 16384, P = 17032, D = 17758, d = 17021;
    pr::DispatchThresholds sp8k;
    sp8k.sp_min_m = 8192;
    REQUIRE(pr::dispatch_class(4480, sp8k) != pr::dispatch_class(16384, sp8k));
    REQUIRE(pr::dispatch_class(4480, pr::DispatchThresholds{}) == pr::dispatch_class(16384, pr::DispatchThresholds{}));
    REQUIRE(pr::dispatch_class(2000, pr::DispatchThresholds{}) != pr::dispatch_class(16384, pr::DispatchThresholds{}));
    pr::Inputs in{d, P, D, C, cold_prov(D, C, sp8k)};
    in.disp = sp8k;
    REQUIRE(!regime_ok(11904, 16384, 4480, P, C, D, sp8k));  // the default-threshold plan crosses SP
    pr::Plan p = pr::plan_cone(in);
    REQUIRE(p.found && p.first_chunk >= 8192 && p.replay_start == 8192 && p.keep_len == 16384);
    REQUIRE(regime_ok(p.replay_start, p.keep_len, p.first_chunk, P, C, D, sp8k));
    REQUIRE(simulate(p.replay_start, p.keep_len, P).exact);
    // SP unavailable: no SP bit for any M, the gate reduces to the BINV + ping-pong classes.
    pr::DispatchThresholds nosp;
    nosp.sp_min_m = INT32_MAX;
    pr::Inputs in2{d, P, D, C, cold_prov(D, C, nosp)};
    in2.disp = nosp;
    pr::Plan q = pr::plan_cone(in2);
    REQUIRE(q.found && q.replay_start == 11904);
    REQUIRE(regime_ok(q.replay_start, q.keep_len, q.first_chunk, P, C, D, nosp));
    // Fuzz over thresholds: every plan respects the class gate and the cone.
    std::mt19937 rng(4242u);
    const int32_t sps[] = {1025, 2048, 4096, 8192, INT32_MAX};
    const int32_t pps[] = {64, 3584, 8193};
    int checked = 0;
    for (int it = 0; it < 200; ++it) {
        pr::DispatchThresholds th;
        th.sp_min_m = sps[rng() % 5];
        th.pp_min_m = pps[rng() % 3];
        const int32_t CC = (rng() % 2) ? 16384 : 8192;
        const int32_t donor = 6000 + static_cast<int32_t>(rng() % 40000);
        const int32_t PP = 6000 + static_cast<int32_t>(rng() % 40000);
        const int32_t lcp = static_cast<int32_t>(rng() % (std::min(donor, PP) + 1));
        pr::Inputs fi{lcp, PP, donor, CC, cold_prov(donor, CC, th)};
        fi.disp = th;
        for (int lvl = 1; lvl <= 2; ++lvl) {
            const pr::Plan fp = pr::plan_best(lvl, fi);
            REQUIRE(pr::plan_invariants_hold(fp, fi));
            if (!fp.found) continue;
            ++checked;
            REQUIRE(regime_ok(fp.replay_start, fp.keep_len, fp.first_chunk, PP, CC, donor, th));
            REQUIRE(simulate(fp.replay_start, fp.keep_len, PP).exact);
        }
    }
    REQUIRE(checked > 40);
    // TP6 (C=16128, SP active at 1025, ping-pong disabled -> pp_min_m=INT32_MAX):
    // lead-in chunk m1 in [1025, 3583] stays in the same dispatch class as C=16128.
    const pr::DispatchThresholds tp6_th{1025, INT32_MAX};
    for (int32_t tp6_c : {16128, 8064}) {
        const int32_t tp6_d = tp6_c + 4096;
        const int32_t tp6_p = tp6_c + 2048;
        const int32_t tp6_lcp = tp6_c + 1200;
        pr::Inputs ti{tp6_lcp, tp6_p, tp6_d, tp6_c, cold_prov(tp6_d, tp6_c, tp6_th)};
        ti.disp = tp6_th;
        const pr::Plan tp6_plan = pr::plan_best(2, ti);
        REQUIRE(pr::plan_invariants_hold(tp6_plan, ti));
        REQUIRE(tp6_plan.found);
        REQUIRE(regime_ok(tp6_plan.replay_start, tp6_plan.keep_len, tp6_plan.first_chunk, tp6_p, tp6_c, tp6_d, tp6_th));
        REQUIRE(simulate(tp6_plan.replay_start, tp6_plan.keep_len, tp6_p).exact);
    }
    std::printf("  dispatch-class fuzz: %d plans ok\n", checked);
}

// Review P0/P1: admission vote, startup capability, sentinel redirect, all-rank rollback.
static void test_vote_and_protocol() {
    REQUIRE(pr::resume_vote_outcome(true, true) == pr::ResumeVote::kCommit);
    REQUIRE(pr::resume_vote_outcome(true, false) == pr::ResumeVote::kRollbackLocal);
    REQUIRE(pr::resume_vote_outcome(false, true) == pr::ResumeVote::kFatal);
    REQUIRE(pr::resume_vote_outcome(false, false) == pr::ResumeVote::kFatal);
    REQUIRE(pr::startup_proto_tag(0) == 0ULL);
    REQUIRE(pr::startup_proto_tag(1) != 0ULL && pr::startup_proto_tag(2) != 0ULL);
    REQUIRE(pr::startup_proto_tag(1) != pr::startup_proto_tag(2));
    // The level differs only outside the low flag bits used by pb_cert (0x1) and hfd (0x2).
    REQUIRE(((pr::startup_proto_tag(1) ^ pr::startup_proto_tag(2)) & 0xFFFFULL) == 0ULL);
    // A peer without resume (tag 0) and one with resume fold different protocol revisions.
    REQUIRE((15ULL ^ pr::startup_proto_tag(1)) != 15ULL);
}

// Host model of the page-table redirect: writers skip negative pages (as every CUDA writer
// variant does: `if (phys_page < 0) return;` / `ppage >= 0`). Suppressing [s, w) leaves the
// shared donor bytes untouched, writes nothing anywhere else, and restores the table exactly.
static void test_sentinel_redirect_model() {
    const int pages = 8, per_page = 64;
    std::vector<int32_t> table = {10, 11, 12, 13, 14, 15, 16, 17};
    std::vector<int> pool(static_cast<size_t>(32 * per_page), 7);  // donor bytes = 7
    const std::vector<int> before = pool;
    const std::vector<int32_t> orig = table;
    const int pi0 = 2, pi1 = 5;                                    // redirected pages
    for (int i = pi0; i < pi1; ++i) table[static_cast<size_t>(i)] = -1;
    // Two writer shapes: one row per CTA, and a page-batched writer; both skip pg < 0.
    for (int c = pi0 * per_page; c < pages * per_page; ++c) {
        const int32_t pg = table[static_cast<size_t>(c / per_page)];
        if (pg < 0) continue;
        pool[static_cast<size_t>(pg * per_page + c % per_page)] = 1000 + c;
    }
    for (int pi = pi0; pi < pages; ++pi) {
        const int32_t pg = table[static_cast<size_t>(pi)];
        if (pg < 0) continue;
        for (int o = 0; o < per_page; ++o) pool[static_cast<size_t>(pg * per_page + o)] = 1000 + pi * per_page + o;
    }
    for (int i = pi0; i < pi1; ++i) table[static_cast<size_t>(i)] = orig[static_cast<size_t>(i)];
    REQUIRE(table == orig);
    for (int i = 0; i < 32 * per_page; ++i) {
        const int pg = i / per_page;
        const bool redirected = pg >= orig[pi0] && pg < orig[pi1];
        const bool written = pg >= orig[pi1] && pg <= orig[pages - 1];
        if (redirected || !written) REQUIRE(pool[static_cast<size_t>(i)] == before[static_cast<size_t>(i)]);
    }
    // All-rank rollback: rank 2 fails its share; the vote rolls every rank back and each rank's
    // donor keeps exactly its pages and holder counts.
    std::vector<MiniPool> ranks(4, MiniPool(200, 4));
    for (auto& r : ranks) REQUIRE(r.grow(0, 50));
    bool votes[4];
    for (int r = 0; r < 4; ++r) votes[r] = (r != 2) && ranks[static_cast<size_t>(r)].share(1, 0, 40);
    bool all_ok = true;
    for (bool v : votes) all_ok = all_ok && v;
    REQUIRE(pr::resume_vote_outcome(true, all_ok) == pr::ResumeVote::kRollbackLocal);
    for (auto& r : ranks) {
        r.reset(1);
        REQUIRE(r.consistent());
        REQUIRE(r.used() == 50 && r.tables[0].size() == 50u);
        for (int32_t pg : r.tables[0]) REQUIRE(r.shares.refs(pg) == 0);
    }
}

// Review P1 (re-review): rollback must be acknowledged collectively. Four ranks run the real
// run_resume_admission template in threads with a lockstep gather as the vote. Every rank must
// end with the SAME outcome; a single worker failing its reset makes every rank fatal.
struct SimVote {
    std::mutex mu;
    std::condition_variable cv;
    int world = 4, arrived = 0, gen = 0;
    bool acc = true, result = true;
    bool transport_ok = true;
    bool vote(bool mine, bool* all_ok) {
        std::unique_lock<std::mutex> lk(mu);
        const int my_gen = gen;
        acc = acc && mine;
        if (++arrived == world) {
            result = acc;
            acc = true;
            arrived = 0;
            ++gen;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != my_gen; });
        }
        *all_ok = result;
        return transport_ok;
    }
};

static std::vector<pr::ResumeAdmission> run_ranks(std::vector<int> apply_mode, std::vector<int> reset_mode,
                                                  bool transport_ok = true) {
    // mode: 0 = ok, 1 = returns false, 2 = throws
    const int world = static_cast<int>(apply_mode.size());
    REQUIRE(world == static_cast<int>(reset_mode.size()) && world > 0);
    SimVote sv;
    sv.world = world;
    sv.transport_ok = transport_ok;
    std::vector<pr::ResumeAdmission> out(static_cast<size_t>(world), pr::ResumeAdmission::kCommitted);
    std::vector<int> resets(static_cast<size_t>(world), 0);
    std::vector<std::thread> th;
    for (int r = 0; r < world; ++r) {
        th.emplace_back([&, r] {
            out[static_cast<size_t>(r)] = pr::run_resume_admission(
                [&]() -> bool {
                    if (apply_mode[static_cast<size_t>(r)] == 2) throw std::runtime_error("apply");
                    return apply_mode[static_cast<size_t>(r)] == 0;
                },
                [&](bool mine, bool* all) { return sv.vote(mine, all); },
                [&]() -> bool {
                    resets[static_cast<size_t>(r)]++;
                    if (reset_mode[static_cast<size_t>(r)] == 2) throw std::runtime_error("reset");
                    return reset_mode[static_cast<size_t>(r)] == 0;
                });
        });
    }
    for (auto& t : th) t.join();
    for (int r = 1; r < world; ++r) REQUIRE(out[static_cast<size_t>(r)] == out[0]); // rank-consistent
    return out;
}

static void test_rollback_ack() {
    using A = pr::ResumeAdmission;
    REQUIRE(run_ranks({0, 0, 0, 0}, {0, 0, 0, 0})[0] == A::kCommitted);
    REQUIRE(run_ranks({0, 1, 0, 0}, {0, 0, 0, 0})[0] == A::kRolledBack);
    REQUIRE(run_ranks({0, 0, 2, 0}, {0, 0, 0, 0})[0] == A::kRolledBack);   // apply throws
    REQUIRE(run_ranks({0, 1, 0, 0}, {0, 0, 1, 0})[0] == A::kFatal);        // single worker reset fails
    REQUIRE(run_ranks({0, 1, 0, 0}, {0, 0, 0, 2})[0] == A::kFatal);        // reset throws
    REQUIRE(run_ranks({0, 0, 0, 0}, {1, 1, 1, 1})[0] == A::kCommitted);    // reset never runs on commit
    REQUIRE(run_ranks({0, 0, 0, 0}, {0, 0, 0, 0}, /*transport_ok=*/false)[0] == A::kFatal);
    // TP6 (6 ranks): ranks 4 and 5 participate in commit, rollback, and fatal-reset voting.
    REQUIRE(run_ranks({0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0})[0] == A::kCommitted);
    REQUIRE(run_ranks({0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 0})[0] == A::kRolledBack);
    REQUIRE(run_ranks({0, 0, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 0})[0] == A::kRolledBack);
    REQUIRE(run_ranks({0, 0, 0, 0, 1, 0}, {0, 0, 0, 0, 0, 1})[0] == A::kFatal);
}

int main() {
    test_constants();
    test_cone_boundary();
    test_provenance();
    test_planner_examples();
    test_planner_fuzz();
    test_lcp_candidates();
    test_env();
    test_cost_model();
    test_page_sharing_model();
    test_alternation_contract();
    test_regime_doc17k_repro();
    test_regime_fuzz();
    test_dispatch_class_gate();
    test_vote_and_protocol();
    test_sentinel_redirect_model();
    test_rollback_ack();
    std::printf("test_prefix_resume_host: all passed\n");
    return 0;
}
