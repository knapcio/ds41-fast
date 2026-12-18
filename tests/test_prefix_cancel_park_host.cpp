// tests/test_prefix_cancel_park_host.cpp — host tests for DS41_PREFIX_CANCEL_PARK
//   (include/ds41_prefix_cancel_park.hpp) and the resume-provenance boundary:
//   - decide(): what a cancelled request may keep (checkpoints that predate it, its own
//     prompt-end checkpoint, or a resume-only donor), and what it must not (a new
//     decode-written ckpt 1, resident snapshots, an armed resume child);
//   - ParkedSlotPrefixManager: resume-only donors are never adopted by find_longest_match
//     but are resume candidates;
//   - scenario B: cancel after a checkpoint hit -> the next turn hits the same checkpoint;
//   - scenario C: cancelled cold prefill -> a retry resumes; every plan passes the cone
//     simulator and the chunk-regime check of tests/test_prefix_resume_host.cpp;
//   - scenario A: under growth, checkpoint hits, decode and cancels, Provenance::relaxed_end
//     always equals the longest prefix whose KV is cold-equivalent in a row model with
//     attention contamination (sound and tight: it cannot be extended exactly).
#include "ds41_prefix_cancel_park.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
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
namespace cp = ds41::prefix_cancel_park;

// ---------------------------------------------------------------------------
// Copies of the exactness models in tests/test_prefix_resume_host.cpp.
// ---------------------------------------------------------------------------
static int source_of_layer(int l) {
    if (l < 2) return -1;
    if (l < 8) return 0;
    if (l < 14) return 1;
    if (l < 20) return 2;
    return 3;
}

static bool simulate_exact(int s, int w, int P) {
    const int n = P - s;
    if (n <= 0) return false;
    std::vector<uint8_t> in(static_cast<size_t>(n), 1u), out(static_cast<size_t>(n), 0u);
    std::vector<int> bad_pref(static_cast<size_t>(n) + 1u, 0);
    int first_bad_entry[4] = {P, P, P, P};
    for (int l = 0; l < kNumLayers; ++l) {
        const int src = source_of_layer(l);
        if (src >= 0 && kKvSourceLayers[src] == l) {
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
            if (ok && lo < s) ok = false;
            if (ok) ok = (bad_pref[static_cast<size_t>(i) + 1u] - bad_pref[static_cast<size_t>(lo - s)]) == 0;
            if (ok && src >= 0 && first_bad_entry[src] < r) ok = false;
            out[static_cast<size_t>(i)] = ok ? 1u : 0u;
        }
        for (int r = std::max(s, P - kSwaWindow); r < P; ++r) {
            if (!in[static_cast<size_t>(r - s)]) return false;
        }
        if (P - kSwaWindow < s) return false;
        in.swap(out);
    }
    for (int src = 0; src < 4; ++src) {
        if (first_bad_entry[src] < P) return false;
    }
    return in[static_cast<size_t>(n - 1)] != 0u;
}

struct Chunk { int start; int m; };
static Chunk chunk_of(int r, int origin, int first, int C, int end) {
    if (r < origin + first) return {origin, std::min(first, end - origin)};
    const int k = (r - origin - first) / C;
    const int st = origin + first + k * C;
    return {st, std::min(C, end - st)};
}
static bool compatible(Chunk a, Chunk b, const pr::DispatchThresholds& th) {
    return (a.start == b.start && a.m == b.m) ||
           (a.m > pr::kBinvSmallMaxM && b.m > pr::kBinvSmallMaxM &&
            pr::dispatch_class(a.m, th) == pr::dispatch_class(b.m, th));
}
// Donor rows [0, w) were computed by full C chunks from 0 (a cold prefill cut at donor_len).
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

static pr::Provenance cold_prov_partial(int32_t P, int32_t C, int32_t done) {
    pr::Provenance pv;
    for (int32_t pos = 0; pos < done; pos += C) {
        const int32_t m = std::min(C, P - pos);
        pv.observe_prefill_chunk(pos, m, P, C);
    }
    return pv;
}

static cp::Inputs base_inputs() {
    cp::Inputs in;
    in.park_enabled = true;
    in.resume_enabled = true;
    in.min_prefix = 256;
    return in;
}

// ---------------------------------------------------------------------------
static void test_env() {
    unsetenv("DS41_PREFIX_CANCEL_PARK");
    REQUIRE(cp::enabled_from_env());
    setenv("DS41_PREFIX_CANCEL_PARK", "0", 1);
    REQUIRE(!cp::enabled_from_env());
    setenv("DS41_PREFIX_CANCEL_PARK", "1", 1);
    REQUIRE(cp::enabled_from_env());
    unsetenv("DS41_PREFIX_CANCEL_PARK");
}

static void test_decide_gates() {
    cp::Inputs in = base_inputs();
    in.cur_seq = 40000;
    in.history_len = 40000;
    in.prompt_ckpt_len = 30000;
    in.snap[0] = {true, false, 30000};
    REQUIRE(cp::decide(in).mode == cp::Mode::kCheckpoints);
    { auto x = in; x.park_enabled = false;   REQUIRE(!cp::decide(x).park()); }
    { auto x = in; x.vision_no_park = true;      REQUIRE(!cp::decide(x).park()); }
    { auto x = in; x.resume_no_park = true;  REQUIRE(!cp::decide(x).park()); }
    { auto x = in; x.redirect_armed = true;  REQUIRE(!cp::decide(x).park()); }
    { auto x = in; x.history_len = 39999;    REQUIRE(!cp::decide(x).park()); }
    { auto x = in; x.cur_seq = 0; x.history_len = 0; REQUIRE(!cp::decide(x).park()); }
}

static void test_decide_checkpoints() {
    // B, mid-prefill: adopted ckpt 0 at hit = 30000, continuation reached 46384.
    cp::Inputs in = base_inputs();
    in.cur_seq = 46384;
    in.history_len = 46384;
    in.prompt_ckpt_len = 30000;
    in.adopted_len[0] = 30000;
    in.snap[0] = {true, false, 30000};
    cp::Decision d = cp::decide(in);
    REQUIRE(d.mode == cp::Mode::kCheckpoints && d.ckpts.size() == 1u);
    REQUIRE(d.ckpts[0].ckpt_id == 0 && d.ckpts[0].seq_len == 30000);

    // Cancel during decode after the prompt finished: own prompt-end ckpt 0 only. A resident
    // ckpt 1 or a ckpt 1 at the cancel point is never taken (decode-written rows).
    in.cur_seq = 52000;
    in.history_len = 52100;
    in.prompt_ckpt_len = 51000;
    in.snap[0] = {true, false, 51000};
    in.snap[1] = {true, true, 52000};
    d = cp::decide(in);
    REQUIRE(d.ckpts.size() == 1u && d.ckpts[0].ckpt_id == 0 && d.ckpts[0].seq_len == 51000);
    in.snap[1] = {true, false, 52000}; // copied, but not one that predates the request
    d = cp::decide(in);
    REQUIRE(d.ckpts.size() == 1u && d.ckpts[0].ckpt_id == 0);

    // A ckpt 1 hit (copied snapshots, DS41_RESIDENT_CKPT1=0): both pre-existing snapshots survive.
    cp::Inputs h = base_inputs();
    h.cur_seq = 70000;
    h.history_len = 70000;
    h.prompt_ckpt_len = 0;
    h.adopted_len[0] = 40000;
    h.adopted_len[1] = 43000;
    h.snap[0] = {true, false, 40000};
    h.snap[1] = {true, false, 43000};
    d = cp::decide(h);
    REQUIRE(d.ckpts.size() == 2u);
    // A snapshot whose length changed since the adoption is not the pre-existing one.
    h.snap[1] = {true, false, 43100};
    REQUIRE(cp::decide(h).ckpts.size() == 1u);
    // Snapshots beyond the committed length or below the park minimum are refused.
    h.snap[0] = {true, false, 40000};
    h.cur_seq = 39000;
    h.history_len = 39000;
    REQUIRE(cp::decide(h).ckpts.empty());
    cp::Inputs small = base_inputs();
    small.cur_seq = small.history_len = 1000;
    small.prompt_ckpt_len = 200;
    small.snap[0] = {true, false, 200};
    REQUIRE(cp::decide(small).ckpts.empty());
    // Invalid snapshot.
    in.snap[0].valid = false;
    in.snap[1] = {};
    in.prov = pr::Provenance{};
    REQUIRE(!cp::decide(in).park());
}

static void test_decide_resume_only() {
    const int32_t C = 16384, P = 300000;
    cp::Inputs in = base_inputs();
    in.cur_seq = in.history_len = 3 * C;
    in.prov = cold_prov_partial(P, C, 3 * C);
    REQUIRE(in.prov.relaxed_end == 3 * C);
    cp::Decision d = cp::decide(in);
    REQUIRE(d.mode == cp::Mode::kResumeOnly && d.resume_horizon == 3 * C && d.ckpts.empty());
    { auto x = in; x.resume_enabled = false; REQUIRE(!cp::decide(x).park()); }
    // Cancelled before any chunk completed: nothing.
    cp::Inputs z = base_inputs();
    REQUIRE(!cp::decide(z).park());
    // Horizon below the resume minimum: nothing.
    cp::Inputs tiny = base_inputs();
    tiny.cur_seq = tiny.history_len = 2000;
    tiny.prov.observe_prefill_chunk(0, 2000, 2500, C);
    REQUIRE(tiny.prov.relaxed_end == 0); // 2000 rows: other dispatch class than C
    REQUIRE(!cp::decide(tiny).park());
    // Checkpoints win over resume-only, the horizon is still reported.
    in.prompt_ckpt_len = 20000;
    in.snap[0] = {true, false, 20000};
    d = cp::decide(in);
    REQUIRE(d.mode == cp::Mode::kCheckpoints && d.resume_horizon == 3 * C);
}

static void test_manager_resume_only() {
    ParkedSlotPrefixManager m;
    std::vector<int32_t> toks(50000);
    for (size_t i = 0; i < toks.size(); ++i) toks[i] = static_cast<int32_t>(i % 1000);
    REQUIRE(!m.park_slot(3, toks, {}));             // old contract unchanged
    REQUIRE(m.park_slot(3, toks, {}, true));        // resume-only donor
    REQUIRE(m.is_parked(3) && m.parked_count() == 1u);
    REQUIRE(m.total_parked_kv_tokens() == 50000u);
    const auto match = m.find_longest_match(toks.data(), toks.size());
    REQUIRE(!match.found);                          // never adopted through a checkpoint
    const auto cands = m.lcp_candidates(toks.data(), toks.size(), pr::kEncoderCone + pr::kGranule);
    REQUIRE(cands.size() == 1u && cands[0].slot_id == 3 && cands[0].lcp == 50000);
    REQUIRE(m.select_lru_evict_slot() == 3);
    REQUIRE(m.evict_slot(3) && m.parked_count() == 0u);
}

// Scenario B: a checkpoint hit consumed the parked entry; the request is cancelled mid-prefill.
// Re-parking returns the pool to the state it had before the request, so the resent turn
// takes the same checkpoint path it would have taken if the cancelled request never ran.
static void test_scenario_b_reparks_adopted_checkpoint() {
    const int32_t C = 16384;
    const int32_t P1 = 100000;  // turn 1 prompt (parked with ckpt 0 at P1 and ckpt 1 after decode)
    std::vector<int32_t> conv(160000);
    for (size_t i = 0; i < conv.size(); ++i) conv[i] = static_cast<int32_t>((i * 7919u) % 120000u);
    ParkedSlotPrefixManager m;
    pr::Provenance prov = cold_prov_partial(P1, C, P1);
    std::vector<int32_t> parked(conv.begin(), conv.begin() + P1 + 900);
    REQUIRE(m.park_slot(5, parked, {{0, P1}, {1, P1 + 900}}));

    // Turn 2: P2 = P1 + 900 (assistant, re-tokenized: diverges inside it) + 40000 new rows.
    const int32_t P2 = 141000;
    std::vector<int32_t> turn2(conv.begin(), conv.begin() + P2);
    turn2[P1 + 10] = -1; // re-rendered previous answer differs (finding G)
    const auto hit = m.find_longest_match(turn2.data(), turn2.size());
    REQUIRE(hit.found && hit.slot_id == 5 && hit.ckpt_id == 0 && hit.hit_len == P1 && !hit.exact_full_prompt);
    REQUIRE(m.adopt_slot(5));
    prov.adopt_checkpoint(P1);
    // Continuation: two chunks of C done, then Esc.
    int32_t seq = P1;
    for (int k = 0; k < 2; ++k) {
        prov.observe_prefill_chunk(seq, C, P2, C);
        seq += C;
    }
    cp::Inputs in = base_inputs();
    in.cur_seq = seq;
    in.history_len = seq;
    in.prompt_ckpt_len = P1;
    in.adopted_len[0] = P1;
    in.snap[0] = {true, false, P1};
    in.snap[1] = {};  // resident ckpt 1 was invalidated by the adoption
    in.prov = prov;
    const cp::Decision d = cp::decide(in);
    REQUIRE(d.mode == cp::Mode::kCheckpoints && d.ckpts.size() == 1u && d.ckpts[0].seq_len == P1);
    std::vector<int32_t> hist(turn2.begin(), turn2.begin() + seq);
    REQUIRE(m.park_slot(5, hist, d.ckpts));
    // Resent turn 2 hits the same checkpoint again (before: a cold 141K prefill).
    const auto again = m.find_longest_match(turn2.data(), turn2.size());
    REQUIRE(again.found && again.slot_id == 5 && again.ckpt_id == 0 && again.hit_len == P1);
    // The continuation chunks the cancelled request finished extended the provenance (they are
    // class-C prefill chunks contiguous with it), so a resume may even beat the checkpoint;
    // any plan must still pass the cone and regime checks.
    pr::Inputs ri{};
    ri.lcp = std::min<int32_t>(seq, P2);
    ri.prompt_len = P2;
    ri.donor_len = seq;
    ri.chunk = C;
    ri.prov = prov;
    const pr::Plan p = pr::plan_best(pr::kLevelCone, ri);
    if (p.found) {
        REQUIRE(simulate_exact(p.replay_start, p.keep_len, P2));
        REQUIRE(p.keep_len <= prov.relaxed_end);
    }
}

// Scenario C: a cold prefill is cancelled after k chunks (client idle timeout); the retry of the
// same prompt (or of one sharing a prefix) resumes from the resume-only donor.
static void test_scenario_c_resume_from_partial_prefill() {
    std::mt19937 rng(20261218u);
    const int32_t chunks[] = {8192, 16384};
    int plans = 0;
    for (int it = 0; it < 120; ++it) {
        const int32_t C = chunks[rng() % 2];
        const int32_t P = 40000 + static_cast<int32_t>(rng() % 400000);
        const int32_t full = (P - 1) / C;              // non-final chunks
        if (full < 1) continue;
        const int32_t k = 1 + static_cast<int32_t>(rng() % static_cast<uint32_t>(full));
        const int32_t done = k * C;
        cp::Inputs in = base_inputs();
        in.cur_seq = in.history_len = done;
        in.prov = cold_prov_partial(P, C, done);
        const cp::Decision d = cp::decide(in);
        REQUIRE(d.mode == cp::Mode::kResumeOnly && d.resume_horizon == done);
        // Retry: the same prompt, an extended one, or one diverging inside the finished chunks.
        const int32_t dv = std::max<int32_t>(4000, done - static_cast<int32_t>(rng() % 20000));
        const int32_t variants[3][2] = {
            {P, done},
            {P + static_cast<int32_t>(rng() % 5000), done},
            {dv + 3000 + static_cast<int32_t>(rng() % 30000), std::min(dv, done)},
        };
        for (const auto& v : variants) {
            const int32_t P2 = v[0];
            const int32_t lcp = std::min(v[1], P2);
            pr::Inputs ri{};
            ri.lcp = lcp;
            ri.prompt_len = P2;
            ri.donor_len = done;
            ri.chunk = C;
            ri.prov = in.prov;
            const pr::Plan p = pr::plan_best(pr::kLevelCone, ri);
            if (!p.found) continue;
            ++plans;
            REQUIRE(pr::plan_invariants_hold(p, ri));
            REQUIRE(p.keep_len <= done);
            REQUIRE(simulate_exact(p.replay_start, p.keep_len, P2));
            REQUIRE(regime_ok(p.replay_start, p.keep_len, p.first_chunk, P2, C, done));
            if (P2 == P && done >= 2 * C) {
                // The retry replays at most ~one lead-in (<= C) more than the remainder.
                REQUIRE(P - p.replay_start <= (P - done) + C);
            }
        }
    }
    REQUIRE(plans > 100);
    std::printf("  partial-prefill retries: %d resume plans exact and regime-consistent\n", plans);
}

// Scenario A: row model of a conversation slot. Row r is "cold-equivalent" iff the chunk that
// wrote it is in the dispatch class of a full chunk (M > 1024, same SP / ping-pong class) and
// every row before it is cold-equivalent: later rows attend to earlier compressed entries and
// SWA rows, so a different bit anywhere below contaminates them (the contiguity rule).
// Decode/verify rows are never cold-equivalent. The engine's Provenance must equal the
// longest cold-equivalent prefix at every point: never more (sound), never less (tight).
struct RowModel {
    int32_t C = 0;
    pr::DispatchThresholds th{};
    std::vector<uint8_t> ok;   // per committed row
    int32_t eq_prefix() const {
        int32_t i = 0;
        while (i < static_cast<int32_t>(ok.size()) && ok[static_cast<size_t>(i)]) ++i;
        return i;
    }
    void truncate(int32_t n) { ok.resize(static_cast<size_t>(n)); }
    void prefill_chunk(int32_t m) {
        const bool cls = m > pr::kBinvSmallMaxM && pr::dispatch_class(m, th) == pr::dispatch_class(C, th);
        ok.insert(ok.end(), static_cast<size_t>(m), cls ? 1u : 0u);
    }
    void decode(int32_t n) { ok.insert(ok.end(), static_cast<size_t>(n), 0u); }
};

static void test_scenario_a_provenance_is_the_exact_boundary() {
    std::mt19937 rng(777u);
    const int32_t C = 16384;
    int frozen_turns = 0, turns = 0;
    for (int conv = 0; conv < 200; ++conv) {
        RowModel rm;
        rm.C = C;
        pr::Provenance pv;
        // Turn 1: cold prefill.
        int32_t P = 3000 + static_cast<int32_t>(rng() % 60000);
        for (int32_t pos = 0; pos < P; pos += C) {
            const int32_t m = std::min(C, P - pos);
            rm.prefill_chunk(m);
            pv.observe_prefill_chunk(pos, m, P, C);
        }
        REQUIRE(pv.relaxed_end == rm.eq_prefix());
        int32_t ckpt0 = P;
        for (int t = 0; t < 25; ++t) {
            ++turns;
            const int32_t gen = static_cast<int32_t>(rng() % 3000);
            rm.decode(gen);                         // decode rows (not cold-equivalent)
            REQUIRE(pv.relaxed_end == std::min(rm.eq_prefix(), pv.relaxed_end));
            // Next turn: diverges inside the previous answer (finding G) -> ckpt 0 hit at ckpt0.
            const uint32_t mode = rng() % 3;        // small turns, mixed, big turns
            const int32_t delta = (mode == 0) ? 200 + static_cast<int32_t>(rng() % 3000)
                                : (mode == 1) ? 200 + static_cast<int32_t>(rng() % 12000)
                                              : 4000 + static_cast<int32_t>(rng() % 30000);
            const int32_t P2 = ckpt0 + gen + delta;
            rm.truncate(ckpt0);
            pv.adopt_checkpoint(ckpt0);
            REQUIRE(pv.relaxed_end == rm.eq_prefix());
            int32_t pos = ckpt0;
            const bool cancel = (rng() % 6) == 0;
            int32_t chunks_done = 0;
            while (pos < P2) {
                const int32_t m = std::min(C, P2 - pos);
                if (cancel && chunks_done == 1) break;   // Esc after one chunk
                rm.prefill_chunk(m);
                pv.observe_prefill_chunk(pos, m, P2, C);
                pos += m;
                ++chunks_done;
                REQUIRE(pv.relaxed_end == rm.eq_prefix());
            }
            if (cancel && pos < P2) {
                // Cancel re-park keeps ckpt 0 at ckpt0 and the provenance as is: the next turn
                // re-adopts ckpt0 (rows above it are rewritten).
                cp::Inputs in = base_inputs();
                in.cur_seq = in.history_len = pos;
                in.prompt_ckpt_len = ckpt0;
                in.adopted_len[0] = ckpt0;
                in.snap[0] = {true, false, ckpt0};
                in.prov = pv;
                const cp::Decision d = cp::decide(in);
                REQUIRE(d.park() && d.resume_horizon <= rm.eq_prefix());
                continue;  // ckpt0 unchanged; the resent turn starts from it
            }
            ckpt0 = P2;
            if (pv.relaxed_end < ckpt0) ++frozen_turns;
        }
    }
    std::printf("  growth model: %d turns, provenance == cold-equivalent prefix at every step; "
                "%d turns ended frozen below the prompt end\n", turns, frozen_turns);
    REQUIRE(frozen_turns > 0);
}

int main() {
    test_env();
    test_decide_gates();
    test_decide_checkpoints();
    test_decide_resume_only();
    test_manager_resume_only();
    test_scenario_b_reparks_adopted_checkpoint();
    test_scenario_c_resume_from_partial_prefill();
    test_scenario_a_provenance_is_the_exact_boundary();
    std::printf("test_prefix_cancel_park_host: OK\n");
    return 0;
}
