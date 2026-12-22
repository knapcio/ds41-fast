// tests/test_prefix_inflight_host.cpp — host tests for DS41_PREFIX_INFLIGHT_SHARE (running requests
// as resume donors, include/ds41_prefix_resume.hpp):
//   - flag, startup tag and startup agreement; donor eligibility; thresholds; hold state machine;
//   - a model of the TP4 engine around the real planner, provenance, PageShareCounts, parked-slot
//     manager, cancel-park decision and long-prefill scheduler. Every rank has its own page pool and
//     runs the same commands. A KV entry stores what determines its bits: the token prefix, the
//     kernel class of the chunk that wrote it, and whether the encoder cone below it was complete.
//     After prefill (and again when it finishes) every request must read exactly the entries of a
//     cold prefill, on every rank, whatever happened to its donor;
//   - Case A (donor already past keep_len, decoding), Case B (hold, donor crosses keep_len, attach),
//     donor cancelled / faulted / finished / evicted, suspended chunks, voted-down attach, isolation,
//     opt-out, and a random mix of all of it. After each case no page may be leaked;
//   - all of it twice: with the 4,096-row class and round-robin prefill, and with the shipped
//     DS41_PREFIX_CLASS_MIN_M=1025 and DS41_PREFILL_SRTF=1, where a leader goes ahead of prompts
//     nobody waits for.
#include "ds41_prefix_cancel_park.hpp"
#include "ds41_prefix_image.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"
#include "ds41_startup_agree.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <utility>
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

static constexpr int32_t kC = 16384; // prefill chunk

// Kernel class and prefill order the scenarios run with (main() runs them for each setting).
struct Setting {
    const char* name;
    pr::DispatchThresholds th;
    PrefillOrder order;
};
static Setting g_set{"", {}, {}};

static uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    h *= 0xFF51AFD7ED558CCDULL;
    return h ^ (h >> 33);
}

using Tokens = std::vector<int32_t>;

// `shared` tokens of family `fam`, then `own` tokens only this request has.
static Tokens prompt_of(int fam, int shared, int own, int who) {
    Tokens t(static_cast<size_t>(shared + own));
    for (int i = 0; i < shared; ++i) t[static_cast<size_t>(i)] = (i * 31 + fam * 7919 + (i >> 9)) % 50000;
    for (int i = 0; i < own; ++i) t[static_cast<size_t>(shared + i)] = 50000 + (who * 977 + i * 13) % 50000;
    return t;
}

static std::vector<uint64_t> prefix_hashes(const Tokens& t) {
    std::vector<uint64_t> h(t.size());
    uint64_t x = 1469598103934665603ULL;
    for (size_t i = 0; i < t.size(); ++i) h[i] = x = mix(x, static_cast<uint64_t>(t[i]));
    return h;
}

static uint64_t prefill_entry(uint64_t prefix_hash, int32_t chunk_rows) {
    return mix(prefix_hash, pr::dispatch_class(chunk_rows, g_set.th));
}

// ---------------------------------------------------------------------------
// One rank: page pool (64 entries per page), slot tables, token histories.
// ---------------------------------------------------------------------------
struct Rank {
    static constexpr int kPage = 64;
    std::vector<std::vector<uint64_t>> pages;
    std::vector<int32_t> free_list;
    pr::PageShareCounts shares;
    struct Slot {
        std::vector<int32_t> table;
        int32_t len = 0;
        int32_t ring_start = 0;  // rings hold rows from here on; 0 = complete
        int32_t redirect_to = 0; // > 0: writes below it are dropped (first replay chunk)
        Tokens history;
    };
    std::vector<Slot> slots;

    Rank(int n_pages, int n_slots) : pages(static_cast<size_t>(n_pages)), slots(static_cast<size_t>(n_slots)) {
        for (int i = n_pages - 1; i >= 0; --i) free_list.push_back(i);
        shares.init(n_pages);
    }
    Slot& at(int s) { return slots[static_cast<size_t>(s)]; }
    void append(Slot& s, uint64_t v) {
        const size_t idx = static_cast<size_t>(s.len / kPage);
        if (idx == s.table.size()) {
            REQUIRE(!free_list.empty());
            const int32_t pg = free_list.back();
            free_list.pop_back();
            pages[static_cast<size_t>(pg)].assign(kPage, 0u);
            s.table.push_back(pg);
        }
        const int32_t pg = s.table[idx];
        REQUIRE(shares.refs(pg) == 0); // nobody writes into a page another slot reads
        pages[static_cast<size_t>(pg)][static_cast<size_t>(s.len % kPage)] = v;
        ++s.len;
    }
    void prefill(int slot, const Tokens& prompt, const std::vector<uint64_t>& ph, int32_t pos, int32_t m) {
        Slot& s = at(slot);
        for (int32_t p = pos; p < pos + m; ++p) {
            if (p < s.redirect_to) continue;
            REQUIRE(p == s.len);
            const bool exact = s.ring_start == 0 || p >= s.ring_start + pr::kEncoderCone;
            append(s, exact ? prefill_entry(ph[static_cast<size_t>(p)], m) : mix(ph[static_cast<size_t>(p)], 0xBAD));
        }
        s.redirect_to = 0;
        REQUIRE(static_cast<int32_t>(s.history.size()) == pos);
        s.history.insert(s.history.end(), prompt.begin() + pos, prompt.begin() + pos + m);
    }
    void decode(int slot, int32_t tok) {
        Slot& s = at(slot);
        append(s, mix(static_cast<uint64_t>(tok), 0xDEC0DE)); // not what a prefill writes
        s.history.push_back(tok);
    }
    // apply_prefix_resume_locked; `fail`: 1 = refuse before, 2 = after the pages were shared.
    bool resume(int child, int donor, int32_t replay_start, int32_t keep, int fail) {
        if (fail == 1) return false;
        Slot& c = at(child);
        const Slot& d = at(donor);
        if (keep <= 0 || keep % (2 * kPage) != 0 || keep > d.len || c.len != 0 || !c.table.empty() ||
            d.redirect_to != 0 || static_cast<int32_t>(d.history.size()) < keep) {
            return false;
        }
        c.table.assign(d.table.begin(), d.table.begin() + keep / kPage);
        for (int32_t pg : c.table) {
            REQUIRE(shares.can_add(pg));
            shares.add(pg);
        }
        c.len = keep;
        if (fail == 2) return false;
        c.ring_start = replay_start;
        c.redirect_to = keep;
        c.history.assign(d.history.begin(), d.history.begin() + replay_start);
        return true;
    }
    void reset(int slot) {
        Slot& s = at(slot);
        for (int32_t pg : s.table) if (shares.release(pg)) free_list.push_back(pg);
        s = Slot{};
    }
    uint64_t entry(int slot, int32_t p) {
        const Slot& s = at(slot);
        return pages[static_cast<size_t>(s.table[static_cast<size_t>(p / kPage)])][static_cast<size_t>(p % kPage)];
    }
    bool accounting_ok() const {
        std::vector<int> holders(pages.size(), 0), in_free(pages.size(), 0);
        for (const Slot& s : slots) for (int32_t pg : s.table) holders[static_cast<size_t>(pg)]++;
        for (int32_t pg : free_list) in_free[static_cast<size_t>(pg)]++;
        for (size_t pg = 0; pg < pages.size(); ++pg) {
            if (in_free[pg] != (holders[pg] == 0 ? 1 : 0)) return false;
            if (shares.refs(static_cast<int32_t>(pg)) != std::max(0, holders[pg] - 1)) return false;
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// Rank 0 control flow of the engine (submit, step, finish), reduced to what the feature touches.
// ---------------------------------------------------------------------------
struct Req {
    uint64_t serial = 0;
    Tokens prompt;
    std::vector<uint64_t> ph;
    uint64_t ns = 0, salt = 0;
    int max_tokens = 1;
    int slot = -1;
    int32_t prefill_done = 0;
    int32_t first_chunk = 0;
    int32_t reused = 0;
    pr::InflightHold hold{};
    bool cancelled = false, faulted = false, refused = false;
    int generated = 0;
    uint32_t wait_turns = 0;
    uint64_t live_donor = 0;
    int rows = 0;        // prompt rows computed for this request
    int ttft_chunk = -1; // chunks the engine had run when its prompt was done
    int attach_chunk = -1; // ... when it resumed from another request
    bool prefilling() const { return prefill_done < static_cast<int32_t>(prompt.size()); }
};

struct Model {
    bool inflight = true;
    bool cancel_park = true;
    int level = pr::kLevelCone;
    int slice_steps = 1;             // steps one chunk takes (DS41_PREFILL_SLICE)
    int fail_rank = -1, fail_how = 0; // this rank refuses the next resume
    std::vector<Rank> ranks;
    std::vector<uint8_t> in_use;
    std::vector<pr::Provenance> prov;
    ParkedSlotPrefixManager parked;
    std::map<uint64_t, Req> reqs;
    std::map<uint64_t, Req> done; // finished normally
    uint64_t clock = 0;
    PrefillFairness fairness{};
    // suspended chunk
    uint64_t slice_id = 0;
    int32_t slice_rows = 0;
    int slice_left = 0;
    // counters
    int holds = 0, attaches = 0, releases = 0, rollbacks = 0, chunks = 0;
    int64_t rows = 0;

    Model(int n_ranks, int n_slots, int n_pages)
        : ranks(static_cast<size_t>(n_ranks), Rank(n_pages, n_slots)),
          in_use(static_cast<size_t>(n_slots), 0u), prov(static_cast<size_t>(n_slots)) {}

    void reset_slot(int s) {
        for (Rank& r : ranks) r.reset(s);
        prov[static_cast<size_t>(s)].reset();
        in_use[static_cast<size_t>(s)] = 0u;
    }
    void evict(int s) {
        REQUIRE(parked.evict_slot(s));
        reset_slot(s);
    }
    int alloc_slot(int keep) {
        for (;;) {
            for (size_t s = 0; s < in_use.size(); ++s) {
                if (!in_use[s]) { in_use[s] = 1u; return static_cast<int>(s); }
            }
            const int32_t v = parked.select_lru_evict_slot(keep);
            if (v < 0) return -1;
            evict(v);
        }
    }
    // resume_child_from_parked_lockstep_locked: apply on every rank, vote, roll back everywhere on a "no".
    bool resume(int child, int donor, const pr::Plan& p) {
        bool all_ok = true;
        for (size_t r = 0; r < ranks.size(); ++r) {
            const int how = static_cast<int>(r) == fail_rank ? fail_how : 0;
            all_ok = ranks[r].resume(child, donor, p.replay_start, p.keep_len, how) && all_ok;
        }
        const bool injected = fail_rank >= 0;
        fail_rank = -1;
        if (pr::resume_vote_outcome(true, all_ok) != pr::ResumeVote::kCommit) {
            REQUIRE(injected); // a plan that the planner chose always applies
            ++rollbacks;
            reset_slot(child);
            in_use[static_cast<size_t>(child)] = 1u; // the request keeps its slot
            return false;
        }
        pr::Provenance pv = prov[static_cast<size_t>(donor)];
        if (p.level == pr::kLevelStrict) {
            pv.strict_end = p.replay_start + kC;
            pv.strict_chunk = kC;
            pv.strict_frozen = false;
        } else {
            pv.strict_end = std::min(pv.strict_end, pr::floor_to(p.replay_start, kC));
            pv.strict_frozen = true;
        }
        pv.relaxed_end = std::min(pv.relaxed_end, p.keep_len);
        prov[static_cast<size_t>(child)] = pv;
        return true;
    }
    std::vector<pr::LiveDonor> live_donors() {
        std::vector<pr::LiveDonor> out;
        for (auto& [id, q] : reqs) {
            pr::LiveDonor d{};
            d.slot_id = q.slot;
            d.request_id = id;
            d.serial = q.serial;
            d.namespace_id = q.ns;
            d.salt_id = q.salt;
            d.tokens = q.prompt.data();
            d.prompt_len = static_cast<int32_t>(q.prompt.size());
            d.prefill_done = q.prefill_done;
            d.first_chunk = slice_id == id ? slice_rows : q.first_chunk;
            d.seq_len = ranks[0].at(q.slot).len;
            d.redirect_armed = ranks[0].at(q.slot).redirect_to != 0;
            d.cancelled = q.cancelled;
            d.faulted = q.faulted;
            d.waiting = q.hold.active();
            d.no_reuse = q.refused;
            d.prov = prov[static_cast<size_t>(q.slot)];
            out.push_back(d);
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a.serial < b.serial; });
        return out;
    }
    std::vector<pr::LiveDonor> parked_donors(const Req& r) {
        std::vector<pr::LiveDonor> out;
        for (const auto& c : parked.lcp_candidates_in_namespace(r.prompt.data(), r.prompt.size(),
                                                                pr::kEncoderCone + pr::kGranule, r.ns, r.salt)) {
            pr::LiveDonor d{};
            d.slot_id = c.slot_id;
            d.namespace_id = r.ns;
            d.salt_id = r.salt;
            d.tokens = parked.parked(c.slot_id)->tokens.data();
            d.prompt_len = d.prefill_done = c.kv_tokens;
            d.seq_len = ranks[0].at(c.slot_id).len;
            d.redirect_armed = ranks[0].at(c.slot_id).redirect_to != 0;
            d.prov = prov[static_cast<size_t>(c.slot_id)];
            out.push_back(d);
        }
        return out;
    }
    pr::InflightRequest request(const Req& r) const {
        pr::InflightRequest rq{};
        rq.prompt = r.prompt.data();
        rq.prompt_len = static_cast<int32_t>(r.prompt.size());
        rq.namespace_id = r.ns;
        rq.salt_id = r.salt;
        rq.level = level;
        rq.chunk = kC;
        rq.disp = g_set.th;
        return rq;
    }
    static int32_t no_cap(const pr::LiveDonor&, int32_t common) { return common; }

    void hold(Req& r, const pr::InflightChoice& c) {
        if (!r.hold.active()) ++holds;
        r.hold = {c.request_id, c.serial, c.donor_done, c.plan.keep_len};
    }
    void attached(Req& r, const pr::Plan& p, uint64_t donor_serial) {
        r.hold = pr::InflightHold{};
        r.prefill_done = r.reused = p.replay_start;
        r.first_chunk = p.first_chunk;
        r.live_donor = donor_serial;
        r.attach_chunk = chunks;
        if (donor_serial != 0u) ++attaches;
    }
    void refuse(uint64_t id, uint64_t serial) {
        auto it = reqs.find(id);
        if (serial != 0u && it != reqs.end() && it->second.serial == serial) it->second.refused = true;
    }

    bool submit(uint64_t id, Tokens prompt, int max_tokens = 4, uint64_t salt = 0, uint64_t ns = 1) {
        Req r;
        r.prompt = std::move(prompt);
        r.ph = prefix_hashes(r.prompt);
        r.ns = ns;
        r.salt = salt;
        r.max_tokens = max_tokens;
        // Parked resume plan, as before the feature.
        pr::Plan plan{};
        int donor = -1;
        for (const pr::LiveDonor& d : parked_donors(r)) {
            pr::Inputs in{};
            in.lcp = pr::common_prefix_len(d.tokens, static_cast<size_t>(d.prompt_len), r.prompt.data(), r.prompt.size());
            in.prompt_len = static_cast<int32_t>(r.prompt.size());
            in.donor_len = std::min(d.prompt_len, d.seq_len);
            in.chunk = kC;
            in.prov = d.prov;
            in.disp = g_set.th;
            const pr::Plan p = pr::plan_best(level, in);
            if (p.found && (!plan.found || p.replay_start > plan.replay_start)) { plan = p; donor = d.slot_id; }
        }
        pr::InflightChoice c{};
        if (inflight && level > 0) {
            pr::InflightRequest rq = request(r);
            rq.parked_tokens = plan.found ? plan.keep_len : 0;
            rq.parked_start = plan.found ? plan.replay_start : 0;
            c = pr::choose_live_donor(rq, live_donors(), no_cap);
        }
        const int slot = alloc_slot(donor);
        if (slot < 0) return false;
        r.slot = slot;
        r.serial = ++clock;
        if (c.action == pr::InflightAction::kHold) {
            hold(r, c);
        } else if (c.action == pr::InflightAction::kAttach) {
            if (resume(slot, c.slot_id, c.plan)) attached(r, c.plan, c.serial);
            else refuse(c.request_id, c.serial);
        } else if (plan.found && resume(slot, donor, plan)) {
            attached(r, plan, 0);
        }
        REQUIRE(reqs.emplace(id, std::move(r)).second);
        check();
        return true;
    }
    void cancel(uint64_t id) { reqs.at(id).cancelled = true; }
    void fault(uint64_t id) { reqs.at(id).faulted = true; }

    // Every rank reads, for every prompt position, exactly what a cold prefill writes.
    void require_cold_equal(const Req& r) {
        const int32_t P = static_cast<int32_t>(r.prompt.size());
        for (Rank& k : ranks) {
            REQUIRE(k.at(r.slot).len >= P);
            for (int32_t p = 0; p < P; ++p) {
                const int32_t m = std::min(kC, P - (p / kC) * kC);
                if (k.entry(r.slot, p) != prefill_entry(r.ph[static_cast<size_t>(p)], m)) {
                    std::fprintf(stderr, "entry %d of a %d-token prompt differs from cold (reused %d)\n", p, P, r.reused);
                    std::exit(1);
                }
            }
            REQUIRE(std::equal(r.prompt.begin(), r.prompt.end(), k.at(r.slot).history.begin()));
        }
    }

    void finish(uint64_t id) {
        auto it = reqs.find(id);
        Req& r = it->second;
        const int32_t len = ranks[0].at(r.slot).len;
        const Tokens& hist = ranks[0].at(r.slot).history;
        bool ok = false;
        if (!r.faulted && r.cancelled) {
            cp::Inputs in{};
            in.park_enabled = cancel_park;
            in.resume_enabled = level > 0;
            in.redirect_armed = ranks[0].at(r.slot).redirect_to != 0;
            in.cur_seq = len;
            in.history_len = static_cast<int32_t>(hist.size());
            in.prov = prov[static_cast<size_t>(r.slot)];
            if (cp::decide(in).park()) {
                ok = parked.park_slot_in_namespace(r.slot, Tokens(hist.begin(), hist.begin() + len), {}, r.ns, r.salt, true);
            }
        } else if (!r.faulted) {
            require_cold_equal(r); // still intact after everything its donor and followers did
            ok = parked.park_slot_in_namespace(r.slot, Tokens(hist.begin(), hist.begin() + len), {{1, len}}, r.ns, r.salt);
        }
        const int slot = r.slot;
        if (!r.cancelled && !r.faulted) done.emplace(id, std::move(r));
        reqs.erase(it);
        if (!ok) reset_slot(slot);
    }

    void resolve_holds() {
        std::vector<std::pair<uint64_t, uint64_t>> held;
        for (auto& [id, q] : reqs) if (q.hold.active() && !q.cancelled && !q.faulted) held.emplace_back(q.serial, id);
        std::sort(held.begin(), held.end());
        for (const auto& entry : held) {
            Req& r = reqs.at(entry.second);
            const auto lead = reqs.find(r.hold.leader_id);
            const bool found = lead != reqs.end();
            const bool again = pr::hold_needs_plan(
                r.hold, found, found ? lead->second.serial : 0u, found && (lead->second.cancelled || lead->second.faulted),
                found && slice_id != 0u && slice_id == r.hold.leader_id, found ? lead->second.prefill_done : 0);
            const pr::HoldOutcome out = pr::resolve_hold(
                again,
                [&]() {
                    std::vector<pr::LiveDonor> d = live_donors();
                    for (const pr::LiveDonor& p : parked_donors(r)) d.push_back(p);
                    return pr::choose_live_donor(request(r), d, no_cap);
                },
                [&](const pr::InflightChoice& c) { hold(r, c); },
                [&](const pr::InflightChoice& c, bool* committed) {
                    *committed = resume(r.slot, c.slot_id, c.plan);
                    if (*committed) attached(r, c.plan, c.serial);
                    else refuse(c.request_id, c.serial);
                    return true;
                },
                [&]() { r.hold = pr::InflightHold{}; ++releases; });
            REQUIRE(out != pr::HoldOutcome::kFatal);
            REQUIRE((out == pr::HoldOutcome::kHeld) == r.hold.active());
        }
    }

    void complete_chunk(uint64_t id, int32_t m) {
        Req& r = reqs.at(id);
        const int32_t P = static_cast<int32_t>(r.prompt.size());
        for (Rank& k : ranks) k.prefill(r.slot, r.prompt, r.ph, r.prefill_done, m);
        prov[static_cast<size_t>(r.slot)].observe_prefill_chunk(r.prefill_done, m, P, kC, g_set.th);
        r.prefill_done += m;
        r.rows += m;
        r.first_chunk = 0;
        r.wait_turns = 0;
        rows += m;
        ++chunks;
        if (!r.prefilling()) {
            r.ttft_chunk = chunks;
            require_cold_equal(r);
        }
    }

    // One engine step: reap, resolve holds, one prefill chunk (or a slice of it), one decode round.
    void step() {
        std::vector<uint64_t> ids;
        for (auto& [id, _] : reqs) ids.push_back(id);
        for (uint64_t id : ids) {
            const Req& r = reqs.at(id);
            if ((r.cancelled || r.faulted) && id != slice_id) finish(id);
        }
        resolve_holds();
        if (slice_id != 0u) {
            if (--slice_left == 0) {
                const uint64_t id = slice_id;
                slice_id = 0u;
                complete_chunk(id, slice_rows);
            }
        } else {
            std::vector<PrefillQueueItem> q;
            for (auto& [id, r] : reqs) {
                if (r.cancelled || r.faulted || r.hold.active() || !r.prefilling()) continue;
                const int32_t P = static_cast<int32_t>(r.prompt.size());
                PrefillQueueItem item{id, P - r.prefill_done, P, r.wait_turns++};
                for (auto& [_, h] : reqs) {
                    if (!h.hold.active() || h.hold.leader_id != id || h.hold.leader_serial != r.serial || h.cancelled || h.faulted) continue;
                    const int32_t left = h.hold.rows_left(r.prefill_done);
                    if (item.unblock_tokens == 0 || left < item.unblock_tokens) item.unblock_tokens = left;
                }
                q.push_back(item);
            }
            const auto plan = plan_interleaved_prefill(q, kC, 256, 4, &fairness, g_set.order);
            bool any_live = false;
            for (auto& [id, r] : reqs) any_live = any_live || (!r.cancelled && !r.faulted && r.prefilling());
            REQUIRE(!any_live || !plan.empty()); // a waiting request always waits for a running one
            for (const PrefillSlicePlan& p : plan) {
                Req& r = reqs.at(p.request_id);
                const int32_t m = r.first_chunk > 0 ? std::min(r.first_chunk, p.chunk_tokens) : p.chunk_tokens;
                if (slice_steps > 1 && !p.is_short) {
                    slice_id = p.request_id;
                    slice_rows = m;
                    slice_left = slice_steps - 1;
                    r.first_chunk = 0;
                } else {
                    complete_chunk(p.request_id, m);
                }
            }
        }
        ids.clear();
        for (auto& [id, r] : reqs) if (!r.prefilling() && !r.cancelled && !r.faulted) ids.push_back(id);
        for (uint64_t id : ids) {
            Req& r = reqs.at(id);
            if (r.generated++ > 0) {
                for (Rank& k : ranks) k.decode(r.slot, static_cast<int32_t>((id * 131 + static_cast<uint64_t>(r.generated)) % 50000));
            }
            if (r.generated >= r.max_tokens) finish(id);
        }
        check();
    }

    void check() {
        for (Rank& k : ranks) {
            REQUIRE(k.accounting_ok());
            REQUIRE(k.free_list == ranks[0].free_list);
            for (size_t s = 0; s < k.slots.size(); ++s) {
                REQUIRE(k.slots[s].table == ranks[0].slots[s].table && k.slots[s].len == ranks[0].slots[s].len);
                REQUIRE(in_use[s] || k.slots[s].table.empty());
            }
        }
        for (auto& [_, r] : reqs) {
            if (!r.hold.active()) continue;
            REQUIRE(ranks[0].at(r.slot).len == 0 && r.prefill_done == 0 && r.rows == 0); // nothing computed
            const auto lead = reqs.find(r.hold.leader_id);
            if (lead != reqs.end() && lead->second.serial == r.hold.leader_serial) REQUIRE(!lead->second.hold.active());
        }
    }
    void run(int max_steps = 2000) {
        while (!reqs.empty()) {
            REQUIRE(max_steps-- > 0); // no deadlock
            step();
        }
    }
    // Everything finished: evict what is parked, then no page may be missing.
    void require_no_leak() {
        REQUIRE(reqs.empty() && slice_id == 0u);
        while (parked.parked_count() > 0u) evict(parked.select_lru_evict_slot());
        for (Rank& k : ranks) REQUIRE(k.free_list.size() == k.pages.size());
        for (uint8_t u : in_use) REQUIRE(u == 0u);
        check();
    }
};

// ---------------------------------------------------------------------------
// Flag, startup agreement
// ---------------------------------------------------------------------------
static void test_env_and_startup_agreement() {
    unsetenv("DS41_PREFIX_INFLIGHT_SHARE");
    REQUIRE(pr::inflight_share_enabled_from_env());
    setenv("DS41_PREFIX_INFLIGHT_SHARE", "", 1);
    REQUIRE(pr::inflight_share_enabled_from_env());
    setenv("DS41_PREFIX_INFLIGHT_SHARE", "1", 1);
    REQUIRE(pr::inflight_share_enabled_from_env());
    setenv("DS41_PREFIX_INFLIGHT_SHARE", "0", 1);
    REQUIRE(!pr::inflight_share_enabled_from_env());
    unsetenv("DS41_PREFIX_INFLIGHT_SHARE");

    // Its own bit, only together with resume.
    for (int level : {0, 1, 2}) {
        for (int bits = 0; bits < 4; ++bits) {
            const bool share = (bits & 1) != 0, park = (bits & 2) != 0;
            const uint64_t off = pr::startup_proto_tag(level, share, park);
            REQUIRE(pr::startup_proto_tag(level, share, park, false) == off);
            REQUIRE((pr::startup_proto_tag(level, share, park, true) != off) == (level > 0));
        }
    }
    REQUIRE(pr::startup_proto_tag(2, true, true) == 0x5052534D02300800ULL);
    REQUIRE(pr::startup_proto_tag(2, true, true, true) == 0x5052534D02700800ULL);

    // One rank with another setting: the cluster refuses to start.
    auto cluster_agrees = [](int odd_rank, std::string* err) {
        StartupAgreement a[4]{};
        for (int r = 0; r < 4; ++r) {
            a[r].binary_digest_u64 = mix(0x1234u, pr::startup_proto_tag(2, true, true, r != odd_rank));
        }
        const bool same = [&]() {
            for (int r = 1; r < 4; ++r) if (startup_agreement_digest_u64(a[r]) != startup_agreement_digest_u64(a[0])) return false;
            return true;
        }();
        std::string report;
        (void)verify_cluster_agreement(a, 4, &report);
        if (err) *err = report;
        return same;
    };
    std::string err;
    REQUIRE(cluster_agrees(-1, &err) && err.find("binary_digest_u64") == std::string::npos);
    REQUIRE(!cluster_agrees(2, &err) && err.find("binary_digest_u64") != std::string::npos);
}

// ---------------------------------------------------------------------------
// choose_live_donor
// ---------------------------------------------------------------------------
struct DonorFixture {
    Tokens donor = prompt_of(1, 60000, 500, 1);
    Tokens prompt = prompt_of(1, 60000, 700, 2);
    pr::LiveDonor d{};
    pr::InflightRequest rq{};
    DonorFixture() {
        d.slot_id = 3;
        d.request_id = 77;
        d.serial = 5;
        d.namespace_id = 9;
        d.salt_id = 4;
        d.tokens = donor.data();
        d.prompt_len = static_cast<int32_t>(donor.size());
        rq.prompt = prompt.data();
        rq.prompt_len = static_cast<int32_t>(prompt.size());
        rq.namespace_id = 9;
        rq.salt_id = 4;
        rq.level = pr::kLevelCone;
        rq.chunk = kC;
        rq.disp = g_set.th;
        done(d.prompt_len);
    }
    void done(int32_t n) { // the donor has prefilled n rows
        d.prov = pr::Provenance{};
        for (int32_t p = 0; p < n; p += kC) {
            d.prov.observe_prefill_chunk(p, std::min(kC, d.prompt_len - p), d.prompt_len, kC, g_set.th);
        }
        d.prefill_done = d.seq_len = n;
    }
    pr::InflightChoice choose() const { return pr::choose_live_donor(rq, {d}, Model::no_cap); }
};

static void test_choice_attach_or_hold() {
    DonorFixture f;
    // Donor done (decoding): attach. keep_len stays inside the provenance and the shared tokens.
    f.d.seq_len += 300; // decode rows
    pr::InflightChoice c = f.choose();
    REQUIRE(c.action == pr::InflightAction::kAttach && c.slot_id == 3 && c.request_id == 77 && c.serial == 5);
    REQUIRE(c.plan.keep_len <= 60000 && c.plan.keep_len <= f.d.prov.relaxed_end && c.plan.keep_len % 128 == 0);
    REQUIRE(c.plan.replay_rows() < 3 * pr::kMinReplay);
    const int32_t best = c.plan.replay_start;
    // Donor not started, or one chunk in: wait for the same plan.
    for (int32_t n : {0, kC, 2 * kC}) {
        f.done(n);
        c = f.choose();
        REQUIRE(c.action == pr::InflightAction::kHold && c.plan.replay_start == best && c.donor_done == n);
    }
    // Its first replay chunk is still pending: its rows cannot be shared yet, only waited for.
    f.done(2 * kC);
    f.d.redirect_armed = true;
    REQUIRE(f.choose().action == pr::InflightAction::kHold);
}

static void test_choice_isolation_and_eligibility() {
    auto none = [](auto change) {
        for (int32_t n : {0, 60500}) { // would be a hold / an attach
            DonorFixture f;
            f.done(n);
            REQUIRE(f.choose().action != pr::InflightAction::kNone);
            change(f);
            REQUIRE(f.choose().action == pr::InflightAction::kNone);
        }
    };
    none([](DonorFixture& f) { f.rq.salt_id = 0; });       // cache_salt
    none([](DonorFixture& f) { f.d.salt_id = 8; });
    none([](DonorFixture& f) { f.rq.namespace_id = 10; }); // model / GLP vector
    none([](DonorFixture& f) { f.d.cancelled = true; });
    none([](DonorFixture& f) { f.d.faulted = true; });
    none([](DonorFixture& f) { f.d.waiting = true; });
    none([](DonorFixture& f) { f.d.no_reuse = true; });
    none([](DonorFixture& f) { f.d.slot_id = -1; });
    none([](DonorFixture& f) { f.rq.level = pr::kLevelOff; });
    none([](DonorFixture& f) { f.prompt[5000] ^= 1; });    // differs early
}

static void test_choice_thresholds() {
    // A shared prefix below 8,192 tokens is never used; the parked match must be beaten by 4,096.
    for (int shared : {4000, 8191}) {
        DonorFixture f;
        f.prompt = prompt_of(1, shared, 40000, 2);
        f.rq.prompt = f.prompt.data();
        f.rq.prompt_len = static_cast<int32_t>(f.prompt.size());
        REQUIRE(f.choose().action == pr::InflightAction::kNone);
    }
    DonorFixture f;
    f.prompt = prompt_of(1, 12000, 40000, 2);
    f.rq.prompt = f.prompt.data();
    f.rq.prompt_len = static_cast<int32_t>(f.prompt.size());
    REQUIRE(f.choose().action == pr::InflightAction::kAttach);

    DonorFixture g;
    const pr::Plan p = g.choose().plan;
    g.rq.parked_tokens = p.keep_len - pr::kMinInflightGainTokens;
    g.rq.parked_start = 1024;
    REQUIRE(g.choose().action == pr::InflightAction::kAttach);
    g.rq.parked_tokens += pr::kGranule;
    REQUIRE(g.choose().action == pr::InflightAction::kNone);
    // More tokens but no fewer rows to compute: not worth it.
    g.rq.parked_tokens = 0;
    g.rq.parked_start = p.replay_start;
    REQUIRE(g.choose().action == pr::InflightAction::kNone);

    // Waiting must gain 4,096 tokens over attaching now.
    DonorFixture h;
    h.prompt = prompt_of(1, 2 * kC + 1000, 20000, 2);
    h.rq.prompt = h.prompt.data();
    h.rq.prompt_len = static_cast<int32_t>(h.prompt.size());
    h.done(2 * kC); // 1,000 more shared tokens to come
    REQUIRE(h.choose().action == pr::InflightAction::kAttach);
}

static void test_choice_image_cap() {
    // Same tokens (placeholders), other picture: only the part before it may be reused.
    namespace pi = ds41::prefix_image;
    DonorFixture f;
    pi::ImageMark a{};
    a.start = 30000;
    a.len = 400;
    a.n_vit_h = a.n_vit_w = 20;
    a.id[0] = 1;
    pi::ImageMark b = a;
    b.id[0] = 2;
    auto with = [&](const pi::Marks& donor, const pi::Marks& prompt) {
        return pr::choose_live_donor(f.rq, {f.d}, [&](const pr::LiveDonor&, int32_t common) {
            return pi::reuse_cap(donor, prompt, common, kC, false).cap;
        });
    };
    REQUIRE(with({a}, {a}).plan.keep_len == f.choose().plan.keep_len);
    const pr::InflightChoice other = with({a}, {b});
    REQUIRE(other.action == pr::InflightAction::kAttach && other.plan.keep_len <= 30000);
    f.done(0);
    REQUIRE(with({a}, {b}).plan.keep_len <= 30000);
    a.start = b.start = 5000;
    REQUIRE(with({a}, {b}).action == pr::InflightAction::kNone);
}

static void test_choice_prefers_best_donor() {
    DonorFixture f;
    Tokens longer = prompt_of(1, 60000, 500, 1), shorter = prompt_of(1, 30000, 9000, 6);
    pr::LiveDonor a = f.d, b = f.d;
    a.tokens = shorter.data();
    a.prompt_len = static_cast<int32_t>(shorter.size());
    a.slot_id = 1;
    b.tokens = longer.data();
    b.slot_id = 2;
    REQUIRE(pr::choose_live_donor(f.rq, {a, b}, Model::no_cap).slot_id == 2);
    REQUIRE(pr::choose_live_donor(f.rq, {b, a}, Model::no_cap).slot_id == 2);
    a = b;
    a.slot_id = 1; // equal plans: the first (oldest) donor
    REQUIRE(pr::choose_live_donor(f.rq, {a, b}, Model::no_cap).slot_id == 1);
    REQUIRE(pr::choose_live_donor(f.rq, {}, Model::no_cap).action == pr::InflightAction::kNone);
}

// The hold target is what the donor really ends up with, whatever chunk it is at.
static void test_predicted_provenance_is_exact() {
    std::mt19937 rng(99u);
    int micro_forced = 0, micro_boundary = 0;
    for (int i = 0; i < 4000; ++i) {
        int32_t P = 1 + static_cast<int32_t>(rng() % 120000u);
        int32_t pos = 0, first = 0;
        bool forced = false;
        pr::Provenance pv{};
        if (P > 2000 && rng() % 4u == 0u) { // DS41_PREFIX_MICRO_CONT: 1..1,024 rows after a cold prompt end
            int32_t hit = P - 1 - static_cast<int32_t>(rng() % 1024u);
            if (rng() % 8u == 0u) { // from a chunk boundary: the only micro-continuation that is not forced
                hit = std::max(1, P / kC) * kC;
                P = hit + 1 + static_cast<int32_t>(rng() % 1024u);
            }
            for (int32_t at = 0; at < hit; at += kC) pv.observe_prefill_chunk(at, std::min(kC, hit - at), hit, kC, g_set.th);
            pv.adopt_checkpoint(hit);
            const auto g = pr::checkpoint_gate(0, hit, P, kC, pv, g_set.th, /*micro_cont_enabled=*/true);
            if (!g.allowed()) continue;
            REQUIRE(g.micro);
            pos = hit;
            first = g.first_chunk;
            forced = g.force_prefill_class;
            REQUIRE(forced == (hit % kC != 0));
            ++(forced ? micro_forced : micro_boundary);
        } else if (P > 12000 && rng() % 2u) { // a resume child: starts anywhere, first chunk ends on a boundary
            pos = static_cast<int32_t>(rng() % static_cast<uint32_t>(P - 5100)) / 128 * 128;
            first = std::min(P, (pos / kC + 1) * kC) - pos;
            pv.relaxed_end = pos;
            pv.strict_frozen = true;
        }
        std::vector<pr::Provenance> predicted{pr::predict_prompt_provenance(pv, pos, first, P, kC, g_set.th, forced)};
        while (pos < P) {
            const auto plan = plan_interleaved_prefill({{1, P - pos, P, 0}}, kC, 256);
            const int32_t m = first > 0 ? std::min(first, plan[0].chunk_tokens) : plan[0].chunk_tokens;
            pv.observe_prefill_chunk(pos, m, P, kC, g_set.th, forced);
            pos += m;
            first = 0;
            forced = false;
            predicted.push_back(pr::predict_prompt_provenance(pv, pos, 0, P, kC, g_set.th));
        }
        for (const pr::Provenance& p : predicted) {
            REQUIRE(p.relaxed_end == pv.relaxed_end && p.strict_end == pv.strict_end);
        }
    }
    REQUIRE(micro_forced > 200 && micro_boundary > 20);
    // A leader that continues a parked prompt of 8,100 tokens by 600 rows: only with that chunk are
    // there 8,192 tokens to share, and only a forced chunk counts for them.
    DonorFixture f;
    f.donor = prompt_of(1, 8700, 0, 1);
    f.prompt = prompt_of(1, 8700, 20000, 2);
    f.d.tokens = f.donor.data();
    f.d.prompt_len = 8700;
    f.rq.prompt = f.prompt.data();
    f.rq.prompt_len = static_cast<int32_t>(f.prompt.size());
    f.d.prov = pr::Provenance{};
    f.d.prov.observe_prefill_chunk(0, 8100, 8100, kC, g_set.th);
    f.d.prov.adopt_checkpoint(8100);
    f.d.prefill_done = f.d.seq_len = 8100;
    f.d.first_chunk = 600;
    REQUIRE(f.choose().action == pr::InflightAction::kNone);
    f.d.first_forced = true;
    const pr::InflightChoice c = f.choose();
    REQUIRE(c.action == pr::InflightAction::kHold && c.plan.keep_len == 8576);
}

// ---------------------------------------------------------------------------
// Hold state machine
// ---------------------------------------------------------------------------
static void test_hold_state_machine() {
    pr::InflightHold h{};
    REQUIRE(!h.active());
    h = {7, 3, kC, 4 * kC};
    REQUIRE(h.active());
    REQUIRE(!pr::hold_needs_plan(h, true, 3, false, false, kC));    // nothing new
    REQUIRE(pr::hold_needs_plan(h, true, 3, false, false, 2 * kC)); // a chunk completed
    REQUIRE(pr::hold_needs_plan(h, false, 0, false, false, 0));     // the leader left
    REQUIRE(pr::hold_needs_plan(h, true, 4, false, false, kC));     // its id was reused
    REQUIRE(pr::hold_needs_plan(h, true, 3, true, false, kC));      // cancelled or faulted
    REQUIRE(!pr::hold_needs_plan(h, true, 3, true, true, kC));      // ... but its chunk still has to end
    REQUIRE(pr::hold_needs_plan(h, false, 0, true, true, kC));

    auto resolve = [](bool again, pr::InflightAction a, bool transport, bool commit, std::string* trace) {
        pr::InflightChoice c{};
        c.action = a;
        return pr::resolve_hold(
            again, [&]() { *trace += 'p'; return c; }, [&](const pr::InflightChoice&) { *trace += 'h'; },
            [&](const pr::InflightChoice&, bool* ok) { *trace += 'a'; *ok = commit; return transport; },
            [&]() { *trace += 'r'; });
    };
    struct Case { bool again; pr::InflightAction action; bool transport, commit; pr::HoldOutcome out; const char* trace; };
    const Case cases[] = {
        {false, pr::InflightAction::kAttach, true, true, pr::HoldOutcome::kHeld, ""},
        {true, pr::InflightAction::kHold, true, true, pr::HoldOutcome::kHeld, "ph"},
        {true, pr::InflightAction::kAttach, true, true, pr::HoldOutcome::kAttached, "pa"},
        {true, pr::InflightAction::kAttach, true, false, pr::HoldOutcome::kReleased, "par"}, // clean rollback
        {true, pr::InflightAction::kAttach, false, false, pr::HoldOutcome::kFatal, "pa"},    // never released
        {true, pr::InflightAction::kNone, true, true, pr::HoldOutcome::kReleased, "pr"},
    };
    for (const Case& c : cases) {
        std::string trace;
        REQUIRE(resolve(c.again, c.action, c.transport, c.commit, &trace) == c.out);
        REQUIRE(trace == c.trace);
    }
}

// ---------------------------------------------------------------------------
// Engine model: scenarios
// ---------------------------------------------------------------------------
static constexpr int kPages = 16000;

// Case A: the leader has the prefix already and is decoding.
static void test_case_a_attach_to_decoding_leader() {
    Model m(4, 8, kPages);
    REQUIRE(m.submit(1, prompt_of(1, 60000, 500, 1), 40));
    while (m.reqs.at(1).prefilling()) m.step();
    for (int i = 0; i < 5; ++i) m.step();
    REQUIRE(m.reqs.at(1).generated >= 5);
    REQUIRE(m.submit(2, prompt_of(1, 60000, 900, 2), 40));
    const Req& f = m.reqs.at(2);
    REQUIRE(!f.hold.active() && m.holds == 0 && m.attaches == 1 && f.live_donor == m.reqs.at(1).serial);
    REQUIRE(f.reused > 50000);
    REQUIRE(m.ranks[0].shares.refs(m.ranks[0].at(f.slot).table[0]) == 1);
    m.run(); // cold equality is checked after each prefill and at each finish
    REQUIRE(m.done.at(2).rows == 60900 - m.done.at(2).reused && m.done.at(2).rows < 3 * pr::kMinReplay);
    m.require_no_leak();
}

// Case B: the leader is still prefilling; the follower waits, computes nothing, then attaches.
static void test_case_b_hold_then_attach() {
    for (int slice_steps : {1, 3}) {
        Model m(4, 8, kPages);
        m.slice_steps = slice_steps;
        REQUIRE(m.submit(1, prompt_of(1, 100000, 700, 1)));
        m.step();
        REQUIRE(m.submit(2, prompt_of(1, 100000, 900, 2)));
        REQUIRE(m.reqs.at(2).hold.active() && m.reqs.at(2).hold.leader_id == 1);
        const int32_t keep = m.reqs.at(2).hold.keep_len;
        while (m.reqs.at(2).hold.active()) {
            REQUIRE(m.prov[static_cast<size_t>(m.reqs.at(1).slot)].relaxed_end <= keep);
            m.step();
        }
        // Attached at the first command boundary where the leader had it, before its own last chunk.
        REQUIRE(m.attaches == 1 && m.releases == 0);
        REQUIRE(m.prov[static_cast<size_t>(m.reqs.at(1).slot)].relaxed_end >= keep);
        REQUIRE(m.reqs.at(1).prefilling() || m.reqs.at(1).generated <= 1);
        m.run();
        REQUIRE(m.done.at(1).rows == 100700);
        REQUIRE(m.done.at(2).rows == 100900 - m.done.at(2).reused && m.done.at(2).rows < 2 * pr::kMinReplay);
        m.require_no_leak();
    }
}

// Many agents at once: the shared prefix is computed once.
static void test_burst_is_single_flight() {
    for (int n : {4, 12, 16}) {
        int64_t rows[2];
        int last_ttft[2];
        for (int on = 0; on <= 1; ++on) {
            Model m(2, 20, 30000);
            m.inflight = on != 0;
            for (int i = 0; i < n; ++i) REQUIRE(m.submit(static_cast<uint64_t>(100 + i), prompt_of(3, 100000, 300 + 50 * i, i)));
            REQUIRE(m.holds == (on ? n - 1 : 0));
            m.run();
            rows[on] = m.rows;
            last_ttft[on] = 0;
            for (auto& [_, r] : m.done) last_ttft[on] = std::max(last_ttft[on], r.ttft_chunk);
            REQUIRE(static_cast<int>(m.done.size()) == n && m.releases == 0);
            REQUIRE(m.attaches == (on ? n - 1 : 0));
            m.require_no_leak();
        }
        REQUIRE(rows[1] < 101000 + static_cast<int64_t>(n) * 2 * pr::kMinReplay);
        std::printf("  %2d agents x 100K shared: %lld prompt rows cold, %lld shared (%.1fx); last prompt done after %d / %d chunks\n",
                    n, static_cast<long long>(rows[0]), static_cast<long long>(rows[1]),
                    static_cast<double>(rows[0]) / static_cast<double>(rows[1]), last_ttft[0], last_ttft[1]);
    }
}

// Unrelated shorter prompts wait beside the leader. With shortest-first order the leader still runs
// first, because the follower waits for it; the follower's short replay is next. Nobody starves.
static void test_leader_goes_first() {
    for (int slice_steps : {1, 3}) {
        Model m(2, 10, kPages);
        m.slice_steps = slice_steps;
        REQUIRE(m.submit(1, prompt_of(1, 100000, 700, 1)));
        for (int i = 2; i <= 6; ++i) REQUIRE(m.submit(static_cast<uint64_t>(i), prompt_of(10 + i, 30000, 100 * i, i)));
        REQUIRE(m.submit(7, prompt_of(1, 100000, 900, 7)));
        REQUIRE(m.reqs.at(7).hold.active() && m.holds == 1);
        m.run();
        REQUIRE(m.done.size() == 7u && m.attaches == 1);
        const Req& f = m.done.at(7);
        const int leader_chunks = (f.reused + kC - 1) / kC + (f.reused % kC == 0 ? 1 : 0);
        if (g_set.order.srtf) {
            // Two replay chunks, after the leader's own last chunk if that is shorter.
            REQUIRE(f.attach_chunk <= leader_chunks + 1 && f.ttft_chunk <= f.attach_chunk + 3);
            for (uint64_t id = 2; id <= 6; ++id) REQUIRE(m.done.at(id).ttft_chunk > f.ttft_chunk);
        } else {
            REQUIRE(f.attach_chunk > leader_chunks + 5); // the others take turns with the leader
        }
        std::printf("  leader beside 5 shorter prompts (%s): follower resumes after %d chunks, its prompt is done after %d of %d\n",
                    g_set.name, f.attach_chunk, f.ttft_chunk, m.chunks);
        m.require_no_leak();
    }
}

// The leader is cancelled: its finished chunks may still be used (cancel park), otherwise the first
// follower prefills cold and the others wait for that one.
static void test_leader_cancel_mid_prefill() {
    for (int slice_steps : {1, 3}) {
        for (int cancel_park = 0; cancel_park <= 1; ++cancel_park) {
            for (int steps : {0, 1, 2, 4, 5}) {
                Model m(4, 8, kPages);
                m.slice_steps = slice_steps;
                m.cancel_park = cancel_park != 0;
                REQUIRE(m.submit(1, prompt_of(1, 100000, 700, 1)));
                for (int i = 2; i <= 4; ++i) REQUIRE(m.submit(static_cast<uint64_t>(i), prompt_of(1, 100000, 700 + i, i)));
                REQUIRE(m.holds == 3);
                for (int i = 0; i < steps; ++i) m.step();
                m.cancel(1);
                const bool suspended = m.slice_id == 1u;
                m.step();
                if (suspended) { // the hold stays while the cancelled leader's chunk still has to finish
                    REQUIRE(m.reqs.count(1) == 1u && m.reqs.at(2).hold.leader_id == 1u && m.reqs.at(2).hold.active());
                    while (m.reqs.count(1)) m.step();
                }
                REQUIRE(m.reqs.count(1) == 0u);
                // Exactly one of them runs, the others wait for it.
                REQUIRE(!m.reqs.at(2).hold.active());
                REQUIRE(m.reqs.at(3).hold.active() && m.reqs.at(3).hold.leader_id == 2u);
                REQUIRE(m.reqs.at(4).hold.active() && m.reqs.at(4).hold.leader_id == 2u);
                m.run();
                REQUIRE(m.done.size() == 3u);
                REQUIRE(m.done.at(3).rows < 2 * pr::kMinReplay && m.done.at(4).rows < 2 * pr::kMinReplay);
                if (!cancel_park) REQUIRE(m.done.at(2).rows == 100702);
                if (cancel_park && steps >= 4 && slice_steps == 1) REQUIRE(m.done.at(2).rows < 100702 - 2 * kC);
                m.require_no_leak();
            }
        }
    }
}

// A leader with a numerical fault is reset, never reused.
static void test_leader_fault_mid_prefill() {
    for (int slice_steps : {1, 2}) {
        for (int steps : {0, 1, 3}) {
            Model m(4, 8, kPages);
            m.slice_steps = slice_steps;
            REQUIRE(m.submit(1, prompt_of(1, 80000, 700, 1)));
            REQUIRE(m.submit(2, prompt_of(1, 80000, 800, 2)));
            REQUIRE(m.submit(3, prompt_of(1, 80000, 900, 3)));
            for (int i = 0; i < steps; ++i) m.step();
            m.fault(1);
            while (m.reqs.count(1)) m.step();
            REQUIRE(m.parked.parked_count() == 0u);
            REQUIRE(m.releases == 1 && !m.reqs.at(2).hold.active() && m.reqs.at(3).hold.leader_id == 2u);
            m.run();
            REQUIRE(m.done.at(2).rows == 80800 && m.done.at(3).rows < 2 * pr::kMinReplay);
            m.require_no_leak();
        }
    }
}

// The leader goes away after the follower attached: the follower's pages stay.
static void test_leader_gone_after_attach() {
    for (int how = 0; how < 4; ++how) {
        Model m(4, 8, kPages);
        REQUIRE(m.submit(1, prompt_of(1, 60000, 20000, 1), 50));
        for (int i = 0; i < 4; ++i) m.step(); // 65,536 rows: past the shared part, still prefilling
        REQUIRE(m.reqs.at(1).prefilling());
        REQUIRE(m.submit(2, prompt_of(1, 60000, 30000, 2), 6));
        REQUIRE(!m.reqs.at(2).hold.active() && m.attaches == 1);
        const int leader_slot = m.reqs.at(1).slot;
        if (how == 0) m.fault(1);                                // slot reset on every rank
        if (how == 1) m.cancel(1);                               // parked, evicted below
        if (how == 2) m.reqs.at(1).max_tokens = 1;               // finishes first, parks, evicted below
        if (how == 3) { m.cancel_park = false; m.cancel(1); }    // slot reset
        while (m.reqs.count(1)) m.step();
        if (m.parked.is_parked(leader_slot)) m.evict(leader_slot);
        REQUIRE(m.ranks[0].at(leader_slot).table.empty());
        m.run();
        REQUIRE(m.done.at(2).reused > 50000);
        m.require_no_leak();
    }
}

// The leader ends before the shared part is complete for the follower, or parks: attach to its
// parked slot, or prefill cold.
static void test_leader_finishes_while_held() {
    // Prompts differ only after the leader's whole prompt: the leader finishes with one token.
    Model m(4, 8, kPages);
    Tokens lead = prompt_of(1, 50000, 0, 1);
    REQUIRE(m.submit(1, lead, 1));
    REQUIRE(m.submit(2, prompt_of(1, 50000, 6000, 2)));
    REQUIRE(m.reqs.at(2).hold.active());
    m.run();
    REQUIRE(m.done.at(2).reused > 40000);
    m.require_no_leak();

    // Identical prompts.
    Model s(4, 8, kPages);
    REQUIRE(s.submit(1, lead, 1));
    REQUIRE(s.submit(2, lead, 1));
    s.run();
    REQUIRE(s.done.at(2).reused > 0);
    s.require_no_leak();

    // Parked leader evicted before the follower is planned again: cold, no stale reference.
    Model e(4, 8, kPages);
    REQUIRE(e.submit(1, prompt_of(1, 50000, 0, 1), 1));
    e.step();
    REQUIRE(e.submit(2, prompt_of(1, 50000, 6000, 2)));
    REQUIRE(e.reqs.at(2).hold.active());
    e.cancel(1);
    e.finish(1);
    REQUIRE(e.parked.parked_count() == 1u);
    e.evict(e.parked.select_lru_evict_slot());
    e.step();
    REQUIRE(e.releases == 1 && !e.reqs.at(2).hold.active());
    e.run();
    REQUIRE(e.done.at(2).rows == 56000);
    e.require_no_leak();
}

static void test_cancelled_follower() {
    Model m(4, 8, kPages);
    REQUIRE(m.submit(1, prompt_of(1, 80000, 700, 1)));
    REQUIRE(m.submit(2, prompt_of(1, 80000, 800, 2)));
    REQUIRE(m.submit(3, prompt_of(1, 80000, 900, 3)));
    m.step();
    m.cancel(2); // held: nothing to park
    m.step();
    REQUIRE(m.reqs.count(2) == 0u && m.parked.parked_count() == 0u);
    while (m.reqs.at(3).hold.active()) m.step();
    m.cancel(3); // attached a moment ago
    m.run();
    REQUIRE(m.done.size() == 1u);
    m.require_no_leak();
}

// One rank cannot apply the attach: every rank rolls back, the follower prefills cold and the
// donor is not asked again.
static void test_voted_down_attach() {
    for (int how : {1, 2}) {
        for (int rank : {0, 3}) {
            for (int held = 0; held <= 1; ++held) {
                Model m(4, 8, kPages);
                REQUIRE(m.submit(1, prompt_of(1, 60000, 700, 1), 30));
                if (!held) while (m.reqs.at(1).prefilling()) m.step();
                m.fail_rank = rank;
                m.fail_how = how;
                REQUIRE(m.submit(2, prompt_of(1, 60000, 800, 2), 30));
                REQUIRE(m.reqs.at(2).hold.active() == (held != 0));
                while (m.rollbacks == 0) m.step();
                REQUIRE(m.rollbacks == 1 && m.attaches == 0 && m.reqs.at(1).refused);
                REQUIRE(!m.reqs.at(2).hold.active() && m.reqs.at(2).reused == 0);
                // A third request does not use the refused donor, but may use the second one.
                REQUIRE(m.submit(3, prompt_of(1, 60000, 900, 3), 30));
                REQUIRE(m.reqs.at(3).hold.leader_id == 2u);
                m.run();
                REQUIRE(m.done.at(2).rows == 60800 && m.done.at(3).rows < 3 * pr::kMinReplay);
                m.require_no_leak();
            }
        }
    }
}

static void test_isolation_in_the_engine() {
    Model m(4, 8, kPages);
    const Tokens p = prompt_of(1, 50000, 100, 1);
    REQUIRE(m.submit(1, p, 4, /*salt=*/0, /*ns=*/1));
    REQUIRE(m.submit(2, p, 4, /*salt=*/11, /*ns=*/1));
    REQUIRE(m.submit(3, p, 4, /*salt=*/12, /*ns=*/1));
    REQUIRE(m.submit(4, p, 4, /*salt=*/0, /*ns=*/2));
    REQUIRE(m.holds == 0 && m.attaches == 0);
    REQUIRE(m.submit(5, prompt_of(1, 50000, 200, 5), 4, /*salt=*/11, /*ns=*/1));
    REQUIRE(m.reqs.at(5).hold.leader_id == 2u); // same salt only
    m.run();
    for (uint64_t id : {1u, 2u, 3u, 4u}) REQUIRE(m.done.at(id).rows == 50100);
    REQUIRE(m.done.at(5).live_donor == m.done.at(2).serial);
    m.require_no_leak();
}

// DS41_PREFIX_INFLIGHT_SHARE=0 and unrelated prompts: scheduling as without the feature.
static void test_opt_out_and_unrelated_prompts() {
    for (int level : {0, 2}) {
        for (int on = 0; on <= 1; ++on) {
            if (level == 2 && on) continue;
            Model m(2, 8, kPages);
            m.level = level;
            m.inflight = on != 0;
            for (int i = 1; i <= 4; ++i) REQUIRE(m.submit(static_cast<uint64_t>(i), prompt_of(1, 40000, 100 * i, i)));
            REQUIRE(m.holds == 0 && m.attaches == 0);
            m.run();
            for (auto& [id, r] : m.done) REQUIRE(r.rows == 40000 + 100 * static_cast<int>(id) && r.reused == 0);
            m.require_no_leak();
        }
    }
    std::vector<int> ttft[2];
    for (int on = 0; on <= 1; ++on) {
        Model m(2, 8, kPages);
        m.inflight = on != 0;
        for (int i = 1; i <= 4; ++i) REQUIRE(m.submit(static_cast<uint64_t>(i), prompt_of(10 + i, 30000, 100 * i, i)));
        m.run();
        REQUIRE(m.holds == 0 && m.attaches == 0);
        for (auto& [_, r] : m.done) ttft[on].push_back(r.ttft_chunk);
        m.require_no_leak();
    }
    REQUIRE(ttft[0] == ttft[1]);
}

// A parked donor is kept unless a live one is clearly better.
static void test_parked_match_versus_live_donor() {
    for (int live_shared : {42000, 80000}) {
        Model m(2, 8, kPages);
        REQUIRE(m.submit(1, prompt_of(1, 40000, 300, 1), 1));
        m.run();
        REQUIRE(m.parked.parked_count() == 1u);
        REQUIRE(m.submit(2, prompt_of(1, live_shared, 20000, 2), 60));
        while (m.reqs.at(2).prefilling()) m.step();
        REQUIRE(m.submit(3, prompt_of(1, 100000, 300, 3), 4));
        REQUIRE((m.reqs.at(3).live_donor != 0u) == (live_shared == 80000));
        REQUIRE(m.reqs.at(3).reused > 0);
        m.run();
        m.require_no_leak();
    }
}

// Followers whose prefixes branch at different points of the leader's prompt.
static void test_tree_of_prefixes() {
    Model m(4, 12, kPages);
    REQUIRE(m.submit(1, prompt_of(1, 90000, 500, 1), 20));
    int i = 2;
    for (int shared : {9000, 20000, 45000, 70000, 90000}) {
        REQUIRE(m.submit(static_cast<uint64_t>(i), prompt_of(1, shared, 9000, i), 20));
        ++i;
    }
    m.run();
    REQUIRE(m.done.size() == 6u && m.attaches == 5);
    int32_t prev = 0;
    for (uint64_t id = 2; id <= 6; ++id) {
        REQUIRE(m.done.at(id).reused > prev);
        prev = m.done.at(id).reused;
    }
    m.require_no_leak();
}

// Random arrivals, cancels, faults, evictions, refused votes, slices and namespaces.
static void test_fuzz() {
    std::mt19937 rng(20261221u);
    int64_t cold = 0, computed = 0;
    int holds = 0, attaches = 0, releases = 0, rollbacks = 0, finished = 0;
    for (int round = 0; round < 60; ++round) {
        Model m(2, 6 + static_cast<int>(rng() % 6u), 14000);
        m.slice_steps = 1 + static_cast<int>(rng() % 3u);
        m.cancel_park = rng() % 4u != 0u;
        m.level = rng() % 5u == 0u ? pr::kLevelStrict : pr::kLevelCone;
        uint64_t next = 1;
        for (int op = 0; op < 60; ++op) {
            const uint32_t k = rng() % 100u;
            std::vector<uint64_t> live;
            for (auto& [id, _] : m.reqs) live.push_back(id);
            if (k < 30u && next <= 14u) {
                const int shared = 2000 + static_cast<int>(rng() % 50000u);
                const int own = 1 + static_cast<int>(rng() % (rng() % 2u ? 400u : 20000u));
                // Request ids are not in admission order.
                const uint64_t id = next % 2u ? next : 1000u - next;
                Tokens p = prompt_of(static_cast<int>(rng() % 2u), shared, own, static_cast<int>(rng() % 40u));
                (void)m.submit(id, std::move(p), 1 + static_cast<int>(rng() % 12u), rng() % 5u == 0u ? 9u : 0u);
                ++next;
            } else if (k < 36u && !live.empty()) {
                m.cancel(live[rng() % live.size()]);
            } else if (k < 39u && !live.empty()) {
                m.fault(live[rng() % live.size()]);
            } else if (k < 42u && m.parked.parked_count() > 0u) {
                m.evict(m.parked.select_lru_evict_slot());
            } else if (k < 45u) {
                m.fail_rank = static_cast<int>(rng() % 2u);
                m.fail_how = 1 + static_cast<int>(rng() % 2u);
            } else {
                m.step();
            }
        }
        m.run();
        for (auto& [_, r] : m.done) {
            REQUIRE(r.rows == static_cast<int>(r.prompt.size()) - r.reused);
            cold += static_cast<int64_t>(r.prompt.size());
            computed += r.rows;
            ++finished;
        }
        holds += m.holds;
        attaches += m.attaches;
        releases += m.releases;
        rollbacks += m.rollbacks;
        m.require_no_leak();
    }
    REQUIRE(holds > 50 && attaches > 50 && releases > 5 && rollbacks > 3);
    std::printf("  fuzz: %d requests equal to cold on every rank (%d holds, %d live attaches, %d releases, %d rollbacks), "
                "%lld of %lld prompt rows computed\n",
                finished, holds, attaches, releases, rollbacks, static_cast<long long>(computed), static_cast<long long>(cold));
}

int main() {
    test_env_and_startup_agreement();
    test_hold_state_machine();
    unsetenv("DS41_PREFIX_CLASS_MIN_M");
    unsetenv("DS41_PREFILL_SRTF");
    const Setting settings[] = {
        {"4,096-row class, round-robin", {}, {}},
        {"shipped", pr::with_class_min({}, pr::class_min_override_from_env()), PrefillOrder::from_env()},
    };
    REQUIRE(settings[1].order.srtf && pr::class_min_rows(kC, settings[1].th) == pr::kDefaultClassMinRows);
    for (const Setting& s : settings) {
        g_set = s;
        std::printf("%s\n", s.name);
        test_choice_attach_or_hold();
        test_choice_isolation_and_eligibility();
        test_choice_thresholds();
        test_choice_image_cap();
        test_choice_prefers_best_donor();
        test_predicted_provenance_is_exact();
        test_case_a_attach_to_decoding_leader();
        test_case_b_hold_then_attach();
        test_burst_is_single_flight();
        test_leader_goes_first();
        test_leader_cancel_mid_prefill();
        test_leader_fault_mid_prefill();
        test_leader_gone_after_attach();
        test_leader_finishes_while_held();
        test_cancelled_follower();
        test_voted_down_attach();
        test_isolation_in_the_engine();
        test_opt_out_and_unrelated_prompts();
        test_parked_match_versus_live_donor();
        test_tree_of_prefixes();
        test_fuzz();
    }
    std::printf("test_prefix_inflight_host: OK\n");
    return 0;
}
