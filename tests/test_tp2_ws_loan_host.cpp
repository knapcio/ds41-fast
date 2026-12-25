// ============================================================================
// tests/test_tp2_ws_loan_host.cpp: prefill workspace as expert slots during decode (DS41_TP2_WS_LOAN)
//   1. Switches, the tails behind the heads of the scratch buffers, the shares of the layers, who owns the memory
//   2. The arena: what is lent never overlaps a buffer of a pass with few rows
//   3. The directories of two ranks through many loans: same state, no expert twice, the busy experts stay
//   4. The running NVMe proxy: experts are read into loan slots, move home, and the tables follow
// ============================================================================

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_longctx_decode.hpp"
#include "ds41_scratch_arena.hpp"
#include "ds41_tp2_ws_loan.hpp"
#include "tp2_sim_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace tp2_sim;
namespace ws = ds41::tp2_ws;
namespace ar = ds41::scratch_arena;

void test_plan() {
    ws::Mode m = ws::Mode::On;
    CHECK(ws::parse_mode(nullptr, m) && m == ws::Mode::On && ws::parse_mode("", m) && m == ws::Mode::On);
    CHECK(ws::parse_mode("0", m) && m == ws::Mode::Off && ws::parse_mode("1", m) && m == ws::Mode::On);
    CHECK(ws::parse_mode("2", m) && m == ws::Mode::Check);
    for (const char* bad : {"3", "-1", "on", "11"}) CHECK(!ws::parse_mode(bad, m) && m == ws::Mode::Off);
    int rows = 0;
    CHECK(ws::parse_head_rows(nullptr, rows) && rows == ws::kHeadRows && ws::parse_head_rows("", rows) && rows == ws::kHeadRows);
    CHECK(ws::parse_head_rows("640", rows) && rows == 640 && ws::parse_head_rows("1152", rows) && rows == 1152);
    for (const char* bad : {"0", "639", "1153", "-640", "1152x", "x", "99999999999999999999"}) {
        CHECK(!ws::parse_head_rows(bad, rows) && rows == ws::kHeadRows);
    }
    const auto same = [](const std::vector<ws::Span>& a, const std::vector<ws::Span>& b) {
        return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const ws::Span& x, const ws::Span& y) {
            return x.begin == y.begin && x.end == y.end;
        });
    };
    CHECK(same(ws::gaps(100u, {}), {{0u, 100u}}));
    CHECK(same(ws::gaps(100u, {{40u, 60u}, {0u, 10u}, {50u, 55u}, {20u, 20u}}), {{10u, 40u}, {60u, 100u}}));
    CHECK(same(ws::gaps(100u, {{0u, 30u}, {90u, 120u}}), {{30u, 90u}}) && ws::gaps(100u, {{0u, 100u}}).empty());

    const auto cut = [](uintptr_t lo, uintptr_t hi, uint32_t n, uintptr_t first) {
        const ws::Region r = ws::slots_in(lo, hi, 8192u);
        return r.slots == n && (n == 0u || r.first == first);
    };
    CHECK(cut(1u, 4096u + 3u * 8192u, 3u, 4096u) && cut(4096u, 5u * 8192u + 100u, 4u, 8192u));
    CHECK(cut(4096u, 4096u + 8191u, 0u, 0u) && cut(5000u, 5001u, 0u, 0u));

    const std::array<uint32_t, 4> base{10u, 20u, 30u, 383u}, target{14u, 20u, 29u, 384u};
    CHECK((ws::split_loan(base, target, 5u, 384u) == std::array<uint32_t, 4>{4u, 0u, 0u, 1u}));
    CHECK((ws::split_loan(base, target, 3u, 384u) == std::array<uint32_t, 4>{3u, 0u, 0u, 0u}));
    CHECK((ws::split_loan(base, target, 9u, 384u) == std::array<uint32_t, 4>{6u, 1u, 1u, 1u}));

    // Lent after two small passes. A larger one takes all of it back, and nothing is lent while it runs or waits.
    ws::Owner o;
    const auto small = [&](bool parked = false) { return o.next(ws::kHeadRows, parked); };
    CHECK(!o.lent && small() == ws::Step::Keep && o.next(ws::kHeadRows + 1, false) == ws::Step::Keep && small() == ws::Step::Keep);
    CHECK(small() == ws::Step::Lend && o.lent && small() == ws::Step::Keep);
    CHECK(o.next(ws::kHeadRows + 1, false) == ws::Step::TakeBack && !o.lent);
    CHECK(o.next(ws::kAllRows, false) == ws::Step::Keep && small() == ws::Step::Keep && small() == ws::Step::Lend);
    // A sliced prefill of 2,048 rows with decode steps in between: parked first, then its next part, then done.
    CHECK(o.next(2048, false) == ws::Step::TakeBack);
    o.large = 1;
    for (int i = 0; i < 5; ++i) CHECK(small(/*parked=*/true) == ws::Step::Keep && !o.lent);
    for (int i = 0; i < 5; ++i) CHECK(small() == ws::Step::Keep && !o.lent);
    o.large = 0;
    for (int i = 0; i < 5; ++i) CHECK(small(/*parked=*/true) == ws::Step::Keep && !o.lent);
    CHECK(small() == ws::Step::Keep && small() == ws::Step::Lend);

    // Longer heads on one node: 1,152 rows leave the loan alone and one row more takes it back. Split and sliced prefill
    // and the resume of a prefix take it back whatever their rows are.
    ws::Owner wide;
    CHECK(wide.head_rows == ws::kHeadRows);
    wide.head_rows = 1152;
    CHECK(wide.next(1152, false) == ws::Step::Keep && wide.next(1152, false) == ws::Step::Lend && wide.lent);
    for (const int n : {1, 640, 641, 1025, 1152}) CHECK(wide.next(ws::claim_rows(n, false, false), false) == ws::Step::Keep && wide.lent);
    for (const int n : {ws::claim_rows(1153, false, false), ws::claim_rows(1152, false, true), ws::claim_rows(641, true, false), ws::kAllRows}) {
        CHECK(wide.next(n, false) == ws::Step::TakeBack && !wide.lent);
        CHECK(wide.next(1152, false) == ws::Step::Keep && wide.next(1, false) == ws::Step::Lend);
    }
    // While a sliced chunk is parked or a large pass runs, a pass with 1,152 rows gets nothing either.
    CHECK(wide.next(ws::claim_rows(1100, false, true), false) == ws::Step::TakeBack);
    for (int i = 0; i < 5; ++i) CHECK(wide.next(1152, /*parked=*/true) == ws::Step::Keep && !wide.lent);
    wide.large = 1;
    for (int i = 0; i < 5; ++i) CHECK(wide.next(1152, false) == ws::Step::Keep && !wide.lent);

    // Two buffers of 20,000 and 300 rows. No slot reaches into the first rows or behind the end.
    for (const int head : {ws::kHeadRows, 1024, ws::kMaxHeadRows}) {
        std::vector<ws::Span> tails;
        constexpr size_t kRow = 1024u, kAt = 1u << 20;
        const size_t keep = static_cast<size_t>(head + ws::kPadRows);
        ws::add_tail(tails, kAt, 20000u, kRow, head);
        ws::add_tail(tails, 1u << 30, 300u, kRow, head);
        CHECK(tails.size() == 1u);
        for (const uint64_t stride : {uint64_t{65536}, uint64_t{1000 * 4096}, uint64_t{40u << 20}}) {
            const auto regions = ws::cut_slots(tails, stride);
            const uint32_t n = ws::count_slots(regions);
            CHECK(n == (20000u - keep) * kRow / stride && regions.size() == (n > 0u ? 1u : 0u));
            for (const ws::Region& g : regions) {
                CHECK(g.first % ws::kSlotAlign == 0u && g.first >= kAt + keep * kRow && g.first + n * stride <= kAt + 20000u * kRow);
            }
        }
    }

    // One vote for the form of the slots and for the loan. A rank without slots to lend, or another pool mode, votes 0.
    const uint64_t a = ws::slot_vote(true, 377u, 361u), b = ws::slot_vote(false, 380u, 360u), none = ws::slot_vote(true, 0u, 0u);
    const auto both = [](uint64_t x, uint64_t y) { return std::array<uint64_t, 2>{x, y}; };
    CHECK(none == 1ULL && ws::slot_vote(false, 0u, 0u) == 0ULL && ws::slot_vote(true, 70000u, 0u) == ((0xFFFFULL << 16) | 1ULL));
    CHECK(ws::loan_slots_agreed(true, a, 2, both(a, b).data()) == 377u && ws::loan_slots_agreed(false, b, 2, both(a, b).data()) == 360u);
    CHECK(ws::loan_slots_agreed(true, a, 2, both(a, none).data()) == 0u && ws::loan_slots_agreed(false, b, 2, both(none, b).data()) == 0u);
    CHECK(ws::loan_slots_agreed(true, a, 1, nullptr) == 377u && ws::loan_slots_agreed(true, a, 2, nullptr) == 0u);

    // DS41_TP2_AVG_CAP=auto on one rank only is found, and the bit does not change the other parts of the vote.
    const uint64_t v = ws::slot_vote(true, 377u, 361u, true);
    CHECK(!ws::auto_cap_agreed(a, 2, both(a, v).data()) && !ws::auto_cap_agreed(v, 2, both(a, v).data()));
    CHECK(ws::auto_cap_agreed(v, 2, both(v, v).data()) && ws::auto_cap_agreed(a, 2, both(a, b).data()) && ws::auto_cap_agreed(v, 1, nullptr));
    CHECK(ws::loan_slots_agreed(true, v, 2, both(v, a).data()) == 377u && (v & 1ULL) == 1ULL);

    // The large prefill banks need the vote of every rank, and that bit does not change the rest either.
    const uint64_t big = ws::slot_vote(true, 377u, 361u, true, true);
    CHECK(ws::large_banks_agreed(2, both(big, big).data()) && !ws::large_banks_agreed(2, both(big, v).data()) &&
          !ws::large_banks_agreed(2, both(v, big).data()) && !ws::large_banks_agreed(2, both(v, v).data()) && !ws::large_banks_agreed(2, nullptr));
    CHECK(ws::auto_cap_agreed(big, 2, both(big, v).data()) && ws::loan_slots_agreed(true, big, 2, both(big, v).data()) == 377u && (big & 1ULL) == 1ULL);
}

void test_arena() {
    const auto no_alloc = [](auto**, size_t, const char*) { return false; };
    const auto measure = [&](const ar::RuntimeScratchDims& d, std::vector<std::pair<size_t, size_t>>& spans) {
        ar::ScratchArena a{};
        a.spans = &spans;
        ar::RuntimeScratchPtrs<uint16_t, ds41::longctx::PackedIndexQuery> p{};
        CHECK(ar::bind_runtime_scratch_arena(a, d, p, no_alloc));
        return a.peak;
    };
    // The layouts of four nodes, and those of one node with and without DS41_SCRATCH_FIT.
    struct Layout { size_t inter; bool one_node, fit; };
    for (const Layout l : {Layout{2304u, false, true}, {1152u, false, true}, {2304u, true, true}, {2304u, true, false}}) {
        const auto dims = [&](size_t rows) {
            return l.one_node ? ar::make_runtime_scratch_dims(rows, 16u, 327680u, 1u, l.inter, 2304u, ds41::kHiddenSize, l.fit)
                              : ar::make_tp4_scratch_dims(rows, 16u, 327680u, l.inter, l.inter, ds41::kHiddenSize);
        };
        const auto full = dims(16384u);
        for (const size_t rows : {static_cast<size_t>(ws::kHeadRows + ws::kPadRows), static_cast<size_t>(ws::kMaxHeadRows + ws::kPadRows), size_t{2560}}) {
            const auto few = dims(rows);
            std::vector<std::pair<size_t, size_t>> big, small;
            const size_t peak = measure(full, big);
            (void)measure(few, small);
            CHECK(big.size() == small.size());
            std::vector<ws::Span> keep;
            size_t lent = 0u;
            for (size_t i = 0; i < big.size(); ++i) {
                CHECK(small[i].second <= big[i].second);
                keep.push_back({big[i].first, big[i].first + small[i].second});
            }
            for (const ws::Span& g : ws::gaps(peak, keep)) {
                CHECK(g.begin < g.end && g.end <= peak);
                for (const ws::Span& k : keep) CHECK(g.end <= k.begin || k.end <= g.begin);
                lent += g.end - g.begin;
            }
            CHECK(lent > peak / 2u);
        }
    }
}

// What every slot of a rank really holds. A move copies it.
struct Rank {
    Tp2ExpertCacheDir dir;
    std::vector<std::array<uint16_t, kNumExperts>> mem{kNumLayers};

    explicit Rank(const std::array<uint32_t, kNumLayers>& caps) {
        Tp2ExpertCacheConfig cfg{};
        cfg.world_size = 2u;
        cfg.expert_slot_bytes = 9437184ULL;
        cfg.has_explicit_layer_caps = true;
        cfg.explicit_layer_caps = caps;
        CHECK(dir.init(cfg));
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            for (uint32_t s = 0u; s < kNumExperts; ++s) mem[l][s] = dir.layer(l).eid_of_slot(s);
        }
    }
    uint32_t decode(uint32_t l, const std::vector<uint16_t>& route) {
        LayerReservation res{};
        CHECK(dir.reserve_decode_batch(l, route.data(), route.size(), res, true));
        for (const auto& adm : res.admissions) {
            if (adm.ram_slot != kNotResident) mem[l][static_cast<uint32_t>(adm.ram_slot)] = adm.expert_id;
        }
        const uint32_t misses = static_cast<uint32_t>(res.admissions.size());
        CHECK(dir.commit_reservation(res));
        return misses;
    }
    uint32_t residents(uint32_t l) const {
        uint32_t n = 0u;
        for (uint16_t e = 0u; e < kNumExperts; ++e) n += dir.is_expert_resident(l, e);
        return n;
    }
    void check() {
        CHECK(dir.verify_all_invariants());
        for (uint32_t l = 0u; l < kNumLayers; ++l) {
            const auto& layer = dir.layer(l);
            for (uint16_t e = 0u; e < kNumExperts; ++e) {
                const int32_t s = layer.slot_of(e);
                if (s == kNotResident) continue;
                CHECK(s < static_cast<int32_t>(layer.effective_cap()) && mem[l][static_cast<uint32_t>(s)] == e);
            }
        }
    }
    void open(const std::array<uint32_t, kNumLayers>& loan) { CHECK(dir.expand_layer_caps(loan)); }
    std::pair<size_t, size_t> close() {
        std::vector<LoanMove> moves;
        std::vector<EvictedLoanSlot> gone;
        const uint64_t loaned = dir.total_loaned_slots();
        CHECK(dir.reclaim_loans_keep_hot(moves, gone));
        CHECK(moves.size() <= loaned && gone.size() <= loaned); // what it reserves before it changes anything
        for (const auto& ev : gone) CHECK(!dir.is_expert_resident(ev.layer, static_cast<uint16_t>(ev.expert_id)));
        for (const auto& mv : moves) {
            CHECK(mem[mv.layer][static_cast<uint32_t>(mv.from)] == mv.expert_id);
            const auto cap = static_cast<int32_t>(dir.layer(mv.layer).effective_cap());
            CHECK(mv.from >= cap && mv.to < cap);
            mem[mv.layer][static_cast<uint32_t>(mv.to)] = mv.expert_id;
        }
        for (uint32_t l = 0u; l < kNumLayers; ++l) { // what is behind the caps now belongs to somebody else
            for (uint32_t s = dir.layer(l).effective_cap(); s < kNumExperts; ++s) mem[l][s] = kInvalidExpert;
        }
        CHECK(dir.total_loaned_slots() == 0ULL);
        return {moves.size(), gone.size()};
    }
};

void test_directory() {
    std::array<uint32_t, kNumLayers> caps{}, loan{};
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        caps[l] = 40u + l;
        loan[l] = l % 7u; // some layers get nothing
    }
    Rank a(caps), b(caps);
    std::mt19937 rng(7u);
    size_t moved = 0u, evicted = 0u;
    uint64_t misses_with = 0ULL, misses_without = 0ULL;
    for (int round = 0; round < 60; ++round) {
        const bool lent = round % 3 != 2;
        if (lent) {
            a.open(loan);
            b.open(loan);
        }
        for (int step = 0; step < 40; ++step) {
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                std::vector<uint16_t> route{static_cast<uint16_t>((l * 11u) % kNumExperts)}; // used by every step
                while (route.size() < 9u) {
                    const double u = static_cast<double>(rng()) / 4294967296.0;
                    const uint16_t e = static_cast<uint16_t>(static_cast<uint32_t>(u * u * 160.0) + (static_cast<uint32_t>(round) / 6u) * 13u);
                    if (std::find(route.begin(), route.end(), e) == route.end()) route.push_back(e);
                }
                std::sort(route.begin(), route.end());
                const uint32_t n = a.decode(l, route);
                CHECK(n == b.decode(l, route));
                (lent ? misses_with : misses_without) += n;
            }
        }
        if (lent) {
            std::vector<uint32_t> before(kNumLayers);
            for (uint32_t l = 0u; l < kNumLayers; ++l) before[l] = a.residents(l);
            const auto n = a.close();
            CHECK(n == b.close());
            moved += n.first;
            evicted += n.second;
            for (uint32_t l = 0u; l < kNumLayers; ++l) {
                CHECK(a.residents(l) == std::min(before[l], caps[l])); // no more than needed leave
                CHECK(a.dir.is_expert_resident(l, static_cast<uint16_t>((l * 11u) % kNumExperts)));
            }
        }
        a.check();
        b.check();
        CHECK(a.dir.state_digest_u64() == b.dir.state_digest_u64());
    }
    CHECK(moved > 0u && evicted > 0u);
    CHECK(misses_with < 2ULL * misses_without); // twice as many rounds had more slots

    // New loan slots are empty, so they must not raise the number of rows that decode at once. 64 + 2 x 63 staging slots
    // hold the 190 misses of 31 rows. With the loan in the count it would be 32 rows, which can miss 192 times.
    caps.fill(192u);
    loan.fill(5u);
    Rank c(caps);
    c.open(loan);
    const auto rows = [](uint32_t cap) { return sa::split_decode_row_limit(cap, 64u, true, 190u); };
    CHECK(c.dir.min_layer_cap() == 197u && c.dir.min_layer_base_cap() == 192u && rows(192u) == 31u && rows(197u) == 32u);
}

void test_proxy(bool compact, bool compact_file) {
    const Ds41ExpbIndex idx = make_full_index(kLayoutW2, compact_file);
    SimPool::Options opt{};
    opt.compact_file = compact_file;
    SimPool pool(compact, opt);
    constexpr uint32_t L = SimPool::kLayer, kCap = SimPool::kCap, kLoan = 3u;
    const size_t stride = static_cast<size_t>(pool.backing.resident_slot_stride());
    // Loan slots anywhere, in any order.
    std::vector<uint8_t> room((kLoan + 1u) * (stride + 4096u));
    uint8_t* const aligned = room.data() + (4096u - reinterpret_cast<uintptr_t>(room.data()) % 4096u) % 4096u;
    uint8_t* const slots[kLoan] = {aligned + 2u * (stride + 4096u), aligned, aligned + (stride + 4096u)};
    std::array<uint32_t, kNumLayers> caps = pool.caps();
    pool.backing.loan_begin = caps;
    pool.backing.loan_count[L] = kLoan;
    pool.backing.loan_slots[L] = slots;
    CHECK(pool.backing.resident_slot_ptr(L, kCap + kLoan) == nullptr);
    CHECK(slot_ref_address(pool.backing.resident_slot_ptr(L, kCap + 1u)) == slots[1]);

    auto table = std::make_unique<Tp2SplitSlotTable>();
    Tp2ExpertCacheDir cache;
    std::string err;
    uint64_t digest = 0ULL;
    CHECK(sa::preload_mode_a_residency_from_expb(idx, caps, 4096u, pool.engine, pool.backing, *table, cache, digest, host_copy, &err));
    Tp2DoorbellAbi db{};
    db.reset();
    Tp2NvmeProxyConfig cfg{};
    cfg.pin_cpu = -1;
    Tp2NvmeProxy proxy;
    CHECK(proxy.init(cfg, &cache, &pool.engine, &pool.arbiter, &db, nullptr, pool.backing, table.get()));
    CHECK(proxy.start());

    uint64_t seq = 0ULL;
    const auto read = [&](std::vector<uint16_t> eids) {
        ++seq;
        CHECK(proxy.submit_and_wait_layer(L, eids.data(), static_cast<uint32_t>(eids.size()), seq, DOORBELL_FLAG_ROLE_MAJOR_SPLIT));
    };
    const auto check_all = [&](uint32_t cap) {
        uint32_t n = 0u;
        for (uint16_t e = 0u; e < kNumExperts; ++e) {
            const uint8_t* const ref = table->load_hot_ptr_acquire(L, e);
            CHECK((ref != nullptr) == cache.layer(L).is_resident(e));
            if (!ref) continue;
            ++n;
            CHECK(cache.layer(L).slot_of(e) < static_cast<int32_t>(cap));
            CHECK(ref == pool.backing.resident_slot_ptr(L, static_cast<uint32_t>(cache.layer(L).slot_of(e))));
            CHECK(slot_matches_blob(ref, pool.file.of(L, e)));
        }
        return n;
    };
    const auto close = [&](uint32_t& moved, uint32_t& evicted) {
        moved = 0u;
        CHECK(proxy.close_loan([&](uint8_t* dst, const uint8_t* src) {
            std::memcpy(dst, src, stride);
            ++moved;
        }, &evicted));
        for (uint32_t i = 0u; i < kLoan; ++i) std::fill_n(slots[i], stride, uint8_t{0xA5}); // the prefill writes over them
    };
    CHECK(check_all(kCap) == kCap);
    uint32_t moved = 9u, evicted = 9u;
    close(moved, evicted); // nothing is lent
    CHECK(moved == 0u && evicted == 0u);

    for (uint16_t round = 0u; round < 4u; ++round) {
        CHECK(proxy.open_loan() && check_all(kCap) == kCap);
        const uint16_t e0 = static_cast<uint16_t>(200u + 10u * round);
        read({e0, static_cast<uint16_t>(e0 + 1u)});
        CHECK(cache.layer(L).slot_of(e0) >= static_cast<int32_t>(kCap)); // the free slots come first
        CHECK(check_all(kCap + kLoan) == kCap + 2u);
        read({e0, static_cast<uint16_t>(e0 + 1u), static_cast<uint16_t>(e0 + 2u)});
        read({e0, static_cast<uint16_t>(e0 + 1u), static_cast<uint16_t>(e0 + 2u)});
        CHECK(check_all(kCap + kLoan) == kCap + kLoan);
        // The layer-major and the shared prefill borrow base slots, so they need the workspace back first, all of it.
        std::array<uint32_t, kNumLayers> borrow{};
        borrow[L] = 2u;
        CHECK(!proxy.lend_resident_slots(borrow));
        if (round % 2u == 1u) { // opened twice: nothing changes
            CHECK(proxy.open_loan() && check_all(kCap + kLoan) == kCap + kLoan);
        }
        close(moved, evicted);
        CHECK(moved == kLoan && evicted == kLoan && check_all(kCap) == kCap);
        for (uint16_t i = 0u; i < kLoan; ++i) CHECK(cache.layer(L).is_resident(static_cast<uint16_t>(e0 + i)));
        read({static_cast<uint16_t>(e0 + 5u)});
        CHECK(check_all(kCap) == kCap);
        if (round % 2u == 0u) {
            CHECK(proxy.lend_resident_slots(borrow) && check_all(kCap - 2u) == kCap - 2u);
            CHECK(!proxy.open_loan());
            proxy.return_resident_slots();
            read({static_cast<uint16_t>(e0 + 6u), static_cast<uint16_t>(e0 + 7u)});
            CHECK(check_all(kCap) == kCap);
        }
    }
    CHECK(proxy.fault_code() == NvmeFaultCode::None);
    proxy.stop();
}

} // namespace

int main() {
    test_plan();
    test_arena();
    test_directory();
    test_proxy(false, false);
    test_proxy(true, false);
    test_proxy(true, true);
    std::printf("test_tp2_ws_loan_host: %d checks passed\n", tp2_sim::g_checks);
    return 0;
}
