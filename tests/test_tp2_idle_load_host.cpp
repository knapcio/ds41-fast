// ============================================================================
// tests/test_tp2_idle_load_host.cpp: experts that short prompts need, read while idle (DS41_TP2_IDLE_LOAD)
//   1. Switches, when a pause loads, how much per layer
//   2. The plan on a directory with a history: who comes, who goes, what the next answer finds
//   3. The running NVMe proxy: tables and bytes after a load, and decode goes on
// ============================================================================

#define DS41_TP4_RUNTIME_HOST_TP2_ONLY 1
#include "ds41_tp2_idle_load.hpp"
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "tp2_sim_pool.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <vector>

// The next `g_allocations` allocations of this thread work, then they fail. Below 0: all work.
static thread_local int g_allocations = -1;
void* operator new(std::size_t n) {
    if (g_allocations == 0) throw std::bad_alloc();
    if (g_allocations > 0) --g_allocations;
    if (void* const p = std::malloc(n > 0u ? n : 1u)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using namespace tp2_sim;
namespace idle = ds41::tp2_idle;
namespace wl = ds41::tp2_wave_lm;
using Active = std::array<bool, kNumExperts>;

void test_state() {
    CHECK(idle::parse_per_layer(nullptr, 1) == idle::kPerLayerDefault && idle::parse_per_layer("", 1) == idle::kPerLayerDefault);
    CHECK(idle::parse_per_layer("0", 1) == 0u && idle::parse_per_layer("1", 1) == idle::kPerLayer);
    CHECK(idle::parse_per_layer("24", 1) == 24u && idle::parse_per_layer("999", 1) == idle::kLimit);
    for (const char* bad : {"on", "-1", "8x"}) CHECK(idle::parse_per_layer(bad, 1) == idle::kPerLayerDefault);
    for (int w : {2, 3, 4}) CHECK(idle::parse_per_layer("16", w) == 0u);

    CHECK(wl::parse_tp2_prefill_seed_rows_env("1", 1) == 1 && wl::parse_tp2_prefill_seed_rows_env("64", 1) == 64);
    for (const char* bad : {"", "0", "-5", "x", "129", "1x"}) CHECK(wl::parse_tp2_prefill_seed_rows_env(bad, 1) == 1);
    CHECK(wl::parse_tp2_prefill_seed_rows_env(nullptr, 1) == 1 && wl::parse_tp2_prefill_seed_rows_env("128", 1) == wl::kPrefillSeedMinRows);
    for (int w : {2, 3, 4}) for (const char* v : {static_cast<const char*>(nullptr), "1"}) CHECK(wl::parse_tp2_prefill_seed_rows_env(v, w) == wl::kPrefillSeedMinRows);

    constexpr uint64_t ms = 1000000ULL;
    idle::IdleLoad off, on;
    off.init(0u);
    on.init(20u);
    CHECK(!off.on() && on.on() && on.done());
    // No short prompt has run, and a long one does not count.
    Active a{};
    a[5] = true;
    on.note_prompt(0u, a.data(), idle::kMaxRows + 1);
    CHECK(on.wait_ms(1u, 0u) > 0u && on.wait_ms(1u, 5000u * ms) > 0u);
    on.note_prompt(0u, a.data(), idle::kMaxRows);
    off.note_prompt(0u, a.data(), 10);
    CHECK(on.values(0u)[5] > 0u && on.values(0u)[6] == 0u && off.values(0u)[5] == 0u);

    // A pass starts the pause again. Then every layer gets up to 20 in pieces of 8, and the pause has no second load.
    CHECK(on.wait_ms(2u, 10000u * ms) == idle::kPauseMs && on.wait_ms(2u, 10400u * ms) == idle::kPauseMs - 400u);
    CHECK(on.wait_ms(3u, 10900u * ms) == idle::kPauseMs && on.wait_ms(3u, 11899u * ms) == 1u);
    CHECK(on.wait_ms(3u, 11900u * ms) == 0u && !on.done() && on.layer() == 0u);
    std::vector<uint32_t> pieces;
    while (on.layer() == 0u) { pieces.push_back(on.piece()); on.loaded(on.piece()); }
    CHECK((pieces == std::vector<uint32_t>{8u, 8u, 4u}));
    CHECK(on.piece() == 8u);
    on.loaded(3u); // fewer than asked for: the layer has no more
    CHECK(on.layer() == 2u && on.piece() == 8u);
    // A stream with fewer places than a piece: the pieces get smaller, the layer still gets all 20.
    for (const uint32_t slots : {0u, 1u, 4u, 6u, 8u, 96u}) {
        idle::IdleLoad s;
        s.init(20u, slots);
        s.note_prompt(0u, a.data(), 10);
        CHECK(s.wait_ms(1u, 0u) == idle::kPauseMs && s.wait_ms(1u, 1000u * ms) == 0u);
        uint32_t sum = 0u;
        while (s.layer() == 0u) {
            CHECK(s.piece() > 0u && s.piece() <= std::max(1u, std::min(slots, idle::kPiece)));
            sum += s.piece();
            s.loaded(s.piece());
        }
        CHECK(sum == 20u && s.layer() == 1u);
    }
    // A request in between: the next pause starts at the first layer again.
    CHECK(on.wait_ms(4u, 12000u * ms) == idle::kPauseMs && on.layer() == 0u);
    for (uint32_t l = 0u; l < kNumLayers; ++l) on.loaded(0u);
    CHECK(on.done() && on.wait_ms(4u, 20000u * ms) > 0u && on.wait_ms(4u, 90000u * ms) > 0u && on.done());
    CHECK(on.wait_ms(5u, 90001u * ms) > 0u && !on.done());

    // The value follows the share of the prompts, stays within its range, and old prompts fade.
    idle::IdleLoad v;
    v.init(16u);
    for (int i = 0; i < 400; ++i) {
        Active p{};
        p[1] = true;
        p[2] = i % 2 == 0;
        p[3] = i < 200;
        v.note_prompt(7u, p.data(), 150);
    }
    const auto& x = v.values(7u);
    CHECK(x[1] > x[2] && x[2] > x[3] && x[1] <= 65536u && x[1] > 60000u && x[3] < 100u && x[4] == 0u);
    CHECK(x[2] > 26000u && x[2] < 40000u);
}

struct Rig {
    static constexpr uint32_t kBase = 120u, kLoaned = 6u;
    Tp2LayerDirectory dir;
    std::mt19937 rng{5u};

    Rig() {
        dir.init(3u, kBase, 0u, EvictionPolicy::CoRouted);
        for (uint32_t s = 0u; s < kBase; ++s) CHECK(dir.assign_initial(s, static_cast<uint16_t>(s)));
        CHECK(dir.expand_loan(kLoaned));
    }
    std::array<uint64_t, kBitmapWords> step(uint32_t first, uint32_t span) {
        std::array<uint64_t, kBitmapWords> bm{};
        for (int i = 0; i < 14; ++i) {
            const uint32_t e = (first + rng() % span) % kNumExperts;
            bm[e >> 6u] |= 1ULL << (e & 63u);
        }
        LayerReservation r;
        CHECK(dir.reserve_decode_bitmap(bm.data(), r) && dir.commit_reservation(r));
        dir.settle_step();
        return bm;
    }
    std::vector<int> residents() const {
        std::vector<int> out;
        for (uint16_t e = 0u; e < kNumExperts; ++e) if (dir.is_resident(e)) out.push_back(e);
        return out;
    }
};

void test_directory() {
    constexpr uint32_t kMax = 16u, kWorst = 48u;
    Rig rig;
    for (int i = 0; i < 200; ++i) (void)rig.step(100u, 90u); // the answer uses experts 100 to 189
    std::array<uint32_t, kNumExperts> value{};
    std::vector<PrefillAdmitEntry> plan;
    rig.dir.plan_idle_load(value, kWorst, kMax, plan);
    CHECK(plan.empty()); // nothing is known about prompts

    for (uint32_t e = 300u; e < 340u; ++e) value[e] = 1000u + e; // missing, 339 most of all
    for (uint32_t e = 100u; e < 110u; ++e) value[e] = 50000u;    // both use them
    const auto before = rig.residents();
    rig.dir.plan_idle_load(value, kWorst, kMax, plan);
    CHECK(plan.size() == kMax);
    std::vector<bool> slot(kNumExperts), gone(kNumExperts);
    for (size_t i = 0u; i < plan.size(); ++i) {
        const auto& p = plan[i];
        CHECK(p.expert_id == 339u - i && !rig.dir.is_resident(p.expert_id));
        CHECK(p.ram_slot >= 0 && p.ram_slot < static_cast<int32_t>(Rig::kBase) && !slot[static_cast<size_t>(p.ram_slot)]);
        slot[static_cast<size_t>(p.ram_slot)] = true;
        CHECK(p.victim_eid >= 0 && rig.dir.slot_of(static_cast<uint16_t>(p.victim_eid)) == p.ram_slot);
        CHECK(p.victim_eid < 100 || p.victim_eid > 189); // the text of the answer keeps its experts
        gone[static_cast<size_t>(p.victim_eid)] = true;
    }
    Rig twin = rig; // the same server without the load
    for (const auto& p : plan) CHECK(rig.dir.apply_post_prefill_entry(p, /*used=*/false));
    CHECK(rig.dir.verify_invariants());
    for (const int e : before) CHECK(rig.dir.is_resident(static_cast<uint16_t>(e)) != gone[static_cast<size_t>(e)]);

    // Once it holds the best ones, nothing moves, and lower values never replace higher ones.
    for (uint32_t e = 300u; e < 324u; ++e) value[e] = 0u;
    std::vector<PrefillAdmitEntry> again;
    rig.dir.plan_idle_load(value, kWorst, kMax, again);
    CHECK(again.empty());
    std::array<uint32_t, kNumExperts> flat{};
    flat.fill(7u);
    rig.dir.plan_idle_load(flat, kWorst, kMax, again);
    CHECK(again.empty());

    // The answer goes on with the same text and misses nothing more than without the load.
    twin.rng = rig.rng;
    uint32_t miss = 0u, miss_twin = 0u;
    for (int i = 0; i < 100; ++i) {
        const auto bm = rig.step(100u, 90u), bt = twin.step(100u, 90u);
        CHECK(bm == bt);
        for (uint32_t e = 100u; e < 190u; ++e) {
            miss += rig.dir.is_resident(static_cast<uint16_t>(e)) ? 0u : 1u;
            miss_twin += twin.dir.is_resident(static_cast<uint16_t>(e)) ? 0u : 1u;
        }
    }
    CHECK(miss == miss_twin);

    // Free slots come first and nobody leaves. A step that is not committed yet and the other policies plan nothing.
    Tp2LayerDirectory fresh;
    fresh.init(0u, 10u, 0u, EvictionPolicy::CoRouted);
    for (uint32_t s = 0u; s < 7u; ++s) CHECK(fresh.assign_initial(s, static_cast<uint16_t>(s)));
    again.clear();
    fresh.plan_idle_load(flat, kWorst, 8u, again);
    CHECK(again.size() == 3u && std::all_of(again.begin(), again.end(), [](const auto& p) { return p.victim_eid == -1 && p.ram_slot >= 7; }));
    const uint64_t one[kBitmapWords] = {1ULL};
    LayerReservation open;
    CHECK(fresh.reserve_decode_bitmap(one, open));
    again.clear();
    fresh.plan_idle_load(flat, kWorst, 8u, again);
    CHECK(again.empty() && fresh.commit_reservation(open));
    Tp2LayerDirectory lfu;
    lfu.init(0u, 10u, 0u, EvictionPolicy::DecayingLfu);
    lfu.plan_idle_load(flat, kWorst, 8u, again);
    CHECK(again.empty());
}

void test_proxy(bool compact, bool compact_file) {
    const Ds41ExpbIndex idx = make_full_index(kLayoutW2, compact_file);
    SimPool::Options opt{};
    opt.compact_file = compact_file;
    SimPool pool(compact, opt);
    constexpr uint32_t L = SimPool::kLayer, kCap = SimPool::kCap;
    auto table = std::make_unique<Tp2SplitSlotTable>();
    Tp2ExpertCacheDir cache;
    std::string err;
    uint64_t digest = 0ULL;
    CHECK(sa::preload_mode_a_residency_from_expb(idx, pool.caps(), 4096u, pool.engine, pool.backing, *table, cache, digest,
                                                 host_copy, &err, EvictionPolicy::CoRouted));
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
    const auto check_all = [&](uint32_t want = SimPool::kCap) {
        uint32_t n = 0u;
        for (uint16_t e = 0u; e < kNumExperts; ++e) {
            const uint8_t* const ref = table->load_hot_ptr_acquire(L, e);
            CHECK((ref != nullptr) == cache.layer(L).is_resident(e));
            if (!ref) continue;
            ++n;
            CHECK(ref == pool.backing.resident_slot_ptr(L, static_cast<uint32_t>(cache.layer(L).slot_of(e))));
            CHECK(slot_matches_blob(ref, pool.file.of(L, e)));
        }
        CHECK(n == want);
    };
    std::vector<uint8_t> bank(pool.backing.slot_bytes);
    for (uint16_t round = 0u; round < 4u; ++round) {
        const uint16_t text = static_cast<uint16_t>(100u + 20u * round);
        for (int i = 0; i < 6; ++i) read({text, static_cast<uint16_t>(text + 1u)});
        std::array<uint32_t, kNumExperts> value{};
        value[300u + round] = 9u;
        value[320u + round] = 8u;
        std::vector<PrefillAdmitEntry> plan;
        proxy.plan_idle_load(L, value, /*worst=*/2u, /*max_admit=*/4u, plan);
        CHECK(plan.size() == 2u && plan[0].expert_id == 300u + round && plan[1].expert_id == 320u + round);
        for (const auto& p : plan) {
            CHECK(pool.file.read(idx.byte_offset_of[L][p.expert_id], bank.data(), static_cast<uint32_t>(bank.size())));
            CHECK(proxy.admit_prefill_expert(p, [&](uint8_t* dst) {
                return write_resident_slot(dst, bank.data(), bank.size(), host_copy);
            }, /*used=*/false));
        }
        check_all();
        CHECK(cache.layer(L).is_resident(text) && cache.layer(L).is_resident(static_cast<uint16_t>(text + 1u)));
        read({text, static_cast<uint16_t>(text + 2u)}); // the loaded ones leave first
        CHECK(cache.layer(L).is_resident(static_cast<uint16_t>(text + 1u)));
        check_all();
    }
    // A copy fails, the second of a piece or a check after both: the slots of the piece are empty, nothing is latched,
    // and the next steps fill them again with the right bytes.
    for (const bool second : {true, false}) {
        read({200, 201});
        std::array<uint32_t, kNumExperts> value{};
        value[340] = 9u;
        value[341] = 8u;
        std::vector<PrefillAdmitEntry> plan;
        proxy.plan_idle_load(L, value, /*worst=*/2u, /*max_admit=*/4u, plan);
        CHECK(plan.size() == 2u);
        for (size_t i = 0u; i < 2u; ++i) {
            CHECK(pool.file.read(idx.byte_offset_of[L][plan[i].expert_id], bank.data(), static_cast<uint32_t>(bank.size())));
            const bool fails = second && i == 1u;
            CHECK(proxy.admit_prefill_expert(plan[i], [&](uint8_t* dst) {
                std::memset(const_cast<uint8_t*>(slot_ref_address(dst)), 0xEE, 4096u); // half a copy
                return !fails && write_resident_slot(dst, bank.data(), bank.size(), host_copy);
            }, /*used=*/false) != fails);
        }
        proxy.drop_idle_experts(plan);
        proxy.drop_idle_experts(plan); // they are gone already
        check_all(kCap - 2u);
        CHECK(!proxy.is_faulted() && cache.layer(L).verify_invariants() && cache.fewest_residents() == kCap - 2u);
        for (const auto& p : plan) {
            CHECK(!cache.layer(L).is_resident(p.expert_id) && !cache.layer(L).is_resident(static_cast<uint16_t>(p.victim_eid)));
        }
        read({340, 341});
        check_all();
        read({360, 361});
        check_all();
    }
    // Planning runs out of memory at any point: no plan, nothing has moved, no fault, and the server goes on.
    idle::IdleLoad load;
    load.init(idle::kPerLayer);
    Active prompt{};
    for (const uint32_t e : {370u, 372u, 371u}) prompt[e] = true;
    load.note_prompt(L, prompt.data(), 30);
    (void)load.wait_ms(1u, 0u);
    CHECK(load.wait_ms(1u, 1000000000ULL) == 0u);
    int  k = 0;
    bool planned = false;
    for (; !planned; ++k) {
        idle::IdleLoad                l = load;
        std::vector<PrefillAdmitEntry> plan;
        std::vector<uint16_t>          need;
        uint32_t                       layer = 0u;
        g_allocations = k;
        planned = idle::plan_piece(proxy, l, layer, plan, need);
        g_allocations = -1;
        CHECK(planned ? layer == L && plan.size() == need.size() && !plan.empty() : plan.empty());
        CHECK(std::is_sorted(need.begin(), need.end()));
        for (size_t i = 0u; i < plan.size(); ++i) CHECK(plan[i].expert_id == need[i] && need[i] >= 370u && need[i] <= 372u);
        check_all();
        CHECK(!proxy.is_faulted() && cache.layer(L).verify_invariants());
    }
    CHECK(k > 4); // it did fail at several points
    read({360, 362});
    check_all();
    CHECK(proxy.fault_code() == NvmeFaultCode::None);
    proxy.stop();
}

} // namespace

int main() {
    test_state();
    test_directory();
    test_proxy(false, false);
    test_proxy(true, false);
    test_proxy(true, true);
    std::printf("test_tp2_idle_load_host: %d checks passed\n", g_checks);
    return 0;
}
