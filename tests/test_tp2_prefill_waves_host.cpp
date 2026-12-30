// Two-rank prefill waves on the host: tensor-map tables of a wave, slots of the cold banks, the startup gate of the
// 32K layer-major encoder, and the tails of several prompts behind one pass over the experts.

#include "ds41_longctx_decode.hpp"
#include "ds41_scratch_arena.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_nvme_proxy.hpp"
#include "ds41_tp2_one_w2.hpp"
#include "ds41_tp_policy.hpp"
#include "ds41_tp2_prefill_tma.hpp"
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "ds41_tp2_split_moe.cuh"
#include "w2_group_reference.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                        \
        }                                                                        \
    } while (0)

namespace tma  = ds41::tp2_prefill_tma;
namespace tp2  = ds41::tp2;
namespace wl   = ds41::tp2_wave_lm;
namespace sp   = ds41::tp2_split_moe;

constexpr uint64_t kSlot = tp2::kTp2AbiSlotStrideBytes;
constexpr tp2::CompactSlotLayout kPacked = tp2::compact_slot_layout(1152);

// Addresses only, nothing is read or written.
const uint8_t* at(uint64_t slots, uint64_t extra = 0u) {
    return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0x100000000ULL + slots * kSlot + extra));
}

void test_tma_switch() {
    CHECK(tma::parse_enabled(nullptr) && tma::parse_enabled("") && tma::parse_enabled("1"));
    CHECK(!tma::parse_enabled("0"));
    for (const char* v : {static_cast<const char*>(nullptr), "", "x", "0", "-5", "1024x"}) CHECK(tma::parse_min_rows(v, 1152) == 768 && tma::parse_min_rows(v, 2304) == 4096);
    for (const int width : {1152, 2304}) {
        CHECK(tma::parse_min_rows("1024", width) == 1024 && tma::parse_min_rows("1", width) == 129);
        CHECK(tma::parse_min_rows("4096", width) == 4096 && tma::parse_min_rows("9000", width) == 4096);
        CHECK(tma::parse_pipe(nullptr, width) == (width == 1152) && tma::parse_pipe("", width) == (width == 1152));
        CHECK(tma::parse_pipe("1", width) && !tma::parse_pipe("0", width));
        CHECK(tma::pipe_min_rows(width) == (width == 1152 ? 10240 : 16384));
    }
}

void test_slot_index() {
    tma::SlotIndex index;
    CHECK(index.size() == 0 && index.find(at(0)) == -1);
    CHECK(index.add_slab(at(1000), 7));
    CHECK(index.add_slab(at(10), 5)); // lower address, added later
    CHECK(index.add_slab(at(15), 3)); // touches the slab before it
    CHECK(index.add_slab(nullptr, 0));
    CHECK(index.size() == 15);
    // Overlap at either end, inside and around; null; misaligned.
    CHECK(!index.add_slab(at(9), 2) && !index.add_slab(at(17), 1) && !index.add_slab(at(11), 1));
    CHECK(!index.add_slab(at(5), 50) && !index.add_slab(at(1006, kSlot / 2), 1));
    CHECK(!index.add_slab(nullptr, 1) && !index.add_slab(at(50, 8), 1));
    CHECK(index.size() == 15);

    std::set<int32_t> seen;
    CHECK(index.for_each([&](int32_t i, const uint8_t* slot) {
        CHECK(index.find(slot) == i);
        CHECK(index.find(slot + 16) == -1);
        return seen.insert(i).second;
    }));
    CHECK(seen.size() == 15u && *seen.begin() == 0 && *seen.rbegin() == 14);
    for (uint64_t gone : {9u, 18u, 999u, 1007u}) CHECK(index.find(at(gone)) == -1);
    int calls = 0;
    CHECK(!index.for_each([&](int32_t, const uint8_t*) { return ++calls < 4; }));
    CHECK(calls == 4);
    index.clear();
    CHECK(index.size() == 0 && index.find(at(10)) == -1);

    // Compact slots have a stride of their own and are only known by their tagged reference.
    const auto packed = [](uint64_t i) { return at(100) + i * kPacked.stride_bytes; };
    CHECK(index.add_slab(packed(0), 30, /*compact=*/true));
    CHECK(!index.add_slab(packed(29), 1, true) && !index.add_slab(at(128), 1)); // 30 compact slots take 28.8 raw ones
    CHECK(index.add_slab(at(129), 3));
    CHECK(index.size() == 33);
    for (uint64_t i = 0; i < 30u; ++i) {
        CHECK(index.find(packed(i) + 1) == static_cast<int32_t>(i) && index.find(packed(i)) == -1);
    }
    CHECK(index.find(packed(30) + 1) == -1 && index.find(at(101) + 1) == -1);
    CHECK(index.find(at(129)) == 30 && index.find(at(131)) == 32 && index.find(at(129) + 1) == -1);
    calls = 0;
    CHECK(index.for_each([&](int32_t i, const uint8_t* slot) {
        CHECK(i == calls++);
        return slot == (i < 30 ? packed(static_cast<uint64_t>(i)) : at(129u + static_cast<uint64_t>(i - 30)));
    }));
    CHECK(calls == 33);
}

// The two scale decoders of the prefill kernels against the one of the compact slots, for every row base and every
// byte of deltas that a packed row can hold.
void test_packed_scale_decoders() {
    for (uint32_t base = 0; base < 256u; ++base) {
        for (uint32_t d = 0; d < 256u; ++d) {
            uint32_t want = 0, top = 0;
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint32_t v = base + ((d >> (2u * k)) & 3u);
                top = std::max(top, v);
                want |= (v & 0xFFu) << (8u * k);
            }
            if (top > 255u) continue;
            CHECK(tp2::unpack_scales4(base, d) == want);
            CHECK(ds41::prefill_w1w3_p24d::unpack_mode2_4(
                      ds41::prefill_w1w3_p24d::replicate_u8x4(static_cast<uint8_t>(base)), d) == want);
        }
    }
}

// `compact`: the residents have packed scales. Staging and the banks are always raw. `l`: the expert width.
void test_wave_table(bool compact, const tp2::CompactSlotLayout& l) {
    tma::SlotIndex index;
    index.clear(l.raw);
    CHECK(index.add_slab(at(100), 252, compact) && index.add_slab(at(2000), 64) && index.add_slab(at(3000), 8));
    std::vector<tma::TensorMapBytes> maps(2u * static_cast<size_t>(index.size()));
    for (size_t i = 0; i < maps.size(); ++i) {
        const uint32_t tag = static_cast<uint32_t>(i) * 0x9E3779B1u;
        for (size_t b = 0; b < sizeof(maps[i].bytes); ++b) maps[i].bytes[b] = static_cast<uint8_t>(tag >> (8 * (b % 4)));
    }
    std::mt19937 rng(41);
    std::vector<const uint8_t*> slots;
    index.for_each([&](int32_t i, const uint8_t* s) { slots.push_back(s + (compact && i < 252 ? 1 : 0)); return true; });
    std::shuffle(slots.begin(), slots.end(), rng);
    std::array<const uint8_t*, tma::kExperts> bases{};
    size_t next = 0;
    for (int e = 0; e < tma::kExperts; ++e) {
        if (e % 5 != 0) bases[static_cast<size_t>(e)] = slots[next++];
    }
    auto table = std::make_unique<tma::WaveTable>();
    const tma::TensorMapBytes none{};
    const auto check_table = [&] {
        for (int e = 0; e < tma::kExperts; ++e) {
            const uint8_t* const b = bases[static_cast<size_t>(e)];
            if (!b) {
                CHECK(!table->s1[e] && !table->s3[e] && !table->w2[e] && !table->s2[e]);
                CHECK(std::memcmp(&table->w1[e], &none, sizeof(none)) == 0);
                CHECK(std::memcmp(&table->w3[e], &none, sizeof(none)) == 0);
                continue;
            }
            const size_t i = static_cast<size_t>(index.find(b));
            CHECK(std::memcmp(&table->w1[e], &maps[2 * i], 128) == 0);
            CHECK(std::memcmp(&table->w3[e], &maps[2 * i + 1], 128) == 0);
            if (tp2::slot_ref_is_compact(b)) { // the scale tables keep the tag, the weights are plain addresses
                CHECK(table->s1[e] == b + l.off_s1 && table->s3[e] == b + l.off_s3);
                CHECK(table->w2[e] == b - 1 + l.off_w2 && table->s2[e] == b + l.off_s2);
                continue;
            }
            CHECK(table->s1[e] == b + l.raw.off_s1 && table->s3[e] == b + l.raw.off_s3);
            CHECK(table->w2[e] == b + l.raw.off_w2 && table->s2[e] == b + l.raw.off_s2);
        }
    };
    CHECK(tma::fill_wave_table(bases.data(), index, maps, *table));
    check_table();
    // The table of a bank is reused. Experts of the last wave that are absent now leave nothing behind, experts
    // that stay may have moved to another slot, and new ones appear.
    const auto first = bases;
    for (int round = 0; round < 3; ++round) {
        const auto before = bases;
        int gone = 0, moved = 0, added = 0;
        std::shuffle(slots.begin(), slots.end(), rng);
        next = 0;
        for (int e = 0; e < tma::kExperts; ++e) {
            const auto at_e = static_cast<size_t>(e);
            bases[at_e] = (e + round) % 3 == 0 ? slots[next++] : nullptr;
            gone += before[at_e] && !bases[at_e];
            moved += before[at_e] && bases[at_e] && before[at_e] != bases[at_e];
            added += !before[at_e] && bases[at_e];
        }
        CHECK(gone > 0 && added > 0 && (round > 0 || moved > 0));
        CHECK(tma::fill_wave_table(bases.data(), index, maps, *table));
        check_table();
    }
    bases.fill(nullptr);
    CHECK(tma::fill_wave_table(bases.data(), index, maps, *table));
    check_table();
    bases = first;
    // A slot without maps, a slot in no slab, a reference to the wrong layout and a missing table all stop the wave.
    bases[3] = at(5000);
    CHECK(!tma::fill_wave_table(bases.data(), index, maps, *table));
    bases[3] = at(2000) + 1;
    CHECK(!tma::fill_wave_table(bases.data(), index, maps, *table));
    bases[3] = nullptr;
    CHECK(!tma::fill_wave_table(nullptr, index, maps, *table));
    maps.pop_back();
    CHECK(!tma::fill_wave_table(bases.data(), index, maps, *table));
}

// What the startup RAM check adds for the tables: 5.4 MiB at an average cap of 252, 64 staging slots and 2 x 8 own
// bank slots. The check itself counts every expert as resident.
void test_table_memory() {
    constexpr uint64_t kRows = 2u * 16384u, kAux = 64u + 2u * 8u;
    const uint64_t at_252 = tma::memory_bytes(40u * 252u + kAux, kRows);
    CHECK(at_252 == 2u * (40u * 252u + kAux) * 128u + 4u * sizeof(tma::WaveTable) + kRows * tma::kW2Bands * 4u);
    CHECK(at_252 > 5529600u && at_252 < 5767168u); // 5.27 and 5.5 MiB
    const uint64_t bound = tma::memory_bytes(uint64_t{tp2::kNumLayers} * tma::kExperts + kAux, kRows);
    CHECK(bound > at_252 && bound < (7u << 20));
    // DS41_TP2_PREFILL_PIPE has a second pair of maps per slot.
    CHECK(tma::memory_bytes(40u * 252u + kAux, kRows, true) == at_252 + 2u * (40u * 252u + kAux) * 128u);
}

// The P43A grid of a wave must cover every 96-row tile of every expert, for any distribution of its rows.
void test_w1w3_grid_bound() {
    std::mt19937 rng(43);
    for (int it = 0; it < 2000; ++it) {
        const int experts = 1 + static_cast<int>(rng() % tma::kExperts);
        int pairs = 0, tiles = 0;
        for (int e = 0; e < experts; ++e) {
            const int rows = 1 + static_cast<int>(rng() % (it % 3 == 0 ? 2u : it % 3 == 1 ? 97u : 900u));
            pairs += rows;
            tiles += (rows + tma::kW1w3Rows - 1) / tma::kW1w3Rows;
        }
        CHECK(tiles * (tma::kInter / tma::kW1w3Cols) <= tma::w1w3_blocks(pairs, experts));
    }
}

void test_bank_plan() {
    using tp2::plan_prefill_banks;
    // The defaults: 2 x 8 own slots and 64 staging slots make 2 x 40 without another byte.
    CHECK(plan_prefill_banks(8, 64, true).own == 8u && plan_prefill_banks(8, 64, true).borrowed == 32u);
    // One node: 32 staging slots make 2 x 24.
    CHECK(ds41::tp::NvmeOffloadSpec::for_world(1).default_staging_slots == 32u);
    CHECK(plan_prefill_banks(8, 32, true).own == 8u && plan_prefill_banks(8, 32, true).total() == 24u);
    CHECK(plan_prefill_banks(32, 64, true).total() == 64u);
    CHECK(plan_prefill_banks(8, 64, false).total() == 8u);
    CHECK(plan_prefill_banks(8, 1, true).total() == 8u);
    for (uint32_t own = 1; own <= tp2::kSlabSplitSlots; ++own) {
        for (uint32_t staging = 0; staging <= 96; ++staging) {
            const auto p = plan_prefill_banks(own, staging, true);
            CHECK(p.own == own && p.total() <= tp2::kSlabSplitSlots);
            CHECK(p.borrowed * tp2::kPrefillScratchBanks <= staging);
        }
    }
    // Slots of both banks are distinct, and the borrowed ones stay inside the staging slab.
    tp2::PrefillBankConfig cfg{};
    const auto p = plan_prefill_banks(8, 64, true);
    cfg.slots_per_bank = p.total();
    cfg.slot_bytes = kSlot;
    cfg.borrowed_slots = p.borrowed;
    cfg.borrowed_buf_index = 0;
    uint8_t* const staging = const_cast<uint8_t*>(at(500));
    std::set<const uint8_t*> seen;
    for (uint32_t b = 0; b < tp2::kPrefillScratchBanks; ++b) {
        cfg.bank_bases[b] = const_cast<uint8_t*>(at(1000 + 100 * b));
        cfg.bank_buf_indices[b] = static_cast<uint16_t>(1u + b);
        cfg.borrowed_bases[b] = staging + b * p.borrowed * kSlot;
        for (uint32_t i = 0; i < cfg.slots_per_bank; ++i) {
            const auto s = cfg.slot(b, i);
            CHECK(seen.insert(s.ptr).second);
            CHECK(i < p.own ? s.ptr == cfg.bank_bases[b] + i * kSlot : s.ptr >= staging && s.ptr < staging + 64 * kSlot);
            CHECK(s.buf_index == (i < p.own ? 1u + b : 0u));
        }
    }
}

void test_layer_major_gate() {
    wl::LayerMajorGate g{true, true, true, true, true, true};
    CHECK(g.ready() && g.reject_reason() == nullptr);
    std::set<std::string> reasons;
    for (bool wl::LayerMajorGate::*field : {&wl::LayerMajorGate::pair_enabled, &wl::LayerMajorGate::switches_on,
                                            &wl::LayerMajorGate::full_chunks, &wl::LayerMajorGate::cqsp64,
                                            &wl::LayerMajorGate::layers_ready, &wl::LayerMajorGate::comm_ready}) {
        g.*field = false;
        CHECK(!g.ready() && reasons.insert(g.reject_reason()).second);
        g.*field = true;
    }
    CHECK(!wl::LayerMajorGate{}.ready());
}

// Routing, slot outputs and CSR of one prompt in one layer.
struct Prompt {
    static constexpr int H = 32;
    int M;
    std::vector<int32_t> active, offs{0}, rows;
    std::vector<uint8_t> slot;
    std::vector<float>   shared, partials, pair_vals;

    Prompt(int m, int experts, std::mt19937& rng) : M(m) {
        std::uniform_real_distribution<float> val(-3.0f, 3.0f);
        std::vector<int> eids(wl::kNumExperts);
        std::iota(eids.begin(), eids.end(), 0);
        std::shuffle(eids.begin(), eids.end(), rng);
        std::vector<std::array<int, wl::kTopK>> route(static_cast<size_t>(M));
        for (auto& r : route) {
            std::set<int> pick;
            while (pick.size() < static_cast<size_t>(wl::kTopK)) {
                pick.insert(eids[rng() % static_cast<unsigned>(experts)]);
            }
            std::copy(pick.begin(), pick.end(), r.begin());
        }
        shared.resize(static_cast<size_t>(M) * H);
        partials.resize(static_cast<size_t>(M) * wl::kTopK * H);
        for (float& v : shared) v = val(rng);
        for (float& v : partials) v = val(rng);
        for (int e = 0; e < wl::kNumExperts; ++e) {
            const size_t before = rows.size();
            for (int r = 0; r < M; ++r) {
                for (int s = 0; s < wl::kTopK; ++s) {
                    if (route[static_cast<size_t>(r)][static_cast<size_t>(s)] != e) continue;
                    rows.push_back(r);
                    slot.push_back(static_cast<uint8_t>(s));
                    const float* v = partials.data() + static_cast<size_t>(r * wl::kTopK + s) * H;
                    pair_vals.insert(pair_vals.end(), v, v + H);
                }
            }
            if (rows.size() == before) continue;
            active.push_back(e);
            offs.push_back(static_cast<int32_t>(rows.size()));
        }
    }
};

struct SweepResult {
    std::vector<std::vector<float>> out;
    int cold_reads = 0;
    int barriers   = 0;
};

// The loop of Ds41Tp4Runtime::run_tp2_prefill_wave_sweep with the reference W2.
SweepResult sweep(const std::vector<const Prompt*>& prompts, const std::array<bool, wl::kNumExperts>& resident,
                  int bank_slots, bool bulk) {
    std::array<bool, wl::kNumExperts> active{};
    SweepResult res;
    for (const Prompt* p : prompts) {
        for (int32_t e : p->active) active[static_cast<size_t>(e)] = true;
        res.out.push_back(p->shared); // the output may alias the shared expert
    }
    const auto plan = wl::plan_ascending_eid_waves(resident, active, bank_slots, bulk);
    CHECK(plan.valid);
    static const uint8_t loaded = 0;
    std::array<bool, wl::kNumExperts> read{};
    for (const auto& w : plan.waves) {
        std::array<const uint8_t*, wl::kNumExperts> slots{};
        for (uint16_t e : w.hot_eids) slots[e] = &loaded;
        for (uint16_t e : w.cold_eids) {
            CHECK(!resident[e] && !read[e]);
            read[e] = true;
            slots[e] = &loaded;
        }
        res.cold_reads += w.num_cold();
        res.barriers += w.num_cold() > 0;
        for (size_t s = 0; s < prompts.size(); ++s) {
            const Prompt& p = *prompts[s];
            const auto part = wl::find_wave_csr_slice(p.active.data(), static_cast<int>(p.active.size()), w.e_lo, w.e_hi);
            CHECK(part.valid);
            if (part.ei_count == 0) continue;
            uint32_t fault = 0;
            CHECK(sp::tp2_w2_wave_accum_ref_host(p.offs.data() + part.ei_begin, p.active.data() + part.ei_begin,
                                                 part.ei_count, slots.data(), p.rows.data(), p.slot.data(),
                                                 p.pair_vals.data(), res.out[s].data(), res.out[s].data(), Prompt::H, &fault));
            CHECK(fault == 0u);
        }
    }
    return res;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// The copies can sit in the queue while the host binds a bank and publishes a seed.
enum class Damage { None, Pinned, Duplicate, Evict, Overwrite, Order };
bool mapped_sweep(const Prompt& p, int step, Damage damage) {
    constexpr int E = wl::kNumExperts;
    const int n = int(p.active.size());
    std::array<bool, E> resident{}, active{}, written{};
    std::array<const uint8_t*, E> slots{}, saved{};
    std::vector<int> needed;
    for (int e : p.active) {
        active[e] = true;
        if ((e * 17 + 3) % 5 < 3) {
            resident[e] = true;
            slots[e] = at(e);
        } else needed.push_back(e);
    }
    std::array<int32_t, 3 * E + 2> pin{};
    pin.front() = pin.back() = -1;
    auto* map = pin.data() + 1;
    const int hot = wl::resident_w13_map(map, p.active.data(), n, resident.data(), slots.data());
    CHECK(hot > 1 && hot + int(needed.size()) == n && pin.front() == -1 && pin.back() == -1);
    const int victim = p.active[map[hot - 1]];
    if (damage == Damage::Pinned) std::memset(map + E, 0, E * sizeof(*slots.data()));
    if (damage == Damage::Duplicate) map[1] = map[0];
    std::memcpy(saved.data(), map + E, sizeof(saved));
    std::vector<float> vals(p.pair_vals.size()), out = p.shared;
    auto source = p.pair_vals;
    if (damage == Damage::Order) {
        std::vector<int> first_pair(p.M);
        for (size_t j = 0; j < p.slot.size(); ++j) {
            if (p.slot[j] == 0) first_pair[p.rows[j]] = int(j);
            if (p.slot[j] == 1) {
                auto a = source.begin() + first_pair[p.rows[j]] * p.H;
                std::swap_ranges(a, a + p.H, source.begin() + j * p.H);
            }
        }
    }
    const auto write = [&](int i, const auto& table) {
        if (i < 0 || i >= n || written[i] || table[p.active[i]] != at(p.active[i])) return false;
        written[i] = true;
        std::copy(source.begin() + p.offs[i] * p.H, source.begin() + p.offs[i + 1] * p.H,
                  vals.begin() + p.offs[i] * p.H);
        return true;
    };
    for (int j = 0; j < hot; ++j) if (!write(map[j], saved)) return false;
    if (damage == Damage::Evict) slots[victim] = at(E);
    if (damage == Damage::Overwrite) vals[p.offs[map[hot - 1]] * p.H] += 20;
    int lo = 0;
    for (int start = 0, idx = 0; start < int(needed.size()); ++idx) {
        const int end = std::min(int(needed.size()), start + step + idx % 3);
        const int hi = end == int(needed.size()) ? E : needed[end];
        const auto wave = wl::make_eid_wave(resident, active, idx, lo, hi);
        const auto part = wl::find_wave_csr_slice(p.active.data(), n, lo, hi);
        CHECK(part.valid && wave.num_active_cold() == end - start);
        for (int e : wave.active_cold_eids) slots[e] = at(e);
        for (int j = start; j < end; ++j) {
            const int i = map[hot + j];
            if (!write(i, slots) || p.active[i] != needed[j]) return false;
        }
        for (int e : wave.hot_eids) if (slots[e] != saved[e]) return false;
        const int first = part.ei_begin, count = part.ei_count;
        uint32_t fault = 0;
        CHECK(sp::tp2_w2_wave_accum_ref_host(p.offs.data() + first, p.active.data() + first, count, slots.data(),
                                             p.rows.data(), p.slot.data(), vals.data(), out.data(), out.data(), p.H, &fault));
        CHECK(!fault);
        for (int e : wave.active_eids) slots[e] = nullptr;
        lo = hi;
        start = end;
    }
    return same_bits(out, sweep({&p}, resident, 40, false).out[0]);
}

void test_resident_w13() {
    for (const char* v : {"", "0", "1", "99", "768", "2000", "-200", "100x", "99999999999"})
        CHECK(!wl::early_w13_vote(v));
    CHECK(!wl::early_w13_vote(nullptr));
    const uint64_t v = wl::early_w13_vote("300");
    const uint64_t votes[] = {v | 1 | (378ULL << 16), v | 6 | (360ULL << 32)};
    const uint64_t split[] = {v, wl::early_w13_vote("200")}, off[] = {v, 0};
    CHECK(wl::early_w13_agreed(votes) == 300 && !wl::early_w13_agreed(split));
    CHECK(!wl::early_w13_agreed(nullptr) && !wl::early_w13_agreed(off));
    for (int world : {1, 2, 3, 4}) CHECK(ds41::tp::tp_feature_policy(world).short_last_chunk == (world == 2));
    for (int world : {1, 2, 3, 4}) CHECK(ds41::tp::tp_feature_policy(world).rotate_idle == (world == 1) &&
                                         ds41::tp::tp_feature_policy(world).shared_copy == (world == 1));
    { // two nodes with other values do not start, and nothing changes while both are off
        const uint64_t seed = wl::prefill_seed_startup_tag(16u, 24u, false);
        std::vector<uint64_t> tags;
        for (uint64_t t : {uint64_t{0}, seed}) for (int few : {0, 100, 2400, 16384}) for (int beside : {0, 128, 2400, 16384}) tags.push_back(wl::short_last_chunk_startup_tag(t, few, beside));
        CHECK(tags[0] == 0ULL && tags[16] == seed);
        std::sort(tags.begin(), tags.end());
        CHECK(std::adjacent_find(tags.begin(), tags.end()) == tags.end());
    }
    CHECK(!wl::early_w13_layer(0, 100) && !wl::early_w13_layer(100, 0) && !wl::early_w13_layer(100, 1));
    CHECK(wl::early_w13_layer(100, 2));
    for (int limit : {100, 200, 300, 600, 767}) {
        CHECK(wl::early_w13_vote(std::to_string(limit).c_str()) == uint64_t(limit) << 3);
        CHECK(wl::short_last_chunk(limit, 100, 16384, true));
        CHECK(wl::short_last_chunk(limit, limit, 100000, true));
        CHECK(!wl::short_last_chunk(limit, limit + 1, 16384, true));
        CHECK(!wl::short_last_chunk(limit, 300, 16384, false));
        CHECK(!wl::short_last_chunk(limit, 300, 0, true));
    }
    std::mt19937 rng(59);
    for (int m : {100, 200, 300, 600, 767}) {
        const Prompt p(m, wl::kNumExperts, rng);
        for (int step : {1, 4, 8, 18, 30, 384}) CHECK(mapped_sweep(p, step, Damage::None));
        for (Damage d : {Damage::Pinned, Damage::Duplicate, Damage::Evict, Damage::Overwrite, Damage::Order})
            CHECK(!mapped_sweep(p, 8, d));
    }
}

// Optional wave records, one line per rank, block and layer. The cuts give the
// cold count of each prefix. Any order inside their intersections has the same cost.
void replay_w13(const char* path) {
    struct Wave { int n, cold; double start, end, host; };
    struct Layer { int rows = 0; double gap = 0; std::vector<Wave> waves; };
    std::map<int, std::map<int, std::array<Layer, 2>>> blocks;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        for (char& ch : line) if (ch == '[' || ch == ']' || ch == ',') ch = ' ';
        std::istringstream s(line);
        int r, block, l;
        CHECK(s >> r >> block >> l && (r == 0 || r == 1) && l >= 0 && l < 40);
        auto& a = blocks[block][l][r];
        CHECK(!a.rows && (s >> a.rows >> a.gap));
        Wave w{};
        double wait;
        int h32, c32;
        while (s >> w.n) {
            CHECK(s >> w.cold >> w.start >> w.end >> w.host >> wait >> h32 >> c32);
            CHECK(w.cold > 0 && w.cold <= w.n && w.end >= w.start && h32 >= w.n - w.cold && c32 >= w.cold);
            a.waves.push_back(w);
        }
        CHECK(s.eof() && !a.waves.empty());
    }
    CHECK(!blocks.empty());
    std::puts("block rows rank waves early after_first gross hidden lost net locked (us)");
    for (const auto& [block, layers] : blocks) {
        int rows = 0;
        using Cost = std::array<double, 8>;
        Cost totals[3]{};
        for (const auto& [l, ranks] : layers) {
            CHECK(ranks[0].rows == ranks[1].rows);
            rows = std::max(rows, ranks[0].rows);
            std::map<int, int> cuts;
            int n = 0, cold = 0;
            for (const auto& a : ranks) {
                int i = 0, j = 0;
                for (auto w : a.waves) {
                    i += w.n;
                    j += w.cold;
                    CHECK(cuts.emplace(i, j).first->second == j);
                }
                CHECK(!n || (i == n && j == cold));
                n = i;
                cold = j;
            }
            constexpr int E = wl::kNumExperts;
            CHECK(n <= E);
            std::array<int32_t, E> ids{};
            std::array<bool, E> resident{};
            std::array<const uint8_t*, E> slots{};
            int i = 0, j = 0;
            for (auto [end, count] : cuts) {
                CHECK(count > j && count - j <= end - i);
                for (; i < end; ++i) {
                    ids[i] = i;
                    if (j < count) ++j;
                    else { resident[i] = true; slots[i] = at(i); }
                }
            }
            std::array<int32_t, 3 * E> map{};
            const int hot = wl::resident_w13_map(map.data(), ids.data(), n, resident.data(), slots.data());
            CHECK(hot == n - cold);
            Cost cost[2]{};
            for (int r : {0, 1}) {
                const auto& a = ranks[r];
                int left = 0, cursor = hot;
                const auto move = [](Wave w) { return (w.n - w.cold) * std::min(23.5, (w.end - w.start) * 2 / (3 * w.n)); };
                double work = 0;
                for (auto w : a.waves) {
                    for (int k = 0; k < w.cold; ++k) {
                        const int ei = map[cursor++];
                        CHECK(ei >= left && ei < left + w.n && !resident[ei]);
                    }
                    left += w.n;
                    work += move(w);
                }
                CHECK(cursor == n);
                cost[r][0] = double(a.waves.size());
                cost[r][3] = std::max(0., std::min(a.gap, hot * 23.5) - 50);
                if (!wl::early_w13_layer(hot, cold)) continue;
                // Preserve gaps. A wave can advance at most to host submission, or not at all if locked.
                double lead = a.gap - 100 - work, locked = lead;
                for (auto w : a.waves) {
                    lead = std::min(lead, std::max(0., w.start - w.host)) + move(w);
                    locked = std::min(locked, 0.) + move(w);
                }
                const double hidden = std::clamp(a.gap - 100, 0., work), tax = 50 + .08 * hidden;
                cost[r][1] = hot;
                cost[r][2] = hot - (a.waves.front().n - a.waves.front().cold);
                cost[r][4] = hidden;
                cost[r][5] = hidden - lead;
                cost[r][6] = lead - tax;
                cost[r][7] = locked - tax;
            }
            for (size_t k = 0; k < cost[0].size(); ++k) {
                for (int r : {0, 1}) totals[r][k] += cost[r][k];
                totals[2][k] += std::min(cost[0][k], cost[1][k]);
            }
        }
        for (int r : {0, 1, 2}) {
            std::printf("%d %d %s", block, rows, r == 2 ? "min" : r ? "1" : "0");
            for (double v : totals[r]) std::printf(" %.1f", v);
            std::puts("");
        }
    }
}

// Prompts that share a sweep get the bits of a sweep of their own, and of the canonical sum.
void test_joint_tail_sweep() {
    std::mt19937 rng(46);
    for (int n : {1, 2, 3, 4}) {
        for (int resident_slots : {192, 252, 384}) {
            std::vector<Prompt> prompts;
            for (int s = 0; s < n; ++s) prompts.emplace_back(40 + 37 * s, s % 2 ? 60 : wl::kNumExperts, rng);
            std::vector<const Prompt*> all;
            for (const Prompt& p : prompts) all.push_back(&p);
            std::array<bool, wl::kNumExperts> resident{};
            std::vector<int> eids(wl::kNumExperts);
            std::iota(eids.begin(), eids.end(), 0);
            std::shuffle(eids.begin(), eids.end(), rng);
            for (int i = 0; i < resident_slots; ++i) resident[static_cast<size_t>(eids[static_cast<size_t>(i)])] = true;

            for (bool bulk : {true, false}) {
                for (int bank : {16, 40, 64}) {
                    const auto joint = sweep(all, resident, bank, bulk);
                    int solo_reads = 0, solo_barriers = 0;
                    for (int s = 0; s < n; ++s) {
                        const Prompt& p = prompts[static_cast<size_t>(s)];
                        const auto solo = sweep({&p}, resident, bank, bulk);
                        std::vector<float> want(p.shared.size());
                        sp::canonical_combine_f32_host(p.shared.data(), p.partials.data(), want.data(), p.M, Prompt::H);
                        CHECK(same_bits(joint.out[static_cast<size_t>(s)], solo.out[0]));
                        CHECK(same_bits(solo.out[0], want));
                        solo_reads += solo.cold_reads;
                        solo_barriers += solo.barriers;
                    }
                    CHECK(joint.cold_reads <= solo_reads && joint.barriers <= solo_barriers);
                    if (bulk) {
                        CHECK(joint.cold_reads == wl::kNumExperts - resident_slots);
                        CHECK(solo_reads == n * joint.cold_reads && solo_barriers == n * joint.barriers);
                    }
                }
            }
        }
    }
}

// Larger banks change where the waves end, never the bits. Fewer waves mean fewer NVMe barriers.
void test_bank_size_keeps_bits() {
    std::mt19937 rng(47);
    const Prompt p(300, wl::kNumExperts, rng);
    std::array<bool, wl::kNumExperts> resident{};
    for (int e = 0; e < wl::kNumExperts; ++e) resident[static_cast<size_t>(e)] = e % 3 != 0; // 128 cold
    const auto b16 = sweep({&p}, resident, 16, true), b32 = sweep({&p}, resident, 32, true);
    const auto b40 = sweep({&p}, resident, 40, true), b64 = sweep({&p}, resident, 64, true);
    CHECK(b16.barriers == 8 && b32.barriers == 4 && b40.barriers == 4 && b64.barriers == 2);
    CHECK(same_bits(b16.out[0], b32.out[0]) && same_bits(b16.out[0], b40.out[0]) && same_bits(b16.out[0], b64.out[0]));
}

std::string read_text(const char* path) {
    std::ifstream f(path);
    std::stringstream s;
    s << f.rdbuf();
    CHECK(!s.str().empty());
    return s.str();
}

// What the units above cannot see: the runtime uses them.
void test_wiring() {
    const std::string waves = read_text("src/runtime/26b_tp2_prefill_waves.cuh");
    const std::string moe   = read_text("src/runtime/26_moe.cuh");
    const std::string fwd   = read_text("src/runtime/29_decode_forward.cuh");
    const std::string pair  = read_text("src/runtime/28b_prefill_paired_32k.cuh");
    const std::string init  = read_text("src/runtime/22_init_lifecycle.cuh");
    const auto has = [](const std::string& s, const char* what) { return s.find(what) != std::string::npos; };
    unsetenv("DS41_TP2_WAVE_RESET");
    CHECK(!tma::env_wave_reset());
    setenv("DS41_TP2_WAVE_RESET", "1", 1);
    CHECK(tma::env_wave_reset());
    unsetenv("DS41_TP2_WAVE_RESET");
    const auto valid_reset = [&](const std::string& code) {
        return has(code, "const bool reset = scalar || !comm_.tp2_wave_reset;") &&
               has(code, "reset && !check_cuda(cudaMemsetAsync(ctrs, 0, 4u * sizeof(uint32_t), stream_)") &&
               has(code, "d_moe_num_tiles_, reset ? nullptr : ctrs);") && has(code, "w.w2_ctr      = ctrs;");
    };
    CHECK(valid_reset(waves));
    const auto inject = [&](const std::string& from, const char* to) {
        auto bad = waves;
        bad.replace(bad.find(from, bad.find("const bool reset =")), from.size(), to);
        CHECK(!valid_reset(bad));
    };
    inject("scalar || ", "");
    // The early launch of DS41_PREFILL_EARLY_W13 runs no tile splitter, so it has to be a scalar one, which clears by itself.
    CHECK(has(waves, "(tp2_wave_tma_ok(c) ? any_tma : any_scalar) = true;"));
    CHECK(has(waves, "if (tp2_early_w13_chunk_ && forward_is_prefill_ && n_chunks == 1 && !bind_csr && !any_tma && !one_w2 &&"));
    CHECK(has(waves, "const bool scalar = !c.joined && !tp2_wave_tma_ok(c);"));
    inject("reset ? nullptr : ctrs", "nullptr");
    const auto splitter = read_text("src/runtime/12_moe_router_csr.cuh");
    const auto split = splitter.find("void rt_moe_split_sparse_dense_w1w3_kernel(");
    CHECK(splitter.find("work_ctr_to_zero[0] = 0u;", split) < splitter.find("const int n_act", split));
    const auto kernels = read_text("include/ds41_tp2_prefill_tma.cuh");
    const auto w13 = kernels.find("inline cudaError_t launch_tp2_wave_w1w3(");
    CHECK(w13 != std::string::npos && kernels.find("w2_ctr", w13) == std::string::npos);
    CHECK(has(read_text("include/ds41_prefill_w2_l2reuse.cuh"), "atomicAdd(work_ctr, 1u)"));
    // Chunks that run one by one after all: the command of their pass did not tell the other rank about a lone request.
    for (const char* path : {"src/runtime/28c_tp1_layer_major.cuh", "src/runtime/28d_shared_prefill.cuh"}) {
        const std::string text = read_text(path);
        const size_t from = text.find("const auto one_by_one = [&](const char* reason) {");
        const size_t clear = text.find("if (weights_->world_size() > 1) tp2_alone_ = false;", from);
        CHECK(from != std::string::npos && clear < text.find("forward_tokens(", from));
    }
    CHECK(has(read_text("src/runtime/26d_tp2_idle_load.cuh"), "cudaMemsetAsync(ctrs + 1, 0,"));
    CHECK(has(read_text("include/ds41_tp2_split_moe.cuh"), "cudaMemsetAsync(d_pool_used, 0, sizeof(uint32_t), stream)"));
    CHECK(has(waves, "fill_wave_table(") && has(waves, "launch_tp2_prefill_wave_tma("));
    // The table of a sweep holds the maps of the kernel that reads it, and the memory plan counts them.
    CHECK(has(waves, "tp2_pf_pipe_ ? tp2_pf_pipe_maps_ : tp2_pf_slot_maps_") && has(waves, "w.pipe        = tp2_pf_pipe_;"));
    CHECK(has(init, "ds41::tp2_prefill_tma::env_pipe(offload_spec.inter_per_rank))"));
    // A joined launch cannot take the pipelined kernel, so its tables hold the other maps.
    CHECK(has(waves, "tp2_pf_pipe_ = false; // reads the rows of one chunk only"));
    // The copies of cold experts come behind the reads of the wave and in front of its table. Seeds keep their source.
    CHECK(has(waves, "if (joined && !tp2_copy_refs_.empty() && !tp2_copy_cold(") && has(waves, "tp2_admit_seed(seed, cold_slot(bank"));
    CHECK(waves.find("!tp2_copy_cold(wave") < waves.find("wl::build_wave_effective_ptrs(wave"));
    // The joined kernels neither count for the P24D kernels of all world sizes nor for the waves of one chunk.
    const std::string tiled = read_text("include/ds41_prefill_w1w3_tiled.cuh");
    const auto own = tiled.find("init_prefill_w1w3_joined_kernel_attributes()");
    CHECK(own != std::string::npos && tiled.find("_kernel<false, false, true, true>") > own && tiled.find("_kernel<false, 96, true, true>") > own);
    CHECK(has(waves, "tp2_join_on_ = tma::join_from_env(weights_->world_size()) && init_tp2_join();\n    return true;"));
    CHECK(has(waves, "launch_tp2_prefill_w1w3_slots(") && has(waves, "launch_tp2_prefill_w2_wave_accum_slots("));
    const auto early = waves.find("wl::resident_w13_map(");
    CHECK(waves.find("tp2_stream_guess(layer + 1)") < early && early < waves.find("tp2_pf_stream_.next_wave("));
    CHECK(has(waves, "w13_map && !with_w2 ? h_tp2_pf_num_active_") && has(waves, "cold_map += wave.num_active_cold()"));
    CHECK(has(waves, "w13_map ? d_active_exp_ : act, w13_map") && has(waves, "offs, act, ei_count, slots, d_expert_rows_"));
    CHECK(has(waves, "early && cudaStreamSynchronize(rt->stream_)") && has(init, "wl::early_w13_agreed("));
    CHECK(has(waves, "tp2_early_w13_chunk_ = tp2_alone_ && ") && has(waves, "tp2_few_guesses_chunk_ = tp2_alone_ && ") && has(waves, "tp2_pf_stream_.launched(id, 0u, 0u, {}, [&] {\n                    return"));
    // DS41_PREFILL_SEED_BESIDE: fork behind the last wave, all copies on the other stream with a counter of their own, and
    // the event that frees their slots behind them. The next experts and the end of the pass join that stream.
    const auto beside = waves.find("        if (seeds_beside) {"), loop = waves.find("for (size_t at = 0u; at < needed.size(); ++idx)");
    const auto in_order = [&](std::initializer_list<const char*> parts) {
        size_t at = beside;
        for (const char* p : parts) if ((at = waves.find(p, at)) == std::string::npos) return false;
        return at < waves.find("tp2_pf_stream_.stats()", beside);
    };
    CHECK(loop < beside && beside != std::string::npos);
    CHECK(in_order({"cudaEventRecord(tp2_promo_ev_[0], stream_)", "cudaStreamWaitEvent(s_promo_, tp2_promo_ev_[0], 0)", "tp2_promo_open_ = drain_on_failure.copies = true;",
                    "d_tp2_work_ctrs_, s_promo_, err_out)", "release_hold(", "launched(id, 0u, 0u, {}", "cudaEventRecord(tp2_pf_bank_ev_[id & 1u], s_promo_)"}));
    CHECK(has(waves, "for (; !seeds_beside && seeded < seeds.size(); ++seeded)") &&
          has(waves, "if (cudaStreamSynchronize(rt->s_promo_) == cudaSuccess) (void)rt->tp2_pf_stream_.drain(/*copies_over=*/true);"));
    CHECK(moe.find("if (!join_tp2_promo(err_out)) return false;") < moe.find("run_tp2_prefill_wave_sweep("));
    CHECK(has(moe, "run_tp2_prefill_wave_sweep(") && has(fwd, "run_tp2_prefill_wave_sweep("));
    CHECK(has(fwd, "drain_tp2_pf_prestream("));
    CHECK(has(init, "plan_prefill_banks(") && has(init, "DS41_TP2_CAP_PROFILE") && has(init, "drain_tp2_pf_prestream("));
    CHECK(has(pair, "tp2_layer_major_gate().reject_reason()") && has(fwd, "tp2_lm_ready_ || split_prefill_ok()"));
    // W2 groups: the map is queued before the host reads the CSR, its counts are read behind that, and the order of the rows is
    // part of what the ranks agree on. A layer that keeps the plain order builds its tile list where it always did.
    const auto map = moe.find("tp2_launch_groups(M, d_num_active"), csr = moe.find("tp2_read_chunk_csr(d_num_active, chunk");
    CHECK(map != std::string::npos && csr != std::string::npos && map < csr && csr < moe.find("tp2_take_groups(layer_id, chunk)"));
    CHECK(moe.find("tp2_group_.on = false;") < map && has(moe, "(one_w2 && !tp2_group_.on)"));
    // A pass that can stop for a running answer keeps the plain order.
    CHECK(has(moe, "const bool map = one_w2 && tp2_groups_for(M);"));
    CHECK(has(waves, "return tp2_group_ready_ && prefill_slice_cuts_ == nullptr && ds41::w2_group::worth_it("));
    // The comparison of the ranks in front of every pass has the order of the rows in it.
    CHECK(has(fwd, "if (tp2_one_w2_for(M) && tp2_groups_for(M)) wire ^= ds41::w2_group::agreement_tag();"));
    // After a failed fence the GPU may still copy into the tables, so the end of the runtime passes its flag on.
    CHECK(has(init, "release_tp2_groups(preserve_gpu_bufs);") && !has(init, "release_tp2_groups()"));
    CHECK(has(pair, "release_p32k_groups(preserve_gpu_bufs);"));
    // Four ranks with the switch off send what they sent before: the switch is in a vote that was there, a new one comes only with it.
    CHECK(has(pair, "kBootAgreeTag ^ 0x5A5A5A5A5A5A5A5AULL ^ group_tag);") && has(pair, "if (group_tag != 0ULL) init_p32k_groups();"));
    for (const char* mem : {"d_p32k_group_mem_", "h_p32k_group_saved_"}) CHECK(has(pair, (std::string("ds41::w2_group::drop(") + mem + ", preserve_gpu_bufs, ").c_str()));
    for (const char* mem : {"d_tp2_group_mem_", "h_tp2_group_bounds_"}) CHECK(has(waves, (std::string("ds41::w2_group::drop(") + mem + ", preserve_gpu_bufs, ").c_str()));
    for (const bool keep : {false, true}) {
        int freed = 0, some = 0;
        int* p = &some;
        ds41::w2_group::drop(p, keep, [&](int*) { ++freed; });
        ds41::w2_group::drop(p, keep, [&](int*) { ++freed; }); // nothing is left to free
        CHECK(p == nullptr && freed == (keep ? 0 : 1));
    }
    for (int w = 1; w <= 4; ++w) CHECK(ds41::tp::tp_feature_policy(w).w2_row_table == ds41::w2_group::world_ok(w) &&
                                     ds41::tp::tp_feature_policy(w).w2_row_parts == ds41::w2_group::pair_world_ok(w));
    // A rank without the tables turns off the groups of both, not the single pass.
    const size_t groups_vote = waves.find("cluster_vote_ranks(tp2_group_ready_, ds41::w2_group::agreement_tag())"),
                 pass_vote   = waves.find("cluster_vote_ranks(why == nullptr, tag)");
    CHECK(groups_vote < pass_vote && pass_vote != std::string::npos);
    const std::string between = waves.substr(groups_vote, pass_vote - groups_vote);
    CHECK(has(between, "if (groups.transport_ok && !groups.accepted && tp2_group_ready_) {") && has(between, "release_tp2_groups("));
    CHECK(has(waves, "if (!wg::env_switch(tp_policy_.w2_groups) ||") &&
          has(init, "(ds41::w2_group::env_switch(tp_policy_.w2_groups) && ds41::w2_group::world_ok("));
    CHECK(has(init, "DS41_PREFILL_W2_GROUP=1: ignored"));
    // Without groups the ranks compare the value they always did.
    CHECK(has(fwd, "if (p32k_group_.world != 0) extra_agree = ds41::paired_32k::fold_u64_fnv1a(extra_agree, 1ULL);") &&
          !has(fwd, "p32k_group_.world != 0 ? 1ULL : 0ULL"));
    // Every constant that decides about groups is part of what the ranks compare.
    uint64_t h = 14695981039346656037ull;
    for (const uint64_t v : {ds41::w2_group::kMapRevision, uint64_t(ds41::w2_group::kPairGain), uint64_t(ds41::w2_group::kVisitCost),
                             uint64_t(ds41::w2_group::kFixedCost), uint64_t(ds41::w2_group::kMinSavedVisits), uint64_t(ds41::w2_group::kMaxTail)})
        h = (h ^ v) * 1099511628211ull;
    CHECK(ds41::w2_group::agreement_tag() == h);
}

} // namespace

// One node: 2,304 columns, raw slots of 18 MiB only.
void test_one_node_slots() {
    CHECK(tma::enabled_for(1152) && tma::enabled_for(2304) && !tma::enabled_for(576) && !tma::enabled_for(768));
    const auto raw = ds41::tp::make_offload_blob_offsets(2304);
    CHECK(raw.slot_bytes == 2u * kSlot);
    tma::SlotIndex index;
    index.clear(raw);
    CHECK(index.add_slab(at(0), 123) && index.add_slab(at(1000), 24));
    CHECK(index.find(at(2)) == 1 && index.find(at(1)) == -1 && index.find(at(1002)) == 124);
    CHECK(!index.add_slab(at(245), 1)); // the last half of the first slab
    std::vector<tma::TensorMapBytes> maps(2u * static_cast<size_t>(index.size()));
    std::array<const uint8_t*, tma::kExperts> bases{};
    bases[7] = at(1002);
    auto table = std::make_unique<tma::WaveTable>();
    CHECK(tma::fill_wave_table(bases.data(), index, maps, *table));
    CHECK(table->s1[7] == at(1002) + raw.off_s1 && table->s3[7] == at(1002) + raw.off_s3);
    CHECK(table->w2[7] == at(1002) + raw.off_w2 && table->s2[7] == at(1002) + raw.off_s2);
    index.clear();
    CHECK(index.size() == 0 && index.raw().slot_bytes == kSlot);
    CHECK(tma::w1w3_blocks(960, 3, 2304) == 2 * tma::w1w3_blocks(960, 3));
}

// DS41_TP2_PREFILL_ONE_W2: the switch, the copies of the W2 half, their room, and the bands of two ranks.
void test_one_w2_pass() {
    namespace ow = ds41::tp2_one_w2;
    for (const char* v : {static_cast<const char*>(nullptr), "", "x", "-1", "12a"}) CHECK(ow::parse_min_rows(v, 0) == 0);
    CHECK(ow::parse_min_rows("0", 7) == 0 && ow::parse_min_rows("1", 0) == ow::kMinRowsDefault);
    CHECK(ow::parse_min_rows("8192", 0) == 8192 && ow::parse_min_rows("300", 0) == ow::kMinRowsFloor);
    for (const char* v : {static_cast<const char*>(nullptr), "", "1", "x", "-1", "00"}) CHECK(ow::parse_hints(v));
    CHECK(!ow::parse_hints("0"));

    // A copy gives W2 the same bytes as the slot: weights, scales and the wide rows behind packed scales.
    const auto raw = ds41::tp::make_offload_blob_offsets(1152);
    std::vector<uint8_t> memory(raw.slot_bytes + 256u), copied(raw.slot_bytes + 256u);
    const auto align = [](std::vector<uint8_t>& v) { return v.data() + (256u - reinterpret_cast<uintptr_t>(v.data()) % 256u) % 256u; };
    uint8_t* const slot = align(memory);
    uint8_t* const copy = align(copied);
    std::mt19937 rng(5);
    for (auto& b : memory) b = static_cast<uint8_t>(rng());
    for (const bool compact : {false, true}) {
        const auto part = ow::w2_part(raw, compact);
        CHECK(part.bytes % 16u == 0u && part.stride >= part.bytes && part.stride % ow::kStashAlign == 0u);
        CHECK(part.from + part.bytes <= (compact ? kPacked.stride_bytes : raw.slot_bytes));
        std::memcpy(copy, slot + part.from, part.bytes);
        const uint8_t* const ref = tp2::make_slot_ref(slot, compact);
        const auto view = tp2::view_expert_slot(ref, raw);
        const auto a = ow::refs_in_slot(ref, raw), b = ow::refs_in_copy(copy, ref, raw);
        CHECK(a.w2 == view.w2 && tp2::slot_ref_address(a.s2) == view.s2 && tp2::slot_ref_is_compact(a.s2) == compact);
        CHECK(tp2::slot_ref_is_compact(b.s2) == compact);
        CHECK(std::memcmp(a.w2, b.w2, raw.w2_bytes) == 0);
        const size_t scales = compact ? kPacked.off_w2 - kPacked.off_s2 : raw.s2_bytes; // with the wide rows
        CHECK(std::memcmp(tp2::slot_ref_address(a.s2), tp2::slot_ref_address(b.s2), scales) == 0);
        CHECK(b.w2 >= copy && b.w2 + raw.w2_bytes <= copy + part.bytes);
    }

    // The copies stay inside the two buffers, clear of the rows that this rank keeps, and apart from each other.
    const auto stride = ow::w2_part(raw, true).stride;
    constexpr size_t kRow = static_cast<size_t>(ds41::kHiddenSize) * sizeof(float);
    uint8_t* const shared = reinterpret_cast<uint8_t*>(uintptr_t{0x100000040});
    uint8_t* const out    = reinterpret_cast<uint8_t*>(uintptr_t{0x200000080});
    for (const int rows : {4096, 4097, 12000, 16384}) {
        const int own = (rows + 1) / 2;
        const auto s = ow::plan_stash(shared, out, 16384, own, stride);
        CHECK(s.capacity() == s.ranges[0].pieces + s.ranges[1].pieces && s.capacity() >= 150);
        CHECK(s.at(-1) == nullptr && s.at(s.capacity()) == nullptr);
        for (int i = 0; i < s.capacity(); ++i) {
            uint8_t* const p = s.at(i);
            const bool first = i < s.ranges[0].pieces;
            uint8_t* const lo = first ? shared : out + static_cast<size_t>(own) * kRow;
            uint8_t* const hi = (first ? shared : out) + 16384u * kRow;
            CHECK(reinterpret_cast<uintptr_t>(p) % ow::kStashAlign == 0u && p >= lo && p + stride <= hi);
            CHECK(i == 0 || i == s.ranges[0].pieces || p == s.at(i - 1) + stride);
        }
    }
    CHECK(ow::plan_stash(nullptr, out, 16384, 8192, stride).capacity() == 0);
    CHECK(ow::plan_stash(shared, out, 16384, 16385, stride).capacity() == 0);
    CHECK(ow::room_for_all(149, 235) && !ow::room_for_all(148, 235));
    CHECK(ow::hold_budget(80) == 30 && ow::hold_budget(0) == 0);

    // Two ranks have a band plan for every chunk, inside the slots of the ring. Three and four keep theirs.
    using ds41::prefill_p16b::plan_w2_direct_mr_bands;
    for (int m = 1024; m <= 16384; m += m < 4700 ? 1 : 61) {
        const auto p = plan_w2_direct_mr_bands(m, 5120, 12u << 20, 0, 0, 0, -1, 2);
        CHECK(p.valid && p.q_bytes <= (12u << 20) && p.num_bands * p.band_cols == 5120);
        CHECK(p.q_rows == static_cast<int>(ds41::tp::sp_stride(m, 2)) && p.num_bands * (p.tiles_per_band / p.sub_nt) <= 32);
    }
    CHECK(plan_w2_direct_mr_bands(16384, 5120, 12u << 20, 0, 0, 0, -1, 2).num_bands == 20);
    CHECK(plan_w2_direct_mr_bands(12288, 5120, 12u << 20, 0, 0, 0, -1, 2).num_bands == 10);
    for (const int world : {3, 4}) CHECK(!plan_w2_direct_mr_bands(16384, 5120, 5u << 20, 0, 0, 0, -1, world).valid);
}

// DS41_PREFILL_W2_GROUP: the switch, the two halves of a chunk and their packets.
void test_w2_group_plan() {
    namespace wg = ds41::w2_group;
    for (const bool on : {false, true}) {
        for (const char* v : {static_cast<const char*>(nullptr), ""}) CHECK(wg::parse_switch(v, on) == on);
        for (const char* v : {"0", "2", "x", "01", "1 "}) CHECK(!wg::parse_switch(v, on));
        CHECK(wg::parse_switch("1", on));
    }
    // Two nodes only, and no other number is told that it ignores a switch nobody set.
    for (int w = 1; w <= 4; ++w) CHECK(ds41::tp::tp_feature_policy(w).w2_groups == (w == 2) && wg::world_ok(w) == (w == 2));
    CHECK(!wg::world_ok(1) && wg::world_ok(2) && !wg::world_ok(3) && !wg::world_ok(4));
    const auto plan = [](int rows, int world = 2, int packets = 20) { return wg::plan_halves(rows, 5120, 12u << 20, world, packets); };
    for (const int world : {1, 3, 4}) CHECK(!plan(16384, world).valid);
    CHECK(!plan(16384, 2, 19).valid && !plan(0).valid && !plan(-1).valid && !plan(9000).valid);
    CHECK(!wg::plan_halves(16384, 5120, 1u << 20, 2, 20).valid);
    for (int m = 1; m <= 18432; m += m < 9000 || (m > 9300 && m < 12200) || (m > 12400 && m < 16300) ? 97 : 1) {
        const auto h = plan(m);
        CHECK(m < ds41::tp2_one_w2::kMinRowsDefault || h.valid); // every chunk of the single W2 pass
        if (!h.valid) continue;
        const auto& l = h.layout;
        CHECK(l.places() >= m && l.places() <= m + 3 && l.live(0) == l.own && l.live(0) + l.live(1) == m);
        CHECK(l.to[1].first == 2 * l.to[0].stride && l.to[0].stride + l.to[1].stride == l.own && l.group_rows(0) + l.group_rows(1) == m);
        CHECK(l.group(l.to[1].first - 1) == 0 && l.group(l.to[1].first) == 1);
        // The packets cover every float that a rank keeps once, and each group sends to the ranks what the kernel expects.
        std::vector<char> col(static_cast<size_t>(h.packets()) * 2u);
        size_t at = 0;
        for (int p = 0; p < h.packets(); ++p) {
            const auto k = h.packet(p, 5120);
            CHECK(k.at == at && k.group == p / 10 && k.band == p % 10 && k.plan->band_cols == 512 && k.plan->q_rows == l.to[k.group].stride);
            CHECK(k.row0 == l.to[k.group].first && k.rows == l.group_rows(k.group) && k.plan->q_bytes <= (12u << 20));
            at += k.plan->q_elems;
        }
        CHECK(at == static_cast<size_t>(l.own) * 5120u);
        CHECK(h.packets() * 512 == 2 * 5120);
        // Any place of a rank is one row before and one after, and the padding is at the end of both.
        for (const int rank : {0, 1}) {
            for (const int i : {0, 1, l.to[0].stride - 1, l.to[0].stride, l.own - 1}) {
                CHECK(l.old_row(rank, i) == rank * l.own + i);
                CHECK(l.new_row(rank, i) == (i < l.to[0].stride ? rank * l.to[0].stride + i : l.to[1].first + rank * l.to[1].stride + i - l.to[0].stride));
                CHECK((i < l.live(rank)) == (l.new_row(rank, i) < m) && (i < l.live(rank)) == (l.old_row(rank, i) < m));
            }
        }
    }
    // The tables do not touch each other.
    std::vector<int32_t> mem(wg::Tables::bytes(16388) / 4u + 1u);
    const auto t = wg::Tables::in(mem.data(), 16388);
    const int32_t* const order[] = {t.saved, t.key, t.order, t.new_of, t.old_of, t.own, t.hist, t.bounds, t.row13, t.row2, reinterpret_cast<int32_t*>(t.rw)};
    CHECK(t.saved == mem.data() && std::is_sorted(std::begin(order), std::end(order)));
    CHECK(t.bounds - t.hist >= static_cast<ptrdiff_t>(2u * wg::Tables::strips(8194) * 384u) && t.row13 - t.bounds == 5 * 384);
    CHECK(t.slot + 16388u * 6u <= reinterpret_cast<uint8_t*>(mem.data() + mem.size()) && wg::Tables::bytes(18436) < (3u << 20));
}

// Six different experts for each row, as the router gives them.
w2_group_reference::HostCsr csr_of(const std::vector<std::array<int, 6>>& rows) {
    w2_group_reference::HostCsr c;
    std::vector<std::vector<std::pair<int, int>>> of(384);
    for (size_t r = 0; r < rows.size(); ++r) {
        auto six = rows[r];
        std::sort(six.begin(), six.end());
        for (int s = 0; s < 6; ++s) of[static_cast<size_t>(six[static_cast<size_t>(s)])].push_back({static_cast<int>(r), s});
    }
    c.offs.push_back(0);
    for (int e = 0; e < 384; ++e) {
        const auto& pairs = of[static_cast<size_t>(e)];
        if (pairs.empty()) continue;
        c.eids.push_back(e);
        for (const auto& [r, s] : pairs) {
            c.rows.push_back(r);
            c.slot.push_back(static_cast<uint8_t>(s));
            c.rw.push_back(static_cast<float>(1 + r * 6 + s));
        }
        c.offs.push_back(static_cast<int32_t>(c.rows.size()));
    }
    return c;
}

// The map of any routing moves rows only inside their rank and takes their pairs along. Each planted fault is found.
void test_w2_group_map() {
    namespace wg = ds41::w2_group;
    namespace ref = w2_group_reference;
    std::mt19937 rng(41);
    const auto random_row = [&](int from, int n) {
        std::array<int, 6> six{};
        for (int s = 0; s < 6; ++s) do six[static_cast<size_t>(s)] = from + static_cast<int>(rng() % static_cast<unsigned>(n));
            while (std::find(six.begin(), six.begin() + s, six[static_cast<size_t>(s)]) != six.begin() + s);
        return six;
    };
    int visits_apart = 0, visits_mixed = 0;
    for (const int m : {9300, 12287, 12288, 12289, 12290, 16381, 16384}) {
        const auto l = wg::plan_halves(m, 5120, 12u << 20, 2, 20).layout;
        for (const int kind : {0, 1, 2, 3, 4}) {
            std::vector<std::array<int, 6>> rows(static_cast<size_t>(m));
            for (int r = 0; r < m; ++r) {
                rows[static_cast<size_t>(r)] = kind == 0 ? random_row(0, 384)                         // no pattern
                                             : kind == 1 ? random_row(rng() % 2u ? 192 : 0, 192)     // two topics
                                             : kind == 2 ? std::array<int, 6>{3, 64, 65, 200, 382, 383} // all routes the same
                                             : kind == 3 ? random_row(0, 12)                          // few experts
                                                         : std::array<int, 6>{1, 2, 3, 4, 5, 6};
            }
            if (kind == 4) rows[static_cast<size_t>(m - 1)] = {10, 20, 30, 40, 50, 383}; // one token, six experts of its own
            const auto c = csr_of(rows);
            const int active = static_cast<int>(c.eids.size());
            for (const int self : {0, 1}) {
                const auto map = ref::make_map(l, c, self);
                CHECK(ref::check_map(l, c, map, self).empty());
                const auto reads = wg::count_reads(map.bounds.data(), 2, active);
                CHECK(reads.visits >= active && reads.visits <= 2 * active && reads.tiles >= reads.visits);
                if (kind == 2) { // the sort is stable, so nothing moves
                    CHECK(reads.visits == 12);
                    for (int i = 0; i < l.own; ++i) CHECK(map.own[static_cast<size_t>(i)] == i);
                }
                if (kind == 4 && self == 1) {
                    CHECK(reads.visits == 6 + 12 && map.own[0] == l.live(1) - 1); // the rarest row comes first
                    CHECK(map.new_of[static_cast<size_t>(m - 1)] == l.new_row(1, 0));
                }
                if (kind < 2) (kind == 0 ? visits_mixed : visits_apart) += reads.visits;
                const auto bad = [&](auto&& plant, const char* what) {
                    auto f = map;
                    plant(f);
                    const std::string found = ref::check_map(l, c, f, self);
                    if (found != what) std::fprintf(stderr, "m=%d kind=%d rank=%d: planted '%s', found '%s'\n", m, kind, self, what, found.c_str());
                    CHECK(found == what);
                };
                const auto z = [](int i) { return static_cast<size_t>(i); };
                bad([&](auto& f) { std::swap(f.old_of[z(l.new_row(0, 5))], f.old_of[z(l.new_row(1, 5))]); }, "a row left its rank");
                bad([&](auto& f) { f.old_of[z(l.new_row(0, 6))] = f.old_of[z(l.new_row(0, 5))]; }, "a row is there twice");
                bad([&](auto& f) { std::swap(f.new_of[z(7)], f.new_of[z(8)]); }, "new_of and old_of differ");
                bad([&](auto& f) { std::swap(f.own[0], f.own[1]); }, "the store puts a row elsewhere");
                bad([&](auto& f) { f.old_of[z(l.new_row(1, 3))] = -1; }, "no row at a place");
                bad([&](auto& f) { f.rw[0] += 1.f; }, "a pair has another weight");
                bad([&](auto& f) { f.slot[1] ^= 1; }, "a pair has another slot");
                bad([&](auto& f) { f.bounds[z(active - 1 + 2 * 384)] -= 1; }, "an expert has other pairs");
                bad([&](auto& f) { f.row13[0] ^= 1; }, "a pair has another row");
                int both = 0; // the first expert with rows in both halves
                while (both < active && (map.bounds[z(384 + both)] == map.bounds[z(both)] || map.bounds[z(768 + both)] == map.bounds[z(384 + both)])) ++both;
                CHECK(both < active);
                bad([&](auto& f) { f.bounds[z(384 + both)] += 1; }, "a pair is in the wrong group");
                if (l.places() > m) {
                    bad([&](auto& f) { f.old_of.back() = m - 1; }, "padding has a row");
                    if (self == 1) bad([&](auto& f) { f.own.back() = 0; }, "padding moved in the store");
                }
            }
        }
    }
    CHECK(visits_apart < visits_mixed);
}

// Four ranks: the rows of a pair of chunks in four sets that are as large as its four parts.
void test_w2_quarters() {
    namespace wg = ds41::w2_group;
    namespace ref = w2_group_reference;
    const std::array<int, 4> parts{9216, 7168, 9216, 7168};
    for (const int world : {1, 2, 3}) CHECK(wg::quarters(parts, world).world == 0);
    CHECK(wg::quarters({9216, 7168, 9216, 7167}, 4).world == 0 && wg::quarters({9216, 7168, 0, 7168}, 4).world == 0); // padding, no part
    // Extended quarters(): A2 < F1 (e.g. 32,000 = {9216,7168,8704,6912}) and A2 + B2 > 4096 are valid while
    // last <= kMaxTail, swap_span <= kMaxTail, swap_span <= own - last, and own <= 65536.
    CHECK(wg::quarters({9216, 7168, 8704, 6912}, 4).world == 4 &&
          wg::quarters({9216, 7168, 7168, 9216}, 4).world == 4 &&
          wg::quarters({9216, 7168, 9216, 9216}, 4).world == 4);
    CHECK(wg::quarters({9216, 7168, 9216, 4 * (wg::kMaxTail + 1)}, 4).world == 0 &&
          wg::quarters({4 * (wg::kMaxTail + 1), 7168, 9216, 7168}, 4).world == 0 &&
          wg::quarters({9216, 7168, 4 * (wg::kMaxTail + 1), 7168}, 4).world == 0 &&
          wg::quarters({9216, 4 * 60000, 9216, 7168}, 4).world == 0);
    const auto l = wg::quarters(parts, 4);
    CHECK(l.world == 4 && l.rows == 32768 && l.own == 8192 && l.places() == l.rows && l.n_from == 4 && l.n_to == 4);
    int first = 0;
    for (int g = 0; g < 4; ++g) {
        CHECK(l.to[g].first == first && l.from[g].first == first && l.to[g].stride == parts[static_cast<size_t>(g)] / 4 && l.from[g].stride == l.to[g].stride);
        first += parts[static_cast<size_t>(g)];
    }
    std::mt19937 rng(43);
    for (const int kind : {0, 1, 2}) {
        std::vector<std::array<int, 6>> rows(32768);
        for (size_t r = 0; r < rows.size(); ++r) {
            const unsigned topic = kind == 0 ? 0u : kind == 1 ? std::array<unsigned, 10>{0, 1, 1, 2, 2, 2, 3, 3, 3, 3}[rng() % 10u] : (r < 9216 ? 3u : static_cast<unsigned>(rng() % 3u));
            const unsigned from = kind == 0 ? 0u : topic * 96u, n = kind == 0 ? 384u : 96u;
            for (size_t s = 0; s < 6; ++s) do rows[r][s] = static_cast<int>(from + rng() % n);
                while (std::find(rows[r].begin(), rows[r].begin() + static_cast<ptrdiff_t>(s), rows[r][s]) != rows[r].begin() + static_cast<ptrdiff_t>(s));
        }
        const auto c = csr_of(rows);
        for (const int self : {0, 3}) {
            int saved = 0;
            const auto map = ref::make_quarters(l, c, self, -100000, &saved);
            CHECK(ref::check_map(l, c, map, self).empty() && !ref::first_part_in_last_set(l, map));
            CHECK((saved >= wg::kMinSavedVisits) == (kind == 1)); // only topics that were in every part save many visits
            // Without the exchange the last set does have rows of the first part, and the check says so.
            CHECK(ref::first_part_in_last_set(l, ref::sort_rows(l, c, self)));
            // On a no every table is that of the pass without a map.
            const auto same = ref::make_quarters(l, c, self, saved + 1);
            CHECK(ref::check_map(l, c, same, self).empty() && same.row13 == c.rows && same.row2 == c.rows && same.rw == c.rw && same.slot == c.slot);
            for (int i = 0; i < l.own; ++i) CHECK(same.own[static_cast<size_t>(i)] == i);
            for (size_t i = 0; i < c.eids.size(); ++i) {
                for (int g = 0; g < 4; ++g) {
                    const auto from = c.rows.begin() + c.offs[i], to = c.rows.begin() + c.offs[i + 1];
                    CHECK(same.bounds[static_cast<size_t>(g) * 384u + i] == std::lower_bound(from, to, l.from[g].first) - c.rows.begin());
                }
            }
            // A row that is exchanged with one of another rank, and one of the first part that stays behind.
            auto f = map;
            std::swap(f.old_of[static_cast<size_t>(l.new_row(0, l.own - 1))], f.old_of[static_cast<size_t>(l.new_row(1, l.own - 1))]);
            CHECK(ref::check_map(l, c, f, self) == "a row left its rank");
            f = map;
            f.old_of.back() = 0;
            CHECK(ref::first_part_in_last_set(l, f));
        }
    }
    std::vector<int32_t> mem(wg::Tables::bytes(32768) / 4u + 1u);
    const auto t = wg::Tables::in(mem.data(), 32768);
    CHECK(t.slot + 32768u * 6u <= reinterpret_cast<uint8_t*>(mem.data() + mem.size()) && t.bounds - t.hist >= static_cast<ptrdiff_t>(4u * wg::Tables::strips(8192) * 384u));
}

// The answer depends on the counts alone. It is no where the pass could lose: few rows, or experts that are all in both halves.
void test_w2_group_guard() {
    namespace wg = ds41::w2_group;
    CHECK(wg::worth_it(16384 * 6, 0) && wg::worth_it(12288 * 6, 0) && !wg::worth_it(1024 * 6, 0));
    // Measured: the real layer with the most extra visits, and layers with an even spread.
    CHECK(wg::worth_it(12288 * 6, 195) && wg::worth_it(16384 * 6, 339) && !wg::worth_it(12288 * 6, 338));
    for (int extra = 1; extra <= 384; ++extra) CHECK(!wg::worth_it(12288 * 6, extra) || wg::worth_it(12288 * 6, extra - 1));
    // From the first number of rows on that needs no counts, no count changes the answer, also at the largest chunk.
    CHECK(!wg::always_worth_it(15900 * 6) && wg::always_worth_it(15901 * 6));
    for (int rows = 15901; rows <= 18432; ++rows) for (const int extra : {0, 384}) CHECK(wg::worth_it(rows * 6, extra));
    int32_t bounds[3 * 384]{};
    const int32_t begin[] = {0, 200, 300}, mid[] = {129, 200, 428}, end[] = {200, 300, 429}; // 129 + 71, 0 + 100, 128 + 1
    for (int i = 0; i < 3; ++i) { bounds[i] = begin[i]; bounds[384 + i] = mid[i]; bounds[768 + i] = end[i]; }
    const auto r = wg::count_reads(bounds, 2, 3);
    CHECK(r.visits == 5 && r.tiles == 2 + 1 + 1 + 1 + 1);
}

struct JoinTables {
    int n_act = 0;
    std::array<int32_t, tma::kExperts> active_exp{};
    std::array<int32_t, tma::kExperts + 1> expert_offs{};
};

void test_join_plan() {
    CHECK(tma::parse_join(nullptr, 1) && !tma::parse_join(nullptr, 2) && tma::parse_join("", 1));
    CHECK(!tma::parse_join("0", 1) && tma::parse_join("1", 2));
    std::mt19937 rng(9);
    for (int round = 0; round < 60; ++round) {
        const int n = 2 + round % (tma::kJoinMaxChunks - 1), kinds = round % 3;
        std::vector<JoinTables> c(static_cast<size_t>(n));
        std::vector<std::array<int, tma::kExperts>> rows(c.size());
        std::array<int, tma::kExperts> sum{};
        int all = 0;
        for (size_t s = 0; s < c.size(); ++s) {
            for (size_t e = 0; e < sum.size(); ++e) {
                const int r = rng() % 4 == 0 ? 0 : static_cast<int>(rng() % (kinds == 0 ? 9u : kinds == 1 ? 300u : 2000u));
                rows[s][e] = r;
                sum[e] += r;
                all += r;
                if (r == 0) continue;
                const auto at = static_cast<size_t>(c[s].n_act++);
                c[s].active_exp[at] = static_cast<int32_t>(e);
                c[s].expert_offs[at + 1u] = c[s].expert_offs[at] + r;
            }
        }
        const int most = *std::max_element(sum.begin(), sum.end());
        JoinTables j;
        tma::JoinFirst first{};
        CHECK(!tma::plan_join(c.data(), n, most - 1, j, first));
        CHECK(tma::plan_join(c.data(), n, most, j, first));
        CHECK(j.expert_offs[static_cast<size_t>(j.n_act)] == all);
        // Every pair has its own place, inside the rows of its expert.
        std::vector<char> taken(static_cast<size_t>(all));
        bool ok = true;
        for (size_t s = 0; s < c.size(); ++s) {
            for (size_t i = 0; i < static_cast<size_t>(c[s].n_act); ++i) {
                const int e = c[s].active_exp[i], r = c[s].expert_offs[i + 1u] - c[s].expert_offs[i], to = first[s][i];
                int32_t* const end = j.active_exp.data() + j.n_act;
                const auto k = static_cast<size_t>(std::lower_bound(j.active_exp.data(), end, e) - j.active_exp.data());
                ok &= static_cast<int>(k) < j.n_act && j.active_exp[k] == e && to >= j.expert_offs[k] && to + r <= j.expert_offs[k + 1u];
                for (int p = to; ok && p < to + r; ++p) ok &= !std::exchange(taken[static_cast<size_t>(p)], 1);
            }
        }
        CHECK(ok && std::all_of(taken.begin(), taken.end(), [](char t) { return t == 1; }));
        // The launches cover a wave, and each fits.
        for (const int cap : {most, std::max(most, all / n)}) {
            int launches = 0;
            for (int at = 0; at < j.n_act; ++launches) {
                const int k = tma::join_experts(j.expert_offs.data(), at, j.n_act, cap);
                ok &= k >= 1 && at + k <= j.n_act && j.expert_offs[static_cast<size_t>(at + k)] - j.expert_offs[static_cast<size_t>(at)] <= cap;
                at += k;
            }
            CHECK(ok);
            // No chunk has more pairs than the cap in the runtime.
            if (all <= n * cap) CHECK(launches <= tma::kJoinMaxLaunches);
        }
    }
    JoinTables none[2]{}, j;
    tma::JoinFirst first{};
    CHECK(tma::plan_join(none, 2, 1, j, first) && j.n_act == 0 && j.expert_offs[0] == 0);
    CHECK(tma::join_bytes(65536) < (4u << 20));
}

void test_copy_plan() {
    const std::vector<uint16_t> cold{3, 7, 20, 21, 300, 383};
    std::array<int, tma::kExperts> rows{};
    rows[3] = tma::kCopyMinRows; rows[7] = tma::kCopyMinRows - 1; rows[20] = 900; rows[21] = 5000; rows[300] = 900; rows[5] = 9000;
    uint16_t out[tma::kExperts]{};
    const auto plan = [&](int slots) { return std::vector<uint16_t>(out, out + tma::plan_copies(cold, rows, slots, out)); };
    CHECK((plan(24) == std::vector<uint16_t>{3, 20, 21, 300}) && (plan(4) == std::vector<uint16_t>{3, 20, 21, 300}));
    CHECK((plan(3) == std::vector<uint16_t>{21, 20, 300}) && (plan(1) == std::vector<uint16_t>{21}) && plan(0).empty());
    CHECK(tma::plan_copies(std::vector<uint16_t>{}, rows, 24, out) == 0);
}

void test_shared_copies() {
    namespace ar = ds41::scratch_arena;
    namespace ws = ds41::tp2_ws;
    constexpr uintptr_t base = 1ULL << 34;
    const auto raw = ds41::tp::make_offload_blob_offsets(2304);
    const auto packed = tp2::compact_slot_layout(raw).stride_bytes;
    const auto layout = [](const ar::RuntimeScratchDims& dims, auto& spans) {
        ar::ScratchArena a{};
        ar::RuntimeScratchPtrs<uint16_t, ds41::longctx::PackedIndexQuery> p{};
        a.spans = &spans;
        CHECK(ar::bind_runtime_scratch_arena(a, dims, p, [](auto**, size_t, const char*) { return false; }));
        return a;
    };
    const auto check = [&](int ctx, int chats, int head, bool fit, bool compact) {
        auto d = ar::make_runtime_scratch_dims(16384, chats, ctx, 1, 2304, 2304, ds41::kHiddenSize, fit);
        std::vector<std::pair<size_t, size_t>> full, few;
        const auto arena = layout(d, full);
        d.max_m = d.max_m_pad4 = head + ws::kPadRows;
        d.eng_chunk = d.max_m;
        d.moe_pair_out_rows = ds41::moe_w2::pair_out_rows(2304, d.max_m, chats, d.hidden_size, fit);
        layout(d, few);
        CHECK(full.size() == few.size());
        std::vector<ws::Span> heads;
        for (size_t i = 0; i < full.size(); ++i) heads.push_back({full[i].first, full[i].first + few[i].second});
        tma::SlotIndex index;
        index.clear(raw);
        const uint64_t bytes = compact ? packed : raw.slot_bytes;
        std::vector<uint8_t*> slots;
        for (const auto& r : ws::cut_slots(ws::gaps(arena.peak, heads), bytes)) {
            CHECK(index.add_slab(reinterpret_cast<uint8_t*>(base + r.first), r.slots, compact));
            for (uint32_t i = 0; i < r.slots; ++i) slots.push_back(reinterpret_cast<uint8_t*>(base + r.first + i * bytes));
        }
        ws::Owner owner;
        owner.large = 1;
        const auto range_for = [&](int world, const char* v) {
            return tma::shared_copy_range(world, v, base, arena.mark(), base + full[1].first);
        };
        const auto q = range_for(1, "1");
        for (int w : {2, 3, 4}) CHECK(range_for(w, "1").begin == 0);
        CHECK(!range_for(1, nullptr).begin && !range_for(1, "0").begin && !range_for(1, "x").begin);
        CHECK(!tma::shared_copy_range(1, "1", 0, 0, 1).begin);
        const auto plan = [&](int l, int rows, ws::Span range, uint64_t stride, int limit = 16) {
            std::vector<uint8_t*> refs;
            tma::shared_copy_refs(l, rows, owner, range, slots, index, stride, limit, refs);
            return refs;
        };
        const auto refs = plan(19, 65939, q, bytes);
        if (!fit) { CHECK(!q.begin && refs.empty()); return; }
        if (compact) CHECK(plan(0, 65536, q, bytes, 24).size() == 24);
        CHECK(refs.size() == 16 && plan(0, 48000, q, bytes) == refs);
        CHECK(plan(20, 65939, q, bytes).empty() && plan(0, 47999, q, bytes).empty());
        CHECK(plan(0, 65536, {}, bytes).empty() && plan(0, 65536, q, bytes, 0).empty());
        CHECK(plan(0, 65536, q, compact ? raw.slot_bytes : packed).empty());
        // The slots decide, not the file: compact slots with a raw file are used too.
        for (const uint64_t file : {raw.slot_bytes, packed}) {
            tp2::Tp2PoolBacking pool{};
            pool.slot_bytes       = file;
            pool.resident_compact = compact;
            if (compact || file == raw.slot_bytes) CHECK(plan(19, 65939, q, pool.resident_slot_stride()) == refs);
        }
        uintptr_t last = 0;
        for (auto* ref : refs) {
            const auto at = reinterpret_cast<uintptr_t>(tp2::slot_ref_address(ref));
            CHECK(index.find(ref) >= 0 && tp2::slot_ref_is_compact(ref) == compact);
            CHECK(at >= last && at + bytes <= base + full[0].second);
            for (size_t i = full.size() - 6; i < full.size(); ++i) CHECK(at >= base + full[i].first + full[i].second);
            last = at + bytes;
        }
        // A slot crosses either edge by one byte, starts off the map, or still holds a decode expert.
        const auto p = last - bytes;
        CHECK(plan(0, 65536, {p, last}, bytes).size() == 1u);
        CHECK(plan(0, 65536, {p + 1, last + 1}, bytes).empty() && plan(0, 65536, {p - 1, last - 1}, bytes).empty());
        slots.insert(slots.begin(), reinterpret_cast<uint8_t*>(p + 4096));
        slots.insert(slots.begin(), 2, tp2::slot_ref_address(refs[0]));
        CHECK(plan(0, 65536, q, bytes) == refs);
        owner.lent = true;
        CHECK(plan(0, 65536, q, bytes).empty());
        owner = {};
        CHECK(plan(0, 65536, q, bytes).empty());
    };
    for (int ctx : {262144, 1048576}) for (int chats : {16, 64}) for (int head : {ws::kHeadRows, ws::kMaxHeadRows}) {
        for (bool fit : {false, true}) for (bool compact : {false, true}) check(ctx, chats, head, fit, compact);
    }
}

// One word at the start carries the votes of several switches: no part may touch another one.
void test_slot_vote_parts() {
    namespace ws = ds41::tp2_ws;
    const ws::SpOutputs outputs{ws::Span{1ULL << 34, 1ULL << 40}, ws::Span{1ULL << 41, 1ULL << 42}};
    const uint64_t slots = ws::slot_vote(true, 0xFFFFu, 0xFFFFu, true, true), early = wl::early_w13_vote("767"),
                   engram = ws::kVoteEngramWait, sp = ws::sp_vote("2", true, outputs);
    const uint64_t parts[] = {slots, 1023ULL << 3, engram, 0xFFFFULL << 48};
    for (int a = 0; a < 4; ++a) for (int b = 0; b < a; ++b) CHECK((parts[a] & parts[b]) == 0u);
    CHECK((early & ~parts[1]) == 0u && (sp & ~parts[3]) == 0u && sp >> 48 == 0xFFFFu);
    for (int mask = 0; mask < 8; ++mask) {
        const uint64_t v = ws::slot_vote(true, 377u, 361u, true, true) | (mask & 1 ? early : 0u) | (mask & 2 ? engram : 0u) | (mask & 4 ? sp : 0u);
        const uint64_t votes[] = {v, v};
        CHECK(wl::early_w13_agreed(votes) == (mask & 1 ? 767 : 0) && ws::engram_wait_agreed(2, votes) == ((mask & 2) != 0));
        CHECK(ws::auto_cap_agreed(v, 2, votes) && ws::large_banks_agreed(2, v, votes));
        CHECK(ws::loan_slots_agreed(true, v, 2, votes) == 377u && ws::loan_slots_agreed(false, v, 2, votes) == 361u);
        std::vector<ws::Span> tails;
        uint32_t loan = 0u;
        CHECK(ws::sp_agreed(2, votes, outputs, 1ULL << 22, tails, loan) == ((mask & 4) != 0));
    }
}

int main(int argc, char** argv) {
    if (argc == 2) replay_w13(argv[1]);
    test_slot_vote_parts();
    test_resident_w13();
    test_shared_copies();
    test_join_plan();
    test_copy_plan();
    test_one_w2_pass();
    test_w2_group_plan();
    test_w2_group_map();
    test_w2_group_guard();
    test_w2_quarters();
    test_one_node_slots();
    test_tma_switch();
    test_slot_index();
    for (const bool compact : {false, true}) {
        test_wave_table(compact, kPacked);
        test_wave_table(compact, tp2::compact_slot_layout(2304));
    }
    test_packed_scale_decoders();
    test_table_memory();
    test_w1w3_grid_bound();
    test_bank_plan();
    test_layer_major_gate();
    test_joint_tail_sweep();
    test_bank_size_keeps_bits();
    test_wiring();
    std::printf("[ALL PASS] test_tp2_prefill_waves_host (%d checks)\n", g_checks);
    return 0;
}
