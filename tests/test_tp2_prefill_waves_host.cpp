// Two-rank prefill waves on the host: tensor-map tables of a wave, slots of the cold banks, the startup gate of the
// 32K layer-major encoder, and the tails of several prompts behind one pass over the experts.

#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefill_w2_direct_mr_plan.hpp"
#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_nvme_proxy.hpp"
#include "ds41_tp2_one_w2.hpp"
#include "ds41_tp2_prefill_tma.hpp"
#include "ds41_tp2_prefill_wave_lm.cuh"
#include "ds41_tp2_split_moe.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
        CHECK(tma::parse_pipe(nullptr, width) == tma::pipe_default(width) && tma::parse_pipe("", width) == tma::pipe_default(width));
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
    CHECK(has(moe, "run_tp2_prefill_wave_sweep(") && has(fwd, "run_tp2_prefill_wave_sweep("));
    CHECK(has(fwd, "drain_tp2_pf_prestream("));
    CHECK(has(init, "plan_prefill_banks(") && has(init, "DS41_TP2_CAP_PROFILE") && has(init, "drain_tp2_pf_prestream("));
    CHECK(has(pair, "tp2_layer_major_gate().reject_reason()") && has(fwd, "tp2_lm_ready_ || split_prefill_ok()"));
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
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "x", "-1", "12"}) CHECK(!ow::parse_hints(v));
    CHECK(ow::parse_hints("1"));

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

int main() {
    test_join_plan();
    test_copy_plan();
    test_one_w2_pass();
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
