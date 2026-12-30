// tests/test_cold_prefill_bundle_host.cpp — Host verification for the zero-flag
// cold-prefill optimization bundle:
//   1. Contiguous slot-run sync + KV seq_len commit (commit_slot_seq_runs)
//   2. Compact inv-RoPE table cache (InvRopeTableCache)
//   3. 4-way LRU CSA2 page certificate tracker (CertTracker)
//   4. emit_p43a M-tile outer / N-panel inner loop swap when run >= 6 tiles

#include "ds41_cold_prefill_opt.hpp"
#include "ds41_csa2_cert_tracker.hpp"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <tuple>
#include <vector>

namespace {

int g_checks = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_checks;                                                                      \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

struct SimSlotState {
    uint64_t kv_epoch     = 1;
    uint64_t dspark_epoch = 1;
    int32_t  last_pos     = -1;
    int32_t  seq_len      = 0;
    int      resets       = 0;
};

static void sim_sync(SimSlotState& st) {
    if (st.dspark_epoch != st.kv_epoch) {
        st.dspark_epoch = st.kv_epoch;
        st.last_pos = -1;
        ++st.resets;
    }
    if (st.last_pos >= st.seq_len) {
        st.last_pos = -1;
        ++st.resets;
    }
}

static void test_commit_slot_seq_runs() {
    // 1. Single-slot 16,384-token cold prefill chunk collapses to 1 sync + 1 set_len.
    {
        constexpr int M = 16384;
        std::vector<int32_t> slots(M, 7);
        std::vector<int32_t> pos(M);
        for (int i = 0; i < M; ++i) pos[i] = 32768 + i;

        std::array<SimSlotState, 16> ref{}, fast{};
        ref[7].seq_len = fast[7].seq_len = 32768;
        ref[7].last_pos = fast[7].last_pos = 32767;

        int ref_syncs = 0, ref_sets = 0;
        for (int m = 0; m < M; ++m) {
            sim_sync(ref[slots[m]]);
            ++ref_syncs;
            if (pos[m] + 1 > ref[slots[m]].seq_len) {
                ref[slots[m]].seq_len = pos[m] + 1;
                ++ref_sets;
            }
        }
        int fast_syncs = 0, fast_sets = 0;
        const int runs = ds41::cold_prefill::commit_slot_seq_runs(
            slots.data(), pos.data(), M,
            [&](int32_t s) { sim_sync(fast[s]); ++fast_syncs; },
            [&](int32_t s) { return fast[s].seq_len; },
            [&](int32_t s, int32_t len) { fast[s].seq_len = len; ++fast_sets; });

        CHECK(runs == 1);
        CHECK(ref_syncs == M && ref_sets == M);
        CHECK(fast_syncs == 1 && fast_sets == 1);
        CHECK(fast[7].seq_len == ref[7].seq_len && fast[7].seq_len == 49152);
        CHECK(fast[7].last_pos == ref[7].last_pos && fast[7].resets == ref[7].resets);
    }

    // 2. Randomized multi-slot, non-monotone, interleaved, rewind & epoch-reset equivalence.
    std::mt19937 rng(0xC01DF00Du);
    for (int trial = 0; trial < 500; ++trial) {
        constexpr int kSlots = 8;
        const int M = static_cast<int>(rng() % 257);
        std::vector<int32_t> slots(M), pos(M);
        int cur_slot = static_cast<int>(rng() % kSlots);
        for (int m = 0; m < M; ++m) {
            if (rng() % 5 == 0) cur_slot = static_cast<int>(rng() % kSlots);
            slots[m] = cur_slot;
            pos[m] = static_cast<int32_t>(rng() % 512);
        }
        std::array<SimSlotState, kSlots> ref{}, fast{};
        for (int s = 0; s < kSlots; ++s) {
            SimSlotState init;
            init.kv_epoch     = 1u + (rng() % 3u);
            init.dspark_epoch = 1u + (rng() % 3u);
            init.seq_len      = static_cast<int32_t>(rng() % 512);
            init.last_pos     = static_cast<int32_t>(rng() % 600) - 50;
            ref[s] = fast[s] = init;
        }
        for (int m = 0; m < M; ++m) {
            sim_sync(ref[slots[m]]);
            if (pos[m] + 1 > ref[slots[m]].seq_len) {
                ref[slots[m]].seq_len = pos[m] + 1;
            }
        }
        ds41::cold_prefill::commit_slot_seq_runs(
            slots.data(), pos.data(), M,
            [&](int32_t s) { sim_sync(fast[s]); },
            [&](int32_t s) { return fast[s].seq_len; },
            [&](int32_t s, int32_t len) { fast[s].seq_len = len; });

        for (int s = 0; s < kSlots; ++s) {
            CHECK(fast[s].seq_len == ref[s].seq_len);
            CHECK(fast[s].last_pos == ref[s].last_pos);
            CHECK(fast[s].dspark_epoch == ref[s].dspark_epoch);
            CHECK(fast[s].resets == ref[s].resets);
        }
    }
}

static void test_inv_rope_cache() {
    using namespace ds41::cold_prefill;
    CHECK(inv_rope_cache_slot_count(1) == 2);
    CHECK(inv_rope_cache_slot_count(2) == 4);
    CHECK(inv_rope_cache_slot_count(4) == 8);
    CHECK(inv_rope_cache_slot_cap(16384, 4) == 4096);
    CHECK(inv_rope_cache_slot_cap(16384, 2) == 8192);
    CHECK(inv_rope_cache_slot_cap(16384, 1) == 16384);
    // Memory budget: <= 8.0 MiB for max_M=16384 across W=1,2,4.
    for (int w : {1, 2, 4}) {
        const size_t bytes = inv_rope_cache_total_float2s(16384, w) * 8u;
        CHECK(bytes == 8u * 1024u * 1024u);
    }

    InvRopeTableCache cache;
    cache.configure(inv_rope_cache_slot_count(4), inv_rope_cache_slot_cap(16384, 4));
    constexpr uintptr_t kBank0 = 0x100000u;
    constexpr uintptr_t kBank1 = 0x200000u;

    // Paired-32K: 4 microbatches (A1, B1, A2, B2) x 2 freq banks = 8 slots -> 0 evictions across 20 layers!
    const uintptr_t mb_pos[4] = {0x300000u, 0x308000u, 0x400000u, 0x408000u};
    int misses = 0, hits = 0;
    for (int L = 0; L < 20; ++L) {
        const uintptr_t bank = (L % 2 == 0) ? kBank0 : kBank1;
        for (int mb = 0; mb < 4; ++mb) {
            const auto lk = cache.lookup_or_allocate(mb_pos[mb], 2048, bank);
            CHECK(lk.slot >= 0 && lk.slot < 8);
            if (lk.hit) ++hits;
            else ++misses;
        }
    }
    CHECK(misses == 8);
    CHECK(hits == 72); // 80 launches reduced to 8 compact builds (10x reduction)!

    // Epoch bump (next chunk uploaded into d_positions_) invalidates all 8 entries.
    cache.bump_epoch();
    const auto lk_after = cache.lookup_or_allocate(mb_pos[0], 2048, kBank0);
    CHECK(!lk_after.hit && lk_after.slot >= 0);
    const auto lk_hit = cache.lookup_or_allocate(mb_pos[0], 2048, kBank0);
    CHECK(lk_hit.hit && lk_hit.slot == lk_after.slot);

    // Different M_sp misses and gets its own slot.
    const auto lk_diff_m = cache.lookup_or_allocate(mb_pos[0], 1024, kBank0);
    CHECK(!lk_diff_m.hit && lk_diff_m.slot != lk_after.slot);

    // Exceeding slot_cap_rows gracefully returns slot=-1 (falls back to inline table).
    const auto lk_over = cache.lookup_or_allocate(mb_pos[0], 4097, kBank0);
    CHECK(lk_over.slot == -1 && !lk_over.hit);

    // Explicit invalidate_all clears entries.
    cache.invalidate_all();
    const auto lk_inv = cache.lookup_or_allocate(mb_pos[0], 2048, kBank0);
    CHECK(!lk_inv.hit && lk_inv.slot == 0);
}

static void test_cert_tracker_4way_lru() {
    using namespace ds41::csa2_prune;
    constexpr int kPagesPerSrc = 1024;

    // 1. Default 1-way compatibility: identical to legacy single-slot tracker.
    {
        CertTracker t1;
        CHECK(t1.ways() == 1);
        const auto a = begin_cert_launch(t1, true, /*slot=*/3, /*src=*/2, 256, kPagesPerSrc);
        CHECK(a.first_page == 2 * kPagesPerSrc);
        CHECK(a.build.first_page == 0 && a.build.end_page == 64);
        const auto b = begin_cert_launch(t1, true, /*slot=*/5, /*src=*/2, 256, kPagesPerSrc);
        CHECK(b.first_page == 2 * kPagesPerSrc);
        CHECK(b.build.first_page == 0 && b.build.end_page == 64);
        CHECK(t1.valid_pages(3, 2) == 0);
        CHECK(t1.valid_pages(5, 2) == 4);
    }

    // 2. 4-way LRU: 4 concurrent 128K prefills interleaved in 16K chunks suffer ZERO thrashing!
    {
        CertTracker t4(kCertLruWays);
        CHECK(t4.ways() == 4);
        CertTracker t1(1);

        int64_t pages_built_1way = 0;
        int64_t pages_built_4way = 0;
        constexpr int kChunks = 8; // 8 x 16K = 128K
        for (int c = 0; c < kChunks; ++c) {
            const int seq_len = (c + 1) * 16384;
            for (int slot = 0; slot < 4; ++slot) {
                for (int src = 0; src < ds41::kNumKvSources; ++src) {
                    const int max_entries = seq_len / ds41::kKvCompressRatios[src];
                    const auto l1 = begin_cert_launch(t1, true, slot, src, max_entries, kPagesPerSrc);
                    const auto l4 = begin_cert_launch(t4, true, slot, src, max_entries, kPagesPerSrc);
                    pages_built_1way += l1.build.pages();
                    pages_built_4way += l4.build.pages();
                    // Every way gets a disjoint area in [0, 4 * kNumKvSources * kPagesPerSrc).
                    CHECK(l4.first_page == (slot * ds41::kNumKvSources + src) * kPagesPerSrc);
                }
            }
        }
        // 1-way rebuilds from page 0 on every chunk switch; 4-way builds each page only incrementally!
        CHECK(pages_built_1way > 3 * pages_built_4way);
        for (int slot = 0; slot < 4; ++slot) {
            CHECK(t4.valid_pages(slot, 3) == 128 * 1024 / kCertPageKeys);
        }

        // 5th slot evicts LRU slot 0 (touch slots 1, 2, 3 first so slot 0 is oldest).
        for (int slot : {1, 2, 3}) {
            const auto lh = begin_cert_launch(t4, true, slot, 0, 64 * 1024, kPagesPerSrc);
            CHECK(lh.build.first_page == 64 * 1024 / kCertPageKeys);
        }
        const auto l_evict = begin_cert_launch(t4, true, /*slot=*/9, /*src=*/0, 1024, kPagesPerSrc);
        CHECK(l_evict.first_page == (0 * ds41::kNumKvSources + 0) * kPagesPerSrc); // took slot 0's way 0!
        CHECK(t4.valid_pages(0, 0) == 0);
        CHECK(t4.valid_pages(1, 0) == 64 * 1024 / kCertPageKeys);
        CHECK(t4.valid_pages(2, 0) == 64 * 1024 / kCertPageKeys);
        CHECK(t4.valid_pages(3, 0) == 64 * 1024 / kCertPageKeys);
        CHECK(t4.valid_pages(9, 0) == 1024 / kCertPageKeys);

        // rewind_slot and invalidate_slot affect only the target slot across all sources.
        t4.rewind_slot(2, 4096);
        CHECK(t4.valid_pages(2, 0) == (4096 / ds41::kKvCompressRatios[0]) / kCertPageKeys);
        CHECK(t4.valid_pages(2, 3) == (4096 / ds41::kKvCompressRatios[3]) / kCertPageKeys);
        CHECK(t4.valid_pages(1, 0) == 64 * 1024 / kCertPageKeys);

        t4.invalidate_slot(3);
        for (int src = 0; src < ds41::kNumKvSources; ++src) CHECK(t4.valid_pages(3, src) == 0);
        CHECK(t4.valid_pages(1, 0) == 64 * 1024 / kCertPageKeys);

        // Q4 launch resets all ways and returns first_page = 0.
        const auto lq4 = begin_cert_launch(t4, false, 1, 0, 1024, kPagesPerSrc);
        CHECK(lq4.first_page == 0 && lq4.build.first_page == 0);
        CHECK(t4.valid_pages(1, 0) == 0);
        CHECK(t4.valid_pages(9, 0) == 0);
    }
}

template <int InterWidth>
static void test_emit_p43a_for_width() {
    namespace w = ds41::prefill_w1w3_p24d;
    constexpr int NT  = InterWidth / w::kW1W3P24dNTile;
    constexpr int PER = 48 / NT;

    // 1. Verify exact M-outer order for run >= 6 tiles vs N-outer order for run < 6 tiles.
    if constexpr (PER >= 8) {
        // Single hot expert with 8 M-tiles (>= 6): consecutive entries share m_off and step n = 0..NT-1.
        const int rows_big = 8 * 96;
        const int total_big = w::p43a_count(rows_big);
        const int n_big = w::p43a_blocks<InterWidth>(total_big);
        std::vector<w::P24dWorkItem> items(static_cast<size_t>(n_big));
        w::emit_p43a<InterWidth>(/*ei=*/3, rows_big, /*begin=*/0, total_big, n_big, items.data());
        for (int j = 0; j < 8; ++j) {
            for (int n = 0; n < NT; ++n) {
                const auto it = items[static_cast<size_t>(j * NT + n)];
                CHECK(it.ei == 3 && it.m_off == 96 * j && it.nt == n);
            }
        }
    }
    {
        // Single hot expert with 5 M-tiles (< 6): consecutive entries share nt and step j = 0..4.
        const int rows_small = 5 * 96;
        const int total_small = w::p43a_count(rows_small);
        const int n_small = w::p43a_blocks<InterWidth>(total_small);
        std::vector<w::P24dWorkItem> items(static_cast<size_t>(n_small));
        w::emit_p43a<InterWidth>(/*ei=*/5, rows_small, /*begin=*/0, total_small, n_small, items.data());
        for (int n = 0; n < NT; ++n) {
            for (int j = 0; j < 5; ++j) {
                const auto it = items[static_cast<size_t>(n * 5 + j)];
                CHECK(it.ei == 5 && it.m_off == 96 * j && it.nt == n);
            }
        }
    }

    // 2. Verify exact 1-to-1 bijection (tile coverage, no duplicates, no OOB) across skewed 32K mixes.
    std::mt19937 rng(0x43A00000u + static_cast<uint32_t>(InterWidth));
    for (int m : {4096, 8192, 16384, 32768}) {
        const int cap = w::compute_max_work_items(m, InterWidth);
        int rows[ds41::kNumRoutedExperts]{};
        int total = 0;
        // Heavy power-law skew: 6 hot experts get 10..40 tiles each (exercising >= 6 across multiple waves).
        int rem = m * ds41::kTopK;
        for (int e = 0; e < 6; ++e) {
            const int r = std::min(rem, 96 * (6 + static_cast<int>(rng() % 20)));
            rows[e] = r;
            rem -= r;
        }
        for (int e = 6; e < ds41::kNumRoutedExperts && rem > 0; ++e) {
            const int r = (e == ds41::kNumRoutedExperts - 1) ? rem : static_cast<int>(rng() % std::min(rem + 1, 700));
            rows[e] = r;
            rem -= r;
        }
        std::set<std::tuple<int, int, int>> expected;
        for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
            total += w::p43a_count(rows[e]);
            const int tiles = (rows[e] + 95) / 96;
            for (int j = 0; j < tiles; ++j)
                for (int n = 0; n < NT; ++n)
                    expected.emplace(e, 96 * j, n);
        }
        const int count = w::p43a_blocks<InterWidth>(total);
        CHECK(count == static_cast<int>(expected.size()));
        CHECK(count <= cap);
        std::vector<w::P24dWorkItem> items(static_cast<size_t>(cap), {-1, 0, 0});
        int begin = 0;
        for (int e = 0; e < ds41::kNumRoutedExperts; ++e) {
            w::emit_p43a<InterWidth>(e, rows[e], begin, total, cap, items.data());
            begin += w::p43a_count(rows[e]);
        }
        std::set<std::tuple<int, int, int>> got;
        for (int i = 0; i < count; ++i) {
            CHECK(items[static_cast<size_t>(i)].m_off >= 0);
            got.emplace(items[static_cast<size_t>(i)].ei,
                        items[static_cast<size_t>(i)].m_off,
                        items[static_cast<size_t>(i)].nt);
        }
        CHECK(got == expected);
        for (int i = count; i < cap; ++i) CHECK(items[static_cast<size_t>(i)].m_off == -1);
    }
}

static void test_paired_32k_pre_mix_a_swap_capacity() {
    // Verify d_p32k_pre_mix_a_ rows match d_pre_mix_a_ (max_m_pad4 from sp_alloc_rows) on TP3 & TP4
    // so O(1) L20 pointer swap never overruns on non-cyclic tail gather (DS41_CED_CYCLIC4_SP=0).
    for (int w : {3, 4}) {
        for (int max_batch : {2048, 8192, 16384}) {
            const int64_t max_m = ds41::tp::sp_alloc_rows(max_batch, w);
            const size_t d_pre_mix_a_rows = static_cast<size_t>(((max_m + 3) / 4) * 4);
            const size_t p32k_rows = ds41::paired_32k::pre_mix_a_alloc_rows(max_batch, w);
            CHECK(p32k_rows >= d_pre_mix_a_rows);
            CHECK(p32k_rows == d_pre_mix_a_rows);
            const auto sb = ds41::paired_32k::compute_scratch_bytes(max_batch, 576, 576, w);
            const size_t expect_mhc =
                p32k_rows * static_cast<size_t>(ds41::kHcMult) * sizeof(float) +
                static_cast<size_t>(max_batch) * static_cast<size_t>(ds41::kHcMult + ds41::kHcMult + 16) * sizeof(float);
            CHECK(sb.mhc_state_extra == expect_mhc);
        }
    }
    CHECK(ds41::paired_32k::pre_mix_a_alloc_rows(16384, 4) == 16388u);
    CHECK(ds41::paired_32k::pre_mix_a_alloc_rows(16384, 3) == 16392u);
}

} // namespace

int main() {
    test_commit_slot_seq_runs();
    test_inv_rope_cache();
    test_cert_tracker_4way_lru();
    test_emit_p43a_for_width<576>();
    test_emit_p43a_for_width<768>();
    test_emit_p43a_for_width<1152>();
    test_paired_32k_pre_mix_a_swap_capacity();
    std::printf("PASS: test_cold_prefill_bundle_host (%d checks)\n", g_checks);
    return 0;
}
