// ============================================================================
// tests/test_p18e_ced_engram_host.cpp — Pass 18E Host Unit & 0-ULP Parity Tests
//
// Verifies all Pass 18E lossless optimizations & env kill-switches:
//   1. Generalized Local-Pair 356B Comp-KV (`LocalPairAnyMPlan`) across all 4
//      (s_odd, m_odd) parity cases (including live M=16250/16161/4111!).
//   2. Cyclic-4 SP Fused Indexer AG constants/env & L35/L36 continuation bounds.
//   3. Decode Engram L14 draft prefetch & DS41_ENGRAM_ASYNC_ROCE env gates.
//   4. 8-way Parallel Sharded `EngramHotCache::resolve_batch_parallel` 0-ULP
//      bit-exact parity vs serial `resolve_batch` (100% hit, 50% hit, 0% hit,
//      Tier-1 + Tier-2 mixed, error validation).
//   5. `EngramCoalescingPlan::execute_and_scatter_ptrs` 0-ULP parity vs
//      `execute_and_scatter` with Sparse A2A 268B direct-destination layout.
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_draft_prefetch.hpp"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_uring.hpp"
#include "ds41_prefill_cqsp64_enc.cuh"
#include "ds41_prefill_cyclic4_ced.cuh"
#include "ds41_prefix_resume.hpp"

#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

static void run_parallel_for_threads(
    size_t n,
    size_t min_chunk,
    const std::function<void(size_t, size_t)>& fn,
    size_t max_threads = 8u
) {
    if (n == 0u) return;
    const size_t mc = std::max<size_t>(1u, min_chunk);
    const size_t nt = std::min(max_threads, (n + mc - 1u) / mc);
    if (nt <= 1u) {
        fn(0u, n);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nt);
    for (size_t t = 0u; t < nt; ++t) {
        const size_t s = (n * t) / nt;
        const size_t e = (n * (t + 1u)) / nt;
        if (s < e) {
            threads.emplace_back([&, s, e]() { fn(s, e); });
        }
    }
    for (auto& th : threads) th.join();
}

// ----------------------------------------------------------------------------
// Test 1: Generalized Local-Pair 356B Comp-KV (`LocalPairAnyMPlan`) coverage
// ----------------------------------------------------------------------------
static void test_local_pair_any_m_plan() {
    using namespace ds41::prefill_cqsp64;

    // Live regression shapes + all 4 (s_odd, m_odd) combinations
    const int test_ms[] = {
        16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
        127, 128, 129, 2063, 4111, 8064, 8097, 8186, 16161, 16250, 16336, 16384
    };
    const size_t max_m_alloc = 16392u;
    const size_t ckv_cap_bytes = max_m_alloc * static_cast<size_t>(ds41::kHeadDim) * sizeof(float);
    const size_t lat_cap_bytes = max_m_alloc * static_cast<size_t>(ds41::kHeadDim) * 2u;

    for (int M : test_ms) {
        const int s = (M + 3) / 4;
        std::vector<int32_t> slots(static_cast<size_t>(M), 0);
        std::vector<int32_t> pos(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) pos[static_cast<size_t>(i)] = 1024 + i;
        assert(can_use_local_pair_comp_kv_any_m(
            /*shard_kv=*/true, /*world_size=*/4, /*ratio=*/2,
            M, s, slots.data(), pos.data(), false, false));

        const LocalPairAnyMPlan plan = LocalPairAnyMPlan::build(
            M, s, /*wg_rows=*/512, ckv_cap_bytes, lat_cap_bytes);
        assert(plan.valid);
        assert(plan.M == M);
        assert(plan.M_sp_stride == s);
        assert(plan.s_odd == ((s & 1) != 0));
        assert(plan.m_odd == ((M & 1) != 0));
        assert(plan.pairs_total == M / 2);

        // Simulate all 4 ranks producing local interior pairs + trailer raw rows + straddle pairs!
        std::vector<int> pair_hits(static_cast<size_t>(M / 2), 0);
        int trailer_raw[4][2];
        for (int r = 0; r < 4; ++r) {
            trailer_raw[r][0] = -1;
            trailer_raw[r][1] = -1;
        }

        for (int r = 0; r < 4; ++r) {
            const int r_off = r * s;
            const int m_sp = std::max(0, std::min(s, M - r_off));
            assert(plan.pairs_local[r] <= plan.pairs_stride);
            for (int p = 0; p < plan.pairs_local[r]; ++p) {
                const int g0 = r_off + plan.loc_pair_row0[r] + 2 * p;
                const int g1 = g0 + 1;
                assert((g0 & 1) == 0);
                assert(g1 < M);
                assert(g0 / 2 == plan.g_pair0[r] + p);
                pair_hits[static_cast<size_t>(plan.g_pair0[r] + p)] += 1;
            }
            if (plan.s_odd && plan.bdy_local_row[r] >= 0) {
                assert(plan.bdy_local_row[r] < m_sp);
                trailer_raw[r][0] = r_off + plan.bdy_local_row[r];
            }
            if (r == 3 && plan.m_odd) {
                assert(plan.carry_local_row >= 0 && plan.carry_local_row < m_sp);
                trailer_raw[3][plan.s_odd ? 1 : 0] = r_off + plan.carry_local_row;
            }
        }

        if (plan.s_odd) {
            assert(trailer_raw[0][0] == s - 1 && trailer_raw[1][0] == s);
            assert(plan.straddle_pair0 == (s - 1) / 2);
            pair_hits[static_cast<size_t>(plan.straddle_pair0)] += 1;

            assert(trailer_raw[2][0] == 3 * s - 1 && trailer_raw[3][0] == 3 * s);
            assert(plan.straddle_pair1 == (3 * s - 1) / 2);
            pair_hits[static_cast<size_t>(plan.straddle_pair1)] += 1;
        }

        if (plan.m_odd) {
            assert(trailer_raw[3][plan.s_odd ? 1 : 0] == M - 1);
        }

        for (int p = 0; p < M / 2; ++p) {
            assert(pair_hits[static_cast<size_t>(p)] == 1);
        }
    }

    // Negative boundary checks: M < 16, odd p0, has_spec_snapshot, has_active_fork
    std::vector<int32_t> s128(128, 0), p128_even(128), p128_odd(128);
    for (int i = 0; i < 128; ++i) { p128_even[i] = i; p128_odd[i] = i + 1; }
    assert(!can_use_local_pair_comp_kv_any_m(true, 4, 2, 15, 4, s128.data(), p128_even.data(), false, false));
    assert(!can_use_local_pair_comp_kv_any_m(true, 4, 2, 128, 32, s128.data(), p128_odd.data(), false, false));
    assert(!can_use_local_pair_comp_kv_any_m(true, 4, 2, 128, 32, s128.data(), p128_even.data(), true, false));
    assert(!can_use_local_pair_comp_kv_any_m(true, 4, 2, 128, 32, s128.data(), p128_even.data(), false, true));
    std::printf("[PASS] test_local_pair_any_m_plan (all 4 parity cases, M=16..16384)\n");
}

// ----------------------------------------------------------------------------
// Test 2: Cyclic-4 SP Fused Indexer AG & L35/L36 Continuation invariants
// ----------------------------------------------------------------------------
static void test_cyclic4_p18e_invariants() {
    using namespace ds41::cyclic4_ced;
    static_assert(kC4IdxTopkRowBytes == 2064, "kC4IdxTopkRowBytes must be 2064");
    static_assert(kC4IdxTopkRowU4 == 129, "kC4IdxTopkRowU4 must be 129");
    static_assert(kC4IdxTopkRowBytes == kC4IdxTopkRowU4 * 16, "16B uint4 alignment");

    assert(env_ced_c4_fused_idx_ag() == true);
    assert(env_ced_c4_cont_min_m() == 500);
    assert(env_ced_c4_exit_layer() == 37);

    // Exact SWA-128 cone widths at L34..L38:
    assert(ced_win_tail(34) == 763);
    assert(ced_win_tail(35) == 636);
    assert(ced_win_tail(36) == 509);
    assert(ced_win_tail(37) == 382);
    // L35 & L36 stay in Cyclic-4 SP; L37 exits cleanly right BEFORE DSpark tap 0 (L37)!
    assert(ced_win_tail(35) >= env_ced_c4_cont_min_m());
    assert(ced_win_tail(36) >= env_ced_c4_cont_min_m());
    assert(ced_win_tail(37) < env_ced_c4_cont_min_m());
    assert(env_ced_c4_exit_layer() == ds41::kDsparkTargetLayers[0]);
    std::printf("[PASS] test_cyclic4_p18e_invariants (fused idx AG + L35/L36 continuation)\n");
}

// ----------------------------------------------------------------------------
// Test 3: Decode Engram L14 draft prefetch & Async RoCE env gates
// ----------------------------------------------------------------------------
static void test_decode_engram_p18e_gates() {
    using namespace ds41::engram_dpf;
    // Explicit overrides remain opt-in for multi-slot drafts. Pass 35A
    // tests the single-slot automatic policy separately.
    assert(parse_engram_draft_prefetch_l14_str(nullptr) == false);
    assert(parse_engram_draft_prefetch_l14_str("") == false);
    assert(parse_engram_draft_prefetch_l14_str("1") == true);
    assert(parse_engram_draft_prefetch_l14_str("on") == true);
    assert(parse_engram_draft_prefetch_l14_str("0") == false);
    assert(parse_engram_draft_prefetch_l14_str("false") == false);
    assert(parse_engram_draft_prefetch_l14_str("off") == false);

    assert(parse_engram_async_roce_str(nullptr) == true);
    assert(parse_engram_async_roce_str("") == true);
    assert(parse_engram_async_roce_str("1") == true);
    assert(parse_engram_async_roce_str("0") == false);
    assert(parse_engram_async_roce_str("false") == false);
    assert(parse_engram_async_roce_str("off") == false);

    // Verify independent L1 & L14 StepPrefetchCache instances stay isolated
    StepPrefetchCache c_l1;
    StepPrefetchCache c_l14;
    c_l1.begin_step();
    c_l14.begin_step();
    std::array<uint8_t, kRawRowBytes> row_l1{};
    std::array<uint8_t, kRawRowBytes> row_l14{};
    std::array<uint8_t, kRawRowBytes> out{};
    for (size_t i = 0; i < kRawRowBytes; ++i) {
        row_l1[i] = static_cast<uint8_t>((i * 7u + 1u) & 0xFFu);
        row_l14[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
    }
    assert(c_l1.insert(1u, 42u, row_l1.data()));
    assert(c_l14.insert(14u, 42u, row_l14.data()));
    assert(c_l1.contains(1u, 42u) && !c_l1.contains(14u, 42u));
    assert(c_l14.contains(14u, 42u) && !c_l14.contains(1u, 42u));
    assert(c_l1.lookup(1u, 42u, out.data()) && out == row_l1);
    assert(c_l14.lookup(14u, 42u, out.data()) && out == row_l14);
    std::printf("[PASS] test_decode_engram_p18e_gates (L14 draft prefetch + async RoCE gates)\n");
}

// ----------------------------------------------------------------------------
// Test 4: `EngramHotCache::resolve_batch_parallel` 0-ULP parity + speedup
// ----------------------------------------------------------------------------
static void test_engram_hot_cache_parallel_resolve() {
    using namespace ds41::engram;

    HotCacheConfig cfg{};
    cfg.entry_bytes = kPhysicalRowBytes;
    cfg.tier1_budget_bytes = 2u * 1024u * 1024u;
    cfg.tier2_budget_bytes = 32u * 1024u * 1024u;
    cfg.verify_integrity = false;
    cfg.admit_misses_to_tier2 = true;

    EngramHotCache cache_serial;
    EngramHotCache cache_par;
    assert(cache_serial.init(cfg));
    assert(cache_par.init(cfg));

    // Seed 256 Tier-1 entries + 8192 Tier-2 entries (identically into both caches)
    constexpr size_t kT1Count = 256u;
    constexpr size_t kT2Count = 8192u;
    std::vector<uint8_t> t1_payloads(kT1Count * kPhysicalRowBytes);
    std::vector<StaticZipfHotTable::EntryInput> t1_in(kT1Count);
    for (size_t i = 0; i < kT1Count; ++i) {
        uint8_t* p = t1_payloads.data() + i * kPhysicalRowBytes;
        for (size_t b = 0; b < kPhysicalRowBytes; ++b) {
            p[b] = static_cast<uint8_t>((i * 31u + b * 17u + 3u) & 0xFFu);
        }
        t1_in[i].key = EngramKey{1u, 0u, 1u, static_cast<uint64_t>(100000u + i)};
        t1_in[i].data = p;
    }
    assert(cache_serial.build_tier1(t1_in));
    assert(cache_par.build_tier1(t1_in));

    std::vector<uint8_t> t2_payloads(kT2Count * kPhysicalRowBytes);
    std::vector<EngramMiss> seed_misses(kT2Count);
    for (size_t i = 0; i < kT2Count; ++i) {
        uint8_t* p = t2_payloads.data() + i * kPhysicalRowBytes;
        for (size_t b = 0; b < kPhysicalRowBytes; ++b) {
            p[b] = static_cast<uint8_t>((i * 53u + b * 29u + 7u) & 0xFFu);
        }
        const uint16_t lid = (i & 1u) ? 14u : 1u;
        seed_misses[i].lookup_index = static_cast<uint32_t>(i);
        seed_misses[i].key = EngramKey{lid, 0u, 1u, static_cast<uint64_t>(i * 7u + 11u)};
        seed_misses[i].dst_buf = p;
        seed_misses[i].byte_len = static_cast<uint32_t>(kPhysicalRowBytes);
    }
    cache_serial.commit_misses(seed_misses);
    cache_par.commit_misses(seed_misses);

    // Helper verifying 0-ULP parity between serial and parallel resolve_batch
    auto verify_batch = [&](const std::vector<EngramKey>& keys, const char* tag) {
        const uint32_t K = static_cast<uint32_t>(keys.size());
        std::vector<uint8_t> buf_s(static_cast<size_t>(K) * kPhysicalRowBytes, 0xA5u);
        std::vector<uint8_t> buf_p(static_cast<size_t>(K) * kPhysicalRowBytes, 0xA5u);
        std::vector<EngramLookup> lk_s(K), lk_p(K);
        for (uint32_t i = 0u; i < K; ++i) {
            lk_s[i] = EngramLookup{keys[i], static_cast<uint64_t>(i) * 4096u, buf_s.data() + static_cast<size_t>(i) * kPhysicalRowBytes, static_cast<uint32_t>(kPhysicalRowBytes), i};
            lk_p[i] = EngramLookup{keys[i], static_cast<uint64_t>(i) * 4096u, buf_p.data() + static_cast<size_t>(i) * kPhysicalRowBytes, static_cast<uint32_t>(kPhysicalRowBytes), i};
        }
        ResolveBatchResult res_s, res_p;
        auto ts0 = std::chrono::steady_clock::now();
        assert(cache_serial.resolve_batch(lk_s.data(), K, res_s));
        auto ts1 = std::chrono::steady_clock::now();
        assert(cache_par.resolve_batch_parallel(lk_p.data(), K, res_p, [&](size_t n, size_t mc, auto&& fn) {
            run_parallel_for_threads(n, mc, fn, 8u);
        }));
        auto tp1 = std::chrono::steady_clock::now();

        assert(res_s.tier1_hits == res_p.tier1_hits);
        assert(res_s.tier2_hits == res_p.tier2_hits);
        assert(res_s.nvme_misses == res_p.nvme_misses);
        assert(res_s.integrity_rejections == res_p.integrity_rejections);
        assert(res_s.misses.size() == res_p.misses.size());
        assert(res_s.read_requests.size() == res_p.read_requests.size());
        for (size_t mi = 0; mi < res_s.misses.size(); ++mi) {
            assert(res_s.misses[mi].lookup_index == res_p.misses[mi].lookup_index);
            assert(res_s.misses[mi].key == res_p.misses[mi].key);
            assert(res_s.misses[mi].nvme_file_offset == res_p.misses[mi].nvme_file_offset);
            assert(res_s.read_requests[mi].file_offset == res_p.read_requests[mi].file_offset);
            assert(res_s.read_requests[mi].byte_len == res_p.read_requests[mi].byte_len);
        }
        assert(std::memcmp(buf_s.data(), buf_p.data(), buf_s.size()) == 0);
        const double ser_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        const double par_ms = std::chrono::duration<double, std::milli>(tp1 - ts1).count();
        std::printf("[PASS] resolve_batch_parallel %-14s K=%u t1=%u t2=%u miss=%u (serial=%.2fms par=%.2fms)\n",
                    tag, K, res_p.tier1_hits, res_p.tier2_hits, res_p.nvme_misses, ser_ms, par_ms);
    };

    // Case A: 100% hit (K=32768, L1 + L14 Tier-2 + Tier-1)
    {
        std::vector<EngramKey> keys(32768u);
        for (size_t i = 0; i < keys.size(); ++i) {
            if ((i & 31u) == 0u) {
                keys[i] = t1_in[i % kT1Count].key;
            } else {
                keys[i] = seed_misses[(i * 97u) % kT2Count].key;
            }
        }
        verify_batch(keys, "100%_hit_32K");
    }
    // Case B: 50% hit / 50% miss (K=16384, verifies canonical miss order!)
    {
        std::vector<EngramKey> keys(16384u);
        for (size_t i = 0; i < keys.size(); ++i) {
            if ((i & 1u) == 0u) {
                keys[i] = seed_misses[(i * 37u) % kT2Count].key;
            } else {
                keys[i] = EngramKey{1u, 0u, 1u, static_cast<uint64_t>(9000000u + i)};
            }
        }
        verify_batch(keys, "50%_hit_16K");
    }
    // Case C: 0% hit (K=4096)
    {
        std::vector<EngramKey> keys(4096u);
        for (size_t i = 0; i < keys.size(); ++i) {
            keys[i] = EngramKey{14u, 0u, 1u, static_cast<uint64_t>(8000000u + i)};
        }
        verify_batch(keys, "0%_hit_4K");
    }
    // Case D: Error validation (null dst_buf)
    {
        std::vector<EngramLookup> bad_lks(2048u);
        std::vector<uint8_t> tmp(2048u * kPhysicalRowBytes, 0u);
        for (size_t i = 0; i < bad_lks.size(); ++i) {
            bad_lks[i] = EngramLookup{seed_misses[i % kT2Count].key, 0u, tmp.data() + i * kPhysicalRowBytes, static_cast<uint32_t>(kPhysicalRowBytes), static_cast<uint32_t>(i)};
        }
        bad_lks[1500].dst_buf = nullptr;
        ResolveBatchResult res_bad;
        assert(!cache_par.resolve_batch_parallel(bad_lks.data(), 2048u, res_bad, [&](size_t n, size_t mc, auto&& fn) {
            run_parallel_for_threads(n, mc, fn, 8u);
        }));
    }
}

// ----------------------------------------------------------------------------
// Test 5: `EngramCoalescingPlan::execute_and_scatter_ptrs` 0-ULP parity
// ----------------------------------------------------------------------------
static void test_coalesce_scatter_ptrs() {
    using namespace ds41::engram;

    // Create a temporary packed4k binary file (16 pages = 240 rows, 15 rows/page)
    std::string path = "/tmp/ds41_test_p18e_scatter_ptrs_" + std::to_string(::getpid()) + ".bin";
    constexpr size_t kNumPages = 16u;
    constexpr size_t kRowsTotal = kNumPages * kRowsPerPackedPage;
    std::vector<uint8_t> file_bytes(kNumPages * kPageBytes, 0u);
    for (size_t r = 0; r < kRowsTotal; ++r) {
        const uint64_t p_off = packed_page_file_offset(r);
        const uint32_t in_p  = packed_row_offset_in_page(r);
        uint8_t* dst = file_bytes.data() + p_off + in_p;
        for (size_t b = 0; b < kPhysicalRowBytes; ++b) {
            dst[b] = static_cast<uint8_t>((r * 41u + b * 19u + 9u) & 0xFFu);
        }
    }
    {
        FILE* f = std::fopen(path.c_str(), "wb");
        assert(f != nullptr);
        assert(std::fwrite(file_bytes.data(), 1u, file_bytes.size(), f) == file_bytes.size());
        std::fclose(f);
    }

    RawUringEngramReader reader;
    ReaderOptions rcfg{};
    rcfg.slab_bytes = 64u * 1024u;
    {   // A probe that runs out of time at open() must leave a working reader.
        RawUringEngramReader slow;
        ReaderOptions scfg = rcfg;
        scfg.pad_probe_timeout_ms = 0u;
        assert(slow.open(path.c_str(), scfg));
        auto slab = slow.acquire_slab_lease();
        assert(slab);
        assert(!slow.is_ring_poisoned());
        assert(slow.read_one(0u, slab.data(), static_cast<uint32_t>(kPageBytes)));
        assert(std::memcmp(slab.data(), file_bytes.data(), kPageBytes) == 0);
        std::printf("  probe timeout: o_direct=%d io_uring=%d, reader works\n",
                    int(slow.is_o_direct()), int(slow.using_io_uring()));
    }
    assert(reader.open(path.c_str(), rcfg));
    auto lease = reader.acquire_slab_lease();
    assert(lease);

    // Build 96 scattered miss tasks across the 16 pages
    constexpr size_t K = 96u;
    std::vector<CoalescedPageTask> tasks(K);
    for (size_t i = 0; i < K; ++i) {
        const uint64_t local_row = (i * 17u + 3u) % kRowsTotal;
        tasks[i] = CoalescedPageTask{
            packed_page_file_offset(local_row),
            static_cast<uint32_t>(i),
            static_cast<uint16_t>(packed_row_offset_in_page(local_row)),
            static_cast<uint16_t>(i)
        };
    }

    EngramCoalescingPlan plan;
    assert(plan.build(tasks.data(), K, reader.max_sqe_bytes(), 1u));

    // Reference: contiguous `execute_and_scatter`
    std::vector<uint8_t> ref_raw(K * kPhysicalRowBytes, 0xEEu);
    assert(plan.execute_and_scatter(
        reader, lease, ref_raw.data(), kPhysicalRowBytes,
        static_cast<uint32_t>(kPhysicalRowBytes), ReadMode::Auto, K));

    // Direct-Destination: mixed `q_raw_dst` (own quarter) + `sparse_tx` (268B entries with 4B headers!)
    std::vector<uint8_t> q_raw_dst(K * kPhysicalRowBytes, 0xCCu);
    std::vector<uint8_t> sparse_tx(K * kSparseA2aEntryBytes, 0xDDu);
    std::vector<uint8_t*> dst_ptrs(K, nullptr);
    for (size_t i = 0; i < K; ++i) {
        if ((i & 1u) == 0u) {
            dst_ptrs[i] = q_raw_dst.data() + i * kPhysicalRowBytes;
        } else {
            uint8_t* ent = sparse_tx.data() + i * kSparseA2aEntryBytes;
            uint32_t hdr = 0u;
            assert(pack_sparse_a2a_header(static_cast<uint32_t>(i), static_cast<uint32_t>(i % 24u), hdr));
            std::memcpy(ent, &hdr, sizeof(hdr));
            dst_ptrs[i] = ent + kSparseA2aHeaderBytes;
        }
    }
    assert(plan.execute_and_scatter_ptrs(
        reader, lease, dst_ptrs.data(),
        static_cast<uint32_t>(kPhysicalRowBytes), ReadMode::Auto, K));

    // Verify 0-ULP byte-exact parity AND intact 4-byte Sparse A2A headers!
    for (size_t i = 0; i < K; ++i) {
        const uint8_t* ref_p = ref_raw.data() + i * kPhysicalRowBytes;
        assert(std::memcmp(ref_p, dst_ptrs[i], kPhysicalRowBytes) == 0);
        if ((i & 1u) != 0u) {
            uint32_t lm = 0u, h = 0u;
            assert(read_sparse_a2a_entry_header(
                sparse_tx.data() + i * kSparseA2aEntryBytes, static_cast<uint32_t>(K), lm, h));
            assert(lm == static_cast<uint32_t>(i) && h == static_cast<uint32_t>(i % 24u));
        }
    }

    // Negative check: null pointer inside dst_ptrs fails closed BEFORE touching buffers
    dst_ptrs[50] = nullptr;
    assert(!plan.execute_and_scatter_ptrs(
        reader, lease, dst_ptrs.data(),
        static_cast<uint32_t>(kPhysicalRowBytes), ReadMode::Auto, K));

    reader.close();
    ::unlink(path.c_str());
    std::printf("[PASS] test_coalesce_scatter_ptrs (0-ULP direct-dst + intact 268B headers)\n");
}

// ----------------------------------------------------------------------------
// Test 6: Pass 25A decode compact RoCE wire helpers, env gates, & K-cap policy
// ----------------------------------------------------------------------------
static void test_pass25a_decode_engram_helpers() {
    using namespace ds41::engram_dpf;

    // 1. Env parsers default ON and obey explicit disable/enable tokens
    assert(parse_engram_decode_compact_roce_str(nullptr) == true);
    assert(parse_engram_decode_compact_roce_str("") == true);
    assert(parse_engram_decode_compact_roce_str("1") == true);
    assert(parse_engram_decode_compact_roce_str("0") == false);
    assert(parse_engram_decode_compact_roce_str("off") == false);
    assert(parse_engram_decode_compact_roce_str("false") == false);
    assert(parse_engram_decode_compact_roce_str("no") == false);

    assert(parse_engram_pf_pin_str(nullptr) == true);
    assert(parse_engram_pf_pin_str("") == true);
    assert(parse_engram_pf_pin_str("1") == true);
    assert(parse_engram_pf_pin_str("0") == false);
    assert(parse_engram_pf_pin_str("off") == false);
    assert(parse_engram_pf_pin_str("false") == false);

    // 2. Multi-user draft prefetch K-cap policy matches live C4/C8/C16 K budgets
    assert(select_draft_pf_k_cap(1, 7) == 7);
    assert(select_draft_pf_k_cap(2, 6) == 6);
    assert(select_draft_pf_k_cap(4, 4) == 4);
    assert(select_draft_pf_k_cap(6, 5) == 3);
    assert(select_draft_pf_k_cap(8, 5) == 3);
    assert(select_draft_pf_k_cap(8, 2) == 2);
    assert(select_draft_pf_k_cap(12, 5) == 2);
    assert(select_draft_pf_k_cap(16, 4) == 2);
    assert(select_draft_pf_k_cap(16, 1) == 1);
    assert(select_draft_pf_k_cap(16, 0) == 0);

    // 3. Compact 268B wire format round-trip + fail-closed bounds check
    static_assert(kDecodeCompactHdrBytes == 4u);
    static_assert(kDecodeCompactEntryBytes == 268u);
    std::array<uint8_t, kDecodeCompactEntryBytes> entry{};
    std::array<uint8_t, kRawRowBytes> payload{};
    for (size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 23u + 11u) & 0xFFu);
    }
    write_decode_compact_entry(entry.data(), 767u, payload.data());
    uint32_t decoded_idx = 0u;
    assert(read_decode_compact_entry_idx(entry.data(), 768u, decoded_idx));
    assert(decoded_idx == 767u);
    assert(std::memcmp(entry.data() + kDecodeCompactHdrBytes, payload.data(), kRawRowBytes) == 0);

    // Fail-closed on out-of-range flat_row_idx
    uint32_t oob_idx = 123u;
    assert(!read_decode_compact_entry_idx(entry.data(), 767u, oob_idx));
    assert(!read_decode_compact_entry_idx(entry.data(), 0u, oob_idx));
    // 4. Pass 26D: Extended non-SP compact 268B RoCE ceiling (`M <= 1024 && M < sp_min_m`)
    static_assert(kCompactRoceMaxM == 1024, "kCompactRoceMaxM must cover BINV=1 M<=1024");
    // DS41_SP_MIN_M=1025: compact AllGather up to 1,024 rows.
    assert(can_use_compact_roce_m(1, 1025) == true);
    assert(can_use_compact_roce_m(96, 1025) == true);
    assert(can_use_compact_roce_m(162, 1025) == true);
    assert(can_use_compact_roce_m(403, 1025) == true);
    assert(can_use_compact_roce_m(1024, 1025) == true);
    assert(can_use_compact_roce_m(1025, 1025) == false);
    assert(can_use_compact_roce_m(0, 1025) == false);
    // Default: from 640 rows on SP Sparse A2A instead of compact AllGather, with and without BINV=1.
    unsetenv("DS41_SP_MIN_M");
    for (const bool binv : {false, true}) {
        const int sp_min = ds41::prefix_resume::sp_min_rows_from_env(binv, 4);
        assert(can_use_compact_roce_m(639, sp_min) == true);
        assert(can_use_compact_roce_m(640, sp_min) == false);
        assert(can_use_compact_roce_m(800, sp_min) == false);
    }
    // Three ranks run SP from 256 rows, so the compact AllGather ends there.
    assert(can_use_compact_roce_m(255, ds41::prefix_resume::sp_min_rows_from_env(true, 3)));
    assert(!can_use_compact_roce_m(256, ds41::prefix_resume::sp_min_rows_from_env(true, 3)));

    // 5. Pass 26D: Compact 268B wire round-trip at M=403 (9,672 total rows, 2.59 MiB << 16 MiB MR)
    {
        constexpr uint32_t kTotalM403 = 403u * 24u;
        static_assert(static_cast<size_t>(kTotalM403) * kDecodeCompactEntryBytes < 16u * 1024u * 1024u,
                      "M=403 compact 268B payload must fit well inside 16 MiB RoCE MR");
        std::array<uint8_t, kDecodeCompactEntryBytes> ent403{};
        assert(write_decode_compact_entry(ent403.data(), kTotalM403 - 1u, payload.data()));
        uint32_t dec403 = 0u;
        assert(read_decode_compact_entry_idx(ent403.data(), kTotalM403, dec403));
        assert(dec403 == kTotalM403 - 1u);
        assert(!read_decode_compact_entry_idx(ent403.data(), kTotalM403 - 1u, dec403));
    }
    std::printf("[PASS] test_pass25a_decode_engram_helpers (compact 268B wire M<=1024 + K-cap + env gates)\n");
}

} // namespace

int main() {
    test_local_pair_any_m_plan();
    test_cyclic4_p18e_invariants();
    test_decode_engram_p18e_gates();
    test_engram_hot_cache_parallel_resolve();
    test_coalesce_scatter_ptrs();
    test_pass25a_decode_engram_helpers();
    std::printf("ALL Pass 18E + Pass 25A host unit tests PASSED (0 diffs)!\n");
    return 0;
}
