// ============================================================================
// tests/test_p18b_ced_engram_hybrid_host.cpp — Pass 18B Host Verification Suite
//
// Verifies:
//   1. CED L20..L39 Pass 18B W2 host eligibility & <= 16 MiB L2 slot-buffer plan
//   2. Engram Tier-2 16-way sharded lock: L1 commit vs L14 resolve zero-contention
//      concurrency + exact 0-byte data integrity
//   3. Engram Balanced Shard V2 (`DS41ENG2`): 2+2+2 head balance across 4 ranks,
//      encode/decode/validate, 1-bit corruption rejection, global->local mapping
//   4. Engram `RawUringEngramReader` & `EngramCoalescingPlan` `on_first_submit`
//      submit-pipelined L1->L14 release callback
//   5. Hybrid-16K (`Mode 4`) qualification across M = 16384, 16213 (odd),
//      8192, and 8225 (odd): split invariants, RAM budget, 20-layer DAG formal
//      hazard verifier, and Direct-MR Half-A / Half-B odd-M padding invariants
// ============================================================================

#include "ds41_ced_w2_slotbuf.cuh"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_uring.hpp"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w2_direct_mr_plan.hpp"

#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

void test_ced_w2_p18b_plan() {
    using namespace ds41::ced_w2_p18b;

    // Default silicon-winning window [577, 1700] covers L26 (1652) .. L34 (636)
    assert(!should_use_ced_w2_stream_p18b(1,    5120, 576, 1024, 16384));
    assert(!should_use_ced_w2_stream_p18b(509,  5120, 576, 1024, 16384));
    assert(should_use_ced_w2_stream_p18b(636,   5120, 576, 1024, 16384));
    assert(should_use_ced_w2_stream_p18b(763,   5120, 576, 1024, 16384));
    assert(should_use_ced_w2_stream_p18b(1017,  5120, 576, 1024, 16384));
    assert(should_use_ced_w2_stream_p18b(1652,  5120, 576, 1024, 16384));
    assert(!should_use_ced_w2_stream_p18b(1779, 5120, 576, 1024, 16384));
    assert(!should_use_ced_w2_stream_p18b(2414, 5120, 576, 1024, 16384));
    assert(!should_use_ced_w2_stream_p18b(1017, 5120, 576, 1024, 16384, /*enabled=*/false));
    assert(!should_use_ced_w2_stream_p18b(1017, 5120, 512, 1024, 16384)); // I_rank != 576 rejected

    // Verify sub_cols selection stays <= 16 MiB L2 and <= d_moe_out_band_ cap (max_M * 1024 floats)
    const int test_ms[] = {636, 763, 890, 1017, 1144, 1271, 1398, 1525, 1652};
    for (int M : test_ms) {
        const int sc = select_slot_sub_cols(M, 16384, 1024);
        assert(sc == 1024 || sc == 512 || sc == 256);
        assert((1024 % sc) == 0);
        const size_t slot_bytes = static_cast<size_t>(M) * 6u * static_cast<size_t>(sc) * sizeof(float);
        assert(slot_bytes <= 16u * 1024u * 1024u);
        assert(static_cast<size_t>(M) * 6u * static_cast<size_t>(sc) <= 16384u * 1024u);
    }
    assert(select_slot_sub_cols(636, 16384, 1024) == 1024);
    assert(select_slot_sub_cols(1017, 16384, 1024) == 512);
    assert(select_slot_sub_cols(1652, 16384, 1024) == 256);
    std::printf("[PASS] test_ced_w2_p18b_plan\n");
}

void test_engram_tier2_sharded_concurrency() {
    using namespace ds41::engram;

    HotCacheConfig cfg{};
    cfg.entry_bytes = kPhysicalRowBytes; // 264 B
    cfg.tier1_budget_bytes = 0u;
    cfg.tier2_budget_bytes = 16u * 1024u * 1024u; // ~63K entries -> 16 shards!
    cfg.combined_budget_bytes = cfg.tier2_budget_bytes;
    cfg.verify_integrity = false;
    cfg.admit_misses_to_tier2 = true;

    EngramHotCache cache;
    assert(cache.init(cfg));
    assert(cache.tier2().num_shards() == SessionEngramReplayCache::kMaxShards);

    // Verify L1 (layer_id=1) and L14 (layer_id=14) map to completely disjoint shard sets!
    for (uint64_t h = 0; h < 2048; ++h) {
        const size_t s1  = cache.tier2().shard_index_for(EngramKey{1u, 0u, 1u, h});
        const size_t s14 = cache.tier2().shard_index_for(EngramKey{14u, 0u, 1u, h});
        assert(s1 >= 8u && s1 < 16u);
        assert(s14 < 8u);
    }

    // Pre-populate 4,096 L14 entries with deterministic payloads
    constexpr uint32_t kL14Count = 4096u;
    std::vector<uint8_t> l14_src(static_cast<size_t>(kL14Count) * kPhysicalRowBytes);
    std::vector<EngramMiss> l14_admit(kL14Count);
    for (uint32_t i = 0; i < kL14Count; ++i) {
        uint8_t* p = l14_src.data() + static_cast<size_t>(i) * kPhysicalRowBytes;
        for (size_t b = 0; b < kPhysicalRowBytes; ++b) {
            p[b] = static_cast<uint8_t>((i * 37u + b * 13u + 14u) & 0xFFu);
        }
        l14_admit[i].key = EngramKey{14u, 0u, 1u, 1000000ULL + i};
        l14_admit[i].dst_buf = p;
        l14_admit[i].byte_len = static_cast<uint32_t>(kPhysicalRowBytes);
    }
    cache.commit_misses(l14_admit);
    assert(cache.tier2().size() == kL14Count);

    // Prepare 16,384 L1 misses to commit concurrently while L14 resolves repeatedly
    constexpr uint32_t kL1Count = 16384u;
    std::vector<uint8_t> l1_src(static_cast<size_t>(kL1Count) * kPhysicalRowBytes);
    std::vector<EngramMiss> l1_admit(kL1Count);
    for (uint32_t i = 0; i < kL1Count; ++i) {
        uint8_t* p = l1_src.data() + static_cast<size_t>(i) * kPhysicalRowBytes;
        for (size_t b = 0; b < kPhysicalRowBytes; ++b) {
            p[b] = static_cast<uint8_t>((i * 53u + b * 7u + 1u) & 0xFFu);
        }
        l1_admit[i].key = EngramKey{1u, 0u, 1u, 5000000ULL + i};
        l1_admit[i].dst_buf = p;
        l1_admit[i].byte_len = static_cast<uint32_t>(kPhysicalRowBytes);
    }

    std::atomic<bool> start_go{false};
    std::atomic<bool> l1_ok{true};
    std::atomic<bool> l14_ok{true};

    std::thread t_l1([&]() {
        while (!start_go.load(std::memory_order_acquire)) {}
        cache.commit_misses(l1_admit);
    });

    std::thread t_l14([&]() {
        std::vector<uint8_t> dst(static_cast<size_t>(kL14Count) * kPhysicalRowBytes, 0u);
        std::vector<EngramLookup> lookups(kL14Count);
        for (uint32_t i = 0; i < kL14Count; ++i) {
            lookups[i].key = EngramKey{14u, 0u, 1u, 1000000ULL + i};
            lookups[i].dst_buf = dst.data() + static_cast<size_t>(i) * kPhysicalRowBytes;
            lookups[i].byte_len = static_cast<uint32_t>(kPhysicalRowBytes);
        }
        ResolveBatchResult res;
        while (!start_go.load(std::memory_order_acquire)) {}
        for (int iter = 0; iter < 8; ++iter) {
            if (!cache.resolve_batch(lookups.data(), kL14Count, res) ||
                res.tier2_hits != kL14Count || res.nvme_misses != 0u) {
                l14_ok.store(false);
                return;
            }
            if (std::memcmp(dst.data(), l14_src.data(), dst.size()) != 0) {
                l14_ok.store(false);
                return;
            }
        }
    });

    start_go.store(true, std::memory_order_release);
    t_l1.join();
    t_l14.join();
    assert(l1_ok.load());
    assert(l14_ok.load());
    assert(cache.tier2().size() == kL14Count + kL1Count);
    std::printf("[PASS] test_engram_tier2_sharded_concurrency (16 shards, L1=[8..15] vs L14=[0..7])\n");
}

void test_engram_balanced_shard_v2_header() {
    using namespace ds41::engram;

    uint64_t g_start[24]{};
    uint64_t g_rows[24]{};
    uint64_t acc = 0u;
    for (int h = 0; h < 24; ++h) {
        g_rows[h] = 1000u + static_cast<uint64_t>(h) * 37u;
        g_start[h] = acc;
        acc += g_rows[h];
    }
    const uint64_t total_rows = acc;

    for (uint32_t r = 0u; r < 4u; ++r) {
        BalancedShardHeaderV2 hdr{};
        hdr.layer_id = 14u;
        hdr.rank = r;
        hdr.world_size = 4u;
        hdr.num_heads = 24u;
        hdr.total_rows = total_rows;
        hdr.data_offset_bytes = kBalancedShardHeaderBytes;
        uint64_t loc = 0u;
        int ord_counts[3] = {0, 0, 0};
        for (uint32_t h = 0u; h < 24u; ++h) {
            hdr.head_owner[h] = balanced_head_owner_mod(h, 4u);
            hdr.head_global_start[h] = g_start[h];
            hdr.head_num_rows[h] = g_rows[h];
            if (hdr.head_owner[h] == r) {
                hdr.head_local_start[h] = loc;
                loc += g_rows[h];
                ++ord_counts[h / 8u];
            } else {
                hdr.head_local_start[h] = kBalancedHeadNotOwned;
            }
        }
        hdr.local_rows = loc;
        // Exact 2+2+2 order balance on every rank!
        assert(ord_counts[0] == 2 && ord_counts[1] == 2 && ord_counts[2] == 2);

        uint8_t page[kBalancedShardHeaderBytes];
        encode_balanced_shard_header_v2(hdr, page);

        BalancedShardHeaderV2 dec{};
        assert(decode_balanced_shard_header_v2(page, dec));
        const uint64_t needed_pages = (loc + kRowsPerPackedPage - 1u) / kRowsPerPackedPage;
        const uint64_t fsize = kBalancedShardHeaderBytes + needed_pages * kPageBytes;
        assert(validate_balanced_shard_header_v2(dec, 14u, r, 4u, fsize));
        // Wrong rank / layer / truncated size rejected!
        assert(!validate_balanced_shard_header_v2(dec, 1u, r, 4u, fsize));
        assert(!validate_balanced_shard_header_v2(dec, 14u, (r + 1u) % 4u, 4u, fsize));
        assert(!validate_balanced_shard_header_v2(dec, 14u, r, 4u, fsize - 1u));

        // 1-bit corruption rejected by digest!
        page[100] ^= 0x80u;
        BalancedShardHeaderV2 bad_dec{};
        assert(!decode_balanced_shard_header_v2(page, bad_dec));

        // Verify exact row mapping
        for (uint32_t h = 0u; h < 24u; ++h) {
            uint64_t lr = 0u;
            const bool owned = balanced_shard_v2_map_row(dec, h, g_start[h] + 7u, lr);
            assert(owned == (h % 4u == r));
            if (owned) {
                assert(lr == dec.head_local_start[h] + 7u);
            }
        }
    }
    std::printf("[PASS] test_engram_balanced_shard_v2_header (DS41ENG2 2+2+2 balanced + CRC)\n");
}

// world_size 3: each of the 24 heads has one owner and one local copy, 8 heads per rank.
void test_engram_balanced_shard_v2_three_ranks() {
    using namespace ds41::engram;
    int copies[24] = {};
    uint64_t rows_of_all_ranks = 0u, total_rows = 0u;
    for (uint32_t h = 0u; h < 24u; ++h) total_rows += 500u + 13u * h;
    for (uint32_t r = 0u; r < 3u; ++r) {
        BalancedShardHeaderV2 hdr{};
        hdr.layer_id = 1u;
        hdr.rank = r;
        hdr.world_size = 3u;
        hdr.total_rows = total_rows;
        uint64_t global = 0u, local = 0u;
        int heads = 0;
        for (uint32_t h = 0u; h < 24u; ++h) {
            hdr.head_owner[h] = balanced_head_owner_mod(h, 3u);
            hdr.head_global_start[h] = global;
            hdr.head_num_rows[h] = 500u + 13u * h;
            const bool own = hdr.head_owner[h] == r;
            hdr.head_local_start[h] = own ? local : kBalancedHeadNotOwned;
            if (own) local += hdr.head_num_rows[h];
            heads += own ? 1 : 0;
            global += hdr.head_num_rows[h];
        }
        hdr.local_rows = local;
        rows_of_all_ranks += local;
        assert(heads == 8);

        uint8_t page[kBalancedShardHeaderBytes];
        encode_balanced_shard_header_v2(hdr, page);
        BalancedShardHeaderV2 dec{};
        const uint64_t fsize = kBalancedShardHeaderBytes + (local + kRowsPerPackedPage - 1u) / kRowsPerPackedPage * kPageBytes;
        assert(decode_balanced_shard_header_v2(page, dec));
        assert(validate_balanced_shard_header_v2(dec, 1u, r, 3u, fsize) && balanced_owner_map_is_mod(dec));
        assert(!validate_balanced_shard_header_v2(dec, 1u, r, 4u, fsize)); // not a TP4 shard
        for (uint32_t h = 0u; h < 24u; ++h) {
            uint64_t lr = 0u;
            const bool own = balanced_shard_v2_map_row(dec, h, dec.head_global_start[h] + dec.head_num_rows[h] - 1u, lr);
            assert(own == (h % 3u == r) && (!own || lr < dec.local_rows));
            copies[h] += own ? 1 : 0;
        }
        // Swapping the owners of two equally valid heads is caught even though this rank's rows still add up.
        BalancedShardHeaderV2 other = dec;
        const uint32_t a = (r + 1u) % 3u, b = (r + 2u) % 3u;
        std::swap(other.head_owner[a], other.head_owner[b]);
        assert(validate_balanced_shard_header_v2(other, 1u, r, 3u, fsize) && !balanced_owner_map_is_mod(other));
    }
    for (int c : copies) assert(c == 1);
    assert(rows_of_all_ranks == total_rows);
    std::printf("[PASS] test_engram_balanced_shard_v2_three_ranks (8 heads per rank)\n");
}

void test_engram_uring_submit_callback() {
    using namespace ds41::engram;

    char tmpl[] = "/tmp/ds41_p18b_uring_cb_XXXXXX";
    const int fd = ::mkstemp(tmpl);
    assert(fd >= 0);
    constexpr size_t kNumPages = 8u;
    std::vector<uint8_t> blob(kNumPages * kPageBytes);
    for (size_t i = 0; i < blob.size(); ++i) {
        blob[i] = static_cast<uint8_t>((i * 29u + 17u) & 0xFFu);
    }
    const ssize_t nw = ::pwrite(fd, blob.data(), blob.size(), 0);
    assert(nw == static_cast<ssize_t>(blob.size()));
    ::close(fd);

    ReaderOptions ropts{};
    ropts.use_o_direct = false;
    ropts.allow_o_direct_fallback = true;
    ropts.enable_io_uring = true;
    ropts.slab_bytes = 64u * 1024u;
    RawUringEngramReader rdr;
    assert(rdr.open(tmpl, ropts));

    auto lease = rdr.acquire_slab_lease();
    assert(static_cast<bool>(lease));

    EngramCoalescingPlan plan;
    auto& tasks = plan.mutable_tasks();
    tasks.push_back(CoalescedPageTask{0u * kPageBytes, 0u, 0u, 0u});
    tasks.push_back(CoalescedPageTask{3u * kPageBytes, 1u, 264u, 1u});
    tasks.push_back(CoalescedPageTask{7u * kPageBytes, 2u, 528u, 2u});
    assert(plan.build_from_scratch(rdr.max_sqe_bytes(), 1u));

    std::vector<uint8_t> dst(3u * kPhysicalRowBytes, 0u);
    std::atomic<int> cb_count{0};
    auto cb = [](void* ctx) {
        static_cast<std::atomic<int>*>(ctx)->fetch_add(1, std::memory_order_relaxed);
    };
    assert(plan.execute_and_scatter(
        rdr, lease, dst.data(), kPhysicalRowBytes, static_cast<uint32_t>(kPhysicalRowBytes),
        ReadMode::Auto, 3u, cb, &cb_count));
    assert(cb_count.load() == 1);
    assert(std::memcmp(dst.data() + 0u * kPhysicalRowBytes, blob.data() + 0u * kPageBytes + 0u, kPhysicalRowBytes) == 0);
    assert(std::memcmp(dst.data() + 1u * kPhysicalRowBytes, blob.data() + 3u * kPageBytes + 264u, kPhysicalRowBytes) == 0);
    assert(std::memcmp(dst.data() + 2u * kPhysicalRowBytes, blob.data() + 7u * kPageBytes + 528u, kPhysicalRowBytes) == 0);

    rdr.close();
    ::unlink(tmpl);
    std::printf("[PASS] test_engram_uring_submit_callback (L1->L14 submit-pipelined release)\n");
}

void test_hybrid_16k_mode4_qualification() {
    using namespace ds41::pingpong;
    using namespace ds41::prefill_p16b;

    // 1. Default auto-select policy with DS41_PREFILL_HYBRID_16K_W1W3=1 (min=12288):
    //    - 16384 & 16213 -> Mode 4 (saves 1x full 384-expert W1W3 cold read vs Mode 2!)
    //    - 8192  & 8225  -> Mode 1 (keeps 1x W1W3 + 1x W2; avoids 2x W2 penalty at 8K!)
    const int32_t auto_cases[] = {16384, 16213, 8192, 8225};
    for (int32_t M : auto_cases) {
        PingPongConfig cfg{};
        cfg.total_tokens = M;
        cfg.num_layers = 20;
        cfg.world_size = 4;
        cfg.sp_active = true;
        cfg.worst_rank_free_mib = 32768;
        cfg.requested_mode = PingPongMode::kAuto;
        cfg.hybrid_16k_w1w3 = true;
        cfg.hybrid_16k_min_tokens = 12288;
        const auto sel = select_pingpong_mode(cfg);
        assert(sel.split.valid);
        assert(sel.split.a_tokens + sel.split.b_tokens == M);
        assert((sel.split.a_tokens % 128) == 0);
        if (M >= 12288) {
            assert(sel.selected_mode == PingPongMode::kHybrid16kW1W3);
        } else if (M < kAutoPingPongMinTokens) {
            assert(sel.selected_mode == PingPongMode::kSingleBatch);
        } else {
            assert(sel.selected_mode == PingPongMode::kAttnPingPongUnifiedMoe);
        }
    }

    // 2. Explicit Mode 4 qualification across ALL 4 sizes (16384, 16213, 8192, 8225):
    //    - Formal 20-layer DAG hazard verification (0 read-write/write-write hazards!)
    //    - Direct-MR Half-A & Half-B plan + odd-M pad_rank_mask + band/scratch bounds
    for (int32_t M : auto_cases) {
        PingPongConfig cfg{};
        cfg.total_tokens = M;
        cfg.num_layers = 20;
        cfg.world_size = 4;
        cfg.sp_active = true;
        cfg.worst_rank_free_mib = 32768;
        cfg.requested_mode = PingPongMode::kHybrid16kW1W3;
        cfg.hybrid_16k_w1w3 = true;

        const DagPlan dag = build_pingpong_dag(cfg);
        assert(dag.mode == PingPongMode::kHybrid16kW1W3);
        assert(dag.split.valid);
        assert(dag.budget.ram_floor_ok);
        const DagVerificationReport vr = verify_dag_invariants(dag);
        assert(vr.ok);

        const int32_t Ma = dag.split.a_tokens;
        const int32_t Mb = dag.split.b_tokens;
        assert(Ma >= 128 && Mb >= 128);
        assert((Ma & 3) == 0);

        // Verify Direct-MR plan for BOTH Half A (Ma) and Half B (Mb) with 16 MiB ring MR budget
        constexpr size_t kMaxQBytes = 16u * 1024u * 1024u;
        const auto plan_a = plan_w2_direct_mr_bands(Ma, 5120, kMaxQBytes, 0, 0, 0);
        const auto plan_b = plan_w2_direct_mr_bands(Mb, 5120, kMaxQBytes, 0, 0, 0);
        assert(plan_a.valid && plan_b.valid);
        assert(plan_a.num_bands <= kMaxDirectMrSpW2Bands);
        assert(plan_b.num_bands <= kMaxDirectMrSpW2Bands);
        assert(plan_a.pad_rank_mask == 0u); // Ma is always % 128 == 0!
        if ((Mb & 3) != 0) {
            // Odd Mb (e.g. 8149 at M=16213, 4129 at M=8225) MUST pad Rank 3 trailing rows!
            assert(plan_b.pad_rank_mask != 0u);
            assert(plan_b.pad_zero_count > 0u);
        } else {
            assert(plan_b.pad_rank_mask == 0u);
        }
        // Verify d_moe_out_band_ capacity (max_M * 1024 floats >= mb * sub_nt * 256)
        const int max_m_cap = 16384;
        assert(static_cast<size_t>(Ma) * static_cast<size_t>(plan_a.sub_nt) * 256u <= static_cast<size_t>(max_m_cap) * 1024u);
        assert(static_cast<size_t>(Mb) * static_cast<size_t>(plan_b.sub_nt) * 256u <= static_cast<size_t>(max_m_cap) * 1024u);
        // Verify mbB.sub_out_f32 capacity (`Mb_pad * 5120 >= num_bands * q_elems`)
        const int Mb_pad = 4 * ((Mb + 3) / 4);
        assert(static_cast<size_t>(plan_b.num_bands) * plan_b.q_elems <= static_cast<size_t>(Mb_pad) * 5120u);
        // Verify d_act_fp8_ non-overlap under CQSP-64 for odd M (`Ma * 8192 + Mb_sp * 32768 <= 16384 * 8192`)
        const size_t mb_sp_stride = static_cast<size_t>((Mb + 3) / 4);
        assert(static_cast<size_t>(Ma) * 8192u + mb_sp_stride * 32768u <= static_cast<size_t>(max_m_cap) * 8192u);
    }

    std::printf("[PASS] test_hybrid_16k_mode4_qualification (M=16384, 16213, 8192, 8225 DAG + Direct-MR + Odd-M)\n");
}

} // namespace

int main() {
    test_ced_w2_p18b_plan();
    test_engram_tier2_sharded_concurrency();
    test_engram_balanced_shard_v2_header();
    test_engram_balanced_shard_v2_three_ranks();
    test_engram_uring_submit_callback();
    test_hybrid_16k_mode4_qualification();
    std::printf("=== ALL PASS 18B HOST TESTS PASSED ===\n");
    return 0;
}
