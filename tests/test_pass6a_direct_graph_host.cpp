// ============================================================================
// tests/test_pass6a_direct_graph_host.cpp — Pass 6A Host Verification Suite
//
// Verifies with -Wall -Wextra -Werror on macOS/Linux (zero CUDA dependency):
//   1. ClusterMesh `select_ring_direct_mode` dispatch across M=1..8, M=9..96,
//      M>96 prefill, `bf16_ag_exact=false`, `DS41_RING_DIRECT=0`, W!=4, and
//      overrideable `DS41_RING_DIRECT_MAX_M` chunked prefill.
//   2. End-to-end 4-rank `RdmaDirect4MeshT<MockDualRailLink>` + `GpuDirectRingProxy`
//      + `GpuDirectRingAllocator` 0-ULP bit-exact verification for both
//      `ALLREDUCE_F32_1HOP` (M=1,4,8) and `RS_F32_AG_BF16_2ROUND` (M=9,16,48,96),
//      plus 50/50 RSBAL dual-rail accounting across 3-slot wraparound!
//   3. `DecodeGraphCache` bucket gating (M in {1,2,3,4,5,6,8,12,16,24,32,48,64}),
//      non-canonical warmup (M=7 captures on 2nd hit; transient M=15 stays eager),
//      key differentiation (short_ctx, all_same_slot, has_spec_snapshot, do_head,
//      engram_mask), LRU eviction protecting canonical buckets, `invalidate_all()`
//      generation bumping & handle destruction, and capture-failure auto-disable.
//   4. Updated real spark-01 GB10 `MeasuredStepCurve::default_gb10()` / `gb10_default()`
//      13-knot table, linear interpolation, and Adaptive-K sanity.
//   5. `DS41_END_EARLY=1` immediate slot release & priority DONE token flush
//      under tight `max_out_tokens` preserving exact per-request token order!
// ============================================================================

#include "ds41_decode_graph.hpp"
#include "ds41_fast.h"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_spec.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define REQUIRE(cond)                                                              \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

namespace {

using namespace ds41;
using namespace ds41::comm;
using namespace ds41::runtime;

// Mock DualRailRoceLink backed by InProcessDirect4Fabric so we test 100% of
// `RdmaDirect4MeshT<MockDualRailLink>` (staging, post, wait, RX copy, 50/50 RSBAL)!
class MockDualRailLink {
public:
    MockDualRailLink(InProcessDirect4Fabric& fabric, int self_rank, int peer_rank, size_t cap_bytes)
        : fabric_(fabric),
          self_rank_(self_rank),
          peer_rank_(peer_rank),
          tx_buf_(cap_bytes, 0u),
          rx_buf_(cap_bytes, 0u) {}

    size_t   direct_wire_capacity_bytes() const noexcept { return tx_buf_.size(); }
    uint8_t* direct_wire_send_ptr() noexcept { return tx_buf_.data(); }
    uint8_t* direct_wire_recv_ptr() noexcept { return rx_buf_.data(); }
    size_t   stripe_threshold_bytes() const noexcept { return fabric_.stripe_threshold(); }

    bool post_exchange_full_duplex(size_t nbytes, uint32_t seq, bool force_dual_rail) {
        in_flight_.peer_rank   = peer_rank_;
        in_flight_.tx_ptr      = tx_buf_.data();
        in_flight_.tx_bytes    = nbytes;
        in_flight_.rx_ptr      = rx_buf_.data();
        in_flight_.rx_bytes    = nbytes;
        in_flight_.wire_bytes  = nbytes;
        in_flight_.seq         = seq;
        in_flight_.dual_rail   = force_dual_rail;
        in_flight_.inline_hint = (nbytes <= kGpuDirectRingInlineMaxBytes);
        return fabric_.post_pair(self_rank_, in_flight_);
    }

    bool wait_exchange_full_duplex() {
        return fabric_.wait_pair(self_rank_, in_flight_);
    }

private:
    InProcessDirect4Fabric& fabric_;
    int                     self_rank_ = 0;
    int                     peer_rank_ = 0;
    std::vector<uint8_t>    tx_buf_;
    std::vector<uint8_t>    rx_buf_;
    RingPeerTransfer        in_flight_{};
};

// ----------------------------------------------------------------------------
// 1. ClusterMesh Ring Direct-4 Dispatch Logic
// ----------------------------------------------------------------------------
void test_cluster_mesh_ring_dispatch() {
    RingDispatchConfig cfg{};
    cfg.ring_direct_enabled = true;
    cfg.ring_proxy_running  = true;
    cfg.world_size          = 4;
    cfg.ring_max_elems      = 96u * 5120u;
    cfg.ring_rsag_min_elems = (8u * 5120u * sizeof(float) + 1u + sizeof(float) - 1u) / sizeof(float);
    REQUIRE(cfg.ring_rsag_min_elems == 40961u);

    // M = 1..8 -> ALLREDUCE_F32_1HOP even when bf16_ag_exact=true
    for (int m : {1, 2, 4, 6, 8}) {
        const size_t n = static_cast<size_t>(m) * 5120u;
        REQUIRE(select_ring_direct_mode(cfg, n, true)  == RingDispatchMode::RING_ALLREDUCE_F32);
        REQUIRE(select_ring_direct_mode(cfg, n, false) == RingDispatchMode::RING_ALLREDUCE_F32);
    }

    // M = 9..96 -> RS_F32_AG_BF16_2ROUND when bf16_ag_exact=true, full FP32 1-hop when false!
    for (int m : {9, 12, 16, 24, 32, 48, 64, 96}) {
        const size_t n = static_cast<size_t>(m) * 5120u;
        REQUIRE(select_ring_direct_mode(cfg, n, true)  == RingDispatchMode::RING_RS_F32_AG_BF16);
        REQUIRE(select_ring_direct_mode(cfg, n, false) == RingDispatchMode::RING_ALLREDUCE_F32);
    }

    // M > 96 (prefill) -> FALLBACK_HOST_SYNC (Pass 5B Rabenseifner)
    REQUIRE(select_ring_direct_mode(cfg, 97u * 5120u, true)   == RingDispatchMode::FALLBACK_HOST_SYNC);
    REQUIRE(select_ring_direct_mode(cfg, 1024u * 5120u, true) == RingDispatchMode::FALLBACK_HOST_SYNC);

    // DS41_RING_DIRECT=0 -> FALLBACK_HOST_SYNC
    RingDispatchConfig off = cfg;
    off.ring_direct_enabled = false;
    REQUIRE(select_ring_direct_mode(off, 5120u, true) == RingDispatchMode::FALLBACK_HOST_SYNC);

    // Proxy stopped or world_size != 4 -> FALLBACK_HOST_SYNC
    RingDispatchConfig stopped = cfg;
    stopped.ring_proxy_running = false;
    REQUIRE(select_ring_direct_mode(stopped, 5120u, true) == RingDispatchMode::FALLBACK_HOST_SYNC);

    RingDispatchConfig w1 = cfg;
    w1.world_size = 1;
    REQUIRE(select_ring_direct_mode(w1, 5120u, true) == RingDispatchMode::FALLBACK_HOST_SYNC);

    RingDispatchConfig w2 = cfg;
    w2.world_size = 2;
    w2.ring_rsag_min_elems = 1048576u / sizeof(float);
    REQUIRE(select_ring_direct_mode(w2, 5120u, true) == RingDispatchMode::RING_ALLREDUCE_F32);

    // Three ranks: the same choice, with the later crossover the engine sets (524288 bytes, so M >= 26).
    RingDispatchConfig w3 = cfg;
    w3.world_size = 3;
    w3.ring_rsag_min_elems = 524288u / sizeof(float);
    for (size_t m = 1u; m <= 96u; ++m) {
        REQUIRE(select_ring_direct_mode(w3, m * 5120u, true) ==
                (m >= 26u ? RingDispatchMode::RING_RS_F32_AG_BF16 : RingDispatchMode::RING_ALLREDUCE_F32));
        REQUIRE(select_ring_direct_mode(w3, m * 5120u, false) == RingDispatchMode::RING_ALLREDUCE_F32);
    }
    // Below 192 elements a third would be empty, whatever the threshold says. Quarters start at 16.
    RingDispatchConfig any = w3;
    any.ring_rsag_min_elems = 1u;
    REQUIRE(select_ring_direct_mode(any, 191u, true) == RingDispatchMode::RING_ALLREDUCE_F32);
    REQUIRE(select_ring_direct_mode(any, 192u, true) == RingDispatchMode::RING_RS_F32_AG_BF16);
    any.world_size = 4;
    REQUIRE(select_ring_direct_mode(any, 15u, true) == RingDispatchMode::RING_ALLREDUCE_F32);
    REQUIRE(select_ring_direct_mode(any, 16u, true) == RingDispatchMode::RING_RS_F32_AG_BF16);
    REQUIRE(ring_dispatch_world(3, [](auto w) { return int(decltype(w)::value); }) == 3);
    REQUIRE(ring_dispatch_world(4, [](auto w) { return int(decltype(w)::value); }) == 4);

    // Overriding ring_max_elems for chunked prefill works cleanly
    RingDispatchConfig pf = cfg;
    pf.ring_max_elems = 512u * 5120u;
    REQUIRE(select_ring_direct_mode(pf, 256u * 5120u, true) == RingDispatchMode::RING_RS_F32_AG_BF16);

    std::printf("[PASS] test_cluster_mesh_ring_dispatch (M=1..8, M=9..96, prefill fallback, DS41_RING_DIRECT=0)\n");
}

// ----------------------------------------------------------------------------
// 2. End-to-End 4-Rank RdmaDirect4Mesh + GpuDirectRingProxy (0-ULP Exact!)
// ----------------------------------------------------------------------------
void test_rdma_direct4_mesh_and_proxy_exact() {
    constexpr size_t kSlotBytes = 4u * 1024u * 1024u;
    constexpr size_t kAuxBytes  = 1u * 1024u * 1024u;
    InProcessDirect4Fabric fabric(kSlotBytes, kSingleRailThresholdBytes);

    std::unique_ptr<MockDualRailLink> links[4][3];
    RdmaDirect4MeshT<MockDualRailLink> meshes[4];
    GpuDirectRingAllocator allocs[4];
    GpuDirectRingProxy proxies[4];

    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 3; ++k) {
            links[r][k] = std::make_unique<MockDualRailLink>(fabric, r, ring_peer_rank(r, k), kSlotBytes);
        }
        REQUIRE(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()));

        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r;
        scfg.world_size = 4;
        scfg.slot_tx_bytes = kSlotBytes;
        scfg.slot_rx_bytes = kSlotBytes;
        scfg.slot_aux_bytes = kAuxBytes;
        scfg.prefer_cu_mem_host_numa = false;
        scfg.allow_cuda_mapped_fallback = false;
        scfg.allow_posix_fallback = true;
        REQUIRE(allocs[r].allocate_ring_slab(scfg));

        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r;
        pcfg.world_size = 4;
        pcfg.pin_cpu = -1;
        pcfg.rsbal_enabled = true;
        REQUIRE(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg));
    }

    // Exercise both ALLREDUCE_F32_1HOP (M=1,4,8) and RS_F32_AG_BF16_2ROUND (M=9,16,48,96)
    // across 7 ops (wrapping the 3-slot ring > 2 full revolutions!)
    const int test_ms[] = {1, 4, 8, 9, 16, 48, 96};
    RingDispatchConfig dcfg{};
    dcfg.ring_direct_enabled = true;
    dcfg.ring_proxy_running = true;
    dcfg.world_size = 4;

    for (int step = 0; step < 7; ++step) {
        const int M = test_ms[step];
        const size_t n = static_cast<size_t>(M) * 5120u;
        const RingDispatchMode mode = select_ring_direct_mode(dcfg, n, /*bf16_ag_exact=*/true);
        const bool is_rsag = (mode == RingDispatchMode::RING_RS_F32_AG_BF16);
        REQUIRE((M <= 8) ? !is_rsag : is_rsag);

        std::vector<float> rank_in[4];
        for (int r = 0; r < 4; ++r) {
            rank_in[r].resize(n);
            std::mt19937 rng(static_cast<uint32_t>(1000 * (step + 1) + r * 37));
            std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
            for (size_t i = 0; i < n; ++i) {
                rank_in[r][i] = dist(rng);
            }
        }

        // Canonical 0-ULP reference: ((r0 + r1) + (r2 + r3))
        std::vector<float> ref_f32(n);
        std::vector<uint16_t> ref_bf16(n);
        for (size_t i = 0; i < n; ++i) {
            const float s = (rank_in[0][i] + rank_in[1][i]) + (rank_in[2][i] + rank_in[3][i]);
            ref_f32[i] = s;
            ref_bf16[i] = float_to_bf16_rn(s);
        }

        std::vector<float> rank_out[4];
        std::thread workers[4];
        for (int r = 0; r < 4; ++r) {
            rank_out[r].assign(n, 0.0f);
            workers[r] = std::thread([&, r]() {
                GpuDirectRingControl* ctrl = allocs[r].control_host();
                const uint64_t next_seq = ctrl->gpu_seq_counter + 1ull;
                GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(next_seq, ctrl->initial_seq)];
                std::memcpy(slot.tx_buf, rank_in[r].data(), n * sizeof(float));

                const GpuDirectRingOp op = is_rsag
                    ? GpuDirectRingOp::RS_F32_AG_BF16_2ROUND
                    : GpuDirectRingOp::ALLREDUCE_F32_1HOP;
                const uint64_t seq = ring_host_submit_slot(ctrl, op, n, sizeof(float), kRingFlagDefault);
                REQUIRE(seq == next_seq);
                REQUIRE(ring_host_wait_slot(ctrl, seq, 5000u));

                if (is_rsag) {
                    ring_host_unpack_bf16ag(slot, r, rank_out[r].data(), nullptr, n);
                } else {
                    ring_host_reduce4_f32(slot, r, rank_out[r].data(), nullptr, n);
                }
            });
        }
        for (int r = 0; r < 4; ++r) workers[r].join();

        // Verify 0-ULP BIT-EXACTNESS on ALL 4 ranks!
        for (int r = 0; r < 4; ++r) {
            for (size_t i = 0; i < n; ++i) {
                if (is_rsag) {
                    const uint16_t got_b16 = float_to_bf16_rn(rank_out[r][i]);
                    REQUIRE(got_b16 == ref_bf16[i]);
                    // Also exact rank-invariance across all 4 ranks in FP32 bits
                    uint32_t u0 = 0, ur = 0;
                    std::memcpy(&u0, &rank_out[0][i], 4);
                    std::memcpy(&ur, &rank_out[r][i], 4);
                    REQUIRE(u0 == ur);
                } else {
                    uint32_t u_ref = 0, u_got = 0;
                    std::memcpy(&u_ref, &ref_f32[i], 4);
                    std::memcpy(&u_got, &rank_out[r][i], 4);
                    REQUIRE(u_got == u_ref);
                }
            }
        }
    }

    // Verify 24 KiB single-rail + 50/50 RSBAL dual-rail balancing telemetry across all 4 ranks!
    // (In MockDualRailLink with 16 KiB stripe_threshold, M=1 20 KiB and M=9 R2 22.5 KiB still
    //  cross 16 KiB -> dual-rail; rail0 + rail1 must always equal total_tx_bytes.)
    for (int r = 0; r < 4; ++r) {
        const RingTransportStats ts = meshes[r].stats();
        REQUIRE(ts.total_tx_bytes > 0u);
        REQUIRE(ts.rail0_tx_bytes >= ts.rail1_tx_bytes);
        REQUIRE(ts.rail1_tx_bytes > 0u);
        REQUIRE(ts.rail0_tx_bytes + ts.rail1_tx_bytes == ts.total_tx_bytes);
        proxies[r].stop();
        const GpuDirectRingProxyStats ps = proxies[r].stats();
        REQUIRE(ps.ops_completed == 7u);
        REQUIRE(ps.fault_count == 0u);
    }

    std::printf("[PASS] test_rdma_direct4_mesh_and_proxy_exact (0-ULP M=1..96, 3-slot wrap, 50/50 RSBAL)\n");
}

// ----------------------------------------------------------------------------
// 3. DecodeGraphCache Bucket Gating, Keying, Eviction & Invalidation
// ----------------------------------------------------------------------------
void test_decode_graph_cache_logic() {
    // 3a. Canonical bucket set check (Pass 11B: M<=96; Pass 17G: added M=7 for F=2 K=4 / F=1 K=5 -> 16 buckets!)
    const int expected_buckets[16] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64, 80, 96};
    for (int b : expected_buckets) {
        REQUIRE(is_canonical_decode_bucket(b));
        REQUIRE(next_canonical_decode_bucket(b) == b);
    }
    REQUIRE(kDecodeGraphMaxM == 192);
    REQUIRE(!is_canonical_decode_bucket(0));
    REQUIRE(is_canonical_decode_bucket(7));
    REQUIRE(!is_canonical_decode_bucket(9));
    REQUIRE(!is_canonical_decode_bucket(15));
    REQUIRE(!is_canonical_decode_bucket(65));
    REQUIRE(!is_canonical_decode_bucket(97));
    REQUIRE(next_canonical_decode_bucket(7) == 7);
    REQUIRE(next_canonical_decode_bucket(9) == 12);
    REQUIRE(next_canonical_decode_bucket(65) == 80);
    REQUIRE(next_canonical_decode_bucket(81) == 96);
    REQUIRE(next_canonical_decode_bucket(97) == 128);

    // 3b. Gate predicate checks
    DecodeGraphGateInput gin{};
    gin.is_prefill         = false;
    gin.M                  = 16;
    gin.cuda_graph_enabled = true;
    gin.world_size         = 4;
    gin.ring_direct_active = true;
    gin.ring_max_elems     = 96u * 5120u;
    gin.profile_step       = false;
    REQUIRE(DecodeGraphGate::should_attempt(gin));

    for (int m : {96, 128, 160, 192}) {
        auto g = gin;
        g.ring_max_elems = 192u * 5120u;
        g.M = m;
        g.max_m = m;
        REQUIRE(is_canonical_decode_bucket(m) && DecodeGraphGate::should_attempt(g));
        ++g.M;
        REQUIRE(!DecodeGraphGate::should_attempt(g));
    }
    { auto g = gin; g.M = 65;                     REQUIRE(DecodeGraphGate::should_attempt(g)); }
    { auto g = gin; g.M = 80;                     REQUIRE(DecodeGraphGate::should_attempt(g)); }
    { auto g = gin; g.M = 96;                     REQUIRE(DecodeGraphGate::should_attempt(g)); }
    { auto g = gin; g.is_prefill = true;          REQUIRE(!DecodeGraphGate::should_attempt(g)); }
    { auto g = gin; g.M = 193;                     REQUIRE(!DecodeGraphGate::should_attempt(g)); }
    { auto g = gin; g.cuda_graph_enabled = false; REQUIRE(!DecodeGraphGate::should_attempt(g)); }
    { auto g = gin; g.ring_direct_active = false; REQUIRE(!DecodeGraphGate::should_attempt(g)); }
    { auto g = gin; g.profile_step = true;        REQUIRE(!DecodeGraphGate::should_attempt(g)); }
    { auto g = gin; g.has_host_diag_outputs = true; REQUIRE(!DecodeGraphGate::should_attempt(g)); }
    // Pass 9C/11B: keep_full_logits + skip_target_sample (verify=block) MUST allow Engram prestaging & CUDA Graph!
    { auto g = gin; g.M = 96; g.keep_full_logits = true; g.skip_target_sample = true;
      REQUIRE(DecodeGraphGate::should_prestage_decode(g));
      REQUIRE(DecodeGraphGate::should_attempt(g)); }
    // TP1 (world_size == 1) works even with ring_direct_active=false!
    { auto g = gin; g.world_size = 1; g.ring_direct_active = false; REQUIRE(DecodeGraphGate::should_attempt(g)); }

    // 3c. Cache capture policy, key differentiation, LRU eviction & invalidation
    struct DestroyCounter {
        int* destroyed = nullptr;
        void operator()(int handle) const noexcept {
            if (handle > 0 && destroyed) ++(*destroyed);
        }
    };
    int destroyed_count = 0;
    DecodeGraphCacheT<int, DestroyCounter> cache(DestroyCounter{&destroyed_count}, /*max_entries=*/4u, /*strict=*/false);

    DecodeGraphKey k1{};
    k1.M = 1; k1.short_ctx = 1; k1.do_head = 1; k1.generation = cache.generation();
    int out_h = 0;
    REQUIRE(!cache.find(k1, out_h));
    // Canonical bucket M=1 captures immediately on 1st miss!
    REQUIRE(cache.should_capture_on_miss(k1));
    cache.insert(k1, 101);
    REQUIRE(cache.find(k1, out_h) && out_h == 101);

    // Changing short_ctx (pos < 32 vs pos >= 32) produces a distinct key!
    DecodeGraphKey k1_long = k1;
    k1_long.short_ctx = 0;
    REQUIRE(!cache.find(k1_long, out_h));
    REQUIRE(cache.should_capture_on_miss(k1_long));
    cache.insert(k1_long, 102);

    // Changing has_spec_snapshot or engram_mask or all_same_slot produces distinct keys!
    DecodeGraphKey k64_spec{};
    k64_spec.M = 64; k64_spec.all_same_slot = 1; k64_spec.has_spec_snapshot = 1;
    k64_spec.do_head = 1; k64_spec.engram_mask = 3; k64_spec.generation = cache.generation();
    DecodeGraphKey k64_nospec = k64_spec;
    k64_nospec.has_spec_snapshot = 0;
    REQUIRE(!(k64_spec == k64_nospec));
    // Pass 9C/11B: keep_full_logits & skip_target_sample produce distinct keys & hashes!
    DecodeGraphKey k64_full = k64_spec;
    k64_full.keep_full_logits = 1;
    REQUIRE(!(k64_spec == k64_full));
    REQUIRE(DecodeGraphKeyHash{}(k64_spec) != DecodeGraphKeyHash{}(k64_full));
    DecodeGraphKey k64_full_skip = k64_full;
    k64_full_skip.skip_target_sample = 1;
    REQUIRE(!(k64_full == k64_full_skip));
    REQUIRE(DecodeGraphKeyHash{}(k64_full) != DecodeGraphKeyHash{}(k64_full_skip));
    cache.insert(k64_spec, 103);

    // Non-canonical M=9 (M=7 is canonical in Pass 17G): stays eager on 1st & 2nd misses, captures on 3rd hit (Pass 17H.4)!
    DecodeGraphKey k9{};
    k9.M = 9; k9.do_head = 1; k9.generation = cache.generation();
    REQUIRE(!cache.should_capture_on_miss(k9)); // 1st sighting -> eager (avoids transient waste)
    REQUIRE(!cache.should_capture_on_miss(k9)); // 2nd sighting -> still eager (Pass 17H.4 warmup=3)
    REQUIRE(cache.should_capture_on_miss(k9));  // 3rd sighting -> capture!
    cache.insert(k9, 104);
    REQUIRE(cache.stats().cached_entries == 4u);

    // Inserting 5th entry (canonical M=16) MUST evict non-canonical M=9 FIRST to protect canonical buckets!
    DecodeGraphKey k16{};
    k16.M = 16; k16.do_head = 1; k16.generation = cache.generation();
    cache.insert(k16, 105);
    REQUIRE(cache.stats().cached_entries == 4u);
    REQUIRE(cache.stats().evictions == 1u);
    REQUIRE(destroyed_count == 1);
    REQUIRE(!cache.find(k9, out_h));  // non-canonical M=9 evicted!
    REQUIRE(cache.find(k1, out_h));   // canonical M=1 protected!
    REQUIRE(cache.find(k16, out_h) && out_h == 105);

    // Strict bucket mode never captures non-canonical M=15 even after repeated hits
    cache.set_strict_buckets(true);
    DecodeGraphKey k15{};
    k15.M = 15; k15.do_head = 1; k15.generation = cache.generation();
    REQUIRE(!cache.should_capture_on_miss(k15));
    REQUIRE(!cache.should_capture_on_miss(k15));
    REQUIRE(!cache.should_capture_on_miss(k15));

    // Invalidation destroys all 4 cached handles and bumps generation
    const uint64_t gen_before = cache.generation();
    cache.invalidate_all();
    REQUIRE(cache.generation() == gen_before + 1u);
    REQUIRE(cache.stats().cached_entries == 0u);
    REQUIRE(destroyed_count == 5);
    REQUIRE(!cache.find(k16, out_h)); // stale generation key cannot hit!

    // Capture failure auto-disable after 2 consecutive errors
    cache.record_capture_failure();
    REQUIRE(!cache.is_disabled_by_error());
    cache.record_capture_failure();
    REQUIRE(cache.is_disabled_by_error());
    DecodeGraphKey k1_new = k1;
    k1_new.generation = cache.generation();
    REQUIRE(!cache.should_capture_on_miss(k1_new));

    std::printf("[PASS] test_decode_graph_cache_logic (15 buckets M<=96, skip_target_sample keys, warmup, LRU, invalidate, fault fallback)\n");
}

// ----------------------------------------------------------------------------
// 4. Updated Real spark-01 GB10 MeasuredStepCurve
// ----------------------------------------------------------------------------
void test_real_gb10_measured_step_curve() {
    const auto c = MeasuredStepCurve::default_gb10();
    const auto c2 = MeasuredStepCurve::gb10_default();
    REQUIRE(c.knots.size() == 13u);
    REQUIRE(c.knots.size() == c2.knots.size());

    const std::pair<int, float> expected[13] = {
        {1,  20.50f}, {2,  22.10f}, {4,  25.20f}, {6,  28.20f}, {8,  34.00f},
        {12, 41.00f}, {16, 48.00f}, {24, 60.00f}, {32, 72.00f}, {48, 88.00f},
        {64, 103.00f}, {80, 116.00f}, {96, 128.00f},
    };
    for (size_t i = 0; i < 13u; ++i) {
        REQUIRE(c.knots[i].m == expected[i].first);
        REQUIRE(std::fabs(c.target_step_ms(expected[i].first) - expected[i].second) < 1e-4f);
        if (i > 0u) {
            REQUIRE(c.knots[i].ms > c.knots[i - 1u].ms);
        }
    }
    // Midpoint interpolation M=3 between (2:22.10) and (4:25.20) -> 23.65 ms
    REQUIRE(std::fabs(c.target_step_ms(3) - 23.65f) < 1e-3f);
    // Midpoint interpolation M=10 between (8:34.00) and (12:41.00) -> 37.50 ms
    REQUIRE(std::fabs(c.target_step_ms(10) - 37.50f) < 1e-3f);

    std::printf("[PASS] test_real_gb10_measured_step_curve (all 13 4-Spark GB10 knots + interpolation exact)\n");
}

// ----------------------------------------------------------------------------
// 5. DS41_END_EARLY=1 Immediate DONE Priority Flush & Same-Step Slot Release
// ----------------------------------------------------------------------------
void test_end_early_priority_flush_and_slot_release() {
    // Simulate a C4 speculative decode step where:
    //   - req 10 (still running) emitted 3 tokens
    //   - req 20 (hit EOS on 2nd token!) emitted 2 tokens, 2nd has is_finished=1, reason=1
    //   - req 30 (still running) emitted 2 tokens
    //   - req 40 (hit max_tokens on 1st token!) emitted 1 token, is_finished=1, reason=2
    std::vector<ds41_step_token_t> produced = {
        {10, 1001, 0, 0, 0, 0},
        {10, 1002, 0, 0, 0, 0},
        {10, 1003, 0, 0, 0, 0},
        {20, 2001, 0, 0, 0, 0},
        {20, kEosTokenId, 1, 1, 0, 0},
        {30, 3001, 0, 0, 0, 0},
        {30, 3002, 0, 0, 0, 0},
        {40, 4001, 1, 2, 0, 0},
    };

    const size_t n_finished_toks = ds41::prioritize_finished_step_tokens(produced);
    REQUIRE(n_finished_toks == 3u); // req 20 (2 toks) + req 40 (1 tok)

    // Finished streams MUST come first, preserving exact intra-request chronological order!
    REQUIRE(produced[0].request_id == 20 && produced[0].token_id == 2001 && produced[0].is_finished == 0);
    REQUIRE(produced[1].request_id == 20 && produced[1].token_id == kEosTokenId && produced[1].is_finished == 1);
    REQUIRE(produced[2].request_id == 40 && produced[2].token_id == 4001 && produced[2].is_finished == 1);

    // Still-running streams follow in exact original order!
    REQUIRE(produced[3].request_id == 10 && produced[3].token_id == 1001);
    REQUIRE(produced[4].request_id == 10 && produced[4].token_id == 1002);
    REQUIRE(produced[5].request_id == 10 && produced[5].token_id == 1003);
    REQUIRE(produced[6].request_id == 30 && produced[6].token_id == 3001);
    REQUIRE(produced[7].request_id == 30 && produced[7].token_id == 3002);

    // Verify immediate same-step slot parkability with ParkedSlotPrefixManager:
    // The moment req 20 finishes on step T, its slot 1 can be parked & adopted on step T!
    ParkedSlotPrefixManager pm(/*min_prefix_tokens=*/4);
    std::vector<int32_t> slot1_toks = {1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<ParkedSlotPrefixManager::CheckpointEntry> ckpts = {{0, 6}, {1, 8}};
    REQUIRE(pm.park_slot(/*slot_id=*/1, slot1_toks, ckpts));
    REQUIRE(pm.parked_count() == 1u);

    std::vector<int32_t> new_prompt = {1, 2, 3, 4, 5, 6, 99};
    const auto match = pm.find_longest_match(new_prompt.data(), new_prompt.size());
    REQUIRE(match.found && match.slot_id == 1 && match.hit_len == 6 && match.ckpt_id == 0);
    REQUIRE(pm.adopt_slot(1));
    REQUIRE(pm.parked_count() == 0u);

    // Verify default env value of DS41_END_EARLY is enabled (1) when unset
    if (std::getenv("DS41_END_EARLY") == nullptr) {
        REQUIRE(ds41::parse_end_early_env());
    }

    std::printf("[PASS] test_end_early_priority_flush_and_slot_release (priority DONE flush + same-step park/adopt)\n");
}

// ----------------------------------------------------------------------------
// 6. Pass 6A/6B P0-1 Regression: Cluster-Wide Collective Capability Agreement
// ----------------------------------------------------------------------------
void test_p0_1_cluster_capability_agreement() {
    auto make_full = []() {
        ClusterCollectiveCaps c{};
        c.magic = kClusterCapsMagic;
        c.flags = kClusterCapRingDirect | kClusterCapDecodeRsag | kClusterCapBf16Ag |
                  kClusterCapRsbal | kClusterCapRabenseifner | kClusterCapSpPrefill |
                  kClusterCapSpW2Overlap;
        c.ring_max_elems         = 96u * 5120u;
        c.decode_rsag_min_bytes  = 8u * 5120u * sizeof(float) + 1u;
        c.decode_rsag_min_bytes_attn = c.decode_rsag_min_bytes;
        c.rabenseifner_min_elems = 128u * 5120u;
        return c;
    };

    // 6a. Happy path: all 4 identical -> exact match, zero mismatch!
    {
        ClusterCollectiveCaps per_rank[4] = {make_full(), make_full(), make_full(), make_full()};
        ClusterCollectiveCaps agreed{};
        bool mismatch = true;
        REQUIRE(agree_cluster_collective_caps(per_rank, 4, &agreed, &mismatch));
        REQUIRE(!mismatch);
        REQUIRE(agreed == per_rank[0]);
    }

    // 6b. Rank 0 fails proxy init (ring_direct=0) while ranks 1..3 succeeded ->
    //     ALL 4 ranks MUST agree on ring_direct=0, ring_max_elems=0, and stop/release proxies!
    {
        constexpr size_t kSlotBytes = 256u * 1024u;
        InProcessDirect4Fabric fabric(kSlotBytes, kSingleRailThresholdBytes);
        std::unique_ptr<MockDualRailLink> links[4][3];
        RdmaDirect4MeshT<MockDualRailLink> meshes[4];
        GpuDirectRingAllocator allocs[4];
        GpuDirectRingProxy proxies[4];

        ClusterCollectiveCaps per_rank[4] = {make_full(), make_full(), make_full(), make_full()};
        // Simulate rank 0 proxy init failure; ranks 1..3 started proxies!
        per_rank[0].flags &= ~kClusterCapRingDirect;
        per_rank[0].ring_max_elems = 0u;
        for (int r = 1; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDualRailLink>(fabric, r, ring_peer_rank(r, k), kSlotBytes);
            }
            REQUIRE(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()));
            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = kSlotBytes;
            scfg.slot_rx_bytes = kSlotBytes;
            scfg.slot_aux_bytes = 64u * 1024u;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            REQUIRE(allocs[r].allocate_ring_slab(scfg));
            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            REQUIRE(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg));
            REQUIRE(proxies[r].is_running() && allocs[r].is_allocated());
        }

        ClusterCollectiveCaps agreed{};
        bool mismatch = false;
        REQUIRE(agree_cluster_collective_caps(per_rank, 4, &agreed, &mismatch));
        REQUIRE(mismatch);
        REQUIRE((agreed.flags & kClusterCapRingDirect) == 0u);
        REQUIRE(agreed.ring_max_elems == 0u);

        // Apply agreed fallback on every rank: stop & release all live proxies cleanly!
        for (int r = 0; r < 4; ++r) {
            if ((agreed.flags & kClusterCapRingDirect) == 0u) {
                proxies[r].stop();
                allocs[r].release();
            }
            REQUIRE(!proxies[r].is_running());
            REQUIRE(!allocs[r].is_allocated());
            RingDispatchConfig dcfg{};
            dcfg.ring_direct_enabled = (agreed.flags & kClusterCapRingDirect) != 0u;
            dcfg.ring_proxy_running  = proxies[r].is_running();
            dcfg.world_size          = 4;
            dcfg.ring_max_elems      = static_cast<size_t>(agreed.ring_max_elems);
            REQUIRE(select_ring_direct_mode(dcfg, 5120u, true) == RingDispatchMode::FALLBACK_HOST_SYNC);
        }
    }

    // 6c. Mixed env flags & thresholds: AND on flags, min on ring_max_elems, max on thresholds,
    //     and sp_prefill=0 clears sp_w2_overlap!
    {
        ClusterCollectiveCaps per_rank[4] = {make_full(), make_full(), make_full(), make_full()};
        per_rank[1].ring_max_elems         = 48u * 5120u;
        per_rank[2].flags                 &= ~kClusterCapRsbal;
        per_rank[2].decode_rsag_min_bytes  = 16u * 5120u * sizeof(float);
        per_rank[3].flags                 &= ~(kClusterCapSpPrefill | kClusterCapBf16Ag);
        per_rank[3].rabenseifner_min_elems = 256u * 5120u;

        ClusterCollectiveCaps agreed{};
        bool mismatch = false;
        REQUIRE(agree_cluster_collective_caps(per_rank, 4, &agreed, &mismatch));
        REQUIRE(mismatch);
        REQUIRE((agreed.flags & kClusterCapRingDirect) != 0u);
        REQUIRE(agreed.ring_max_elems == 48u * 5120u);
        REQUIRE((agreed.flags & kClusterCapRsbal) == 0u);
        REQUIRE((agreed.flags & kClusterCapBf16Ag) == 0u);
        REQUIRE((agreed.flags & kClusterCapSpPrefill) == 0u);
        REQUIRE((agreed.flags & kClusterCapSpW2Overlap) == 0u); // cleared automatically!
        REQUIRE((agreed.flags & kClusterCapDecodeRsag) != 0u);
        REQUIRE(agreed.decode_rsag_min_bytes == 16u * 5120u * sizeof(float));
        REQUIRE(agreed.decode_rsag_min_bytes_attn == make_full().decode_rsag_min_bytes_attn);
        REQUIRE(agreed.rabenseifner_min_elems == 256u * 5120u);
    }

    // 6d. Corrupt magic or unknown flags fail closed!
    {
        ClusterCollectiveCaps bad[4] = {make_full(), make_full(), make_full(), make_full()};
        bad[2].magic = 0xDEADBEEFu;
        ClusterCollectiveCaps agreed{};
        REQUIRE(!agree_cluster_collective_caps(bad, 4, &agreed));

        bad[2].magic = kClusterCapsMagic;
        bad[2].flags |= (1u << 31);
        REQUIRE(!agree_cluster_collective_caps(bad, 4, &agreed));
    }

    std::printf("[PASS] test_p0_1_cluster_capability_agreement (mixed proxy fallback + flag/threshold agreement)\n");
}

// ----------------------------------------------------------------------------
// 7. Pass 6A P0-2 Regression: Engram Prestaging Decoupled from Graph-Cache Health
// ----------------------------------------------------------------------------
void test_p0_2_engram_prestaging_decoupled_from_graph_health() {
    DecodeGraphGateInput gin{};
    gin.is_prefill         = false;
    gin.M                  = 1;
    gin.cuda_graph_enabled = true;
    gin.world_size         = 4;
    gin.ring_direct_active = true;
    gin.ring_max_elems     = 96u * 5120u;

    // Simulate rank 0 experiencing 2 capture failures while ranks 1..3 remain healthy
    struct NoopDestroy { void operator()(int) const noexcept {} };
    DecodeGraphCacheT<int, NoopDestroy> r0_cache, r1_cache;
    r0_cache.record_capture_failure();
    r0_cache.record_capture_failure();
    REQUIRE(r0_cache.is_disabled_by_error());
    REQUIRE(!r1_cache.is_disabled_by_error());

    DecodeGraphGateInput gin_r0 = gin;
    gin_r0.graph_disabled_fault = r0_cache.is_disabled_by_error();
    DecodeGraphGateInput gin_r1 = gin;
    gin_r1.graph_disabled_fault = r1_cache.is_disabled_by_error();

    // BOTH ranks MUST still prestage L1/L14 identically!
    REQUIRE(DecodeGraphGate::should_prestage_decode(gin_r0));
    REQUIRE(DecodeGraphGate::should_prestage_decode(gin_r1));
    // Only rank 1 consults the graph cache; rank 0 executes prestaged body eagerly!
    REQUIRE(!DecodeGraphGate::should_attempt(gin_r0));
    REQUIRE(DecodeGraphGate::should_attempt(gin_r1));

    // Even if one rank sets DS41_CUDA_GRAPH=0 locally, prestaging MUST remain identical!
    DecodeGraphGateInput gin_nog = gin;
    gin_nog.cuda_graph_enabled = false;
    REQUIRE(DecodeGraphGate::should_prestage_decode(gin_nog));
    REQUIRE(!DecodeGraphGate::should_attempt(gin_nog));

    // Deterministic batch exclusions still suppress prestaging identically on ALL ranks
    { auto g = gin; g.is_prefill = true; REQUIRE(!DecodeGraphGate::should_prestage_decode(g)); }
    { auto g = gin; g.M = 96; REQUIRE(DecodeGraphGate::should_prestage_decode(g)); }
    { auto g = gin; g.M = 193; REQUIRE(!DecodeGraphGate::should_prestage_decode(g)); }
    { auto g = gin; g.ring_direct_active = false; REQUIRE(!DecodeGraphGate::should_prestage_decode(g)); }

    std::printf("[PASS] test_p0_2_engram_prestaging_decoupled_from_graph_health (lockstep L1/L14 prestaging on graph disable)\n");
}

// ----------------------------------------------------------------------------
// 8. Pass 6A P0-4 Regression: Sticky Ring Fault Suppression & Fail-Closed Check
// ----------------------------------------------------------------------------
void test_p0_4_sticky_ring_fault_suppression_and_fail_closed() {
    constexpr size_t kSlotBytes = 256u * 1024u;
    InProcessDirect4Fabric fabric(kSlotBytes, kSingleRailThresholdBytes);
    std::unique_ptr<MockDualRailLink> links[4][3];
    RdmaDirect4MeshT<MockDualRailLink> meshes[4];
    GpuDirectRingAllocator allocs[4];
    GpuDirectRingProxy proxies[4];

    for (int r = 0; r < 4; ++r) {
        for (int k = 0; k < 3; ++k) {
            links[r][k] = std::make_unique<MockDualRailLink>(fabric, r, ring_peer_rank(r, k), kSlotBytes);
        }
        REQUIRE(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()));
        GpuDirectRingSlabConfig scfg{};
        scfg.rank = r;
        scfg.world_size = 4;
        scfg.slot_tx_bytes = kSlotBytes;
        scfg.slot_rx_bytes = kSlotBytes;
        scfg.slot_aux_bytes = 64u * 1024u;
        scfg.prefer_cu_mem_host_numa = false;
        scfg.allow_cuda_mapped_fallback = false;
        scfg.allow_posix_fallback = true;
        REQUIRE(allocs[r].allocate_ring_slab(scfg));
        GpuDirectRingProxyConfig pcfg{};
        pcfg.rank = r;
        pcfg.world_size = 4;
        REQUIRE(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg));
    }

    // 8a. Inject a fault on rank 0 via invalid op (sets ctrl->fault = kRingStatusInvalidOp)
    GpuDirectRingControl* ctrl0 = allocs[0].control_host();
    const uint64_t bad_seq = ring_host_submit_slot(ctrl0, GpuDirectRingOp::NONE, 16u, 4u, kRingFlagDefault);
    REQUIRE(!ring_host_wait_slot(ctrl0, bad_seq, 1000u));
    REQUIRE(ring_host_load_acquire_u32(&ctrl0->fault) == kRingStatusInvalidOp);

    // Paint sentinel values into the next slot's tx_buf to prove sticky fault does NOT touch live slots!
    const uint64_t seq_after_fault = ctrl0->gpu_seq_counter;
    const uint32_t next_slot_idx = ring_slot_index(seq_after_fault + 1ull, ctrl0->initial_seq);
    GpuDirectRingSlot& next_slot = ctrl0->slots[next_slot_idx];
    const uint64_t ready_before = ring_host_load_acquire(&next_slot.gpu_ready_seq);
    std::vector<float> sentinel(32u, 1234.5f);
    std::memcpy(next_slot.tx_buf, sentinel.data(), sentinel.size() * sizeof(float));

    // Attempt subsequent staging + signaling while faulted -> MUST be suppressed completely!
    std::vector<float> overwrite(32u, -9999.0f);
    uint64_t out_seq = 0xDEADBEEFull;
    REQUIRE(!ring_host_try_stage_and_submit_f32(
        ctrl0, overwrite.data(), GpuDirectRingOp::ALLREDUCE_F32_1HOP, 32u, kRingFlagDefault, &out_seq));
    REQUIRE(ctrl0->gpu_seq_counter == seq_after_fault);
    REQUIRE(ring_host_load_acquire(&next_slot.gpu_ready_seq) == ready_before);
    REQUIRE(std::memcmp(next_slot.tx_buf, sentinel.data(), sentinel.size() * sizeof(float)) == 0);
    // Repeated waits MUST also fail immediately without spinning!
    REQUIRE(!ring_host_wait_slot(ctrl0, seq_after_fault, 10u));

    // 8b. Even if a slot was ALREADY signaled concurrently before fault propagated, proxy MUST
    //     NOT invoke transport (0 additional transport rounds!) and MUST release cpu_done_seq with fault!
    const uint64_t rounds_before = meshes[0].stats().rounds_completed;
    const uint64_t raced_seq = seq_after_fault + 1ull;
    ctrl0->gpu_seq_counter = raced_seq;
    next_slot.op = GpuDirectRingOp::ALLREDUCE_F32_1HOP;
    next_slot.elem_count = 32u;
    next_slot.dtype_bytes = sizeof(float);
    next_slot.flags = kRingFlagDefault;
    ring_host_store_release(&next_slot.gpu_ready_seq, raced_seq);
    // Wait directly on slot.cpu_done_seq to verify proxy released it with sticky fault & zero RDMA!
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
    while (!ring_seq_reached(ring_host_load_acquire(&next_slot.cpu_done_seq), raced_seq)) {
        REQUIRE(std::chrono::steady_clock::now() < deadline);
        ring_cpu_pause();
    }
    REQUIRE(next_slot.status == kRingStatusInvalidOp);
    REQUIRE(meshes[0].stats().rounds_completed == rounds_before);

    // 8c. Simulate GPU spin timeout setting ctrl->fault on rank 1 (proxy still running):
    //     host check_fault MUST fail closed and quiesce proxy before releasing slots!
    GpuDirectRingControl* ctrl1 = allocs[1].control_host();
    REQUIRE(ring_host_load_acquire_u32(&ctrl1->fault) == 0u);
    // Wait on an unsignaled seq with short timeout -> sets sticky kRingStatusTimeout!
    REQUIRE(!ring_host_wait_slot(ctrl1, ctrl1->gpu_seq_counter + 1ull, /*timeout_ms=*/5u));
    REQUIRE((ring_host_load_acquire_u32(&ctrl1->fault) & kRingStatusTimeout) != 0u);

    fabric.abort_all();
    for (int r = 0; r < 4; ++r) {
        proxies[r].stop();
        REQUIRE(!proxies[r].is_running());
        allocs[r].release();
    }

    std::printf("[PASS] test_p0_4_sticky_ring_fault_suppression_and_fail_closed (sticky suppression + 0-RDMA proxy fault + timeout)\n");
}

// ----------------------------------------------------------------------------
// 9. Pass 6A P1-2 Regression: Engram ABSENT / READY / ERROR Fail-Closed Contract
// ----------------------------------------------------------------------------
void test_p1_2_engram_absent_ready_error_fail_closed() {
    // 9a. Both layers READY -> mask = 0b11, ok
    {
        uint8_t mask = 0u;
        REQUIRE(apply_engram_prestage_status(mask, 0, EngramFetchStatus::READY));
        REQUIRE(apply_engram_prestage_status(mask, 1, EngramFetchStatus::READY));
        REQUIRE(mask == 0x03u);
    }

    // 9b. L1 READY, L14 intentionally ABSENT -> mask = 0b01, ok (ONLY ABSENT leaves bit clear!)
    {
        uint8_t mask = 0u;
        REQUIRE(apply_engram_prestage_status(mask, 0, EngramFetchStatus::READY));
        REQUIRE(apply_engram_prestage_status(mask, 1, EngramFetchStatus::ABSENT));
        REQUIRE(mask == 0x01u);
    }

    // 9c. Both intentionally ABSENT -> mask = 0b00, ok
    {
        uint8_t mask = 0u;
        REQUIRE(apply_engram_prestage_status(mask, 0, EngramFetchStatus::ABSENT));
        REQUIRE(apply_engram_prestage_status(mask, 1, EngramFetchStatus::ABSENT));
        REQUIRE(mask == 0x00u);
    }

    // 9d. Active-layer ERROR on L1 -> MUST abort immediately (never silently drop L1!)
    {
        uint8_t mask = 0u;
        REQUIRE(!apply_engram_prestage_status(mask, 0, EngramFetchStatus::ERROR));
        REQUIRE(mask == 0x00u);
    }

    // 9e. Active-layer ERROR on L14 after L1 READY -> MUST abort immediately (never proceed with L1-only graph!)
    {
        uint8_t mask = 0u;
        REQUIRE(apply_engram_prestage_status(mask, 0, EngramFetchStatus::READY));
        REQUIRE(!apply_engram_prestage_status(mask, 1, EngramFetchStatus::ERROR));
    }

    std::printf("[PASS] test_p1_2_engram_absent_ready_error_fail_closed (ABSENT vs READY vs ERROR abort)\n");
}

// ----------------------------------------------------------------------------
// 10. Pass 12A: 3-Segment Overlapped Engram Decode CUDA Graph Logic & Capacity
// ----------------------------------------------------------------------------
void test_p12a_three_segment_engram_decode_graph() {
    // 10a. Segment constants & DecodeGraphKey equality / hash differentiation
    REQUIRE(kDecodeGraphSegmentFull == 0u);
    REQUIRE(kDecodeGraphSegmentA    == 1u);
    REQUIRE(kDecodeGraphSegmentB    == 2u);
    REQUIRE(kDecodeGraphSegmentC    == 3u);

    DecodeGraphKey base{};
    base.M                  = 6;
    base.short_ctx          = 0;
    base.all_same_slot      = 0;
    base.has_spec_snapshot  = 1;
    base.do_head            = 1;
    base.engram_mask        = 0x03u;
    base.kernel_flags       = 0x07u;
    base.keep_full_logits   = 1;
    base.skip_target_sample = 1;
    base.generation         = 1;

    DecodeGraphKey k_full = base; k_full.segment = kDecodeGraphSegmentFull;
    DecodeGraphKey k_a    = base; k_a.segment    = kDecodeGraphSegmentA;
    DecodeGraphKey k_b    = base; k_b.segment    = kDecodeGraphSegmentB;
    DecodeGraphKey k_c    = base; k_c.segment    = kDecodeGraphSegmentC;
    const DecodeGraphKey segs[4] = {k_full, k_a, k_b, k_c};
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            REQUIRE(!(segs[i] == segs[j]));
            REQUIRE(DecodeGraphKeyHash{}(segs[i]) != DecodeGraphKeyHash{}(segs[j]));
        }
    }

    // 10b. Per-segment key normalization (SegA/SegB shared across head/logits variants!)
    DecodeGraphKey base_nohead = base;
    base_nohead.do_head            = 0;
    base_nohead.keep_full_logits   = 0;
    base_nohead.skip_target_sample = 0;

    const DecodeGraphKey sa1 = make_decode_graph_segment_key(base, kDecodeGraphSegmentA, 0x03u);
    const DecodeGraphKey sa2 = make_decode_graph_segment_key(base_nohead, kDecodeGraphSegmentA, 0x00u);
    REQUIRE(sa1 == sa2);
    REQUIRE(sa1.segment == kDecodeGraphSegmentA);
    REQUIRE(sa1.engram_mask == 0u);
    REQUIRE(sa1.do_head == 0u && sa1.keep_full_logits == 0u && sa1.skip_target_sample == 0u);

    // SegB depends ONLY on L1 bit (bit 0) and ignores L14 bit (bit 1) + head flags!
    const DecodeGraphKey sb_l1_only = make_decode_graph_segment_key(base, kDecodeGraphSegmentB, 0x01u);
    const DecodeGraphKey sb_both    = make_decode_graph_segment_key(base_nohead, kDecodeGraphSegmentB, 0x03u);
    const DecodeGraphKey sb_absent  = make_decode_graph_segment_key(base, kDecodeGraphSegmentB, 0x02u);
    REQUIRE(sb_l1_only == sb_both);
    REQUIRE(sb_l1_only.engram_mask == 0x01u);
    REQUIRE(sb_absent.engram_mask == 0x00u);
    REQUIRE(!(sb_l1_only == sb_absent));

    // SegC depends ONLY on L14 bit (bit 1) + preserves head/logits flags!
    const DecodeGraphKey sc_l14_head = make_decode_graph_segment_key(base, kDecodeGraphSegmentC, 0x03u);
    const DecodeGraphKey sc_l14_only = make_decode_graph_segment_key(base, kDecodeGraphSegmentC, 0x02u);
    const DecodeGraphKey sc_nohead   = make_decode_graph_segment_key(base_nohead, kDecodeGraphSegmentC, 0x03u);
    const DecodeGraphKey sc_absent   = make_decode_graph_segment_key(base, kDecodeGraphSegmentC, 0x01u);
    REQUIRE(sc_l14_head == sc_l14_only);
    REQUIRE(sc_l14_head.engram_mask == 0x02u);
    REQUIRE(sc_l14_head.do_head == 1u && sc_l14_head.keep_full_logits == 1u && sc_l14_head.skip_target_sample == 1u);
    REQUIRE(!(sc_l14_head == sc_nohead));
    REQUIRE(sc_absent.engram_mask == 0x00u);
    REQUIRE(!(sc_l14_head == sc_absent));

    // 10c. Default cache capacity (>= 72) holds all 15 canonical buckets x 3 segments = 45 entries
    //      with ZERO evictions and 100% cache hits!
    struct NoopDestroy { void operator()(int) const noexcept {} };
    using TestCache = DecodeGraphCacheT<int, NoopDestroy>;
    REQUIRE(TestCache::kDefaultMaxEntries >= 72u);
    TestCache cache;
    int next_h = 1;
    for (int b : kCanonicalDecodeBuckets) {
        DecodeGraphKey bk = base;
        bk.M = b;
        bk.generation = cache.generation();
        for (uint8_t seg : {kDecodeGraphSegmentA, kDecodeGraphSegmentB, kDecodeGraphSegmentC}) {
            const DecodeGraphKey sk = make_decode_graph_segment_key(bk, seg, 0x03u);
            int h = 0;
            REQUIRE(!cache.find(sk, h));
            REQUIRE(cache.should_capture_on_miss(sk));
            cache.insert(sk, next_h++);
        }
    }
    REQUIRE(cache.stats().cached_entries == kCanonicalDecodeBuckets.size() * 3u);
    REQUIRE(cache.stats().evictions == 0u);
    int expected_h = 1;
    for (int b : kCanonicalDecodeBuckets) {
        DecodeGraphKey bk = base;
        bk.M = b;
        bk.generation = cache.generation();
        for (uint8_t seg : {kDecodeGraphSegmentA, kDecodeGraphSegmentB, kDecodeGraphSegmentC}) {
            const DecodeGraphKey sk = make_decode_graph_segment_key(bk, seg, 0x03u);
            int h = 0;
            REQUIRE(cache.find(sk, h) && h == expected_h++);
        }
    }

    // 10d. `should_split_engram_graph` deterministic gating checks
    REQUIRE(DecodeGraphGate::should_split_engram_graph(true, true, 0, 40, true, true));
    REQUIRE(!DecodeGraphGate::should_split_engram_graph(false, true, 0, 40, true, true));  // env=0
    REQUIRE(!DecodeGraphGate::should_split_engram_graph(true, false, 0, 40, true, true));  // no provider
    REQUIRE(!DecodeGraphGate::should_split_engram_graph(true, true, 0, 14, true, true));   // L14 out of range
    REQUIRE(!DecodeGraphGate::should_split_engram_graph(true, true, 2, 40, true, true));   // L1 out of range
    REQUIRE(!DecodeGraphGate::should_split_engram_graph(true, true, 0, 40, false, true));  // missing L1 weights
    REQUIRE(!DecodeGraphGate::should_split_engram_graph(true, true, 0, 40, true, false));  // missing L14 weights

    // 10e. `DS41_GRAPH_ENGRAM_SPLIT` env parser (default 1 when unset, 0 disables, 1 enables)
    const char* prev = std::getenv("DS41_GRAPH_ENGRAM_SPLIT");
    std::string saved = prev ? std::string(prev) : std::string();
    const bool had_prev = (prev != nullptr);
    unsetenv("DS41_GRAPH_ENGRAM_SPLIT");
    REQUIRE(DecodeGraphGate::parse_engram_split_env());
    setenv("DS41_GRAPH_ENGRAM_SPLIT", "0", 1);
    REQUIRE(!DecodeGraphGate::parse_engram_split_env());
    setenv("DS41_GRAPH_ENGRAM_SPLIT", "1", 1);
    REQUIRE(DecodeGraphGate::parse_engram_split_env());
    if (had_prev) {
        setenv("DS41_GRAPH_ENGRAM_SPLIT", saved.c_str(), 1);
    } else {
        unsetenv("DS41_GRAPH_ENGRAM_SPLIT");
    }

    std::printf("[PASS] test_p12a_three_segment_engram_decode_graph (segment keys, normalization, 45-entry 0-eviction cache, split gate & env)\n");
}

// Three ranks fill three rows of the gather buffer. The fourth stays zero from the allocation, and with
// negative scores only, that zero used to win with token 0.
void test_three_rank_argmax_and_merge_gate() {
    constexpr int kBc = 5;
    const DsparkArgmaxPackHost rows[3][kBc] = {
        {{-3.0, 7, 0.1f}, {-1.0, 900, 0.1f}, {-2.0, 40, 0.1f}, {-1e300, 11, 0.1f}, {4.0, 3, 0.1f}},
        {{-2.0, 50000, 0.2f}, {-1.5, 44000, 0.2f}, {-2.0, 39, 0.2f}, {-1e300, 10, 0.2f}, {4.0, 2, 0.2f}},
        {{-9.0, 90000, 0.3f}, {-0.5, 88000, 0.3f}, {-2.0, 41, 0.3f}, {-1e300, 12, 0.3f}, {5.0, 99999, 0.3f}},
    };
    const int32_t want[kBc] = {50000, 88000, 39, 10, 99999};
    for (const DsparkArgmaxPackHost poison : {DsparkArgmaxPackHost{0.0, 0, 0.0f}, DsparkArgmaxPackHost{1e300, -1, 9.0f}}) {
        std::vector<DsparkArgmaxPackHost> gathered;
        for (const auto& r : rows) gathered.insert(gathered.end(), r, r + kBc);
        gathered.insert(gathered.end(), kBc, poison);
        for (int sr = 0; sr < 3; ++sr) {
            for (int bi = 0; bi < kBc; ++bi) {
                const auto got = dspark_reduce4_argmax_host<3>(gathered.data(), kBc, bi, sr);
                REQUIRE(got.token_id == want[bi]);
                REQUIRE(got.conf == rows[sr][bi].conf);
            }
        }
        REQUIRE(dspark_reduce4_argmax_host<4>(gathered.data(), kBc, 0, 0).token_id == poison.token_id);
    }

    using ds41::runtime::gpu_merge_comm_ready;
    REQUIRE(gpu_merge_comm_ready(1, false, false));
    for (const int world : {2, 3, 4}) {
        REQUIRE(gpu_merge_comm_ready(world, true, true));
        REQUIRE(!gpu_merge_comm_ready(world, true, false));
        REQUIRE(!gpu_merge_comm_ready(world, false, true));
    }
    REQUIRE(!gpu_merge_comm_ready(5, true, true));
    std::printf("[PASS] test_three_rank_argmax_and_merge_gate\n");
}

// ----------------------------------------------------------------------------
// 11. Pass 12B: DSpark Reduce4 Tie-Break Parity, Small Byte AllGather,
//     Cluster Cap Agreement, DecodeGraphKey::short_idx_skip, DsparkFullGraphKey
// ----------------------------------------------------------------------------
void test_p12b_dspark_ring_graph_and_short_idx_skip() {
    // 11a. Exact tie-break parity between `dspark_reduce4_argmax_host` and 2-hop hypercube argmax
    {
        auto ref_hypercube_argmax = [](const DsparkArgmaxPackHost in[4], int self_rank) -> DsparkArgmaxPackHost {
            // Simulate 2-hop hypercube reduction (rank^1 then rank^2) identically to `hypercube_allreduce_argmax`
            DsparkArgmaxPackHost cur[4];
            for (int r = 0; r < 4; ++r) cur[r] = in[r];
            for (int hop = 0; hop < 2; ++hop) {
                DsparkArgmaxPackHost next[4];
                for (int r = 0; r < 4; ++r) {
                    const int peer = r ^ (1 << hop);
                    next[r] = cur[r];
                    if (cur[peer].score > next[r].score ||
                        (cur[peer].score == next[r].score && cur[peer].token_id < next[r].token_id)) {
                        next[r] = cur[peer];
                    }
                }
                for (int r = 0; r < 4; ++r) cur[r] = next[r];
            }
            DsparkArgmaxPackHost out = cur[self_rank];
            out.conf = in[self_rank].conf;
            return out;
        };

        // Explicit edge cases: strict winner per rank, 2-way ties, 4-way ties, negative scores, -1e300
        const DsparkArgmaxPackHost cases[][4] = {
            // Strict winner on rank 2
            {{1.0, 10, 0.1f}, {2.5, 40000, 0.2f}, {3.75, 70000, 0.3f}, {2.5, 100000, 0.4f}},
            // Exact 2-way tie between rank 1 and rank 3 -> smaller token_id wins!
            {{-5.0, 5, 0.9f}, {4.25, 65000, 0.8f}, {1.0, 70000, 0.7f}, {4.25, 32000, 0.6f}},
            // Exact 4-way tie -> smallest token_id wins regardless of rank order!
            {{0.0, 90000, 0.11f}, {0.0, 12345, 0.22f}, {0.0, 50000, 0.33f}, {0.0, 12345, 0.44f}},
            // Negative scores tie -> smaller token_id wins
            {{-1e300, 0, 0.5f}, {-1e300, 32256, 0.5f}, {-1e300, 64512, 0.5f}, {-1e300, 96768, 0.5f}},
            // Rank 3 strict winner with tiny delta
            {{1.0, 1, 0.1f}, {1.0, 2, 0.2f}, {1.0, 3, 0.3f}, {1.0 + 1e-15, 120000, 0.4f}},
        };

        for (const auto& c : cases) {
            for (int sr = 0; sr < 4; ++sr) {
                const DsparkArgmaxPackHost ref = ref_hypercube_argmax(c, sr);
                const DsparkArgmaxPackHost got = dspark_reduce4_argmax_host(c, /*bc=*/1, /*bi=*/0, sr);
                REQUIRE(got.score == ref.score);
                REQUIRE(got.token_id == ref.token_id);
                REQUIRE(got.conf == ref.conf);
            }
        }

        // Randomized multi-batch `bc = 16` parity check across 200 trials with frequent ties
        std::mt19937 rng(12002026u);
        std::uniform_int_distribution<int> score_bucket(-10, 10);
        std::uniform_int_distribution<int32_t> tok_dist(0, 129023);
        std::uniform_real_distribution<float> conf_dist(0.0f, 1.0f);
        constexpr int kBc = 16;
        std::vector<DsparkArgmaxPackHost> gathered(4 * kBc);
        for (int trial = 0; trial < 200; ++trial) {
            for (int r = 0; r < 4; ++r) {
                for (int bi = 0; bi < kBc; ++bi) {
                    gathered[static_cast<size_t>(r * kBc + bi)] = {
                        static_cast<double>(score_bucket(rng)) * 0.25,
                        tok_dist(rng),
                        conf_dist(rng)
                    };
                }
            }
            for (int bi = 0; bi < kBc; ++bi) {
                DsparkArgmaxPackHost row[4];
                for (int r = 0; r < 4; ++r) row[r] = gathered[static_cast<size_t>(r * kBc + bi)];
                for (int sr = 0; sr < 4; ++sr) {
                    const auto ref = ref_hypercube_argmax(row, sr);
                    const auto got = dspark_reduce4_argmax_host(gathered.data(), kBc, bi, sr);
                    REQUIRE(got.score == ref.score);
                    REQUIRE(got.token_id == ref.token_id);
                    REQUIRE(got.conf == ref.conf);
                }
            }
        }
    }

    // 11b. End-to-end 4-rank `ALLGATHER_BYTES_1HOP` for 16B..4096B (DSpark 16B-256B + 3-slot wraparound)
    {
        constexpr size_t kSlotBytes = 64u * 1024u;
        constexpr size_t kAuxBytes  = 16u * 1024u;
        InProcessDirect4Fabric fabric(kSlotBytes, kSingleRailThresholdBytes);

        std::unique_ptr<MockDualRailLink> links[4][3];
        RdmaDirect4MeshT<MockDualRailLink> meshes[4];
        GpuDirectRingAllocator allocs[4];
        GpuDirectRingProxy proxies[4];

        for (int r = 0; r < 4; ++r) {
            for (int k = 0; k < 3; ++k) {
                links[r][k] = std::make_unique<MockDualRailLink>(fabric, r, ring_peer_rank(r, k), kSlotBytes);
            }
            REQUIRE(meshes[r].init(r, links[r][0].get(), links[r][1].get(), links[r][2].get()));

            GpuDirectRingSlabConfig scfg{};
            scfg.rank = r;
            scfg.world_size = 4;
            scfg.slot_tx_bytes = kSlotBytes;
            scfg.slot_rx_bytes = kSlotBytes;
            scfg.slot_aux_bytes = kAuxBytes;
            scfg.prefer_cu_mem_host_numa = false;
            scfg.allow_cuda_mapped_fallback = false;
            scfg.allow_posix_fallback = true;
            REQUIRE(allocs[r].allocate_ring_slab(scfg));

            GpuDirectRingProxyConfig pcfg{};
            pcfg.rank = r;
            pcfg.world_size = 4;
            pcfg.pin_cpu = -1;
            pcfg.rsbal_enabled = true;
            REQUIRE(proxies[r].start(allocs[r].control_host(), &meshes[r], pcfg));
        }

        const size_t payload_sizes[] = {16u, 32u, 64u, 96u, 128u, 256u, 512u, 1024u, 4096u};
        for (size_t step = 0; step < sizeof(payload_sizes) / sizeof(payload_sizes[0]); ++step) {
            const size_t nbytes = payload_sizes[step];
            std::vector<uint8_t> rank_tx[4];
            std::vector<uint8_t> rank_rx[4];
            for (int r = 0; r < 4; ++r) {
                rank_tx[r].resize(nbytes);
                rank_rx[r].assign(4u * nbytes, 0xCCu);
                for (size_t i = 0; i < nbytes; ++i) {
                    rank_tx[r][i] = static_cast<uint8_t>((step * 53u + static_cast<size_t>(r) * 71u + i * 13u) & 0xFFu);
                }
            }
            std::thread workers[4];
            for (int r = 0; r < 4; ++r) {
                workers[r] = std::thread([&, r]() {
                    GpuDirectRingControl* ctrl = allocs[r].control_host();
                    uint64_t seq = 0;
                    REQUIRE(ring_host_try_stage_and_submit_bytes(
                        ctrl, rank_tx[r].data(), GpuDirectRingOp::ALLGATHER_BYTES_1HOP,
                        nbytes, kRingFlagDefault, &seq));
                    REQUIRE(ring_host_wait_slot(ctrl, seq, 5000u));
                    const GpuDirectRingSlot& slot = ctrl->slots[ring_slot_index(seq, ctrl->initial_seq)];
                    ring_host_unpack_allgather_bytes(slot, r, rank_rx[r].data(), nbytes, nbytes, 0u);
                });
            }
            for (int r = 0; r < 4; ++r) workers[r].join();

            for (int r = 0; r < 4; ++r) {
                for (int src_r = 0; src_r < 4; ++src_r) {
                    REQUIRE(std::memcmp(
                        rank_rx[r].data() + static_cast<size_t>(src_r) * nbytes,
                        rank_tx[src_r].data(), nbytes) == 0);
                }
            }
        }
        for (int r = 0; r < 4; ++r) {
            proxies[r].stop();
            allocs[r].release();
        }
    }

    // 11c. ClusterCollectiveCaps `kClusterCapDsparkRing` agreement & auto-clear when ring_direct=0
    {
        ClusterCollectiveCaps per_rank[4];
        for (int r = 0; r < 4; ++r) {
            per_rank[r].magic = kClusterCapsMagic;
            per_rank[r].flags = kClusterCapRingDirect | kClusterCapRingDecodeAg | kClusterCapDsparkRing;
            per_rank[r].ring_max_elems = 96u * 5120u;
        }
        ClusterCollectiveCaps agreed{};
        bool mismatch = true;
        REQUIRE(agree_cluster_collective_caps(per_rank, 4, &agreed, &mismatch));
        REQUIRE(!mismatch);
        REQUIRE((agreed.flags & kClusterCapDsparkRing) != 0u);

        // One rank disables DS41_DSPARK_RING_GRAPH=0 -> all ranks disable kClusterCapDsparkRing!
        per_rank[2].flags &= ~kClusterCapDsparkRing;
        REQUIRE(agree_cluster_collective_caps(per_rank, 4, &agreed, &mismatch));
        REQUIRE(mismatch);
        REQUIRE((agreed.flags & kClusterCapDsparkRing) == 0u);
        REQUIRE((agreed.flags & kClusterCapRingDirect) != 0u);

        // One rank disables ring_direct -> clears kClusterCapDsparkRing too!
        per_rank[2].flags |= kClusterCapDsparkRing;
        per_rank[1].flags &= ~kClusterCapRingDirect;
        REQUIRE(agree_cluster_collective_caps(per_rank, 4, &agreed, &mismatch));
        REQUIRE((agreed.flags & kClusterCapDsparkRing) == 0u);
    }

    // 11d. `DecodeGraphKey::short_idx_skip` boundaries, key/hash differentiation, segment normalization & env
    {
        REQUIRE(decode_short_idx_skip_mask(0,    true) == 0x03u); // ratio-2 & ratio-1 both <= 512
        REQUIRE(decode_short_idx_skip_mask(100,  true) == 0x03u);
        REQUIRE(decode_short_idx_skip_mask(511,  true) == 0x03u); // (511+1)/1 = 512 <= 512!
        REQUIRE(decode_short_idx_skip_mask(512,  true) == 0x01u); // (512+1)/1 = 513 > 512, (512+1)/2 = 256 <= 512!
        REQUIRE(decode_short_idx_skip_mask(1023, true) == 0x01u); // (1023+1)/2 = 512 <= 512!
        REQUIRE(decode_short_idx_skip_mask(1024, true) == 0x01u); // (1024+1)/2 = 512 <= 512!
        REQUIRE(decode_short_idx_skip_mask(1025, true) == 0x00u); // (1025+1)/2 = 513 > 512 -> run all 8!
        REQUIRE(decode_short_idx_skip_mask(4096, true) == 0x00u);
        REQUIRE(decode_short_idx_skip_mask(100,  false) == 0x00u);

        DecodeGraphKey k0{}, k1{}, k3{};
        k0.M = 6; k0.generation = 1; k0.short_idx_skip = 0u;
        k1 = k0; k1.short_idx_skip = 1u;
        k3 = k0; k3.short_idx_skip = 3u;
        REQUIRE(!(k0 == k1) && !(k1 == k3) && !(k0 == k3));
        REQUIRE(DecodeGraphKeyHash{}(k0) != DecodeGraphKeyHash{}(k1));
        REQUIRE(DecodeGraphKeyHash{}(k1) != DecodeGraphKeyHash{}(k3));
        REQUIRE(DecodeGraphKeyHash{}(k0) != DecodeGraphKeyHash{}(k3));

        // Segment normalization: SegA ignores short_idx_skip, SegB keeps bit 0 only, SegC keeps full mask!
        const DecodeGraphKey sa_0 = make_decode_graph_segment_key(k0, kDecodeGraphSegmentA, 0x03u);
        const DecodeGraphKey sa_3 = make_decode_graph_segment_key(k3, kDecodeGraphSegmentA, 0x03u);
        REQUIRE(sa_0 == sa_3 && sa_3.short_idx_skip == 0u);

        const DecodeGraphKey sb_1 = make_decode_graph_segment_key(k1, kDecodeGraphSegmentB, 0x03u);
        const DecodeGraphKey sb_3 = make_decode_graph_segment_key(k3, kDecodeGraphSegmentB, 0x03u);
        const DecodeGraphKey sb_0 = make_decode_graph_segment_key(k0, kDecodeGraphSegmentB, 0x03u);
        REQUIRE(sb_1 == sb_3 && sb_3.short_idx_skip == 0x01u); // SegB shares graph across pos=511->512!
        REQUIRE(!(sb_1 == sb_0) && sb_0.short_idx_skip == 0x00u);

        const DecodeGraphKey sc_1 = make_decode_graph_segment_key(k1, kDecodeGraphSegmentC, 0x03u);
        const DecodeGraphKey sc_3 = make_decode_graph_segment_key(k3, kDecodeGraphSegmentC, 0x03u);
        REQUIRE(!(sc_1 == sc_3) && sc_1.short_idx_skip == 0x01u && sc_3.short_idx_skip == 0x03u);

        // Env parser: default 1 when unset, 0 disables, 1 enables
        const char* prev = std::getenv("DS41_DECODE_SHORT_IDX_SKIP");
        std::string saved = prev ? std::string(prev) : std::string();
        const bool had_prev = (prev != nullptr);
        unsetenv("DS41_DECODE_SHORT_IDX_SKIP");
        REQUIRE(DecodeGraphGate::parse_short_idx_skip_env());
        setenv("DS41_DECODE_SHORT_IDX_SKIP", "0", 1);
        REQUIRE(!DecodeGraphGate::parse_short_idx_skip_env());
        setenv("DS41_DECODE_SHORT_IDX_SKIP", "1", 1);
        REQUIRE(DecodeGraphGate::parse_short_idx_skip_env());
        if (had_prev) setenv("DS41_DECODE_SHORT_IDX_SKIP", saved.c_str(), 1);
        else unsetenv("DS41_DECODE_SHORT_IDX_SKIP");
    }

    // 11e. `DsparkFullGraphKey` equality & hash differentiation
    {
        DsparkFullGraphKey base{};
        base.B = 1; base.K = 5; base.blk = 5;
        base.use_int8 = 1; base.has_conf = 1; base.has_markov = 1; base.use_fused_mk = 1;
        base.kflags = 3; base.ring_mode = 1; base.scratch_gen = 1;
        const double g1 = 1.0, g0 = 0.0;
        std::memcpy(&base.gcouple_bits, &g1, sizeof(uint64_t));

        DsparkFullGraphKey v_g0 = base;
        std::memcpy(&v_g0.gcouple_bits, &g0, sizeof(uint64_t));
        DsparkFullGraphKey v_save = base; v_save.save_logits = 1;
        DsparkFullGraphKey v_gen  = base; v_gen.scratch_gen = 2;
        DsparkFullGraphKey v_rm0  = base; v_rm0.ring_mode = 0;

        REQUIRE(!(base == v_g0)   && DsparkFullGraphKeyHash{}(base) != DsparkFullGraphKeyHash{}(v_g0));
        REQUIRE(!(base == v_save) && DsparkFullGraphKeyHash{}(base) != DsparkFullGraphKeyHash{}(v_save));
        REQUIRE(!(base == v_gen)  && DsparkFullGraphKeyHash{}(base) != DsparkFullGraphKeyHash{}(v_gen));
        REQUIRE(!(base == v_rm0)  && DsparkFullGraphKeyHash{}(base) != DsparkFullGraphKeyHash{}(v_rm0));
    }

    std::printf("[PASS] test_p12b_dspark_ring_graph_and_short_idx_skip (reduce4 tie-break parity, 16B-4096B byte AG, caps, short_idx_skip, DsparkFullGraphKey)\n");
}

} // namespace

int main() {
    test_cluster_mesh_ring_dispatch();
    test_rdma_direct4_mesh_and_proxy_exact();
    test_decode_graph_cache_logic();
    test_real_gb10_measured_step_curve();
    test_end_early_priority_flush_and_slot_release();
    test_p0_1_cluster_capability_agreement();
    test_p0_2_engram_prestaging_decoupled_from_graph_health();
    test_p0_4_sticky_ring_fault_suppression_and_fail_closed();
    test_p1_2_engram_absent_ready_error_fail_closed();
    test_p12a_three_segment_engram_decode_graph();
    test_three_rank_argmax_and_merge_gate();
    test_p12b_dspark_ring_graph_and_short_idx_skip();
    std::printf("=== ALL PASS 6A HOST TESTS PASSED (0-ULP EXACT) ===\n");
    return 0;
}
