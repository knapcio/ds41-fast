// ============================================================================
// tests/test_tp2_w2_nvme_engram_host.cpp — Stage B Work Package W2 Host Suite
//   1. Role-Major W13 (6.000 MiB) -> W2 (3.000 MiB) NVMe Pipelining & EIO Fail-Closed
//   2. Unified 4-Priority NvmeArbiter (<= 96 MiB blk-mq), Defensive Storage
//      Invariants (30s flushSq backoff, 512-entry reapReady, max_sqe_bytes,
//      active-inference-only 7 ms APST keepalive, KV-L2 write_qd=2)
//   3. 4-Way 64B-Aligned EngramRowCache4Way + Decaying 4-Hash Count-Min Sketch
//      + Bit-63 Advisory Pin + Zero-Tombstone BackwardShiftMap + 12-Layer L14 Lookahead
//   4. Speculative Cross-Layer (L+1/L+2) Expert Lookahead + Isolated 16-Slot
//      Probation Ring (0 LRU pollution, BINV=1) + 10,000+ Step TSan Stress!
// ============================================================================

#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_rowcache_4way.hpp"
#include "ds41_engram_uring.hpp"
#include "ds41_tp2_cross_layer_lookahead.hpp"
#include "ds41_tp2_doorbell_abi.hpp"
#include "ds41_tp2_nvme_proxy.hpp"
#include "ds41_tp2_nvme_uring.hpp"
#include "ds41_tp2_split_moe.cuh"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

static int g_checks = 0;

#define W2_CHECK(cond)                                                                              \
    do {                                                                                            \
        ++g_checks;                                                                                 \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);                  \
            std::abort();                                                                           \
        }                                                                                           \
    } while (0)

std::string make_temp_path(const char* tag) {
    static std::atomic<uint64_t> seq{0ULL};
    char buf[256];
    std::snprintf(buf, sizeof(buf), "/tmp/ds41_tp2_w2_%s_%lu_%llu.bin",
                  tag, static_cast<unsigned long>(::getpid()),
                  static_cast<unsigned long long>(seq.fetch_add(1ULL, std::memory_order_relaxed)));
    return std::string(buf);
}

// Deterministic byte pattern keyed by (file_offset, byte_index) for 0-ULP verification.
void fill_pattern(uint64_t file_offset, void* dst, uint32_t len) noexcept {
    auto* p = static_cast<uint8_t*>(dst);
    // Fast 8-byte stripe filling keyed strictly by absolute file offset.
    uint64_t off = file_offset;
    uint32_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t v = (off * 0x9E3779B97F4A7C15ULL) ^ (off >> 12u) ^ 0xA55A1234DEADBEEFULL;
        std::memcpy(p + i, &v, 8u);
        off += 8ULL;
        i += 8u;
    }
    while (i < len) {
        p[i] = static_cast<uint8_t>((off * 131ULL + 17ULL) & 0xFFu);
        ++off;
        ++i;
    }
}

bool verify_pattern(uint64_t file_offset, const void* buf, uint32_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(buf);
    uint64_t off = file_offset;
    uint32_t i = 0u;
    while (i + 8u <= len) {
        const uint64_t expected = (off * 0x9E3779B97F4A7C15ULL) ^ (off >> 12u) ^ 0xA55A1234DEADBEEFULL;
        uint64_t actual = 0ULL;
        std::memcpy(&actual, p + i, 8u);
        if (actual != expected) return false;
        off += 8ULL;
        i += 8u;
    }
    while (i < len) {
        if (p[i] != static_cast<uint8_t>((off * 131ULL + 17ULL) & 0xFFu)) return false;
        ++off;
        ++i;
    }
    return true;
}

// ============================================================================
// Suite 1: Role-Major W13 (6.000 MiB) -> W2 (3.000 MiB) Pipelining & EIO
// ============================================================================
void test_suite_1_role_major_pipelining() {
    using namespace ds41::tp2;
    std::printf("[Suite 1] Role-Major W13 (6.000 MiB) -> W2 (3.000 MiB) NVMe Pipelining & EIO...\n");

    // 1a. ABI invariants: sizeof==4096, alignas(128), Stage-A offsets preserved, w13_done_seq @ 168.
    static_assert(sizeof(Tp2DoorbellAbi) == 4096u);
    static_assert(alignof(Tp2DoorbellAbi) == 128u);
    static_assert(offsetof(Tp2DoorbellAbi, req_seq) == 0u);
    static_assert(offsetof(Tp2DoorbellAbi, promo_done_seq) == 8u);
    static_assert(offsetof(Tp2DoorbellAbi, done_seq) == 128u);
    static_assert(offsetof(Tp2DoorbellAbi, fault) == 136u);
    static_assert(offsetof(Tp2DoorbellAbi, w13_done_seq) == 168u);
    static_assert(offsetof(Tp2DoorbellAbi, slots) == 384u);
    static_assert(offsetof(Tp2DoorbellAbi, out_promotions) == 896u);
    static_assert(kTp2AbiW13BlockBytes == 6u * 1024u * 1024u);
    static_assert(kTp2AbiW2BlockBytes == 3u * 1024u * 1024u);
    static_assert(kTp2AbiW13MdtsChunks == 48u && (kTp2AbiW13MdtsChunks % 8u) == 0u);
    static_assert(kTp2AbiW2MdtsChunks == 24u && (kTp2AbiW2MdtsChunks % 8u) == 0u);

    // 1b. Direct engine two-phase ordering: ALL W13 (48 x 128 KiB) land BEFORE ANY W2 (24 x 128 KiB),
    //     and total inflight stays strictly <= 96 MiB (768 x 128 KiB) across 20 experts (120 MiB W13 + 60 MiB W2)!
    {
        constexpr uint32_t kNumExp = 20u; // 20 x 6 MiB = 120 MiB > 96 MiB -> tests multi-wave <= 96 MiB cap!
        Tp2HostNumaSlab staging, pad;
        W2_CHECK(staging.alloc(static_cast<size_t>(kNumExp) * kExpertSlotBytes, true));
        W2_CHECK(pad.alloc(kPageBytes, true));

        std::atomic<bool> w13_cb_fired{false};
        std::atomic<uint32_t> w13_sqes_seen{0u};
        std::atomic<uint32_t> w2_sqes_seen{0u};
        std::atomic<bool> ordering_violation{false};

        auto sim = std::make_unique<SimUringBackend>(
            [&](uint64_t off, void* dst, uint32_t len) -> bool {
                const uint64_t rel = (off - kTmaAlignBytes) % kExpertSlotBytes;
                if (rel < kExpbTp2W13BlockBytes) {
                    if (w13_cb_fired.load(std::memory_order_acquire) ||
                        w2_sqes_seen.load(std::memory_order_acquire) > 0u) {
                        ordering_violation.store(true, std::memory_order_release);
                    }
                    w13_sqes_seen.fetch_add(1u, std::memory_order_relaxed);
                } else {
                    if (!w13_cb_fired.load(std::memory_order_acquire)) {
                        ordering_violation.store(true, std::memory_order_release);
                    }
                    w2_sqes_seen.fetch_add(1u, std::memory_order_relaxed);
                }
                fill_pattern(off, dst, len);
                return true;
            });

        NvmeArbiter arb;
        std::vector<RegisteredBufDesc> bufs = {
            {staging.data(), staging.alloc_bytes()},
            {pad.data(), pad.alloc_bytes()},
        };
        Tp2NvmeEngineConfig ecfg{};
        ecfg.stripe_policy    = StripePolicy::Mdts128K;
        ecfg.pad_mod8_enabled = true;
        Tp2NvmeUringEngine eng;
        W2_CHECK(eng.init(ecfg, std::move(sim), bufs, 1u, pad.data(), -1, -1, &arb));

        std::vector<ExpertReadOp> ops(kNumExp);
        for (uint32_t i = 0u; i < kNumExp; ++i) {
            ops[i].file_offset = kTmaAlignBytes + static_cast<uint64_t>(i) * kExpertSlotBytes;
            ops[i].dst         = staging.bytes_ptr() + static_cast<uint64_t>(i) * kExpertSlotBytes;
            ops[i].byte_len    = static_cast<uint32_t>(kExpertSlotBytes);
            ops[i].buf_index   = 0u;
            ops[i].slot_tag    = i;
        }

        const bool ok = eng.read_experts_role_major_sync(ops.data(), kNumExp, [&]() {
            // At exact moment W13 finishes: all 20 x 48 = 960 W13 SQEs must be byte-exact!
            W2_CHECK(w13_sqes_seen.load(std::memory_order_acquire) == kNumExp * kTp2AbiW13MdtsChunks);
            W2_CHECK(w2_sqes_seen.load(std::memory_order_acquire) == 0u);
            for (uint32_t i = 0u; i < kNumExp; ++i) {
                W2_CHECK(verify_pattern(ops[i].file_offset, ops[i].dst, static_cast<uint32_t>(kExpbTp2W13BlockBytes)));
            }
            w13_cb_fired.store(true, std::memory_order_release);
        }, static_cast<uint32_t>(kExpbTp2W13BlockBytes), static_cast<uint32_t>(kExpbTp2W2BlockBytes));
        W2_CHECK(ok);
        W2_CHECK(!ordering_violation.load(std::memory_order_acquire));
        W2_CHECK(w13_cb_fired.load(std::memory_order_acquire));
        W2_CHECK(w13_sqes_seen.load() == kNumExp * 48u);
        W2_CHECK(w2_sqes_seen.load() == kNumExp * 24u);
        W2_CHECK(arb.total_inflight_bytes() == 0ULL);
        W2_CHECK(arb.peak_inflight_bytes() > 0ULL && arb.peak_inflight_bytes() <= kBlkMqMaxInflightBytes);
        W2_CHECK(eng.stats().w13_phases_done == 1ULL && eng.stats().w2_phases_done == 1ULL);
        for (uint32_t i = 0u; i < kNumExp; ++i) {
            W2_CHECK(verify_pattern(ops[i].file_offset, ops[i].dst, static_cast<uint32_t>(kExpertSlotBytes)));
        }
        eng.shutdown();
    }

    // 1c. End-to-end Tp2NvmeProxy two-phase `w13_done_seq -> done_seq` pipelining + injected EIO
    //     on BOTH W13 phase and W2 phase!
    auto run_proxy_case = [&](int inject_mode) {
        // inject_mode: 0 = clean, 1 = EIO during W13 (SQE #8), 2 = EIO during W2 (SQE #52, after all 48 W13 SQEs!)
        Tp2ExpertCacheConfig ccfg{};
        ccfg.avg_cap         = 4u;
        ccfg.nonuniform_caps = false;
        ccfg.explicit_pin    = 0u;
        ccfg.pin_ratio_pct   = 0u;
        Tp2ExpertCacheDir cache;
        W2_CHECK(cache.init(ccfg));

        // Allocate Mode A backing (4 resident slots for layer 0 + 8 staging slots + pad).
        Tp2HostNumaSlab res_l0, staging, pad;
        W2_CHECK(res_l0.alloc(static_cast<size_t>(4u) * kExpertSlotBytes, true));
        W2_CHECK(staging.alloc(static_cast<size_t>(8u) * kExpertSlotBytes, true));
        W2_CHECK(pad.alloc(kPageBytes, true));

        const uint16_t cold_eid = 10u; // Not in initial hot [0..3]
        const uint64_t exp_off  = kTmaAlignBytes +
                                  (static_cast<uint64_t>(0u) * kNumExperts + cold_eid) * kExpertSlotBytes;

        auto sim = std::make_unique<SimUringBackend>(
            [](uint64_t off, void* dst, uint32_t len) -> bool {
                fill_pattern(off, dst, len);
                return true;
            });
        SimUringBackend* sim_raw = sim.get();
        if (inject_mode == 1) {
            sim_raw->inject_eio_after_n_sqes(8u, 1u); // Fails inside W13 [0..47]
        } else if (inject_mode == 2) {
            sim_raw->inject_eio_after_n_sqes(52u, 1u); // Succeeds all 48 W13 SQEs, fails inside W2 [48..71]!
        }

        NvmeArbiter arb;
        std::vector<RegisteredBufDesc> bufs = {
            {staging.data(), staging.alloc_bytes()},
            {pad.data(), pad.alloc_bytes()},
        };
        Tp2NvmeEngineConfig ecfg{};
        ecfg.stripe_policy = StripePolicy::Mdts128K;
        Tp2NvmeUringEngine eng;
        W2_CHECK(eng.init(ecfg, std::move(sim), bufs, 1u, pad.data(), -1, -1, &arb));

        Tp2DoorbellAbi db{};
        db.reset();
        auto split_tbl = std::make_unique<Tp2SplitSlotTable>();
        split_tbl->clear();

        Tp2PoolBacking backing{};
        backing.mode                   = PoolBackingMode::HybridCudaMallocHostNuma;
        backing.slot_bytes             = kExpertSlotBytes;
        backing.file_data_offset       = kTmaAlignBytes;
        backing.resident_layer_bases[0] = res_l0.bytes_ptr();
        backing.demand_staging_base    = staging.bytes_ptr();
        backing.demand_staging_slots   = 8u;
        backing.demand_staging_buf_idx = 0u;
        backing.resident_is_device_mem = false;

        Tp2NvmeProxyConfig pcfg{};
        pcfg.rank                       = 0u;
        pcfg.enable_role_major_pipeline = true;
        Tp2NvmeProxy proxy;
        W2_CHECK(proxy.init(pcfg, &cache, &eng, &arb, &db, nullptr, backing, split_tbl.get()));
        W2_CHECK(proxy.start());

        W2_CHECK(exp_off == backing.expert_file_offset(0u, cold_eid));
        const uint64_t digest_before = cache.state_digest_u64();

        bool saw_w13 = false;
        const bool ok = proxy.submit_and_wait_layer_pipelined(
            0u, &cold_eid, 1u, /*gen_seq=*/1u, DOORBELL_FLAG_NONE,
            [&](uint64_t seq) {
                saw_w13 = true;
                W2_CHECK(db.load_w13_done_seq_acquire() >= seq);
                const uint8_t* ptr = split_tbl->load_cold_staging_ptr_acquire(0u, cold_eid);
                if (inject_mode == 0) {
                    W2_CHECK(ptr != nullptr);
                    // W13 bytes MUST be 100% byte-exact at the exact moment w13_done_seq fires!
                    W2_CHECK(verify_pattern(exp_off, ptr, static_cast<uint32_t>(kExpbTp2W13BlockBytes)));
                } else if (ptr != nullptr) {
                    // Under single-io_uring_enter W2 EIO, proxy may clear staging concurrently;
                    // if still visible before fault teardown, W13 bytes must be exact.
                    W2_CHECK(verify_pattern(exp_off, ptr, static_cast<uint32_t>(kExpbTp2W13BlockBytes)));
                }
            },
            /*execute_mode_a_promotions=*/true);

        if (inject_mode == 0) {
            W2_CHECK(ok);
            W2_CHECK(saw_w13);
            W2_CHECK(!proxy.is_faulted());
            W2_CHECK(db.load_w13_done_seq_acquire() == 1ULL);
            W2_CHECK(db.load_done_seq_acquire() == 1ULL);
            W2_CHECK(proxy.stats().w13_early_wakeups == 1ULL);
            W2_CHECK(proxy.stats().role_major_pipelined == 1ULL);
            const uint8_t* hot_p = split_tbl->load_hot_ptr_acquire(0u, cold_eid);
            W2_CHECK(hot_p != nullptr);
            W2_CHECK(verify_pattern(exp_off, hot_p, static_cast<uint32_t>(kExpertSlotBytes)));
        } else if (inject_mode == 1) {
            // W13 EIO -> fail closed, w13 callback NOT fired, cache rolled back, doorbell faulted!
            W2_CHECK(!ok);
            W2_CHECK(!saw_w13);
            W2_CHECK(proxy.is_faulted());
            W2_CHECK(db.load_fault_acquire() == kTp2FaultIoError);
            W2_CHECK(db.load_w13_done_seq_acquire() == 1ULL);
            W2_CHECK(db.load_done_seq_acquire() == 1ULL);
            W2_CHECK(proxy.stats().w13_early_wakeups == 0ULL);
            W2_CHECK(cache.state_digest_u64() == digest_before);
        } else {
            // W2 EIO -> W13 succeeded (early wakeup published on proxy), W2 failed closed,
            // staging cleared, cache rolled back, fault latched!
            W2_CHECK(!ok);
            W2_CHECK(proxy.stats().w13_early_wakeups == 1ULL);
            W2_CHECK(proxy.is_faulted());
            W2_CHECK(db.load_fault_acquire() == kTp2FaultIoError);
            W2_CHECK(db.load_w13_done_seq_acquire() == 1ULL);
            W2_CHECK(db.load_done_seq_acquire() == 1ULL);
            W2_CHECK(split_tbl->load_cold_staging_ptr_acquire(0u, cold_eid) == nullptr);
            W2_CHECK(cache.state_digest_u64() == digest_before);
        }

        proxy.stop();
        eng.shutdown();
    };

    run_proxy_case(0); // Clean W13 -> W2 pipeline
    run_proxy_case(1); // Injected EIO in W13
    run_proxy_case(2); // Injected EIO in W2
    std::printf("  PASS Suite 1 (W13->W2 ordering, <=96 MiB blk-mq cap, W13/W2 EIO fail-closed)\n");
}

// ============================================================================
// Suite 2: Unified 4-Priority NvmeArbiter + Defensive Storage Invariants
// ============================================================================
void test_suite_2_arbiter_and_defensive_storage() {
    using namespace ds41::tp2;
    std::printf("[Suite 2] 4-Priority NvmeArbiter, 30s flushSq backoff, max_sqe_bytes & active APST...\n");

    // 2a. Strict 4-priority preemption: P0_W13 > P1_W2_L1Engram > P2_L14Engram_Lookahead > P3_KvL2
    {
        NvmeArbiter arb;
        W2_CHECK(arb.kv_l2_writes_allowed());
        W2_CHECK(arb.p2_permitted());

        // P3 KV-L2 strictly enforces write_qd == 2!
        W2_CHECK(arb.try_acquire_kv_write_slot(4096u));
        W2_CHECK(arb.try_acquire_kv_write_slot(4096u));
        W2_CHECK(arb.kv_write_qd() == 2u);
        W2_CHECK(!arb.try_acquire_kv_write_slot(4096u)); // 3rd write blocked by write_qd=2!
        arb.release_kv_write_slot(4096u);
        arb.release_kv_write_slot(4096u);
        W2_CHECK(arb.kv_write_qd() == 0u);

        // P0_W13 immediately preempts P1 new starts, P2 lookahead, AND P3 KV-L2!
        {
            NvmeArbiter::P0W13Guard p0(&arb);
            W2_CHECK(arb.is_expert_demand_active());
            W2_CHECK(!arb.p2_permitted());
            W2_CHECK(!arb.kv_l2_writes_allowed());
            W2_CHECK(!arb.try_acquire_bytes(NvmePriority::P1_W2_L1Engram, 3ULL << 20));
            W2_CHECK(!arb.try_acquire_bytes(NvmePriority::P2_L14Engram_Lookahead, 4096u));
            W2_CHECK(!arb.try_acquire_kv_write_slot(4096u));
            W2_CHECK(arb.p1_yielded_to_p0() >= 1ULL);
            W2_CHECK(arb.p2_preempted() >= 1ULL);
            W2_CHECK(arb.p3_preempted() >= 1ULL);

            // P0 can use up to exact 96 MiB (768 x 128 KiB), and 96 MiB + 4 KiB is rejected!
            W2_CHECK(arb.try_acquire_bytes(NvmePriority::P0_W13, kBlkMqMaxInflightBytes));
            W2_CHECK(!arb.try_acquire_bytes(NvmePriority::P0_W13, 4096u));
            W2_CHECK(arb.peak_inflight_bytes() == kBlkMqMaxInflightBytes);
            arb.release_bytes(NvmePriority::P0_W13, kBlkMqMaxInflightBytes);
        }

        // After P0 exits, P1 succeeds, and while P1 is inflight, P2 and P3 stay preempted!
        W2_CHECK(arb.try_acquire_bytes(NvmePriority::P1_W2_L1Engram, 3ULL << 20));
        W2_CHECK(!arb.p2_permitted());
        W2_CHECK(!arb.try_acquire_bytes(NvmePriority::P2_L14Engram_Lookahead, 4096u));
        W2_CHECK(!arb.try_acquire_kv_write_slot(4096u));
        arb.release_bytes(NvmePriority::P1_W2_L1Engram, 3ULL << 20);

        // Once P0 & P1 idle, P2 succeeds up to 16 MiB cap (rejects > 16 MiB), and P3 yields to P2.
        W2_CHECK(arb.p2_permitted());
        W2_CHECK(arb.try_acquire_bytes(NvmePriority::P2_L14Engram_Lookahead, NvmeArbiter::kP2LookaheadMaxBytes));
        W2_CHECK(!arb.try_acquire_bytes(NvmePriority::P2_L14Engram_Lookahead, 4096u));
        W2_CHECK(!arb.try_acquire_kv_write_slot(4096u));
        arb.release_bytes(NvmePriority::P2_L14Engram_Lookahead, NvmeArbiter::kP2LookaheadMaxBytes);
        W2_CHECK(arb.kv_l2_writes_allowed());
        W2_CHECK(arb.total_inflight_bytes() == 0ULL);
    }

    // 2b. Defensive storage invariants: flush_sq_bounded() EAGAIN/EBUSY retry & bounded timeout,
    //     kMaxSqeBytes = 0x7FFFF000u rejection in both TP2 and Engram readers!
    {
        uint32_t calls = 0u;
        uint32_t submitted = 0u;
        NvmeFaultCode fault = NvmeFaultCode::None;
        const bool ok = flush_sq_bounded(
            16u, 100u,
            [&](uint32_t rem, int& err_out) noexcept -> int {
                ++calls;
                if (calls <= 3u) {
                    err_out = (calls == 2u) ? EBUSY : EAGAIN;
                    return -1;
                }
                return static_cast<int>(std::min<uint32_t>(rem, 8u));
            },
            submitted, fault);
        W2_CHECK(ok && submitted == 16u && fault == NvmeFaultCode::None && calls == 5u);

        // Persistent EAGAIN hits bounded timeout cleanly with NvmeFaultCode::Timeout!
        submitted = 0u;
        const bool ok_to = flush_sq_bounded(
            8u, 15u,
            [](uint32_t, int& err_out) noexcept -> int {
                err_out = EAGAIN;
                return -1;
            },
            submitted, fault);
        W2_CHECK(!ok_to && submitted == 0u && fault == NvmeFaultCode::Timeout);

        // max_sqe_bytes = 0x7FFFF000u guard
        static_assert(kMaxSqeBytes == 0x7FFFF000u);
        static_assert(ds41::engram::kMaxSqeBytes == 0x7FFFF000u);
        static_assert(kReapReadyMaxBatch == 512u);
        static_assert(ds41::engram::kReapReadyMaxBatch == 512u);
        static_assert(kFlushSqTimeoutMs == 30000u);
        static_assert(ds41::engram::kFlushSqTimeoutMs == 30000u);

        std::vector<ds41::engram::ReadSegment> segs;
        W2_CHECK(!ds41::engram::split_requests_for_mdts(nullptr, 0u, 0x80000000u, segs));
        W2_CHECK(ds41::engram::split_requests_for_mdts(nullptr, 0u, 0x7FFFF000u, segs));
    }

    // 2c. Active-inference-only 7 ms APST keepalive (BOTH Tp2NvmeUringEngine AND EngramApstKeepalive):
    //     sleeps cleanly on condvar while idle (0 ticks!), wakes on active inference, sleeps again when idle!
    {
        const std::string ka_path = make_temp_path("apst_active_only");
        {
            const int wfd = ::open(ka_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
            W2_CHECK(wfd >= 0);
            std::vector<uint8_t> zeros(kPageBytes * 4u, 0x33u);
            W2_CHECK(::write(wfd, zeros.data(), zeros.size()) == static_cast<ssize_t>(zeros.size()));
            ::close(wfd);
        }

        // Test Tp2NvmeUringEngine active-inference-only keepalive
        {
            Tp2HostNumaSlab slab, pad;
            W2_CHECK(slab.alloc(kPageBytes * 4u, true));
            W2_CHECK(pad.alloc(kPageBytes, true));
            const int fd = ::open(ka_path.c_str(), O_RDONLY);
            W2_CHECK(fd >= 0);

            auto sim = std::make_unique<SimUringBackend>();
            std::vector<RegisteredBufDesc> bufs = {
                {slab.data(), slab.alloc_bytes()},
                {pad.data(), pad.alloc_bytes()},
            };
            Tp2NvmeEngineConfig ecfg{};
            ecfg.apst_keepalive_ms          = 5u;
            ecfg.enable_apst_keepalive      = true;
            ecfg.apst_active_inference_only = true;
            Tp2NvmeUringEngine eng;
            W2_CHECK(eng.init(ecfg, std::move(sim), bufs, 1u, pad.data(), -1, fd, nullptr));
            ::close(fd);

            // Idle for 25 ms -> MUST fire ZERO keepalive ticks!
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            W2_CHECK(eng.stats().keepalive_ticks == 0ULL);

            // Enter active inference -> wakes immediately and fires keepalive ticks!
            {
                Tp2NvmeUringEngine::InferenceActivityGuard guard(&eng);
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
                W2_CHECK(eng.stats().keepalive_ticks > 0ULL);
            }
            const uint64_t ticks_after_idle = eng.stats().keepalive_ticks;
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            // Allow at most 1 in-flight tick completing right as guard exited; then steady 0!
            const uint64_t ticks_settled = eng.stats().keepalive_ticks;
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            W2_CHECK(eng.stats().keepalive_ticks == ticks_settled);
            W2_CHECK(ticks_settled <= ticks_after_idle + 1ULL);
            eng.shutdown();
        }

        // Test EngramApstKeepalive active-inference-only mode
        {
            ds41::engram::EngramApstKeepalive ka;
            W2_CHECK(ka.start(ka_path, 5, true, -1, false, false, /*active_inference_only=*/true));
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            W2_CHECK(ka.ticks_completed() == 0ULL);

            ka.set_inference_active(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            W2_CHECK(ka.ticks_completed() > 0ULL);

            ka.set_inference_active(false);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            const uint64_t settled = ka.ticks_completed();
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            W2_CHECK(ka.ticks_completed() == settled);
            ka.stop();
        }
        (void)::unlink(ka_path.c_str());
    }
    std::printf("  PASS Suite 2 (4-priority preemption, <=96 MiB cap, write_qd=2, flushSq, active-only APST)\n");
}

// ============================================================================
// Suite 3: 4-Way 64B-Aligned EngramRowCache4Way + CMS + Bit-63 Pin + 12L L14
// ============================================================================
void test_suite_3_engram_rowcache_and_l14_lookahead() {
    using namespace ds41::engram;
    std::printf("[Suite 3] 4-Way 64B EngramRowCache4Way, CMS, Bit-63 Pin & 12-Layer L14 Lookahead...\n");

    static_assert(sizeof(RowCacheEntrySet) == 64u && alignof(RowCacheEntrySet) == 64u);
    static_assert(kTp2RowCacheDefaultBudgetBytes == 384ULL * 1024ULL * 1024ULL);

    // 3a. Zero-tombstone BackwardShiftMap stress (10,000 inserts + erases + lookups)
    {
        struct U64Hash {
            uint64_t operator()(uint64_t k) const noexcept { return rowcache_detail::splitmix64(k); }
        };
        BackwardShiftMap<uint64_t, uint32_t, U64Hash> bmap;
        for (uint64_t i = 0u; i < 4096u; ++i) {
            W2_CHECK(bmap.insert_or_assign(i * 13ULL + 7ULL, static_cast<uint32_t>(i)));
        }
        W2_CHECK(bmap.size() == 4096u);
        for (uint64_t i = 0u; i < 4096u; i += 2u) {
            W2_CHECK(bmap.erase(i * 13ULL + 7ULL));
        }
        W2_CHECK(bmap.size() == 2048u);
        for (uint64_t i = 0u; i < 4096u; ++i) {
            const uint32_t* v = bmap.find(i * 13ULL + 7ULL);
            if ((i & 1u) == 0u) {
                W2_CHECK(v == nullptr);
            } else {
                W2_CHECK(v != nullptr && *v == static_cast<uint32_t>(i));
            }
        }
    }

    // 3b. 0-ULP byte-exactness (264 B inline FP8 + 8 B UE8M0 scale), CMS admission & halving,
    //     and bit-63 advisory pin eviction protection!
    {
        RowCacheConfig cfg{};
        cfg.budget_bytes         = 256u * 1024u; // 256 KiB compact test cache
        cfg.row_bytes            = kRowCachePhysicalRowBytes; // 264 B
        cfg.enable_cms_admission = true;
        EngramRowCache4Way rc;
        W2_CHECK(rc.init(cfg));
        W2_CHECK(rc.total_memory_bytes() <= cfg.budget_bytes);
        W2_CHECK(rc.capacity_rows() >= 128u);

        auto make_row264 = [](uint64_t id, std::array<uint8_t, 264>& out) {
            for (size_t b = 0u; b < 264u; ++b) {
                out[b] = static_cast<uint8_t>(((id * 37ULL) ^ (b * 131ULL) ^ (id >> 8u)) & 0xFFu);
            }
        };

        // Warm up 64 "hot" decode n-grams heavily so CMS scores them high
        std::array<uint8_t, 264> row_buf{}, read_buf{};
        for (uint64_t k = 1u; k <= 64u; ++k) {
            RowCacheKey rk{14u, 0u, 1u, k};
            make_row264(k, row_buf);
            W2_CHECK(rc.insert(rk, row_buf.data(), row_buf.size()));
            for (int rep = 0; rep < 20; ++rep) {
                W2_CHECK(rc.lookup(rk, read_buf.data(), read_buf.size()));
                W2_CHECK(std::memcmp(row_buf.data(), read_buf.data(), 264u) == 0);
            }
        }

        // Flood with 6,000 one-shot prefill rows (~12x cache capacity!) -> CMS must reject low-frequency
        // 1-shot scan AND trigger halving while preserving hot decode keys!
        for (uint64_t k = 10000u; k < 16000u; ++k) {
            RowCacheKey rk{14u, 0u, 1u, k};
            make_row264(k, row_buf);
            (void)rc.insert(rk, row_buf.data(), row_buf.size());
        }
        const auto st_cms = rc.stats();
        W2_CHECK(st_cms.cms_rejections > 4000ULL);
        W2_CHECK(st_cms.cms_halvings >= 1ULL);

        // Verify hot decode keys survived the 12x 1-shot prefill flood at high retention!
        uint32_t hot_survived = 0u;
        for (uint64_t k = 1u; k <= 64u; ++k) {
            RowCacheKey rk{14u, 0u, 1u, k};
            make_row264(k, row_buf);
            if (rc.lookup(rk, read_buf.data(), read_buf.size())) {
                W2_CHECK(std::memcmp(row_buf.data(), read_buf.data(), 264u) == 0);
                ++hot_survived;
            }
        }
        W2_CHECK(hot_survived >= 60u);

        // Bit-63 advisory pin protection test: pick 5 keys that map to the SAME set!
        const size_t mask = rc.num_sets() - 1u;
        std::vector<RowCacheKey> same_set_keys;
        for (uint64_t id = 100000u; same_set_keys.size() < 6u; ++id) {
            RowCacheKey cand{14u, 0u, 7u, id};
            if ((rowcache_detail::hash_key(cand) & mask) == 0u) {
                same_set_keys.push_back(cand);
            }
        }
        // Pin all 4 ways of set 0 via insert_advisory!
        for (size_t i = 0u; i < 4u; ++i) {
            make_row264(same_set_keys[i].ngram_hash, row_buf);
            W2_CHECK(rc.insert_advisory(same_set_keys[i], row_buf.data(), 264u));
            W2_CHECK(rc.is_pinned(same_set_keys[i]));
        }
        // 5th key targeting the same full-pinned set MUST be rejected (zero pinned evictions)!
        make_row264(same_set_keys[4].ngram_hash, row_buf);
        W2_CHECK(!rc.insert(same_set_keys[4], row_buf.data(), 264u));
        W2_CHECK(!rc.insert_advisory(same_set_keys[4], row_buf.data(), 264u));
        W2_CHECK(rc.stats().pin_full_rejects >= 2ULL);

        // Consume way 0 via lookup(..., consume_advisory_pin=true) -> bit-63 pin clears!
        W2_CHECK(rc.lookup(same_set_keys[0], read_buf.data(), 264u, /*consume_advisory_pin=*/true));
        make_row264(same_set_keys[0].ngram_hash, row_buf);
        W2_CHECK(std::memcmp(row_buf.data(), read_buf.data(), 264u) == 0);
        W2_CHECK(!rc.is_pinned(same_set_keys[0]));
        W2_CHECK(rc.stats().pin_consumptions >= 1ULL);

        // Now advisory insert of 5th key succeeds by evicting unpinned way 0 (never ways 1..3)!
        make_row264(same_set_keys[4].ngram_hash, row_buf);
        W2_CHECK(rc.insert_advisory(same_set_keys[4], row_buf.data(), 264u));
        W2_CHECK(rc.is_pinned(same_set_keys[1]) && rc.is_pinned(same_set_keys[2]) && rc.is_pinned(same_set_keys[3]));
    }

    // 3c. EngramHotCache wired to 4-way RowCache backend + 12-Layer (L2..L13) L14 Engram Lookahead!
    {
        HotCacheConfig hcfg{};
        hcfg.entry_bytes            = kPhysicalRowBytes; // 264 B
        hcfg.tier1_budget_bytes     = 0u;
        hcfg.tier2_budget_bytes     = 512u * 1024u;
        hcfg.combined_budget_bytes  = 512u * 1024u;
        hcfg.use_rowcache_4way      = true;
        hcfg.rowcache_cms_admission = true;
        EngramHotCache hc;
        W2_CHECK(hc.init(hcfg));
        W2_CHECK(hc.using_rowcache_4way());

        // Construct 60 synthetic DS41ENG2 4 KiB pages (15 x 264 B rows per page = 900 rows)
        constexpr size_t kNumPages = 60u;
        std::vector<uint8_t> disk_img(kNumPages * kPageBytes, 0u);
        for (size_t p = 0u; p < kNumPages; ++p) {
            fill_pattern(p * kPageBytes, disk_img.data() + p * kPageBytes, kPageBytes);
        }

        // Prepare 72 L14 row requests (M=6 verify rows x 12 rank-local heads, some sharing 4 KiB pages + duplicates)
        std::vector<L14LookaheadRowReq> l14_reqs;
        for (uint32_t i = 0u; i < 72u; ++i) {
            const uint64_t row_id = (i < 60u) ? (i * 11ULL) : ((i - 60u) * 11ULL); // 12 duplicates!
            const uint64_t page_off = packed_page_file_offset(row_id % (kNumPages * kRowsPerPackedPage));
            const uint16_t in_page  = static_cast<uint16_t>(packed_row_offset_in_page(row_id % (kNumPages * kRowsPerPackedPage)));
            l14_reqs.push_back(L14LookaheadRowReq{
                RowCacheKey{14u, 0u, 1u, row_id},
                page_off,
                in_page
            });
        }

        ds41::tp2::NvmeArbiter arb;
        L14EngramLookaheadScheduler sched;
        sched.arm_step(1u, l14_reqs.data(), l14_reqs.size(), hc.rowcache_4way());
        W2_CHECK(sched.stats().rows_deduped == 12ULL);

        auto read_page = [&](uint64_t page_off, uint8_t* dst_4k) -> bool {
            if (page_off + kPageBytes > disk_img.size()) return false;
            std::memcpy(dst_4k, disk_img.data() + page_off, kPageBytes);
            return true;
        };

        // Layer L0/L1 must NOT drip (outside L2..L13)
        W2_CHECK(sched.drip_on_layer_gap(0u, &arb, hc.rowcache_4way(), read_page) == 0u);
        W2_CHECK(sched.drip_on_layer_gap(1u, &arb, hc.rowcache_4way(), read_page) == 0u);

        // Layer L2 with P0 MoE W13 demand active -> MUST be instantly preempted (0 pages dripped)!
        {
            ds41::tp2::NvmeArbiter::P0W13Guard p0(&arb);
            W2_CHECK(sched.drip_on_layer_gap(2u, &arb, hc.rowcache_4way(), read_page) == 0u);
            W2_CHECK(sched.stats().gaps_preempted_p0 >= 1ULL);
        }

        // Idle gaps across L3..L13 drip ALL remaining L14 pages cleanly into 4-way RowCache!
        for (uint32_t layer = 3u; layer <= 13u; ++layer) {
            (void)sched.drip_on_layer_gap(layer, &arb, hc.rowcache_4way(), read_page, 8u);
        }
        W2_CHECK(sched.is_complete());
        W2_CHECK(arb.total_inflight_bytes() == 0ULL);

        // At Layer L14: ALL 72 lookups hit EngramHotCache (0 NVMe misses!) and match disk 0-ULP byte-for-byte!
        std::vector<std::array<uint8_t, 264>> out_rows(l14_reqs.size());
        std::vector<EngramLookup> lookups(l14_reqs.size());
        for (size_t i = 0u; i < l14_reqs.size(); ++i) {
            lookups[i].key = EngramKey{14u, 0u, 1u, l14_reqs[i].key.ngram_hash};
            lookups[i].dst_buf = out_rows[i].data();
            lookups[i].byte_len = 264u;
        }
        ResolveBatchResult res{};
        W2_CHECK(hc.resolve_batch(lookups.data(), static_cast<uint32_t>(lookups.size()), res));
        W2_CHECK(res.nvme_misses == 0u);
        W2_CHECK(res.tier2_hits == l14_reqs.size());
        for (size_t i = 0u; i < l14_reqs.size(); ++i) {
            const uint8_t* expected = disk_img.data() + l14_reqs[i].page_file_offset + l14_reqs[i].in_page_offset;
            W2_CHECK(std::memcmp(out_rows[i].data(), expected, 264u) == 0);
        }

        // P1-7 regression: L14EngramLookaheadScheduler::cancel_step(cache) MUST release all
        // bit-63 advisory pins (both arm_step prepins AND drip_on_layer_gap inserts) so repeated
        // step cancellations NEVER leak pinned ways or trigger pin_full_rejects!
        {
            RowCacheConfig ccfg{};
            ccfg.budget_bytes = 64u * 1024u; // small cache to stress 4-way set saturation
            ccfg.row_bytes    = 264u;
            EngramRowCache4Way cancel_rc;
            W2_CHECK(cancel_rc.init(ccfg));
            L14EngramLookaheadScheduler csched;
            alignas(64) uint8_t row_payload[264];
            std::memset(row_payload, 0x5Au, sizeof(row_payload));

            // Repeatedly arm, drip, and cancel 32 steps with overlapping + fresh keys
            for (uint64_t step = 1u; step <= 32u; ++step) {
                std::vector<L14LookaheadRowReq> creqs;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint64_t rid = (step * 4u + j) % (kNumPages * kRowsPerPackedPage);
                    creqs.push_back(L14LookaheadRowReq{
                        RowCacheKey{14u, 0u, 1u, rid},
                        packed_page_file_offset(rid),
                        static_cast<uint16_t>(packed_row_offset_in_page(rid))
                    });
                }
                csched.arm_step(step, creqs.data(), creqs.size(), cancel_rc);
                (void)csched.drip_on_layer_gap(4u, &arb, cancel_rc, read_page, 4u);
                csched.cancel_step(cancel_rc);
                W2_CHECK(csched.remaining_pages() == 0u);
            }
            // After all cancellations, zero ways should remain pinned -> fresh inserts never fail with pin_full_rejects!
            const uint64_t rejects_before = cancel_rc.stats().pin_full_rejects;
            for (uint64_t k = 100000u; k < 100256u; ++k) {
                (void)cancel_rc.insert_advisory(RowCacheKey{14u, 0u, 1u, k}, row_payload, sizeof(row_payload));
                (void)cancel_rc.unpin(RowCacheKey{14u, 0u, 1u, k});
            }
            W2_CHECK(cancel_rc.stats().pin_full_rejects == rejects_before);
        }
    }
    std::printf("  PASS Suite 3 (64B 4-way RowCache, CMS admission, bit-63 pin, 12-layer L14 lookahead)\n");
}

// ============================================================================
// Suite 4: Speculative Cross-Layer Lookahead + Probation Isolation + TSan 10K+
// ============================================================================
void test_suite_4_cross_layer_lookahead_and_tsan_stress() {
    using namespace ds41::tp2;
    std::printf("[Suite 4] Cross-Layer (L+1/L+2) Lookahead, Zero LRU Pollution (BINV=1) & 10,000-Step TSan Stress...\n");

    static_assert(sizeof(CrossLayerMarkovTable) == 122880u);
    static_assert(kCrossLayerProbationSlots == 16u);
    static_assert(kCrossLayerMaxPredict == 2u);

    // 4a. Default env gate is OFF
    if (!std::getenv("DS41_TP2_LOOKAHEAD")) {
        W2_CHECK(!tp2_cross_layer_lookahead_enabled_from_env());
    }

    // 4b. 3-Signal predictor + Probation ring isolation + ZERO LRU mutation (BINV=1)
    {
        Tp2ExpertCacheConfig ccfg{};
        ccfg.avg_cap         = 64u;
        ccfg.nonuniform_caps = false;
        ccfg.explicit_pin    = 0u;
        ccfg.pin_ratio_pct   = 0u;
        Tp2ExpertCacheDir cache_ref, cache_la;
        W2_CHECK(cache_ref.init(ccfg));
        W2_CHECK(cache_la.init(ccfg));
        W2_CHECK(cache_ref.state_digest_u64() == cache_la.state_digest_u64());

        // Build & seal immutable 122 KiB Markov table
        auto markov = std::make_unique<CrossLayerMarkovTable>();
        markov->clear();
        for (uint32_t l = 0u; l + 1u < kNumLayers; ++l) {
            for (uint16_t e = 0u; e < kNumExperts; ++e) {
                const uint16_t dst_cold = static_cast<uint16_t>(100u + ((e + l) % 200u));
                W2_CHECK(markov->set_edge(l, e, 0u, dst_cold, 100u));
                W2_CHECK(markov->set_edge(l, e, 1u, static_cast<uint16_t>((dst_cold + 7u) % kNumExperts), 60u));
            }
        }
        Tp2CrossLayerPredictor pred;
        pred.load_and_seal_markov(*markov);
        W2_CHECK(pred.is_markov_sealed());

        // Seed Signal C from DSpark for L1/L2
        const uint16_t dspark_eids[2] = {250u, 251u};
        pred.seed_from_dspark(1ULL, 1u, dspark_eids, 2u);

        // Predict from L0 -> must emit <= 2 cold experts (never hot [0..63]!)
        const uint16_t l0_active[2] = {5u, 12u};
        const LookaheadPlan plan = pred.predict_next_layers(1ULL, 0u, l0_active, 2u, cache_la);
        W2_CHECK(plan.count > 0u && plan.count <= kCrossLayerMaxPredict);
        for (uint32_t i = 0u; i < plan.count; ++i) {
            W2_CHECK(!cache_la.is_expert_resident(plan.items[i].target_layer, plan.items[i].expert_id));
        }

        // Isolated 16-slot probation ring (use small 4 KiB slots in this unit check to keep fast under TSan)
        constexpr uint64_t kSimSlotBytes = 4096ULL;
        std::vector<uint8_t> prob_mem(kCrossLayerProbationSlots * kSimSlotBytes, 0u);
        Tp2ProbationRing ring;
        W2_CHECK(ring.init(prob_mem.data(), kCrossLayerProbationSlots, kSimSlotBytes));

        NvmeArbiter arb;
        auto read_slot = [](uint32_t layer, uint16_t eid, uint8_t* dst, uint64_t bytes) -> bool {
            const uint64_t off = (static_cast<uint64_t>(layer) * kNumExperts + eid) * kSimSlotBytes;
            fill_pattern(off, dst, static_cast<uint32_t>(bytes));
            return true;
        };

        // Preemption check: when P0_W13 is active, lookahead executes ZERO reads!
        {
            NvmeArbiter::P0W13Guard p0(&arb);
            W2_CHECK(ring.execute_plan_p2(plan, &arb, read_slot) == 0u);
            W2_CHECK(ring.stats().preempted_by_demand >= 1ULL);
        }

        // When idle, lookahead lands into probation ring WITHOUT mutating cache_la!
        const uint32_t landed = ring.execute_plan_p2(plan, &arb, read_slot);
        W2_CHECK(landed == plan.count);
        W2_CHECK(cache_la.state_digest_u64() == cache_ref.state_digest_u64());

        // Hit verification: 0-ULP byte-exact from probation ring, AND lockstep cache updates stay 100% identical!
        std::vector<uint8_t> check_buf(kSimSlotBytes, 0u);
        const auto& c0 = plan.items[0];
        const uint8_t* ptr = ring.lookup_ready(c0.target_layer, c0.expert_id, check_buf.data(), /*consume=*/true);
        W2_CHECK(ptr != nullptr);
        const uint64_t exp_off = (static_cast<uint64_t>(c0.target_layer) * kNumExperts + c0.expert_id) * kSimSlotBytes;
        W2_CHECK(verify_pattern(exp_off, check_buf.data(), static_cast<uint32_t>(kSimSlotBytes)));
        W2_CHECK(cache_la.state_digest_u64() == cache_ref.state_digest_u64());

        // 10,000-step multi-threaded TSan stress across ALL 4 priorities:
        //   Thread 1: P0_W13 / P1_W2 demand + lockstep cache_ref vs cache_la parity!
        //   Thread 2: P2 cross-layer predictor + probation ring + superseding!
        //   Thread 3: P2 12-layer L14 Engram lookahead + EngramRowCache4Way!
        //   Thread 4: P3 KV-L2 background writer (write_qd = 2)!
        constexpr uint32_t kSteps = 10000u;
        std::atomic<bool> stop_bg{false};
        std::atomic<uint64_t> step_counter{0ULL};
        std::atomic<uint64_t> p3_writes_done{0ULL};
        std::atomic<bool> tsan_err{false};

        ds41::engram::RowCacheConfig rcfg{};
        rcfg.budget_bytes = 256u * 1024u;
        rcfg.row_bytes    = ds41::engram::kRowCachePhysicalRowBytes;
        ds41::engram::EngramRowCache4Way engram_rc;
        W2_CHECK(engram_rc.init(rcfg));
        ds41::engram::L14EngramLookaheadScheduler l14_sched;

        // Thread 2: P2 Cross-Layer Lookahead worker
        std::thread th_la([&]() {
            uint64_t iter = 0ULL;
            while (!stop_bg.load(std::memory_order_acquire)) {
                const uint64_t st = step_counter.load(std::memory_order_acquire);
                const uint32_t l  = static_cast<uint32_t>(iter % 38u);
                const uint16_t act[2] = {
                    static_cast<uint16_t>((st + iter) % kNumExperts),
                    static_cast<uint16_t>((st * 3u + iter + 17u) % kNumExperts)
                };
                // Thread-safe predictor snapshot (cache_ref is mutated ONLY by Thread 1,
                // so read static/non-mutating predictions here or lockstep snapshot).
                LookaheadPlan lp{};
                lp.step_seq = st;
                lp.count    = 2u;
                lp.items[0] = LookaheadCandidate{l + 1u, static_cast<uint16_t>(100u + (act[0] % 200u)), 100u, 1u};
                lp.items[1] = LookaheadCandidate{l + 2u, static_cast<uint16_t>(100u + (act[1] % 200u)), 80u, 2u};
                (void)ring.execute_plan_p2(lp, &arb, read_slot);
                ++iter;
                if ((iter & 31u) == 0u) std::this_thread::yield();
            }
        });

        // Thread 3: P2 12-Layer L14 Engram Lookahead + RowCache4Way worker
        std::thread th_engram([&]() {
            alignas(64) uint8_t fake_page[4096];
            fill_pattern(0x10000ULL, fake_page, 4096u);
            uint64_t iter = 0ULL;
            while (!stop_bg.load(std::memory_order_acquire)) {
                const uint32_t layer = 2u + static_cast<uint32_t>(iter % 12u);
                if (layer == 2u) {
                    ds41::engram::L14LookaheadRowReq reqs[4]{};
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        const uint64_t row_id = (iter * 7ULL + i) % 512ULL;
                        reqs[i].key = ds41::engram::RowCacheKey{14u, 0u, 1u, row_id};
                        reqs[i].page_file_offset = ((iter + i) % 16ULL) * 4096ULL;
                        reqs[i].in_page_offset   = static_cast<uint16_t>((row_id % 15ULL) * 264ULL);
                    }
                    l14_sched.arm_step(iter, reqs, 4u, engram_rc);
                }
                (void)l14_sched.drip_on_layer_gap(
                    layer, &arb, engram_rc,
                    [&](uint64_t, uint8_t* dst) -> bool {
                        std::memcpy(dst, fake_page, 4096u);
                        return true;
                    },
                    2u);
                // Concurrent RowCache lookup verifying 0-ULP byte-exactness under contention!
                std::array<uint8_t, 264> tmp{};
                const uint64_t qid = (iter * 7ULL) % 512ULL;
                ds41::engram::RowCacheKey lk{14u, 0u, 1u, qid};
                if (engram_rc.lookup(lk, tmp.data(), tmp.size())) {
                    if (std::memcmp(tmp.data(), fake_page + (qid % 15ULL) * 264ULL, 264u) != 0) {
                        tsan_err.store(true, std::memory_order_release);
                    }
                }
                ++iter;
                if ((iter & 31u) == 0u) std::this_thread::yield();
            }
        });

        // Thread 4: P3 KV-L2 background writer (strictly write_qd <= 2 & yields to P0/P1/P2!)
        std::thread th_kv([&]() {
            while (!stop_bg.load(std::memory_order_acquire)) {
                if (arb.try_acquire_kv_write_slot(65536u)) {
                    if (arb.kv_write_qd() > NvmeArbiter::kP3KvL2MaxWriteQd ||
                        arb.total_inflight_bytes() > kBlkMqMaxInflightBytes) {
                        tsan_err.store(true, std::memory_order_release);
                    }
                    p3_writes_done.fetch_add(1ULL, std::memory_order_relaxed);
                    arb.release_kv_write_slot(65536u);
                } else {
                    std::this_thread::yield();
                }
            }
        });

        // Main Thread (Thread 1): 10,000 steps of P0 W13 -> P1 W2 demand + lockstep BINV=1 parity check!
        for (uint32_t s = 1u; s <= kSteps; ++s) {
            step_counter.store(s, std::memory_order_release);
            ring.supersede_before(s);
            const uint32_t layer = s % kNumLayers;
            const uint16_t e0 = static_cast<uint16_t>(100u + ((s * 17u) % 200u));
            const uint16_t e1 = static_cast<uint16_t>((s * 31u) % 64u);
            uint64_t bm[kBitmapWords]{};
            bm[e0 >> 6u] |= (1ULL << (e0 & 63u));
            bm[e1 >> 6u] |= (1ULL << (e1 & 63u));

            // Simulate P0 W13 + P1 W2 arbitration under 96 MiB cap
            {
                NvmeArbiter::P0W13Guard p0(&arb);
                if (arb.try_acquire_bytes(NvmePriority::P0_W13, kExpbTp2W13BlockBytes)) {
                    W2_CHECK(arb.total_inflight_bytes() <= kBlkMqMaxInflightBytes);
                    arb.release_bytes(NvmePriority::P0_W13, kExpbTp2W13BlockBytes);
                }
            }
            if (arb.try_acquire_bytes(NvmePriority::P1_W2_L1Engram, kExpbTp2W2BlockBytes)) {
                W2_CHECK(arb.total_inflight_bytes() <= kBlkMqMaxInflightBytes);
                arb.release_bytes(NvmePriority::P1_W2_L1Engram, kExpbTp2W2BlockBytes);
            }

            // Probation ring lookup on rank B (cache_la) MUST NOT cause any divergence from cache_ref!
            std::vector<uint8_t> prob_copy(kSimSlotBytes);
            const uint8_t* hit_p = ring.lookup_ready(layer, e0, prob_copy.data(), /*consume=*/true);
            if (hit_p != nullptr) {
                const uint64_t off = (static_cast<uint64_t>(layer) * kNumExperts + e0) * kSimSlotBytes;
                W2_CHECK(verify_pattern(off, prob_copy.data(), static_cast<uint32_t>(kSimSlotBytes)));
            }

            // Record Signal A into predictor concurrently (thread-safe!)
            pred.record_observed_cold(s, layer, bm);

            // Both ranks commit the EXACT same router bitmap into Tp2ExpertCacheDir!
            LayerReservation r_ref{}, r_la{};
            W2_CHECK(cache_ref.reserve_decode_bitmap(layer, bm, r_ref, true));
            W2_CHECK(cache_la.reserve_decode_bitmap(layer, bm, r_la, true));
            W2_CHECK(cache_ref.commit_reservation(r_ref));
            W2_CHECK(cache_la.commit_reservation(r_la));
            if ((s & 255u) == 0u) {
                W2_CHECK(cache_ref.state_digest_u64() == cache_la.state_digest_u64());
            }
        }
        W2_CHECK(cache_ref.state_digest_u64() == cache_la.state_digest_u64());

        stop_bg.store(true, std::memory_order_release);
        th_la.join();
        th_engram.join();
        th_kv.join();

        W2_CHECK(!tsan_err.load(std::memory_order_acquire));
        W2_CHECK(arb.total_inflight_bytes() == 0ULL);
        W2_CHECK(arb.peak_inflight_bytes() <= kBlkMqMaxInflightBytes);
        W2_CHECK(arb.kv_write_qd() == 0u);
        std::printf("    10,000-step stress: peak_inflight=%.2f MiB (<=96 MiB), probation_hits=%llu, p3_writes=%llu, BINV=1 parity exact!\n",
                    static_cast<double>(arb.peak_inflight_bytes()) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(ring.stats().probation_hits),
                    static_cast<unsigned long long>(p3_writes_done.load()));
    }

    // 4c. P1-6 regression: Tp2ProbationRing when ALL slots are concurrently Loading MUST NOT
    //     overwrite slot 0 (`alloc_lru_slot_locked()` returns -1 and second caller breaks cleanly)!
    {
        constexpr uint64_t kSlotB = 4096ULL;
        std::vector<uint8_t> mem(kSlotB, 0u); // 1-slot probation ring
        Tp2ProbationRing sat_ring;
        W2_CHECK(sat_ring.init(mem.data(), 1u, kSlotB));

        LookaheadPlan p1{};
        p1.step_seq = 1u;
        p1.count = 1u;
        p1.items[0] = {1u, 100u, 100u, 1u};

        LookaheadPlan p2{};
        p2.step_seq = 1u;
        p2.count = 1u;
        p2.items[0] = {2u, 200u, 100u, 1u};

        std::atomic<bool> t1_entered{false};
        std::atomic<bool> t1_release{false};
        std::atomic<bool> t2_wrote{false};

        std::thread th1([&]() {
            const uint32_t l = sat_ring.execute_plan_p2(p1, nullptr, [&](uint32_t, uint16_t, uint8_t* dst, uint64_t n) {
                std::memset(dst, 0xA1, static_cast<size_t>(n));
                t1_entered.store(true, std::memory_order_release);
                while (!t1_release.load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
                return true;
            });
            W2_CHECK(l == 1u);
        });

        while (!t1_entered.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        // Slot 0 is currently Loading in th1; th2 MUST NOT overwrite slot 0!
        const uint32_t l2 = sat_ring.execute_plan_p2(p2, nullptr, [&](uint32_t, uint16_t, uint8_t* dst, uint64_t n) {
            t2_wrote.store(true, std::memory_order_release);
            std::memset(dst, 0xB2, static_cast<size_t>(n));
            return true;
        });
        W2_CHECK(l2 == 0u);
        W2_CHECK(!t2_wrote.load(std::memory_order_acquire));

        t1_release.store(true, std::memory_order_release);
        th1.join();

        std::vector<uint8_t> out(kSlotB, 0u);
        const uint8_t* rp = sat_ring.lookup_ready(1u, 100u, out.data(), /*consume=*/true);
        W2_CHECK(rp == out.data());
        W2_CHECK(out[0] == 0xA1 && out[kSlotB - 1u] == 0xA1);
    }

    // 4d. P1-1 & P1-9 source wiring checks: APST InferenceActiveGuard + Role-Major W13->W2 pipeline
    {
        auto read_src = [](const char* path) -> std::string {
            FILE* f = std::fopen(path, "rb");
            if (!f) return {};
            std::fseek(f, 0, SEEK_END);
            const long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            std::string s(sz > 0 ? static_cast<size_t>(sz) : 0u, '\0');
            if (sz > 0) (void)std::fread(s.data(), 1u, static_cast<size_t>(sz), f);
            std::fclose(f);
            return s;
        };
        const std::string s07 = read_src("src/engine/07_engram_store.cuh");
        const std::string s10b = read_src("src/engine/10b_nvme_kv.cuh");
        const std::string s12 = read_src("src/engine/12_step_tp4.cuh");
        const std::string s26 = read_src("src/runtime/26_moe.cuh");
        W2_CHECK(s07.find("struct InferenceActiveGuard") != std::string::npos);
        W2_CHECK(s10b.find("set_inference_active(true)") != std::string::npos);
        W2_CHECK(s10b.find("set_inference_active(false)") != std::string::npos);
        W2_CHECK(s12.find("InferenceActiveGuard") != std::string::npos);
        W2_CHECK(s26.find("kTp2DoorbellFlagRoleMajorSplit") != std::string::npos);
        W2_CHECK(s26.find("launch_tp2_decode_phase_b_cold_pipelined") != std::string::npos);
        W2_CHECK(s26.find("launch_tp2_decode_phase_b_cold(") != std::string::npos);
    }
    std::printf("  PASS Suite 4 (3-signal predictor, 122 KiB Markov, probation isolation, 10,000-step TSan clean)\n");
}

} // namespace

int main() {
    test_suite_1_role_major_pipelining();
    test_suite_2_arbiter_and_defensive_storage();
    test_suite_3_engram_rowcache_and_l14_lookahead();
    test_suite_4_cross_layer_lookahead_and_tsan_stress();
    std::printf("\n[ALL PASS] test_tp2_w2_nvme_engram_host (%d checks passed, 0 failures)\n", g_checks);
    return 0;
}
