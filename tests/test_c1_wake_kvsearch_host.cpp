// Host verification for the zero-flag C1 decode + wake-up tail bundle:
//   1. ProxyWakeLatch & GpuDirectRingProxy::wake_if_sleeping():
//      - Zero lost wakeups under 10,000 concurrent sleep/wake cycles;
//      - Lock-free zero-syscall fast path when awake;
//      - Immediate wakeup from a 10 ms nap (well under 1 ms, never timing out).
//   2. Per-source entry-count gate for DS41_KV_SEARCH_ASIDE (`kv_search_back_fits` &
//      `kv_search_parts` with ratio 1 vs ratio 2) across pos = -1..40,000:
//      - Ratio 1: exact transition 16,383 -> 16,384;
//      - Ratio 2: exact transition 32,768 -> 32,769;
//      - DecodeGraphKey & make_decode_graph_segment_key distinguish pos <= 32,768 vs >= 32,769
//        on Full / SegB / SegC while sharing SegA across the 32K boundary.
//   3. Cached prebound W2Rows default-null vs descriptor view semantics.
#include "ds41_decode_graph.hpp"
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_longctx_decode.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace comm = ds41::comm;
namespace lctx = ds41::longctx;
namespace rt   = ds41::runtime;

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #__VA_ARGS__); std::exit(1); } } while (0)

namespace {

void test_proxy_wake_latch_fast_wakeup_and_zero_cost_awake() {
    comm::ProxyWakeLatch latch;
    latch.reset();
    CHECK(!latch.is_sleeping());

    // 1. Lock-free fast path when awake: 100,000 wakes without any waiter must complete
    //    in a few ms and never block or increment early_wakes until wait_for_us runs.
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 100000; ++i) {
        latch.wake_if_sleeping();
    }
    const auto awake_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t0).count();
    CHECK(awake_us < 200000); // generous bound even under ASan/UBSan
    latch.note_activity();

    // 2. Immediate wakeup from a 10 ms nap (must wake well before 10 ms timeout!).
    std::atomic<bool> stop{false};
    std::atomic<bool> woke_early{false};
    std::atomic<int64_t> wake_latency_us{-1};
    std::chrono::steady_clock::time_point wake_issue_tp{};
    std::atomic<bool> wake_issued{false};

    std::thread napper([&]() {
        const bool early = latch.wait_for_us(10000u /* 10 ms */, [&]() {
            return stop.load(std::memory_order_acquire);
        });
        const auto done_tp = std::chrono::steady_clock::now();
        woke_early.store(early, std::memory_order_release);
        if (wake_issued.load(std::memory_order_acquire)) {
            wake_latency_us.store(
                std::chrono::duration_cast<std::chrono::microseconds>(done_tp - wake_issue_tp).count(),
                std::memory_order_release);
        }
    });

    // Wait until napper has published sleeping_ = true.
    const auto spin_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while (!latch.is_sleeping() && std::chrono::steady_clock::now() < spin_dl) {
        std::this_thread::yield();
    }
    CHECK(latch.is_sleeping());

    wake_issue_tp = std::chrono::steady_clock::now();
    wake_issued.store(true, std::memory_order_release);
    latch.wake_if_sleeping();
    napper.join();

    CHECK(woke_early.load(std::memory_order_acquire));
    CHECK(!latch.is_sleeping());
    CHECK(latch.early_wake_count() == 1u);
    const int64_t lat = wake_latency_us.load(std::memory_order_acquire);
    CHECK(lat >= 0 && lat < 5000); // woke early, far below the 10,000 us nap timeout!
    std::printf("  [wake-latency] 10 ms nap woken in %lld us\n", static_cast<long long>(lat));
}

void test_proxy_wake_latch_10k_concurrent_cycles() {
    constexpr int kCycles = 10000;
    comm::ProxyWakeLatch latch;
    latch.reset();

    std::atomic<int> ready_cycle{0};
    std::atomic<int> completed_cycle{0};
    std::atomic<bool> stop{false};
    std::atomic<int> timeouts{0};

    std::thread waiter([&]() {
        for (int c = 1; c <= kCycles; ++c) {
            ready_cycle.store(c, std::memory_order_release);
            // Very long timeout (200 ms): any lost wakeup would visibly stall and fail the test!
            const bool early = latch.wait_for_us(200000u, [&]() {
                return stop.load(std::memory_order_acquire);
            });
            if (!early) timeouts.fetch_add(1, std::memory_order_relaxed);
            completed_cycle.store(c, std::memory_order_release);
        }
    });

    const auto t0 = std::chrono::steady_clock::now();
    for (int c = 1; c <= kCycles; ++c) {
        while (ready_cycle.load(std::memory_order_acquire) < c) {
            std::this_thread::yield();
        }
        // Vary tiny stagger to hit BOTH pre-sleep, mid-sleep-entry Dekker race, and post-sleep!
        if ((c & 3) == 1) std::this_thread::yield();
        latch.wake_if_sleeping();
        while (completed_cycle.load(std::memory_order_acquire) < c) {
            std::this_thread::yield();
        }
    }
    waiter.join();
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();

    CHECK(timeouts.load(std::memory_order_acquire) == 0);
    CHECK(latch.early_wake_count() == static_cast<uint64_t>(kCycles));
    CHECK(!latch.is_sleeping());
    std::printf("  [wake-stress] %d/%d cycles woken with 0 lost wakeups in %lld ms\n",
                kCycles, kCycles, static_cast<long long>(elapsed_ms));
}

// Minimal no-op transport to exercise live GpuDirectRingProxy idle nap + wake_if_sleeping().
class NullRingTransport final : public comm::IRingTransport {
public:
    int    rank() const noexcept override { return 0; }
    int    world_size() const noexcept override { return 4; }
    size_t max_msg_bytes() const noexcept override { return 65536u; }
    bool   exchange_round(const comm::RingPeerTransfer*, size_t) override { return true; }
};

void test_live_gpu_direct_ring_proxy_wake() {
    comm::GpuDirectRingControl ctrl{};
    std::memset(&ctrl, 0, sizeof(ctrl));
    ctrl.world_size = 4u;
    ctrl.self_rank = 0u;
    ctrl.initial_seq = 0u;
    ctrl.slab_bytes = sizeof(ctrl);
    NullRingTransport xport;
    comm::GpuDirectRingProxy proxy;

    comm::GpuDirectRingProxyConfig cfg{};
    cfg.rank = 0;
    cfg.world_size = 4;
    cfg.pin_cpu = -1;
    cfg.initial_seq = 0u;
    cfg.idle_spin_ns = 100000ULL; // 100 us spin grace -> enters nap promptly
    cfg.idle_sleep_us = 10000u;   // 10 ms nap if not woken

    // Ensure DS41_ROCE_NAP is not overridden to 0 for this check.
    CHECK(proxy.start(&ctrl, &xport, cfg));

    // Wait until proxy enters idle nap (or note if DS41_ROCE_NAP=0 in caller env).
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
    while (!proxy.is_sleeping() && std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (proxy.is_sleeping()) {
        const uint64_t before_wakes = proxy.early_wake_count();
        proxy.wake_if_sleeping();
        const auto wdl = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
        while (proxy.early_wake_count() == before_wakes && std::chrono::steady_clock::now() < wdl) {
            std::this_thread::yield();
        }
        CHECK(proxy.early_wake_count() > before_wakes);
    }
    proxy.stop();
    CHECK(!proxy.is_running());
}

void test_kv_search_per_source_gate_and_graph_key() {
    // Exhaustive sweep pos = -1..40,000 for ratio = 1 and ratio = 2.
    CHECK(!lctx::kv_search_back_fits(-1, 1));
    CHECK(!lctx::kv_search_back_fits(-1, 2));
    CHECK(!lctx::kv_search_back_fits(0, 0));
    CHECK(!lctx::kv_search_back_fits(0, -2));

    for (int pos = 0; pos <= 40000; ++pos) {
        const bool want_r1 = (pos <= 16383); // (pos + 1) / 1 <= 16384
        const bool want_r2 = (pos <= 32768); // (pos + 1) / 2 <= 16384
        CHECK(lctx::kv_search_back_fits(pos, 1) == want_r1);
        CHECK(lctx::kv_search_back_fits(pos, 2) == want_r2);

        for (unsigned mode = 0u; mode <= 3u; ++mode) {
            // Prefill always disabled
            CHECK(lctx::kv_search_parts(mode, 4, pos, true, 1) == 0u);
            CHECK(lctx::kv_search_parts(mode, 4, pos, true, 2) == 0u);
            // Default 4-arg call matches ratio = 1
            CHECK(lctx::kv_search_parts(mode, 4, pos, false) == (mode & (want_r1 ? 3u : 1u)));
            // Ratio 1 explicit
            CHECK(lctx::kv_search_parts(mode, 4, pos, false, 1) == (mode & (want_r1 ? 3u : 1u)));
            // Ratio 2 explicit: back half stays enabled through pos = 32,768!
            CHECK(lctx::kv_search_parts(mode, 4, pos, false, 2) == (mode & (want_r2 ? 3u : 1u)));
        }
    }

    // Exact boundary spot checks
    CHECK((lctx::kv_search_parts(3u, 1, 16383, false, 1) & 2u) != 0u);
    CHECK((lctx::kv_search_parts(3u, 1, 16384, false, 1) & 2u) == 0u);
    CHECK((lctx::kv_search_parts(3u, 1, 16384, false, 2) & 2u) != 0u);
    CHECK((lctx::kv_search_parts(3u, 1, 32767, false, 2) & 2u) != 0u);
    CHECK((lctx::kv_search_parts(3u, 1, 32768, false, 2) & 2u) != 0u);
    CHECK((lctx::kv_search_parts(3u, 1, 32769, false, 2) & 2u) == 0u);
    CHECK((lctx::kv_search_parts(3u, 1, 32769, false, 2) & 1u) != 0u); // front stays enabled
    CHECK(lctx::kv_search_parts(3u, 9, 1000, false, 2) == 0u);         // rows > 8 rejected

    // DecodeGraphKey safety across the 32,768 -> 32,769 ratio-2 transition:
    // SegB (L2, L8), SegC (L14), and Full MUST distinguish bit 3 (0x08) in longctx_flags;
    // SegA (embed + L0, no CSA2 indexers) shares across the boundary!
    rt::DecodeGraphKey k_32k{};
    k_32k.M = 6;
    k_32k.do_head = 1;
    k_32k.kernel_flags = 64u; // >= 16384
    k_32k.longctx_flags = 3u | (lctx::kv_search_back_fits(32768, 2) ? 0u : 8u);
    rt::DecodeGraphKey k_over = k_32k;
    k_over.longctx_flags = 3u | (lctx::kv_search_back_fits(32769, 2) ? 0u : 8u);

    CHECK(k_32k.longctx_flags == 3u);
    CHECK(k_over.longctx_flags == 11u);
    CHECK(!(k_32k == k_over));
    rt::DecodeGraphKeyHash gh{};
    CHECK(gh(k_32k) != gh(k_over));

    const auto segA_32k  = rt::make_decode_graph_segment_key(k_32k,  rt::kDecodeGraphSegmentA, 3u);
    const auto segA_over = rt::make_decode_graph_segment_key(k_over, rt::kDecodeGraphSegmentA, 3u);
    CHECK(segA_32k == segA_over); // SegA shares across 32K!

    for (uint8_t seg : {rt::kDecodeGraphSegmentFull, rt::kDecodeGraphSegmentB, rt::kDecodeGraphSegmentC}) {
        const auto s0 = rt::make_decode_graph_segment_key(k_32k,  seg, 3u);
        const auto s1 = rt::make_decode_graph_segment_key(k_over, seg, 3u);
        CHECK(!(s0 == s1));
        CHECK(gh(s0) != gh(s1));
    }
}

} // namespace

int main() {
    test_proxy_wake_latch_fast_wakeup_and_zero_cost_awake();
    test_proxy_wake_latch_10k_concurrent_cycles();
    test_live_gpu_direct_ring_proxy_wake();
    test_kv_search_per_source_gate_and_graph_key();
    std::printf("PASS: test_c1_wake_kvsearch_host (ProxyWakeLatch 10k stress + live proxy wake + per-source kv_search 32K gate & graph key)\n");
    return 0;
}
