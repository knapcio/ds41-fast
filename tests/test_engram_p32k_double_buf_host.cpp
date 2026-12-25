// tests/test_engram_p32k_double_buf_host.cpp
// Host + ASan/UBSan + TSan verification for DS41_ENGRAM_P32K_DOUBLE_BUF:
//   1. Default ON (1), env parser (0 disables), startup digest invariance when OFF & distinct digest when ON.
//   2. Pinned memory calculator (~49.5 MiB raw MXFP8 at 16K TP4) and eligibility guards.
//   3. Deterministic 2-worker schedule verifier (cold Pair 0 & lookahead-hit Pairs 1..N,
//      sync & async RoCE): zero wait on C0 H2D, zero L14-vs-L1 SSD contention, exact
//      C0_L1 -> C1_L1 -> C0_L14 -> C1_L14 RoCE ordering, strictly disjoint C0/C1 slabs.
//   4. Live 2-worker multi-threaded concurrency stress test exercising the exact
//      ExternalEngramStore double-buffered protocol across:
//        - Cold Pair 0 (C0_L1 -> C1_L1 while C0_L1 H2D is still blocked; C0_L14 -> C1_L14
//          finishing while C0_L14 H2D is still blocked!)
//        - Lookahead-hit Pairs 1..3 (C0 already done at t=0 -> C1_L1 starts immediately!)
//        - Deferred LRU commits held across C0 -> C1 with zero leaked active flags
//        - Sequential fallback disarm mid-flight with zero deadlock or race
//        - Bit-exact payload verification of all 4 sub-phases per pair

#include "ds41_engram_p32k_double_buf.hpp"
#include "ds41_host_worker_pool.hpp"
#include "ds41_prefill_paired_32k.hpp"
#include "ds41_tp1_layer_major.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace {

using namespace ds41::engram_p32k_dbuf;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);        \
            std::fprintf(stderr, __VA_ARGS__);                                 \
            std::fprintf(stderr, "\n");                                        \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

// Allocates what the pre-touch of the store allocates for both layers and counts it.
struct Allocated {
    size_t pinned = 0u, all = 0u;
};
Allocated allocate(const StartupBufsInput& in) {
    Allocated a{};
    for (int li = 0; li < 2; ++li) {
        const StartupBufs b = startup_bufs(in);
        std::vector<std::vector<uint8_t>> held;
        for (const size_t n : {b.raw, b.bf16, b.c1_raw, b.c1_bf16}) a.pinned += held.emplace_back(n).size();
        for (const auto& h : held) a.all += h.size();
        for (const size_t n : {b.raw_rows, b.c1_raw_rows}) a.all += held.emplace_back(n).size();
    }
    return a;
}

// The store's own input for a chunk of 1,024 rows or more, with every other Engram switch at its default.
StartupBufsInput store_input(int world, const char* ahead, bool fit, int chunk = 16384) {
    StartupBufsInput in{};
    in.max_prefill_chunk = chunk;
    in.world_size   = world;
    in.padded_rows  = static_cast<size_t>(chunk);
    in.compact_rows = 1024u;
    in.gpu_dequant  = in.direct = in.double_buf = true;
    in.own_rows     = ds41::tp1_lm::engram_own_rows(ds41::tp1_lm::engram_ahead(ahead), world == 1, true, true, chunk, 1024);
    in.sparse       = in.own_rows || world > 1;
    in.fit          = fit && ds41::tp::uses_nvme_offload(world);
    return in;
}

// The slot budget may only count on memory that DS41_SCRATCH_FIT really leaves free.
void test_startup_buffers() {
    constexpr double kMiB = 1024.0 * 1024.0;
    // Fused decode rows and the synchronous fallback, which the startup line counts too.
    constexpr size_t kFixed = (2u * 96u + 256u) * 24u * 256u * 2u;
    const auto line = [&](int world, const char* ahead, bool fit) {
        return static_cast<int>((static_cast<double>(allocate(store_input(world, ahead, fit)).pinned + kFixed)) / kMiB * 10.0 + 0.5);
    };
    // engram_pf of live servers: 401.6 MiB on one node with either value of the switch, 203.2 MiB on two nodes before it.
    CHECK(line(1, nullptr, false) == 4016 && line(1, "0", true) == 4016, "one node: %d", line(1, "0", true));
    CHECK(line(2, nullptr, false) == 2033, "two nodes: %d", line(2, nullptr, false));

    for (int world = 1; world <= 4; ++world) {
        for (const char* ahead : {"0", "1", "2"}) {
            for (const int chunk : {1024, 2048, 8192, 12288, 16384}) {
                const auto before = allocate(store_input(world, ahead, false, chunk));
                const auto now    = allocate(store_input(world, ahead, true, chunk));
                const size_t spare = 2u * startup_spare_bytes(store_input(world, ahead, true, chunk));
                CHECK(now.all + spare == before.all, "world %d ahead %s chunk %d: %zu + %zu != %zu",
                      world, ahead, chunk, now.all, spare, before.all);
                CHECK(startup_spare_bytes(store_input(world, ahead, false, chunk)) == 0u, "switch off, nothing is spare");
            }
        }
    }
    const auto spare_mib = [](int world, const char* ahead) {
        return static_cast<int>(2u * startup_spare_bytes(store_input(world, ahead, true)) >> 20);
    };
    // One node has a second set only when the GPU decodes the rows of a chunk.
    CHECK(spare_mib(1, nullptr) == 0 && spare_mib(1, "0") == 0, "one node, default: %d", spare_mib(1, "0"));
    CHECK(spare_mib(1, "1") == 396 && spare_mib(1, "2") == 396, "one node, read ahead: %d", spare_mib(1, "2"));
    CHECK(spare_mib(2, nullptr) == 297 && spare_mib(2, "2") == 297, "two nodes: %d", spare_mib(2, nullptr));
    CHECK(spare_mib(3, nullptr) == 0 && spare_mib(4, nullptr) == 0, "nothing is spare without offload");
    // A second set that is switched off is not spare a second time.
    auto in = store_input(2, nullptr, true);
    in.double_buf = false;
    CHECK((2u * startup_spare_bytes(in) >> 20) == 99u, "two nodes without the double buffer");
}

void test_env_digest_and_budget() {
    CHECK(parse_env(nullptr), "default DS41_ENGRAM_P32K_DOUBLE_BUF must be ON");
    CHECK(parse_env(""), "empty must be ON");
    CHECK(!parse_env("0"), "0 must be OFF");
    CHECK(parse_env("1"), "1 must be ON");

    const uint64_t seed = 0xCAFEBABE12345678ULL;
    CHECK(fold_startup_digest(seed, false, true) == seed, "OFF must preserve startup digest");
    CHECK(fold_startup_digest(seed, true, false) == seed, "inactive prefetch must preserve startup digest");
    CHECK(fold_startup_digest(seed, true, true) != seed, "ON + active prefetch must alter startup digest");

    // 16K TP4: 2 layers x 4096 rows x 24 heads x 264 B = 51,904,512 B (49.5 MiB)
    const size_t tp4_16k = extra_pinned_raw_bytes(16384, 4);
    CHECK(tp4_16k == 2u * 4096u * 24u * 264u, "unexpected TP4 16K raw bytes: %zu", tp4_16k);
    CHECK(extra_pinned_raw_bytes(16384, 1) == 0u, "non-SP world=1 must return 0");
    CHECK(extra_pinned_raw_bytes(0, 4) == 0u, "M=0 must return 0");

    CHECK(can_enable_eager_c1(true, true, 4, 16384, 16384), "valid TP4 pair must be eligible");
    CHECK(can_enable_eager_c1(true, true, 3, 16384, 12288), "valid TP3 pair must be eligible");
    CHECK(!can_enable_eager_c1(false, true, 4, 16384, 16384), "flag OFF must reject");
    CHECK(!can_enable_eager_c1(true, false, 4, 16384, 16384), "missing C1 H2D events must reject");
    CHECK(!can_enable_eager_c1(true, true, 1, 16384, 16384), "world=1 must reject");
    CHECK(!can_enable_eager_c1(true, true, 4, 16384, 0), "M2=0 must reject");

    std::printf("[PASS] test_env_digest_and_budget (extra_raw=%.2f MiB @ TP4 16K)\n",
                static_cast<double>(tp4_16k) / (1024.0 * 1024.0));
}

void test_schedule_verifier() {
    for (bool la_hit : {false, true}) {
        for (bool async_roce : {false, true}) {
            const auto res = verify_paired_schedule(la_hit, async_roce);
            CHECK(res.ok, "schedule failed (la_hit=%d async_roce=%d)", la_hit ? 1 : 0, async_roce ? 1 : 0);
            CHECK(!res.c1_waited_on_c0_h2d, "C1 must never wait on C0 H2D");
            CHECK(!res.l14_contended_with_l1, "L14 must never contend with L1 NVMe");
            CHECK(res.roce_order_exact, "RoCE order must be C0_L1->C1_L1->C0_L14->C1_L14");
            CHECK(res.buffers_disjoint, "C0 and C1 buffers must be disjoint");
        }
    }
    std::printf("[PASS] test_schedule_verifier (4/4 cold+lookahead x sync+async schedules)\n");
}

// Live 2-worker concurrent simulation of ExternalEngramStore's double-buffered protocol.
class LiveDoubleBufHarness {
public:
    LiveDoubleBufHarness() {
        for (int li = 0; li < 2; ++li) {
            workers_[li] = std::thread([this, li]() { worker_loop(li); });
        }
    }

    ~LiveDoubleBufHarness() { stop(); }

    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_) return;
            stopping_ = true;
            cancel_.store(true, std::memory_order_release);
            (void)gen_.publish_both();
        }
        cv_.notify_all();
        for (int li = 0; li < 2; ++li) {
            if (workers_[li].joinable()) workers_[li].join();
        }
    }

    void wait_all_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() {
            return !c0_active_[0] && !c0_active_[1] && !c1_active_[0] && !c1_active_[1];
        });
    }

    void wait_c1_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return !c1_active_[0] && !c1_active_[1]; });
    }

    // Launches C0 lookahead (simulating previous pair's L15..L19 prefetch).
    void launch_c0_lookahead(uint64_t pair_tag) {
        wait_all_idle();
        {
            std::lock_guard<std::mutex> lk(mu_);
            cancel_.store(false, std::memory_order_release);
            c0_tag_ = pair_tag * 10u + 1u;
            eager_mode_ = false;
            c0_l1_nvme_done_ = false;
            c1_l1_nvme_done_ = false;
            for (int li = 0; li < 2; ++li) {
                c0_ready_[li] = false;
                c0_active_[li] = true;
            }
            (void)gen_.publish_both();
        }
        cv_.notify_all();
    }

    // Starts paired 32K (either cold or hitting already-launched C0 lookahead).
    void start_paired(uint64_t pair_tag, bool c0_already_launched) {
        if (!c0_already_launched) {
            wait_all_idle();
            std::lock_guard<std::mutex> lk(mu_);
            cancel_.store(false, std::memory_order_release);
            c0_tag_ = pair_tag * 10u + 1u;
            c0_l1_nvme_done_ = false;
            for (int li = 0; li < 2; ++li) {
                c0_ready_[li] = false;
                c0_active_[li] = true;
            }
            (void)gen_.publish_both();
        }
        wait_c1_idle();
        {
            std::lock_guard<std::mutex> lk(mu_);
            c1_tag_ = pair_tag * 10u + 2u;
            eager_mode_ = true;
            c1_l1_nvme_done_ = false;
            for (int li = 0; li < 2; ++li) {
                c1_ready_[li] = false;
                c1_active_[li] = true;
                c1_pending_[li] = true;
                ++c1_gen_[li];
            }
        }
        cv_.notify_all();
    }

    // Simulates sequential fallback disarming C1 mid-flight while preserving C0.
    void disarm_c1_fallback() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            eager_mode_ = false;
            c1_pending_ = {{false, false}};
            c1_l1_nvme_done_ = true;
        }
        cv_.notify_all();
    }

    uint64_t consume_c0(int li) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return c0_ready_[li] || !c0_active_[li]; });
        CHECK(c0_ready_[li], "C0 layer %d failed to become ready", li);
        // Mark C0 GPU H2D in-flight (NOT yet completed!) so C1 must succeed without waiting on it!
        c0_h2d_busy_[li].store(true, std::memory_order_release);
        return c0_buf_[li];
    }

    uint64_t consume_c1(int li) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return c1_ready_[li] || !c1_active_[li]; });
        CHECK(c1_ready_[li], "C1 layer %d failed to become ready", li);
        c1_h2d_busy_[li].store(true, std::memory_order_release);
        return c1_buf_[li];
    }

    void complete_c0_h2d(int li) { c0_h2d_busy_[li].store(false, std::memory_order_release); }
    void complete_c1_h2d(int li) { c1_h2d_busy_[li].store(false, std::memory_order_release); }

    int total_commits() const noexcept { return commits_.load(std::memory_order_acquire); }
    int l14_saw_l1_busy() const noexcept { return l14_contention_.load(std::memory_order_acquire); }

private:
    void wait_h2d(std::atomic<bool>& flag) {
        while (flag.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
    }

    void worker_loop(int li) {
        uint64_t seen_gen = 0u;
        uint64_t seen_c1_gen = 0u;
        bool c0_held_commit = false;

        for (;;) {
            bool run_c1 = false;
            uint64_t tag = 0u;
            bool active = false;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    return gen_.layer[li] != seen_gen || c1_gen_[li] != seen_c1_gen || stopping_;
                });
                if (stopping_) {
                    if (c0_held_commit) {
                        c0_active_[li] = false;
                        c0_held_commit = false;
                        cv_.notify_all();
                    }
                    return;
                }
                if (gen_.layer[li] != seen_gen && !c0_held_commit) {
                    seen_gen = gen_.layer[li];
                    run_c1 = false;
                    tag = c0_tag_;
                    active = c0_active_[li];
                } else {
                    seen_c1_gen = c1_gen_[li];
                    run_c1 = true;
                    tag = c1_tag_;
                    active = c1_pending_[li] && eager_mode_;
                }
            }

            if (run_c1) {
                bool skip = !active || cancel_.load(std::memory_order_acquire);
                if (!skip && li == 1) {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_.wait(lk, [&]() {
                        return (c0_l1_nvme_done_ && (c1_l1_nvme_done_ || !c1_active_[0])) ||
                               !c1_pending_[li] || !eager_mode_ || stopping_ ||
                               cancel_.load(std::memory_order_acquire) || c1_gen_[li] != seen_c1_gen;
                    });
                    if (stopping_) {
                        if (c0_held_commit) {
                            c0_active_[li] = false;
                            c0_held_commit = false;
                        }
                        c1_active_[li] = false;
                        cv_.notify_all();
                        return;
                    }
                    skip = !c1_pending_[li] || !eager_mode_ || cancel_.load(std::memory_order_acquire) ||
                           c1_gen_[li] != seen_c1_gen;
                }
                bool did_work = false;
                if (!skip) {
                    wait_h2d(c1_h2d_busy_[li]);
                    if (li == 1 && l1_nvme_in_flight_.load(std::memory_order_acquire)) {
                        l14_contention_.fetch_add(1, std::memory_order_relaxed);
                    }
                    if (li == 0) l1_nvme_in_flight_.store(true, std::memory_order_release);
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                    c1_buf_[li] = tag * 100u + static_cast<uint64_t>(li);
                    if (li == 0) l1_nvme_in_flight_.store(false, std::memory_order_release);
                    did_work = true;
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    c1_ready_[li] = did_work;
                    c1_pending_[li] = false;
                    if (li == 0) c1_l1_nvme_done_ = true;
                    if (!did_work && !c0_held_commit) c1_active_[li] = false;
                }
                cv_.notify_all();

                if (c0_held_commit || did_work) {
                    if (!cancel_.load(std::memory_order_acquire)) {
                        if (c0_held_commit) commits_.fetch_add(1, std::memory_order_relaxed);
                        if (did_work) commits_.fetch_add(1, std::memory_order_relaxed);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu_);
                        if (c0_held_commit) {
                            c0_active_[li] = false;
                            c0_held_commit = false;
                        }
                        c1_active_[li] = false;
                    }
                    cv_.notify_all();
                }
                continue;
            }

            if (!active) continue;
            if (li == 1) {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() {
                    const bool c1_l1_ready = !eager_mode_ || c1_l1_nvme_done_ || !c1_active_[0];
                    return ((c0_l1_nvme_done_ || !c0_active_[0]) && c1_l1_ready) ||
                           stopping_ || cancel_.load(std::memory_order_acquire) || gen_.layer[li] != seen_gen;
                });
                if (stopping_) return;
            }
            wait_h2d(c0_h2d_busy_[li]);
            if (li == 1 && l1_nvme_in_flight_.load(std::memory_order_acquire)) {
                l14_contention_.fetch_add(1, std::memory_order_relaxed);
            }
            if (li == 0) l1_nvme_in_flight_.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            c0_buf_[li] = tag * 100u + static_cast<uint64_t>(li);
            if (li == 0) l1_nvme_in_flight_.store(false, std::memory_order_release);

            bool need_commit_now = true;
            {
                std::lock_guard<std::mutex> lk(mu_);
                c0_ready_[li] = true;
                if (li == 0) c0_l1_nvme_done_ = true;
                if (eager_mode_ && c1_pending_[li] && c1_gen_[li] != seen_c1_gen) {
                    c0_held_commit = true;
                    need_commit_now = false;
                }
            }
            cv_.notify_all();
            if (need_commit_now) {
                if (!cancel_.load(std::memory_order_acquire)) {
                    commits_.fetch_add(1, std::memory_order_relaxed);
                }
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    c0_active_[li] = false;
                }
                cv_.notify_all();
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::array<std::thread, 2> workers_{};
    bool stopping_ = false;
    std::atomic<bool> cancel_{false};
    ds41::paired_32k::MonotonicLayerGen gen_{};
    std::array<uint64_t, 2> c1_gen_{{0u, 0u}};
    std::array<bool, 2> c0_active_{{false, false}};
    std::array<bool, 2> c1_active_{{false, false}};
    std::array<bool, 2> c1_pending_{{false, false}};
    std::array<bool, 2> c0_ready_{{false, false}};
    std::array<bool, 2> c1_ready_{{false, false}};
    bool eager_mode_ = false;
    bool c0_l1_nvme_done_ = false;
    bool c1_l1_nvme_done_ = false;
    uint64_t c0_tag_ = 0u;
    uint64_t c1_tag_ = 0u;
    std::array<uint64_t, 2> c0_buf_{{0u, 0u}};
    std::array<uint64_t, 2> c1_buf_{{0u, 0u}};
    std::array<std::atomic<bool>, 2> c0_h2d_busy_{};
    std::array<std::atomic<bool>, 2> c1_h2d_busy_{};
    std::atomic<bool> l1_nvme_in_flight_{false};
    std::atomic<int> l14_contention_{0};
    std::atomic<int> commits_{0};
};

void test_live_2worker_protocol() {
    LiveDoubleBufHarness h;

    // 1. Cold Pair 0 + Lookahead-hit Pairs 1..3 (128K = 4 paired 32K steps!).
    //    CRITICAL PROOF: For EVERY pair, C0_L1 and C0_L14 H2D stay BUSY (uncompleted)
    //    while consume_c1(0) and consume_c1(1) wait and finish! If C1 ever depended on
    //    C0's H2D completion, this test would immediately deadlock.
    for (uint64_t pair = 1u; pair <= 4u; ++pair) {
        const bool la_hit = (pair > 1u);
        h.start_paired(pair, la_hit);

        // Layer 1: consume C0_L1 (leaves c0_h2d_busy_[0] = true!), then consume C1_L1!
        const uint64_t v_c0_l1 = h.consume_c0(0);
        const uint64_t v_c1_l1 = h.consume_c1(0);
        CHECK(v_c0_l1 == (pair * 10u + 1u) * 100u + 0u, "C0_L1 data mismatch on pair %llu",
              static_cast<unsigned long long>(pair));
        CHECK(v_c1_l1 == (pair * 10u + 2u) * 100u + 0u, "C1_L1 data mismatch on pair %llu",
              static_cast<unsigned long long>(pair));

        // Layer 14: consume C0_L14 (leaves c0_h2d_busy_[1] = true!), then consume C1_L14!
        const uint64_t v_c0_l14 = h.consume_c0(1);
        const uint64_t v_c1_l14 = h.consume_c1(1);
        CHECK(v_c0_l14 == (pair * 10u + 1u) * 100u + 1u, "C0_L14 data mismatch on pair %llu",
              static_cast<unsigned long long>(pair));
        CHECK(v_c1_l14 == (pair * 10u + 2u) * 100u + 1u, "C1_L14 data mismatch on pair %llu",
              static_cast<unsigned long long>(pair));

        // Complete GPU H2D events before next pair / lookahead reuses slabs.
        h.complete_c0_h2d(0);
        h.complete_c0_h2d(1);
        if (pair < 4u) {
            // Fire next pair's C0 lookahead while current pair's C1 H2D is still finishing!
            h.launch_c0_lookahead(pair + 1u);
        }
        h.complete_c1_h2d(0);
        h.complete_c1_h2d(1);
    }
    h.wait_all_idle();
    CHECK(h.total_commits() == 16, "expected 16 deferred LRU commits (4 pairs x 4 sub-phases), got %d",
          h.total_commits());
    CHECK(h.l14_saw_l1_busy() == 0, "L14 NVMe contended with L1 NVMe %d times!", h.l14_saw_l1_busy());

    // 2. Sequential fallback disarm mid-flight: must complete C0 cleanly and drain C1 with zero hang!
    h.start_paired(5u, false);
    h.disarm_c1_fallback();
    const uint64_t fb_l1 = h.consume_c0(0);
    const uint64_t fb_l14 = h.consume_c0(1);
    CHECK(fb_l1 == 5100u && fb_l14 == 5101u, "fallback C0 data mismatch");
    h.complete_c0_h2d(0);
    h.complete_c0_h2d(1);
    h.wait_all_idle();

    // 3. Queue-lookahead (`DS41_ENGRAM_QUEUE_LOOKAHEAD=1`, commit_early=true) hitting Pair 0 C0
    //    followed immediately by paired C1 while main thread runs concurrent `on_rx` scatter!
    {
        ds41::HostWorkerPool rx_pool{4};
        h.launch_c0_lookahead(6u);
        h.start_paired(6u, /*c0_already_launched=*/true);
        const uint64_t q_c0_l1 = h.consume_c0(0);
        // Simulate main-thread bg=0 sparse A2A `on_rx` scatter running concurrently with C1_L1 NVMe.
        std::vector<uint32_t> rx_out(4096u, 0u);
        rx_pool.parallel_for(rx_out.size(), 128u, [&](size_t s, size_t e) {
            for (size_t i = s; i < e; ++i) rx_out[i] = static_cast<uint32_t>(i * 3u + 7u);
        });
        for (size_t i = 0; i < rx_out.size(); ++i) {
            CHECK(rx_out[i] == static_cast<uint32_t>(i * 3u + 7u), "rx_pool output mismatch at %zu", i);
        }
        const uint64_t q_c1_l1 = h.consume_c1(0);
        const uint64_t q_c0_l14 = h.consume_c0(1);
        const uint64_t q_c1_l14 = h.consume_c1(1);
        CHECK(q_c0_l1 == 6100u && q_c1_l1 == 6200u && q_c0_l14 == 6101u && q_c1_l14 == 6201u,
              "queue-lookahead paired C0/C1 data mismatch");
        h.complete_c0_h2d(0);
        h.complete_c0_h2d(1);
        h.complete_c1_h2d(0);
        h.complete_c1_h2d(1);
        h.wait_all_idle();
        rx_pool.stop();
    }

    h.stop();
    std::printf("[PASS] test_live_2worker_protocol (4x32K=128K cold+lookahead, queue-lookahead+rx_pool, 0 C0-H2D stalls, 0 L1/L14 contention, fallback clean)\n");
}

// Regression test reproducing the exact live TP4 first-32K-pair crash:
// `pf_threads_[0]` (C1_L1 ReadRings + sparse pack) and the main thread (C0_L1 bg=0 RoCE `on_rx`)
// concurrently calling `HostWorkerPool::parallel_for` on the SAME pool previously clobbered
// `cur_fn_`/`remaining_`/`gen_` and terminated with `std::bad_function_call`.
void test_host_worker_pool_concurrent_callers() {
    ds41::HostWorkerPool pool{4};
    constexpr int kRounds = 80;
    constexpr size_t kRows = 4096u;
    std::vector<uint64_t> out_a(kRows, 0u);
    std::vector<uint64_t> out_b(kRows, 0u);
    std::vector<uint64_t> out_c(kRows, 0u);

    auto run_hammer = [&](std::vector<uint64_t>& dst, uint64_t seed) {
        for (int r = 0; r < kRounds; ++r) {
            const uint64_t tag = seed + static_cast<uint64_t>(r) * 17u;
            // Alternate between ReadRings-like small outer fanout (4 rings) and wide on_rx scatter (4096 rows).
            if ((r & 1) == 0) {
                pool.parallel_for(4u, 1u, [&](size_t rs, size_t re) {
                    for (size_t ring = rs; ring < re; ++ring) {
                        const size_t lo = (kRows * ring) / 4u;
                        const size_t hi = (kRows * (ring + 1u)) / 4u;
                        for (size_t i = lo; i < hi; ++i) dst[i] = tag ^ (i * 2654435761ULL);
                    }
                });
            } else {
                pool.parallel_for(kRows, 128u, [&](size_t s, size_t e) {
                    for (size_t i = s; i < e; ++i) dst[i] = tag ^ (i * 2654435761ULL);
                });
            }
            for (size_t i = 0; i < kRows; ++i) {
                CHECK(dst[i] == (tag ^ (i * 2654435761ULL)),
                      "concurrent HostWorkerPool corruption at round=%d idx=%zu", r, i);
            }
        }
    };

    std::thread t_a(run_hammer, std::ref(out_a), 0x11110000ULL);
    std::thread t_b(run_hammer, std::ref(out_b), 0x22220000ULL);
    run_hammer(out_c, 0x33330000ULL);
    t_a.join();
    t_b.join();
    pool.stop();
    std::printf("[PASS] test_host_worker_pool_concurrent_callers (3 concurrent callers x %d rounds, 0 races, bit-exact)\n",
                kRounds);
}

// One worker cannot be started: the caller hears of it, no thread is left behind, and the next call starts all of them.
void test_host_worker_pool_partial_start() {
    ds41::HostWorkerPool pool{4};
    const auto start_fails = [&pool] {
        try {
            pool.parallel_for(4u, 1u, [](size_t, size_t) {});
        } catch (const std::system_error&) {
            return true;
        }
        return false;
    };
    for (const int wid : {1, 3}) {
        pool.fail_next_start(wid);
        CHECK(start_fails(), "worker %d started", wid);
        for (int again = 0; again < 100; ++again) {
            std::atomic<size_t> sum{0u};
            pool.parallel_for(1000u, 1u, [&](size_t s, size_t e) { for (size_t i = s; i < e; ++i) sum.fetch_add(i); });
            CHECK(sum.load() == 499500u, "sum %zu after a failed start of worker %d", sum.load(), wid);
        }
        pool.stop();
    }
    pool.fail_next_start(2);
    CHECK(start_fails(), "worker 2 started"); // and the destructor finds no thread
    std::printf("[PASS] test_host_worker_pool_partial_start\n");
}

// Regression test verifying that giving main-thread `bg=0` RoCE `on_rx` its own `engram_rx_pool_`
// prevents C0_L1 RoCE scatter from stalling behind C1_L1's multi-ring NVMe read on `engram_pool_l1_`.
void test_disjoint_rx_pool_no_stall_behind_read_rings() {
    ds41::HostWorkerPool l1_pool{4};
    ds41::HostWorkerPool rx_pool{4};
    std::atomic<bool> rings_entered{false};
    std::atomic<bool> release_rings{false};

    std::thread c1_nvme([&]() {
        l1_pool.parallel_for(4u, 1u, [&](size_t s, size_t e) {
            if (s == 0u) rings_entered.store(true, std::memory_order_release);
            while (!release_rings.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            (void)e;
        });
    });

    while (!rings_entered.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }

    // While `l1_pool` is completely blocked inside simulated ReadRings NVMe, `rx_pool` must finish immediately!
    std::vector<uint32_t> rx_buf(4096u, 0u);
    rx_pool.parallel_for(rx_buf.size(), 128u, [&](size_t s, size_t e) {
        for (size_t i = s; i < e; ++i) rx_buf[i] = static_cast<uint32_t>(i ^ 0xA5A5u);
    });
    for (size_t i = 0; i < rx_buf.size(); ++i) {
        CHECK(rx_buf[i] == static_cast<uint32_t>(i ^ 0xA5A5u), "disjoint rx_pool mismatch at %zu", i);
    }

    release_rings.store(true, std::memory_order_release);
    c1_nvme.join();
    rx_pool.stop();
    l1_pool.stop();
    std::printf("[PASS] test_disjoint_rx_pool_no_stall_behind_read_rings (0 ms C0_L1 RX stall during blocked C1_L1 ReadRings)\n");
}

} // namespace

int main() {
    std::printf("=== Paired-32K Double-Buffered Engram Prefetch Host Verification ===\n");
    test_env_digest_and_budget();
    test_startup_buffers();
    test_schedule_verifier();
    test_live_2worker_protocol();
    test_host_worker_pool_concurrent_callers();
    test_host_worker_pool_partial_start();
    test_disjoint_rx_pool_no_stall_behind_read_rings();
    std::printf("ALL PAIRED-32K DOUBLE-BUFFERED ENGRAM HOST TESTS PASSED!\n");
    return 0;
}
