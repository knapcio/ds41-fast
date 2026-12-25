#pragma once
// ============================================================================
// include/ds41_host_worker_pool.hpp — Persistent Thread-Safe Host Worker Pool
//
// Low-latency persistent worker pool (zero per-call thread spawn overhead).
// Serializes concurrent callers via `call_mu_` so multiple host threads (e.g.
// background Engram prefetch workers and main-thread RoCE scatter) can never
// clobber `cur_fn_`, `remaining_`, `gen_`, or lazy worker initialization.
// ============================================================================

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#ifdef __linux__
#include "ds41_gb10_affinity.hpp"
#include <sched.h>
#include <unistd.h>
#endif

namespace ds41 {

class HostWorkerPool {
public:
    explicit HostWorkerPool(int total_threads = 8)
        : total_threads_(std::max(1, total_threads)) {
#ifdef __linux__
        // Pass 13B: Capture process CPU affinity BEFORE step-thread pinning (`DS41_PIN_CPU=5`)!
        // `ar_pool_` starts lazily inside `ds41_engine_step` AFTER core-5 pinning; without
        // restoring full multi-core affinity, all 7 workers inherit `{core 5}` and serialize!
        CPU_ZERO(&worker_affinity_);
        has_worker_affinity_ =
            (::sched_getaffinity(0, sizeof(worker_affinity_), &worker_affinity_) == 0);
        if (!has_worker_affinity_ || CPU_COUNT(&worker_affinity_) <= 1) {
            const long nprocs = ::sysconf(_SC_NPROCESSORS_ONLN);
            if (nprocs > 1) {
                CPU_ZERO(&worker_affinity_);
                const int limit = static_cast<int>(
                    std::min<long>(nprocs, static_cast<long>(CPU_SETSIZE)));
                for (int c = 0; c < limit; ++c) {
                    CPU_SET(c, &worker_affinity_);
                }
                has_worker_affinity_ = true;
            }
        }
        // Wave-9D: On >=12-core hosts (e.g. 20-core GB10), keep HostWorkerPool off the latency-critical
        // P-cores reserved for step_thread, ring proxy, Engram prefetchers, and RSAG NEON helpers so
        // bulk host work cannot preempt RoCE collectives under SCHED_OTHER.
        const char* iso_env = std::getenv("DS41_HOST_POOL_ISOLATE");
        const bool isolate_rt = (!iso_env || !*iso_env || std::atoi(iso_env) != 0);
        if (isolate_rt && has_worker_affinity_ && CPU_COUNT(&worker_affinity_) >= 12) {
            cpu_set_t filtered = worker_affinity_;
            int step_cpu = 5;
            if (const char* pe = std::getenv("DS41_PIN_CPU"); pe && *pe) {
                const int v = std::atoi(pe);
                if (v >= 0 && v < CPU_SETSIZE) step_cpu = v;
            }
            const int proxy_cpu = ds41::gb10::default_proxy_cpu(step_cpu);
            const auto rsag_cpus = ds41::gb10::rsag_helper_cpus(
                static_cast<std::size_t>(step_cpu), proxy_cpu,
                [&](int c) { return c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &worker_affinity_); });
            const int reserved[7] = {
                step_cpu,
                proxy_cpu,
                ds41::gb10::engram_prefetch_cpu(0),
                ds41::gb10::engram_prefetch_cpu(1),
                rsag_cpus[0],
                rsag_cpus[1],
                rsag_cpus[2],
            };
            for (int c : reserved) {
                if (c >= 0 && c < CPU_SETSIZE) CPU_CLR(c, &filtered);
            }
            if (CPU_COUNT(&filtered) >= 4) {
                worker_affinity_ = filtered;
            }
        }
#endif
    }
    ~HostWorkerPool() { stop(); }
    HostWorkerPool(const HostWorkerPool&) = delete;
    HostWorkerPool& operator=(const HostWorkerPool&) = delete;

    template <typename Fn>
    void parallel_for(size_t total, size_t min_per_thread, Fn&& fn) {
        if (total == 0u) return;
        const size_t min_slice = std::max<size_t>(1u, min_per_thread);
        if (total_threads_ <= 1 || total < min_slice * 2u) {
            fn(0u, total);
            return;
        }
        const int n_active = std::min<int>(
            total_threads_,
            static_cast<int>(total / min_slice));
        if (n_active <= 1) {
            fn(0u, total);
            return;
        }

        // Serialize concurrent callers so stack-bound `wrapped`, `remaining_`,
        // `gen_`, and lazy worker startup can never race across threads.
        std::lock_guard<std::mutex> call_lk(call_mu_);
        ensure_started();

        std::function<void(size_t, size_t)> wrapped(std::ref(fn));
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = &wrapped;
            cur_total_ = total;
            cur_active_ = n_active;
            remaining_.store(n_active - 1, std::memory_order_release);
            ++gen_;
        }
        cv_work_.notify_all();

        // Calling thread executes slice 0
        const size_t e0 = total / static_cast<size_t>(n_active);
        if (e0 > 0u) fn(0u, e0);

        while (remaining_.load(std::memory_order_acquire) > 0) {
            for (int sp = 0; sp < 256; ++sp) {
                if (remaining_.load(std::memory_order_acquire) == 0) break;
#if defined(__aarch64__)
                asm volatile("yield" ::: "memory");
#endif
            }
            if (remaining_.load(std::memory_order_acquire) == 0) break;
            std::unique_lock<std::mutex> lk(done_mu_);
            cv_done_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_fn_ = nullptr;
        }
    }

    void stop() {
        std::lock_guard<std::mutex> call_lk(call_mu_);
        if (started_) join_workers();
    }

    // Test hook: worker `wid` cannot be started, once.
    void fail_next_start(int wid) {
        std::lock_guard<std::mutex> call_lk(call_mu_);
        fail_start_ = wid;
    }

private:
    void join_workers() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        started_ = false;
        stopping_ = false;
    }

    void ensure_started() {
        if (started_) return;
        stopping_ = false;
        workers_.reserve(static_cast<size_t>(total_threads_ - 1));
        try {
            for (int wid = 1; wid < total_threads_; ++wid) {
                if (wid == fail_start_) {
                    fail_start_ = 0;
                    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
                }
                workers_.emplace_back([this, wid]() { worker_loop(wid); });
            }
        } catch (...) { // all or none: a thread nobody joins ends the process, and the next try would start its number again
            join_workers();
            throw;
        }
        started_ = true;
    }

    void worker_loop(int wid) {
#ifdef __linux__
        if (has_worker_affinity_) {
            (void)::sched_setaffinity(0, sizeof(worker_affinity_), &worker_affinity_);
        }
#endif
        uint64_t seen_gen = 0u;
        for (;;) {
            const std::function<void(size_t, size_t)>* fn = nullptr;
            size_t total = 0u;
            int active = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_work_.wait(lk, [&]() { return gen_ != seen_gen; });
                seen_gen = gen_;
                if (stopping_) return;
                fn = cur_fn_;
                total = cur_total_;
                active = cur_active_;
            }
            if (fn && wid < active) {
                const size_t s = (total * static_cast<size_t>(wid)) / static_cast<size_t>(active);
                const size_t e = (total * static_cast<size_t>(wid + 1)) / static_cast<size_t>(active);
                if (s < e) (*fn)(s, e);
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> dlk(done_mu_);
                    cv_done_.notify_one();
                }
            }
        }
    }

    int total_threads_ = 8;
    bool started_ = false;  // under call_mu_
    int  fail_start_ = 0;
    bool stopping_ = false;
    uint64_t gen_ = 0u;
    const std::function<void(size_t, size_t)>* cur_fn_ = nullptr;
    size_t cur_total_ = 0u;
    int cur_active_ = 0;
    std::atomic<int> remaining_{0};
    std::mutex call_mu_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::mutex done_mu_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
#ifdef __linux__
    cpu_set_t worker_affinity_{};
    bool has_worker_affinity_ = false;
#endif
};

} // namespace ds41
