// src/engine/03_host_runtime.cuh — Pinned host buffers, worker pool, VMM map, and bringup guard kernel
#ifndef DS41_ENGINE_TU
#error "src/engine/03_host_runtime.cuh must only be included from src/ds41_engine.cu"
#endif
std::mutex& cuda_vmm_alloc_map_mtx() {
    static std::mutex mtx;
    return mtx;
}

std::unordered_map<void*, ds41::comm::GpuDirectRingAllocation>& cuda_vmm_alloc_map() {
    static std::unordered_map<void*, ds41::comm::GpuDirectRingAllocation> tbl;
    return tbl;
}

// Pass 6E: Prefer cuMemCreate(CU_MEM_LOCATION_TYPE_HOST_NUMA) (full 200+ GB/s Grace-Blackwell
// coherent cacheable RAM for both CPU & GPU!) with clean fallback to cudaHostAllocMapped.
void* cuda_pinned_mapped_alloc(size_t bytes) {
    ds41::comm::GpuDirectRingAllocation alloc{};
    if (!ds41::comm::GpuDirectRingAllocator::allocate_raw(
            bytes, /*gpu_device_id=*/0, /*host_numa_id=*/0,
            /*prefer_vmm=*/true, /*allow_cuda_mapped=*/true, /*allow_posix=*/false, alloc)) {
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(cuda_vmm_alloc_map_mtx());
        cuda_vmm_alloc_map()[alloc.host_ptr] = alloc;
    }
    return alloc.host_ptr;
}

void* cuda_pinned_mapped_dev_ptr(void* host_ptr) {
    if (!host_ptr) return nullptr;
    {
        std::lock_guard<std::mutex> lk(cuda_vmm_alloc_map_mtx());
        auto& tbl = cuda_vmm_alloc_map();
        auto it = tbl.find(host_ptr);
        if (it != tbl.end()) {
            return it->second.dev_ptr;
        }
    }
    void* dptr = nullptr;
    if (cudaHostGetDevicePointer(&dptr, host_ptr, 0) == cudaSuccess) {
        return dptr;
    }
    return nullptr;
}

ds41::comm::RingAllocBackend cuda_pinned_mapped_backend(void* host_ptr) {
    if (!host_ptr) return ds41::comm::RingAllocBackend::NONE;
    std::lock_guard<std::mutex> lk(cuda_vmm_alloc_map_mtx());
    auto& tbl = cuda_vmm_alloc_map();
    auto it = tbl.find(host_ptr);
    if (it != tbl.end()) return it->second.backend;
    return ds41::comm::RingAllocBackend::CUDA_HOST_MAPPED;
}

void cuda_pinned_free(void* p) {
    if (!p) return;
    ds41::comm::GpuDirectRingAllocation alloc{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(cuda_vmm_alloc_map_mtx());
        auto& tbl = cuda_vmm_alloc_map();
        auto it = tbl.find(p);
        if (it != tbl.end()) {
            alloc = it->second;
            tbl.erase(it);
            found = true;
        }
    }
    if (found) {
        ds41::comm::GpuDirectRingAllocator::free_raw(alloc);
    } else {
        (void)cudaFreeHost(p);
    }
}

template <typename T>
class PinnedHostBuf {
public:
    PinnedHostBuf() = default;
    ~PinnedHostBuf() { free_buf(); }
    PinnedHostBuf(const PinnedHostBuf&) = delete;
    PinnedHostBuf& operator=(const PinnedHostBuf&) = delete;

    bool ensure(size_t count) {
        if (count <= cap_) {
            size_ = count;
            return true;
        }
        free_buf();
        if (count == 0u) return true;
        const size_t bytes = count * sizeof(T);
        void* p = nullptr;
        if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped) == cudaSuccess && p) {
            ptr_ = static_cast<T*>(p);
            is_cuda_pinned_ = true;
            void* dp = nullptr;
            if (cudaHostGetDevicePointer(&dp, p, 0) == cudaSuccess) {
                dev_ptr_ = static_cast<T*>(dp);
            }
        } else {
            if (::posix_memalign(&p, 4096, bytes) != 0 || !p) return false;
            ptr_ = static_cast<T*>(p);
            is_cuda_pinned_ = false;
            dev_ptr_ = nullptr;
        }
        cap_ = count;
        size_ = count;
        return true;
    }

    void free_buf() noexcept {
        if (ptr_) {
            if (is_cuda_pinned_) {
                (void)cudaFreeHost(ptr_);
            } else {
                std::free(ptr_);
            }
            ptr_ = nullptr;
            dev_ptr_ = nullptr;
        }
        cap_ = 0u;
        size_ = 0u;
        is_cuda_pinned_ = false;
    }

    void detach_without_free() noexcept {
        ptr_ = nullptr;
        dev_ptr_ = nullptr;
        cap_ = 0u;
        size_ = 0u;
        is_cuda_pinned_ = false;
    }

    void swap(PinnedHostBuf& o) noexcept {
        std::swap(ptr_, o.ptr_);
        std::swap(dev_ptr_, o.dev_ptr_);
        std::swap(cap_, o.cap_);
        std::swap(size_, o.size_);
        std::swap(is_cuda_pinned_, o.is_cuda_pinned_);
    }

    T*       data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    T*       dev_data() noexcept { return dev_ptr_; }
    size_t   size() const noexcept { return size_; }
    size_t   capacity() const noexcept { return cap_; }
    bool     is_pinned() const noexcept { return is_cuda_pinned_; }

private:
    T*     ptr_ = nullptr;
    T*     dev_ptr_ = nullptr;
    size_t cap_ = 0u;
    size_t size_ = 0u;
    bool   is_cuda_pinned_ = false;
};

// Persistent low-latency worker pool (zero per-call thread spawn overhead).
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
        // Wave-9D: On >=16-core hosts (e.g. 20-core GB10), keep HostWorkerPool off the latency-critical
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
        ensure_started();
        const int n_active = std::min<int>(
            total_threads_,
            static_cast<int>(total / min_slice));
        if (n_active <= 1) {
            fn(0u, total);
            return;
        }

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
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!started_) return;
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

private:
    void ensure_started() {
        if (started_) return;
        stopping_ = false;
        workers_.reserve(static_cast<size_t>(total_threads_ - 1));
        for (int wid = 1; wid < total_threads_; ++wid) {
            workers_.emplace_back([this, wid]() { worker_loop(wid); });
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
    bool started_ = false;
    bool stopping_ = false;
    uint64_t gen_ = 0u;
    const std::function<void(size_t, size_t)>* cur_fn_ = nullptr;
    size_t cur_total_ = 0u;
    int cur_active_ = 0;
    std::atomic<int> remaining_{0};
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

// Lightweight live step profiler (active ONLY when DS41_PROFILE_STEP=1; zero overhead otherwise).
struct StepProfileStats {
    bool     enabled = false;
    uint32_t rank    = 0;

    ds41::runtime::DsparkStepProfile draft_profile{};
    double dspark_draft_ms      = 0.0;
    double dspark_cont_ms       = 0.0;
    double spec_snapshot_ms     = 0.0;
    double target_forward_ms    = 0.0;
    double spec_truncate_ms     = 0.0;
    double allreduce_sync_ms    = 0.0;
    double allreduce_d2h_ms     = 0.0;
    double allreduce_roce_ms    = 0.0;
    double allreduce_cpu_add_ms = 0.0;
    double allreduce_h2d_ms     = 0.0;
    double engram_nvme_ms       = 0.0;
    double engram_roce_ms       = 0.0;
    double engram_h2d_ms        = 0.0;
    double engram_l1_nvme_ms    = 0.0;
    double engram_l1_roce_ms    = 0.0;
    double engram_l14_nvme_ms   = 0.0;
    double engram_l14_roce_ms   = 0.0;
    double engram_lock_ms       = 0.0;
    double engram_deq_ms        = 0.0;
    double ctrl_bcast_ms        = 0.0;
    double finish_req_ms        = 0.0;
    double step_total_ms        = 0.0;
    // Pass 27D: Lightweight host/ctrl/compaction breakdown (populated ONLY when DS41_PROFILE_STEP=1)
    double host_plan_ms         = 0.0;
    double host_post_ms         = 0.0;

    uint64_t allreduce_calls     = 0;
    uint64_t engram_draft_hits[2] = {};
    uint64_t engram_cache_hits   = 0;
    uint64_t engram_cache_misses = 0;
    uint64_t finish_req_calls    = 0;
    uint64_t decode_steps        = 0;
    uint64_t decode_m_sum        = 0;
    uint64_t decode_out_sum      = 0;
    uint64_t last_graph_hits     = 0;
    uint64_t last_graph_captures = 0;
    uint64_t last_graph_eager    = 0;
    // Pass 19A: Zero-overhead PB-Cert-BV telemetry (populated ONLY when DS41_PROFILE_STEP=1)
    uint64_t pb_cert_rows        = 0;
    uint64_t pb_fallback_rows    = 0;
    uint32_t pb_skip_reason      = 0;
    // Pass 27D: Control coalescing & pre-draft compaction counters
    uint64_t ctrl_bcast_calls       = 0;
    uint64_t ctrl_trunc_coalesced   = 0;
    uint64_t ctrl_trunc_flushed     = 0;
    uint64_t dspark_slots_compacted = 0;

    static inline double ms_since(std::chrono::steady_clock::time_point t0) noexcept {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    void reset_window() noexcept {
        dspark_draft_ms = 0.0;
        dspark_cont_ms = 0.0;
        draft_profile = {};
        spec_snapshot_ms = 0.0;
        target_forward_ms = 0.0;
        spec_truncate_ms = 0.0;
        allreduce_sync_ms = 0.0;
        allreduce_d2h_ms = 0.0;
        allreduce_roce_ms = 0.0;
        allreduce_cpu_add_ms = 0.0;
        allreduce_h2d_ms = 0.0;
        engram_nvme_ms = 0.0;
        engram_roce_ms = 0.0;
        engram_h2d_ms = 0.0;
        engram_l1_nvme_ms = 0.0;
        engram_l1_roce_ms = 0.0;
        engram_l14_nvme_ms = 0.0;
        engram_l14_roce_ms = 0.0;
        engram_lock_ms = 0.0;
        engram_deq_ms = 0.0;
        ctrl_bcast_ms = 0.0;
        finish_req_ms = 0.0;
        step_total_ms = 0.0;
        host_plan_ms = 0.0;
        host_post_ms = 0.0;
        allreduce_calls = 0;
        engram_draft_hits[0] = engram_draft_hits[1] = 0;
        engram_cache_hits = 0;
        engram_cache_misses = 0;
        finish_req_calls = 0;
        decode_steps = 0;
        decode_m_sum = 0;
        decode_out_sum = 0;
        pb_cert_rows = 0;
        pb_fallback_rows = 0;
        pb_skip_reason = 0;
        ctrl_bcast_calls = 0;
        ctrl_trunc_coalesced = 0;
        ctrl_trunc_flushed = 0;
        dspark_slots_compacted = 0;
    }

    void flush_prefill(int M, double chunk_total_ms, const ds41::runtime::PrefillDiag* diag = nullptr) noexcept {
        if (!enabled) return;
        const uint64_t eng_tot = engram_cache_hits + engram_cache_misses;
        const double hit_pct = eng_tot
            ? (100.0 * static_cast<double>(engram_cache_hits) / static_cast<double>(eng_tot))
            : 0.0;
        if (diag) {
            std::fprintf(stderr,
                "[ds41_prof] rank=%u PREFILL M=%d total=%.2fms (%.0f tok/s) | fwd=%.2f ctrl=%.2f | "
                "ar(n=%llu): sync=%.2f d2h=%.2f roce=%.2f add=%.2f h2d=%.2f | "
                "engram: nvme=%.2f roce=%.2f h2d=%.2f L1_nvme=%.2f L1_roce=%.2f L14_nvme=%.2f L14_roce=%.2f lock_ms=%.2f deq_ms=%.2f hit_pct=%.1f%% | "
                "pp: mode=%d m1_dmr_valid=%d use_skip_h4b=%d Ma=%d Mb=%d pad_rows=%d cdfp16_bands=%d\n",
                rank, M, chunk_total_ms,
                (chunk_total_ms > 0.0) ? (1000.0 * static_cast<double>(M) / chunk_total_ms) : 0.0,
                target_forward_ms, ctrl_bcast_ms,
                static_cast<unsigned long long>(allreduce_calls),
                allreduce_sync_ms, allreduce_d2h_ms, allreduce_roce_ms,
                allreduce_cpu_add_ms, allreduce_h2d_ms,
                engram_nvme_ms, engram_roce_ms, engram_h2d_ms,
                engram_l1_nvme_ms, engram_l1_roce_ms, engram_l14_nvme_ms, engram_l14_roce_ms,
                engram_lock_ms, engram_deq_ms, hit_pct,
                diag->pp_mode, diag->m1_dmr_valid, diag->use_skip_h4b,
                diag->ma, diag->mb, diag->pad_rows, diag->cdfp16_bands);
        } else {
            std::fprintf(stderr,
                "[ds41_prof] rank=%u PREFILL M=%d total=%.2fms (%.0f tok/s) | fwd=%.2f ctrl=%.2f | "
                "ar(n=%llu): sync=%.2f d2h=%.2f roce=%.2f add=%.2f h2d=%.2f | "
                "engram: nvme=%.2f roce=%.2f h2d=%.2f L1_nvme=%.2f L1_roce=%.2f L14_nvme=%.2f L14_roce=%.2f lock_ms=%.2f deq_ms=%.2f hit_pct=%.1f%%\n",
                rank, M, chunk_total_ms,
                (chunk_total_ms > 0.0) ? (1000.0 * static_cast<double>(M) / chunk_total_ms) : 0.0,
                target_forward_ms, ctrl_bcast_ms,
                static_cast<unsigned long long>(allreduce_calls),
                allreduce_sync_ms, allreduce_d2h_ms, allreduce_roce_ms,
                allreduce_cpu_add_ms, allreduce_h2d_ms,
                engram_nvme_ms, engram_roce_ms, engram_h2d_ms,
                engram_l1_nvme_ms, engram_l1_roce_ms, engram_l14_nvme_ms, engram_l14_roce_ms,
                engram_lock_ms, engram_deq_ms, hit_pct);
        }
        reset_window();
    }

    void maybe_flush_decode(const ds41::runtime::DecodeGraphCacheStats* gstats = nullptr) noexcept {
        if (!enabled || decode_steps < 16u) return;
        const double n = static_cast<double>(decode_steps);
        const uint64_t eng_tot = engram_cache_hits + engram_cache_misses;
        const double hit_pct = eng_tot
            ? (100.0 * static_cast<double>(engram_cache_hits) / static_cast<double>(eng_tot))
            : 0.0;
        if (gstats) {
            const uint64_t dh = (gstats->hits >= last_graph_hits)
                ? (gstats->hits - last_graph_hits) : gstats->hits;
            const uint64_t dc = (gstats->captures >= last_graph_captures)
                ? (gstats->captures - last_graph_captures) : gstats->captures;
            const uint64_t de = (gstats->eager_fallbacks >= last_graph_eager)
                ? (gstats->eager_fallbacks - last_graph_eager) : gstats->eager_fallbacks;
            last_graph_hits     = gstats->hits;
            last_graph_captures = gstats->captures;
            last_graph_eager    = gstats->eager_fallbacks;
            const uint64_t dtot = dh + dc + de;
            const auto& ds = draft_profile;
            const double drafts = std::max(1u, ds.hits + ds.captures + ds.eager);
            std::fprintf(stderr,
                "[ds41_prof] rank=%u DECODE(%llust avg, M=%.1f, out=%.2f/st) total=%.2fms | "
                "draft=%.2f snap=%.2f fwd=%.2f trunc=%.2f ctrl=%.2f fin=%.2f(n=%llu) | "
                "ar(n=%.1f): sync=%.2f d2h=%.2f roce=%.2f add=%.2f h2d=%.2f | "
                "graph: ghit=%llu/%llu gcap=%llu geager=%llu gevict_total=%llu gfail_total=%llu | "
                "ds_prep_ms=%.3f ds_body_ms=%.3f ds_head_ms=%.3f ds_roll_ms=%.3f "
                "ds_attn_ms=%.3f ds_moe_ms=%.3f ds_ar_ms=%.3f "
                "ds_ghit=%u ds_gcap=%u ds_geager=%u ds_gfail=%u ds_blk=%.2f ds_B=%.2f ds_K=%.2f "
                "ds_chunks=%u ds_host_steps=%u ds_cont_ms=%.3f | "
                "engram: nvme=%.2f roce=%.2f h2d=%.2f L1_nvme=%.2f L1_roce=%.2f L14_nvme=%.2f L14_roce=%.2f lock_ms=%.2f deq_ms=%.2f hit_pct=%.1f%% | "
                "draft_hits_L1=%.2f draft_hits_L14=%.2f | pbc: cert=%llu fb=%llu skip=%s | "
                "p27d: plan=%.2f post=%.2f ctrl_n=%.1f coal=%llu flush=%llu comp=%llu\n",
                rank, static_cast<unsigned long long>(decode_steps),
                static_cast<double>(decode_m_sum) / n,
                static_cast<double>(decode_out_sum) / n,
                step_total_ms / n,
                dspark_draft_ms / n, spec_snapshot_ms / n, target_forward_ms / n,
                spec_truncate_ms / n, ctrl_bcast_ms / n,
                finish_req_ms / n, static_cast<unsigned long long>(finish_req_calls),
                static_cast<double>(allreduce_calls) / n,
                allreduce_sync_ms / n, allreduce_d2h_ms / n, allreduce_roce_ms / n,
                allreduce_cpu_add_ms / n, allreduce_h2d_ms / n,
                static_cast<unsigned long long>(dh),
                static_cast<unsigned long long>(dtot),
                static_cast<unsigned long long>(dc),
                static_cast<unsigned long long>(de),
                static_cast<unsigned long long>(gstats->evictions),
                static_cast<unsigned long long>(gstats->capture_failures),
                ds.prep_ms / n, ds.body_ms / n, ds.head_ms / n, ds.roll_ms / n,
                ds.attn_ms / n, ds.moe_ms / n, ds.ar_ms / n,
                ds.hits, ds.captures, ds.eager, ds.failures, ds.blk / drafts, ds.batch / drafts,
                ds.depth / drafts, ds.chunks, ds.host_steps, dspark_cont_ms / n,
                engram_nvme_ms / n, engram_roce_ms / n, engram_h2d_ms / n,
                engram_l1_nvme_ms / n, engram_l1_roce_ms / n,
                engram_l14_nvme_ms / n, engram_l14_roce_ms / n,
                engram_lock_ms / n, engram_deq_ms / n, hit_pct,
                engram_draft_hits[0] / n, engram_draft_hits[1] / n,
                static_cast<unsigned long long>(pb_cert_rows),
                static_cast<unsigned long long>(pb_fallback_rows),
                ds41::pb_cert::pb_cert_skip_reason_name(pb_skip_reason),
                host_plan_ms / n, host_post_ms / n,
                static_cast<double>(ctrl_bcast_calls) / n,
                static_cast<unsigned long long>(ctrl_trunc_coalesced),
                static_cast<unsigned long long>(ctrl_trunc_flushed),
                static_cast<unsigned long long>(dspark_slots_compacted));
        } else {
            std::fprintf(stderr,
                "[ds41_prof] rank=%u DECODE(%llust avg, M=%.1f, out=%.2f/st) total=%.2fms | "
                "draft=%.2f snap=%.2f fwd=%.2f trunc=%.2f ctrl=%.2f fin=%.2f(n=%llu) | "
                "ar(n=%.1f): sync=%.2f d2h=%.2f roce=%.2f add=%.2f h2d=%.2f | "
                "engram: nvme=%.2f roce=%.2f h2d=%.2f L1_nvme=%.2f L1_roce=%.2f L14_nvme=%.2f L14_roce=%.2f lock_ms=%.2f deq_ms=%.2f hit_pct=%.1f%% | "
                "draft_hits_L1=%.2f draft_hits_L14=%.2f | pbc: cert=%llu fb=%llu skip=%s | "
                "p27d: plan=%.2f post=%.2f ctrl_n=%.1f coal=%llu flush=%llu comp=%llu\n",
                rank, static_cast<unsigned long long>(decode_steps),
                static_cast<double>(decode_m_sum) / n,
                static_cast<double>(decode_out_sum) / n,
                step_total_ms / n,
                dspark_draft_ms / n, spec_snapshot_ms / n, target_forward_ms / n,
                spec_truncate_ms / n, ctrl_bcast_ms / n,
                finish_req_ms / n, static_cast<unsigned long long>(finish_req_calls),
                static_cast<double>(allreduce_calls) / n,
                allreduce_sync_ms / n, allreduce_d2h_ms / n, allreduce_roce_ms / n,
                allreduce_cpu_add_ms / n, allreduce_h2d_ms / n,
                engram_nvme_ms / n, engram_roce_ms / n, engram_h2d_ms / n,
                engram_l1_nvme_ms / n, engram_l1_roce_ms / n,
                engram_l14_nvme_ms / n, engram_l14_roce_ms / n,
                engram_lock_ms / n, engram_deq_ms / n, hit_pct,
                engram_draft_hits[0] / n, engram_draft_hits[1] / n,
                static_cast<unsigned long long>(pb_cert_rows),
                static_cast<unsigned long long>(pb_fallback_rows),
                ds41::pb_cert::pb_cert_skip_reason_name(pb_skip_reason),
                host_plan_ms / n, host_post_ms / n,
                static_cast<double>(ctrl_bcast_calls) / n,
                static_cast<unsigned long long>(ctrl_trunc_coalesced),
                static_cast<unsigned long long>(ctrl_trunc_flushed),
                static_cast<unsigned long long>(dspark_slots_compacted));
        }
        reset_window();
    }
};

// ============================================================================
// Bringup Padded Row Guard Kernel (used only in no-pack GpuWorkspace fallback)
// ============================================================================
__global__ void ds41_bound_padded_rows_kernel(
    float* __restrict__ out,
    const int32_t* __restrict__ d_active_m,
    int bucket_m,
    int H
) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= bucket_m) return;
    const int active_m = d_active_m ? static_cast<int>(*d_active_m) : 0;
    if (row < active_m) return;
    float* dst = out + static_cast<size_t>(row) * static_cast<size_t>(H);
    for (int h = static_cast<int>(threadIdx.x); h < H; h += static_cast<int>(blockDim.x)) {
        dst[h] = 0.0f;
    }
}

