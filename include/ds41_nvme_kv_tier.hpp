#pragma once
// ============================================================================
// include/ds41_nvme_kv_tier.hpp — policy, payload layout, writer thread and parallel verified
// reads of the NVMe prefix-cache tier (DS41_NVME_KV). See docs/running.md and the file format in
// ds41_nvme_kv_store.hpp. Pure C++17, no CUDA: device copies come in through callbacks.
//
// Restore rule: a record is the parked donor restricted to [0, U). It is turned back into a parked
// slot and every later decision (checkpoint gate, resume planner, share, votes) is the existing one.
// ============================================================================

#include "ds41_nvme_kv_store.hpp"
#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <thread>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#endif

namespace ds41::nvme_kv {

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------- settings
struct TierConfig {
    bool enabled = false;
    std::string dir;
    uint64_t file_bytes = 32ULL << 30;
    uint64_t min_free_bytes = 64ULL << 30;
    int64_t delay_ms = 60000;
    int32_t min_tokens = 8192;
    int32_t min_save = 4096;
    double write_mbps = 1000.0;     // engine idle
    double busy_write_mbps = 64.0;  // engine active; 0 = pause
    int64_t deadline_ms = 2500;     // restore, per rank; below the 5 s mesh timeout
    int64_t flush_ms = 4000;        // clean shutdown
    int64_t ttl_s = 168 * 3600;     // since last use; 0 = no limit
    bool verify_device = false;
    int read_threads = 4;

    static TierConfig from_env() {
        TierConfig c;
        auto num = [](const char* name, double def, double lo, double hi) {
            const char* e = std::getenv(name);
            if (!e || !*e) return def;
            char* end = nullptr;
            const double v = std::strtod(e, &end);
            if (end == e || !(v == v)) return def;
            return std::min(hi, std::max(lo, v));
        };
        const char* on = std::getenv("DS41_NVME_KV");
        c.enabled = on && std::strcmp(on, "1") == 0;
        const char* dir = std::getenv("DS41_NVME_KV_DIR");
        const char* home = std::getenv("HOME");
        if (dir && *dir) c.dir = kv_l2::detail::strip_trailing_slashes(dir);
        else if (home && *home) c.dir = std::string(home) + "/.cache/ds41-fast-kv";
        const double gib = 1024.0 * 1024.0 * 1024.0;
        c.file_bytes = static_cast<uint64_t>(num("DS41_NVME_KV_GIB", 32, 1, 4096) * gib);
        c.min_free_bytes = static_cast<uint64_t>(num("DS41_NVME_KV_MIN_FREE_GIB", 64, 0, 65536) * gib);
        c.delay_ms = static_cast<int64_t>(num("DS41_NVME_KV_DELAY_MS", 60000, 0, 86400000));
        c.min_tokens = static_cast<int32_t>(num("DS41_NVME_KV_MIN_TOKENS", 8192, 256, 1 << 20));
        c.min_save = static_cast<int32_t>(num("DS41_NVME_KV_MIN_SAVE", 4096, 0, 1 << 20));
        c.write_mbps = num("DS41_NVME_KV_WRITE_MBPS", 1000, 1, 100000);
        c.busy_write_mbps = num("DS41_NVME_KV_BUSY_WRITE_MBPS", c.busy_write_mbps, 0, 100000);
        c.deadline_ms = static_cast<int64_t>(num("DS41_NVME_KV_DEADLINE_MS", 2500, 50, 4000));
        c.flush_ms = static_cast<int64_t>(num("DS41_NVME_KV_FLUSH_MS", 4000, 0, 60000));
        c.ttl_s = static_cast<int64_t>(num("DS41_NVME_KV_TTL_HOURS", 168, 0, 876000) * 3600);
        c.verify_device = num("DS41_NVME_KV_VERIFY", 0, 0, 1) != 0;
        return c;
    }
};

// ---------------------------------------------------------------------------- token hashes
// Candidate selection and consistency checks only; a hit still needs token equality.
inline constexpr uint64_t kTokenHashSeed = 0x9E3779B97F4A7C15ULL;
inline uint64_t token_hash(uint64_t h, const int32_t* t, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ static_cast<uint32_t>(t[i])) * 0xD6E8FEB86659FD93ULL;
        h ^= h >> 32;
    }
    return h;
}
inline constexpr int32_t kChainStep = prefix_resume::kGranule; // 128 tokens
inline std::vector<uint64_t> token_chain(const int32_t* t, size_t n) {
    std::vector<uint64_t> out;
    out.reserve(n / kChainStep);
    uint64_t h = kTokenHashSeed;
    for (size_t i = 0; i + kChainStep <= n; i += kChainStep) out.push_back(h = token_hash(h, t + i, kChainStep));
    return out;
}
inline int32_t chain_lcp(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) noexcept {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return static_cast<int32_t>(i) * kChainStep;
}
inline uint64_t prefix_hash(const std::vector<uint64_t>& chain, const int32_t* t, int32_t len) noexcept {
    const size_t k = std::min(static_cast<size_t>(len / kChainStep), chain.size());
    const size_t done = k * kChainStep;
    return token_hash(k ? chain[k - 1] : kTokenHashSeed, t + done, static_cast<size_t>(len) - done);
}

// ---------------------------------------------------------------------------- what is reusable
// U: the gate and the planners never read a donor above this length (ckpt 1 and decode-written
// rows are not admitted), so the rest of the slot is not stored.
inline int32_t stored_len(const prefix_resume::Provenance& p, int32_t ckpt0_len, int32_t slot_len) noexcept {
    return std::max(0, std::min(slot_len, std::max({p.relaxed_end, p.strict_end, ckpt0_len})));
}

// Prompt rows still to prefill with one donor, by the engine's own gate and planners.
// `ckpts`: {ckpt_id, seq_len} of checkpoints whose tokens all match the prompt.
inline int32_t rows_left(int32_t level, int32_t prompt_len, int32_t lcp, int32_t donor_len,
                         const std::pair<int32_t, int32_t>* ckpts, size_t n_ckpts, int32_t chunk,
                         const prefix_resume::Provenance& prov, const prefix_resume::DispatchThresholds& th,
                         bool micro_cont_enabled = false) noexcept {
    int32_t best = prompt_len;
    for (size_t i = 0; i < n_ckpts; ++i) {
        const auto g = prefix_resume::checkpoint_gate(
            ckpts[i].first, ckpts[i].second, prompt_len, chunk, prov, th, micro_cont_enabled);
        if (g.allowed()) best = std::min(best, prompt_len - ckpts[i].second);
    }
    prefix_resume::Inputs in{};
    in.lcp = std::min(lcp, donor_len);
    in.prompt_len = prompt_len;
    in.donor_len = donor_len;
    in.chunk = chunk;
    in.prov = prov;
    in.disp = th;
    const auto p = prefix_resume::plan_best(level, in);
    if (p.found) best = std::min(best, p.replay_rows());
    return best;
}

inline prefix_resume::Provenance provenance_of(const RecordMeta& m) noexcept {
    prefix_resume::Provenance p;
    p.strict_end = m.strict_end;
    p.strict_chunk = m.strict_chunk;
    p.strict_frozen = m.strict_frozen != 0;
    p.relaxed_end = m.relaxed_end;
    return p;
}

// ---------------------------------------------------------------------------- payload
// The payload is one byte stream made of memory segments (chain, tokens, snapshot arrays, KV
// pages). The same list drives the copy out (spill) and the copy back (restore).
struct Segment {
    uint64_t off = 0;     // in the stream
    uint8_t* ptr = nullptr;
    size_t   bytes = 0;
    bool     device = false;
};
class SegmentList {
public:
    void add(void* p, size_t bytes, bool device) {
        if (bytes == 0) return;
        auto* b = static_cast<uint8_t*>(p);
        if (!segs_.empty() && segs_.back().device == device && segs_.back().ptr + segs_.back().bytes == b) {
            segs_.back().bytes += bytes; // physically consecutive pages become one copy
        } else {
            segs_.push_back({total_, b, bytes, device});
        }
        total_ += bytes;
    }
    uint64_t bytes() const noexcept { return total_; }
    size_t count() const noexcept { return segs_.size(); }
    // copy(segment pointer, offset inside [off, off + n), bytes, device) for the overlap.
    template <class Copy>
    bool for_range(uint64_t off, size_t n, Copy&& copy) const {
        const uint64_t end = std::min<uint64_t>(off + n, total_);
        auto it = std::upper_bound(segs_.begin(), segs_.end(), off,
                                   [](uint64_t v, const Segment& s) { return v < s.off; });
        if (it != segs_.begin()) --it;
        for (; it != segs_.end() && it->off < end; ++it) {
            const uint64_t a = std::max(off, it->off), b = std::min<uint64_t>(end, it->off + it->bytes);
            if (a >= b) continue;
            if (!copy(it->ptr + (a - it->off), static_cast<size_t>(a - off), static_cast<size_t>(b - a), it->device)) {
                return false;
            }
        }
        return true;
    }
private:
    std::vector<Segment> segs_;
    uint64_t total_ = 0;
};

// ---------------------------------------------------------------------------- writer thread
// What SpillJob::read reports; `true` and `false` stand for kDone and kFailed.
struct CopyResult {
    enum Kind : uint8_t { kFailed, kDone, kBusy } kind; // kBusy: nothing was copied, the engine needs the drive now
    constexpr CopyResult(bool ok) noexcept : kind(ok ? kDone : kFailed) {}
    constexpr CopyResult(Kind k) noexcept : kind(k) {}
};
struct SpillJob {
    Record rec;
    int32_t slot = -1;
    std::vector<uint64_t> supersede; // dropped once this record is published
    // Copies stream bytes [off, off + n) to dst and returns when they have landed. Runs on the
    // tier thread, never after cancel_slot(slot) returned. It must not wait for the engine, which may be waiting
    // in cancel_slot: it returns kBusy and is called again later.
    std::function<CopyResult(uint64_t off, size_t n, uint8_t* dst)> read;
};

// Shared with the threads, so a thread stuck in a disk syscall can be left behind safely.
class Writer {
public:
    struct Stats { uint64_t spilled = 0, spilled_bytes = 0, cancelled = 0, failed = 0, erased_blocks = 0; };
    // Test hook: called before each durable step; returning false simulates a crash there.
    using CrashHook = std::function<bool(const char* stage, uint32_t block)>;

    // staging: 4 KiB aligned, kBlockBytes, outlives the writer (pinned in the engine).
    void start(std::shared_ptr<Store> store, const TierConfig& cfg, uint8_t* staging,
               std::function<void()> thread_init = {}, CrashHook crash = {},
               std::shared_ptr<std::atomic<bool>> gpu_fault_flag = {}) {
        // Construct local state and thread BEFORE publishing st_/th_ so any allocation or
        // thread-creation exception leaves the Writer cleanly unstarted (never detaching an empty thread).
        auto st = std::make_shared<State>();
        st->store = std::move(store);
        st->cfg = cfg;
        st->staging = staging;
        st->init = std::move(thread_init);
        st->crash = std::move(crash);
        st->gpu_fault = gpu_fault_flag ? std::move(gpu_fault_flag) : std::make_shared<std::atomic<bool>>(false);
        st->activity_ns.store(0);
        std::thread th([s = st] {
            try {
                run(*s);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[ds41_engine] nvme_kv writer exception: %s\n", ex.what());
            } catch (...) {
                std::fprintf(stderr, "[ds41_engine] nvme_kv writer unknown exception\n");
            }
            {
                std::lock_guard<std::mutex> lk(s->mu);
                s->sweeping = false;
                s->housekeeping = false;
                s->cur.reset();
                s->stop = true;
                s->cv.notify_all();
            }
            s->exited.store(true, std::memory_order_release);
        });
        st_ = std::move(st);
        th_ = std::move(th);
    }
    bool running() const noexcept { return st_ != nullptr; }
    bool is_gpu_faulted() const noexcept { return st_ && st_->is_gpu_faulted(); }
    void mark_gpu_faulted() noexcept {
        if (!st_) return;
        st_->gpu_fault->store(true, std::memory_order_release);
        std::lock_guard<std::mutex> lk(st_->mu);
        st_->abort_sweep = true;
        st_->cv.notify_all();
    }
    // Any lockstep work on this rank: writes drop to the busy rate for the next 200 ms.
    void note_activity() noexcept { if (st_) st_->activity_ns.store(now_ns(), std::memory_order_relaxed); }
    // Takes ownership of j.rec's store reservation: if GPU fence was lost or queue push throws,
    // releases j.rec immediately so store blocks/directory entries never leak!
    void submit(SpillJob&& j) {
        if (!st_) return;
        if (st_->is_gpu_faulted()) {
            st_->store->release(j.rec);
            return;
        }
        std::shared_ptr<SpillJob> sp;
        try {
            sp = std::make_shared<SpillJob>(std::move(j));
        } catch (...) {
            st_->store->release(j.rec);
            throw;
        }
        try {
            std::lock_guard<std::mutex> lk(st_->mu);
            if (st_->is_gpu_faulted()) {
                st_->store->release(sp->rec);
                return;
            }
            st_->q.push_back(std::move(sp));
            st_->cv.notify_all();
        } catch (...) {
            if (sp) st_->store->release(sp->rec);
            throw;
        }
    }
    // In the background: clear directory entries of dropped records, write last-use times, and
    // overwrite unreferenced blocks with zeros. Gives way to spill jobs, paced like them.
    void kick() { std::lock_guard<std::mutex> lk(st_->mu); st_->housekeeping = true; st_->cv.notify_all(); }
    // Nothing of kick() left to do (tests and wipe).
    bool swept() const { if (!st_) return true; std::lock_guard<std::mutex> lk(st_->mu); return !st_->housekeeping && !st_->sweeping; }
    // Interrupt the sweep and wait for it; it starts again with the next kick().
    bool halt_sweep(int64_t timeout_ms) {
        if (!st_) return true;
        std::unique_lock<std::mutex> lk(st_->mu);
        st_->housekeeping = false;
        st_->abort_sweep = true;
        st_->cv.notify_all();
        return st_->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return !st_->sweeping; });
    }
    size_t pending() const {
        if (!st_) return 0;
        std::lock_guard<std::mutex> lk(st_->mu);
        return st_->q.size() + (st_->cur ? 1u : 0u);
    }
    // The slot's memory is about to be freed or rewritten. On return no copy from it is running or
    // will run. Waits for at most one block copy. slot < 0: every job.
    // Allocation-free: extracts matching queued jobs in bounded stack batches so eviction under
    // memory pressure can never throw std::bad_alloc.
    void cancel_slot(int32_t slot) noexcept {
        if (!st_) return;
        bool current = false;
        for (;;) {
            std::array<std::shared_ptr<SpillJob>, 64> batch{};
            size_t n_batch = 0u;
            bool more = false;
            {
                std::lock_guard<std::mutex> lk(st_->mu);
                if (st_->q.empty() && !st_->cur) break;
                for (auto it = st_->q.begin(); it != st_->q.end();) {
                    if (slot < 0 || (*it)->slot == slot) {
                        if (n_batch < batch.size()) {
                            batch[n_batch++] = std::move(*it);
                            it = st_->q.erase(it);
                        } else {
                            more = true;
                            break;
                        }
                    } else {
                        ++it;
                    }
                }
                if (st_->cur && (slot < 0 || st_->cur->slot == slot)) {
                    st_->cancel_cur = true;
                    current = true;
                }
                st_->stats.cancelled += n_batch;
                if (n_batch > 0u || current) st_->cv.notify_all();
            }
            for (size_t i = 0u; i < n_batch; ++i) {
                st_->store->release(batch[i]->rec);
                batch[i].reset();
            }
            if (!more) break;
        }
        if (current) std::lock_guard<std::mutex> copy(st_->copy_mu);
    }
    // Restore in progress: hold back writes.
    void pause(bool on) noexcept { if (st_) st_->paused.store(on); }
    // Wait until all submitted jobs ended; `fast` lifts the rate limit. False on timeout.
    bool drain(int64_t timeout_ms, bool fast) {
        if (!st_) return true;
        if (fast) st_->fast.store(true);
        std::unique_lock<std::mutex> lk(st_->mu);
        st_->cv.notify_all();
        const bool ok = st_->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                         [&] { return st_->q.empty() && !st_->cur; });
        if (fast) st_->fast.store(false);
        return ok;
    }
    // Cancel everything and end the thread. False: the thread is stuck in a disk call and was left
    // behind; the staging buffer and the file must then stay untouched.
    bool stop(int64_t timeout_ms = 2000) {
        if (!st_) return true;
        cancel_slot(-1);
        if (!th_.joinable()) {
            st_.reset();
            return true;
        }
        { std::lock_guard<std::mutex> lk(st_->mu); st_->stop = st_->abort_sweep = true; st_->cv.notify_all(); }
        const auto end = Clock::now() + std::chrono::milliseconds(timeout_ms);
        while (!st_->exited.load(std::memory_order_acquire) && Clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const bool ok = st_->exited.load(std::memory_order_acquire);
        if (ok) th_.join(); else { st_->store->leak_fd(); th_.detach(); }
        st_.reset();
        return ok;
    }
    Stats stats() const { if (!st_) return {}; std::lock_guard<std::mutex> lk(st_->mu); return st_->stats; }
    ~Writer() { (void)stop(); }

private:
    struct State {
        std::shared_ptr<Store> store;
        TierConfig cfg;
        uint8_t* staging = nullptr;
        std::function<void()> init;
        CrashHook crash;
        std::mutex mu;      // queue
        std::mutex copy_mu; // held while a block is copied out of slot memory
        std::condition_variable cv;
        std::deque<std::shared_ptr<SpillJob>> q;
        std::shared_ptr<SpillJob> cur;
        bool cancel_cur = false, stop = false, housekeeping = false, sweeping = false, abort_sweep = false;
        std::atomic<bool> exited{false}, paused{false}, fast{false};
        std::shared_ptr<std::atomic<bool>> gpu_fault;
        std::atomic<int64_t> activity_ns{0};
        Stats stats;
        bool is_gpu_faulted() const noexcept {
            return gpu_fault && gpu_fault->load(std::memory_order_acquire);
        }
    };
    enum class End { kDone, kCancelled, kFailed, kCrashed };

    static int64_t now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    }
    static bool cancelled(State& s) { std::lock_guard<std::mutex> lk(s.mu); return s.cancel_cur; }

    // Bytes to write now (after waiting for the rate limit); 0 = `abort` (guarded by mu) was set.
    static size_t pace(State& s, size_t left, Clock::time_point& due, const bool& abort) {
        for (;;) {
            std::unique_lock<std::mutex> lk(s.mu);
            if (abort || s.is_gpu_faulted()) return 0;
            const bool fast = s.fast.load();
            const bool busy = now_ns() - s.activity_ns.load(std::memory_order_relaxed) < 200000000LL;
            const bool hold = s.paused.load() || (busy && !fast && s.cfg.busy_write_mbps <= 0);
            const auto now = Clock::now();
            if (!hold && (fast || now >= due)) {
                const size_t n = std::min<size_t>(left, (busy && !fast) ? (128u << 10) : kBlockBytes);
                const double mbps = busy ? s.cfg.busy_write_mbps : s.cfg.write_mbps;
                if (fast) { due = now; return n; }
                due = std::max(due, now - std::chrono::milliseconds(5)) +
                      std::chrono::nanoseconds(static_cast<int64_t>(static_cast<double>(n) / std::max(0.001, mbps) * 1e3));
                return n;
            }
            s.cv.wait_until(lk, hold ? now + std::chrono::milliseconds(20) : std::min(due, now + std::chrono::milliseconds(100)));
        }
    }

    // A block could not be copied yet: wait without copy_mu, at most 20 ms and as long as writes are held back.
    // False = the job was cancelled (cancel_slot, stop) or the GPU is lost; both end the wait at once.
    static bool wait_busy(State& s) {
        std::unique_lock<std::mutex> lk(s.mu);
        const auto gone = [&] { return s.cancel_cur || s.is_gpu_faulted(); };
        do {
            if (s.cv.wait_for(lk, std::chrono::milliseconds(20), gone)) return false;
        } while (s.paused.load());
        return true;
    }

    static End write_job(State& s, SpillJob& j, bool& published, bool& released) {
        published = false;
        released = false;
        if (s.is_gpu_faulted()) return End::kFailed;
        auto crash = [&](const char* stage, uint32_t b) { return s.crash && !s.crash(stage, b); };
        size_t cleared = 0;
        if (!s.store->flush_clears(&cleared)) return End::kFailed;
        if (s.is_gpu_faulted()) return End::kFailed;
        if (!s.store->mark_dirty(j.rec.blocks)) return End::kFailed;
        if (s.is_gpu_faulted()) return End::kFailed;
        if (!s.store->sync()) return End::kFailed;
        if (crash("cleared", 0)) return End::kCrashed;
        Record& r = j.rec;
        auto due = Clock::now();
        for (uint32_t b = 0; b < r.m.n_blocks; ++b) {
            if (s.is_gpu_faulted()) return End::kFailed;
            const uint64_t off = static_cast<uint64_t>(b) * kBlockBytes;
            const size_t n = static_cast<size_t>(std::min<uint64_t>(kBlockBytes, r.m.payload_bytes - off));
            for (;;) {
                {
                    std::lock_guard<std::mutex> copy(s.copy_mu);
                    if (cancelled(s)) return End::kCancelled; // checked under copy_mu: see cancel_slot
                    if (s.is_gpu_faulted()) return End::kFailed;
                    if (n < kBlockBytes) std::memset(s.staging + n, 0, kBlockBytes - n);
                    const CopyResult got = j.read(off, n, s.staging);
                    if (got.kind == CopyResult::kFailed || s.is_gpu_faulted()) return End::kFailed;
                    if (got.kind == CopyResult::kDone) break;
                }
                if (!wait_busy(s)) return s.is_gpu_faulted() ? End::kFailed : End::kCancelled;
            }
            r.crc[b] = block_crc(s.staging);
            if (crash("data", b)) return End::kCrashed;
            for (size_t done = 0; done < kBlockBytes;) {
                const size_t piece = pace(s, kBlockBytes - done, due, s.cancel_cur);
                if (piece == 0) return s.is_gpu_faulted() ? End::kFailed : End::kCancelled;
                if (s.is_gpu_faulted()) return End::kFailed;
                if (!s.store->write_piece(r.blocks[b], done, s.staging + done, piece)) return End::kFailed;
                done += piece;
            }
        }
        if (s.is_gpu_faulted()) return End::kFailed;
        if (!s.store->sync()) return End::kFailed;
        if (crash("entry", 0)) return End::kCrashed;
        if (s.is_gpu_faulted()) return End::kFailed;
        // Prepare all throwing publication resources BEFORE writing the durable directory entry!
        Store::PublishStage stage;
        s.store->prepare_publish(r, &stage);
        if (s.is_gpu_faulted()) return End::kFailed;
        if (!s.store->write_entry(r)) {
            s.store->release_written_entry(r);
            released = true;
            return End::kFailed;
        }
        if (s.is_gpu_faulted()) {
            s.store->release_written_entry(r);
            released = true;
            return End::kFailed;
        }
        if (!s.store->sync()) {
            s.store->release_written_entry(r);
            released = true;
            return End::kFailed;
        }
        if (s.is_gpu_faulted()) {
            s.store->release_written_entry(r);
            released = true;
            return End::kFailed;
        }
        s.store->publish_prepared(stage); // noexcept, zero allocations!
        published = true;
        if (crash("supersede", 0)) return End::kCrashed;
        try {
            for (uint64_t uid : j.supersede) {
                if (s.is_gpu_faulted()) break;
                if (uid != r.m.uid) (void)s.store->drop(uid);
            }
            if (!s.is_gpu_faulted()) {
                (void)s.store->flush_clears();
                (void)s.store->flush_usage();
            }
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[ds41_engine] nvme_kv post-publish housekeeping exception uid=%016llx: %s\n",
                         static_cast<unsigned long long>(r.m.uid), ex.what());
        } catch (...) {
            std::fprintf(stderr, "[ds41_engine] nvme_kv post-publish housekeeping unknown exception uid=%016llx\n",
                         static_cast<unsigned long long>(r.m.uid));
        }
        return End::kDone;
    }

    // Returns true when done, false when it should go on later (a job came in) or was stopped.
    static bool sweep(State& s) {
        if (s.is_gpu_faulted()) return true;
        auto stopped = [&] {
            if (s.is_gpu_faulted()) return true;
            std::lock_guard<std::mutex> lk(s.mu);
            return s.abort_sweep || !s.q.empty();
        };
        // Entries first: after a crash their blocks are unreferenced and the bitmap still lists them.
        if (!s.store->flush_clears()) return true;
        if (s.is_gpu_faulted()) return true;
        if (!s.store->flush_usage()) return true;
        if (s.is_gpu_faulted()) return true;
        if (!s.store->sync()) return true;
        auto due = Clock::now();
        for (;;) {
            if (s.is_gpu_faulted()) return true;
            // Re-flush and sync any entries dropped concurrently BEFORE erasing the next 64-block batch.
            size_t batch_cleared = 0u;
            if (!s.store->flush_clears(&batch_cleared)) return true;
            if (batch_cleared > 0u) {
                if (s.is_gpu_faulted()) return true;
                if (!s.store->sync()) return true;
            }
            bool clears_pending = false;
            const std::vector<uint32_t> todo = s.store->to_erase(64, &clears_pending);
            if (clears_pending) continue;
            if (todo.empty()) return true;
            if (s.is_gpu_faulted()) return true;
            std::memset(s.staging, 0, kBlockBytes); // this thread's buffer; no job is running
            std::vector<uint32_t> done;
            bool go_on = true;
            for (uint32_t b : todo) {
                if (!(go_on = !stopped())) break;
                size_t at = 0;
                while (at < kBlockBytes) {
                    const size_t n = pace(s, kBlockBytes - at, due, s.abort_sweep);
                    if (n == 0) break;
                    if (s.is_gpu_faulted()) return true;
                    if (!s.store->write_piece(b, at, s.staging + at, n)) return true; // disk error: retried later
                    at += n;
                }
                if (at < kBlockBytes) { go_on = false; break; }
                done.push_back(b);
            }
            if (!done.empty()) {
                if (s.is_gpu_faulted()) return true;
                if (!s.store->sync()) return true;
                if (s.is_gpu_faulted()) return true;
                if (s.crash && !s.crash("erased", 0)) return true;
                if (s.is_gpu_faulted()) return true;
                if (!s.store->mark_erased(done)) return true;
                std::lock_guard<std::mutex> lk(s.mu);
                s.stats.erased_blocks += done.size();
            }
            if (!go_on) return false;
        }
    }

    static void run(State& s) {
#if defined(__linux__)
        (void)::setpriority(PRIO_PROCESS, static_cast<id_t>(::syscall(SYS_gettid)), 15);
#endif
        if (s.init) {
            try {
                s.init();
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[ds41_engine] nvme_kv writer init exception: %s\n", ex.what());
            } catch (...) {
                std::fprintf(stderr, "[ds41_engine] nvme_kv writer init unknown exception\n");
            }
        }
        auto safe_release = [&](const Record& rec) noexcept {
            try { s.store->release(rec); } catch (...) {}
        };
        for (;;) {
            std::shared_ptr<SpillJob> j;
            {
                std::unique_lock<std::mutex> lk(s.mu);
                s.cv.wait(lk, [&] { return s.stop || s.is_gpu_faulted() || s.housekeeping || !s.q.empty(); });
                if (s.stop || s.is_gpu_faulted()) {
                    // On terminal GPU fence loss, immediately release remaining queued reservations
                    // and exit WITHOUT touching s.staging, running more jobs, or sweeping!
                    while (!s.q.empty()) {
                        auto rem = std::move(s.q.front());
                        s.q.pop_front();
                        lk.unlock();
                        safe_release(rem->rec);
                        lk.lock();
                    }
                    s.housekeeping = false;
                    s.cur.reset();
                    s.cv.notify_all();
                    return;
                }
                if (s.q.empty()) {
                    s.housekeeping = s.abort_sweep = false;
                    s.sweeping = true;
                    lk.unlock();
                    bool done = true;
                    try {
                        done = sweep(s);
                    } catch (const std::exception& ex) {
                        std::fprintf(stderr, "[ds41_engine] nvme_kv sweep exception: %s\n", ex.what());
                        done = true;
                    } catch (...) {
                        std::fprintf(stderr, "[ds41_engine] nvme_kv sweep unknown exception\n");
                        done = true;
                    }
                    lk.lock();
                    s.sweeping = false;
                    if (!done && !s.abort_sweep && !s.is_gpu_faulted()) s.housekeeping = true; // after the waiting job
                    s.cv.notify_all();
                    continue;
                }
                j = s.q.front();
                s.q.pop_front();
                s.cur = j;
                s.cancel_cur = false;
            }
            const auto t0 = Clock::now();
            bool published = false;
            bool released = false;
            End e = End::kFailed;
            try {
                e = write_job(s, *j, published, released);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[ds41_engine] nvme_kv spill exception uid=%016llx slot=%d published=%d: %s\n",
                             static_cast<unsigned long long>(j->rec.m.uid), j->slot, published ? 1 : 0, ex.what());
                e = published ? End::kDone : End::kFailed;
            } catch (...) {
                std::fprintf(stderr, "[ds41_engine] nvme_kv spill unknown exception uid=%016llx slot=%d published=%d\n",
                             static_cast<unsigned long long>(j->rec.m.uid), j->slot, published ? 1 : 0);
                e = published ? End::kDone : End::kFailed;
            }
            if (!published && !released && (e == End::kCancelled || e == End::kFailed)) safe_release(j->rec);
            if (s.is_gpu_faulted()) {
                // Immediately stop touching s.staging or scheduling further work!
                std::unique_lock<std::mutex> lk(s.mu);
                s.cur.reset();
                s.housekeeping = false;
                s.abort_sweep = true;
                while (!s.q.empty()) {
                    auto rem = std::move(s.q.front());
                    s.q.pop_front();
                    lk.unlock();
                    safe_release(rem->rec);
                    lk.lock();
                }
                s.cv.notify_all();
                return;
            }
            const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
            if (e != End::kCancelled) {
                std::fprintf(stderr, "[ds41_engine] nvme_kv spill uid=%016llx slot=%d len=%d ckpt=%d MiB=%u sec=%.2f %s\n",
                             static_cast<unsigned long long>(j->rec.m.uid), j->slot, j->rec.m.len, j->rec.m.ckpt_len,
                             j->rec.m.n_blocks, sec, e == End::kDone ? "stored" : "FAILED");
            }
            {
                std::lock_guard<std::mutex> lk(s.mu);
                if (e == End::kDone) { ++s.stats.spilled; s.stats.spilled_bytes += j->rec.m.payload_bytes; }
                else if (e == End::kCancelled) ++s.stats.cancelled;
                else ++s.stats.failed;
                s.cur.reset();
                s.cancel_cur = false;
                s.cv.notify_all();
                if (e == End::kCrashed) { s.stop = true; return; }
            }
        }
    }

    std::shared_ptr<State> st_;
    std::thread th_;
};

// ---------------------------------------------------------------------------- verified reads
// Reads all blocks of a record with a few threads in two alternating windows. Each block is
// CRC-checked before the sink sees it. Gives up at the deadline: a thread stuck in the kernel is
// left behind with its buffers, and the reader refuses further work (dead()).
class Reader {
public:
    static constexpr uint32_t kWindow = 16u; // blocks per half
    static constexpr size_t kStagingBytes = 2u * kWindow * kBlockBytes;

    // staging: kStagingBytes, 4 KiB aligned; must outlive the reader, and forever once dead().
    void start(std::shared_ptr<Store> store, uint8_t* staging, int threads) {
        auto st = std::make_shared<State>();
        st->store = std::move(store);
        const int n = std::max(1, threads);
        std::vector<std::thread> started;
        started.reserve(static_cast<size_t>(n));
        try {
            for (int i = 0; i < n; ++i) {
                started.emplace_back([s = st] {
                    try { run(*s); } catch (...) {}
                    ++s->exited;
                });
            }
        } catch (...) {
            { std::lock_guard<std::mutex> lk(st->mu); st->stop = true; st->cv.notify_all(); }
            for (auto& t : started) if (t.joinable()) t.join();
            throw;
        }
        st_ = std::move(st);
        staging_ = staging;
        th_ = std::move(started);
    }
    bool dead() const noexcept { return dead_; }

    // copy_out(half, first stream offset, bytes, ptr) queues the copy of one verified window;
    // wait_half(half) returns once that window's buffer may be overwritten.
    bool read(const Record& r, Clock::time_point deadline,
              const std::function<bool(int half, uint64_t off, size_t n, const uint8_t* p)>& copy_out,
              const std::function<bool(int half)>& wait_half, std::string* err) {
        auto fail = [&](const char* m) { if (err) *err = m; return false; };
        if (!st_ || dead_) return fail("reader is off");
        const uint32_t n = r.m.n_blocks;
        try {
            bool ok = launch(r, 0, 0);
            for (uint32_t w = 0; w * kWindow < n; ++w) {
                const int half = static_cast<int>(w & 1u);
                if (!wait_window(deadline)) {
                    dead_ = true;
                    st_->store->leak_fd();
                    return fail("deadline exceeded with a read in flight");
                }
                if (st_->io_error.load()) return fail("read error");
                if (st_->bad_crc.load()) return fail("checksum mismatch");
                const bool more = (w + 1u) * kWindow < n;
                if (more && Clock::now() > deadline) return fail("deadline exceeded");
                if (more) {
                    if (!wait_half(half ^ 1)) return fail("device copy failed");
                    ok = ok && launch(r, w + 1u, half ^ 1);
                }
                const uint64_t off = static_cast<uint64_t>(w) * kWindow * kBlockBytes;
                const uint64_t end = std::min<uint64_t>(r.m.payload_bytes, off + kWindow * kBlockBytes);
                if (!copy_out(half, off, static_cast<size_t>(end - off), window(half))) {
                    (void)quiesce(deadline);
                    return fail("device copy failed");
                }
            }
            return (ok && wait_half(0) && wait_half(1)) ? true : fail("device copy failed");
        } catch (...) {
            // Never return with queued/running reads targeting staging_ on host OOM or callback throw!
            (void)quiesce(deadline);
            throw;
        }
    }

    // First 256 KiB of a record, checked (the token hash chain). Any thread, own buffer.
    static bool read_head(const Store& s, const Record& r, uint8_t* buf) {
        if (!s.read_piece(r.blocks[0], 0, buf, kQuarterBytes)) return false;
        return kv_l2::crc32c(buf, kQuarterBytes) == r.crc[0][0];
    }

    bool stop(int64_t timeout_ms = 1000) {
        if (!st_) return true;
        { std::lock_guard<std::mutex> lk(st_->mu); st_->stop = true; st_->cv.notify_all(); }
        const auto end = Clock::now() + std::chrono::milliseconds(timeout_ms);
        while (st_->exited.load() < static_cast<int>(th_.size()) && Clock::now() < end) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        const bool ok = st_->exited.load() == static_cast<int>(th_.size());
        for (auto& t : th_) {
            if (!t.joinable()) continue;
            if (ok) t.join(); else t.detach();
        }
        if (!ok) { dead_ = true; st_->store->leak_fd(); }
        th_.clear();
        st_.reset();
        return ok;
    }
    ~Reader() { (void)stop(); }

private:
    struct Task { uint32_t block; BlockCrc crc; uint8_t* dst; };
    struct State {
        std::shared_ptr<Store> store;
        std::mutex mu;
        std::condition_variable cv, done_cv;
        std::deque<Task> q;
        uint32_t open = 0; // queued or running
        bool stop = false;
        std::atomic<bool> io_error{false}, bad_crc{false};
        std::atomic<int> exited{0};
    };
    uint8_t* window(int half) const noexcept { return staging_ + static_cast<size_t>(half) * kWindow * kBlockBytes; }

    bool launch(const Record& r, uint32_t w, int half) {
        std::lock_guard<std::mutex> lk(st_->mu);
        if (w == 0) { st_->io_error.store(false); st_->bad_crc.store(false); }
        const size_t base_q = st_->q.size();
        const uint32_t base_open = st_->open;
        try {
            for (uint32_t i = 0; i < kWindow && w * kWindow + i < r.m.n_blocks; ++i) {
                const uint32_t b = w * kWindow + i;
                st_->q.push_back({r.blocks[b], r.crc[b], window(half) + static_cast<size_t>(i) * kBlockBytes});
                ++st_->open;
            }
        } catch (...) {
            // Atomic window rollback while holding st_->mu before any worker is notified!
            st_->q.resize(base_q);
            st_->open = base_open;
            throw;
        }
        st_->cv.notify_all();
        return true;
    }
    bool wait_window(Clock::time_point deadline) {
        std::unique_lock<std::mutex> lk(st_->mu);
        return st_->done_cv.wait_until(lk, deadline, [&] { return st_->open == 0; });
    }
    bool quiesce(Clock::time_point deadline) {
        if (wait_window(deadline)) return true;
        dead_ = true;
        st_->store->leak_fd();
        return false;
    }
    static void run(State& s) {
        for (;;) {
            Task t;
            {
                std::unique_lock<std::mutex> lk(s.mu);
                s.cv.wait(lk, [&] { return s.stop || !s.q.empty(); });
                if (s.q.empty()) return;
                t = s.q.front();
                s.q.pop_front();
            }
            if (!s.io_error.load() && !s.bad_crc.load()) {
                if (!s.store->read_piece(t.block, 0, t.dst, kBlockBytes)) s.io_error.store(true);
                else if (block_crc(t.dst) != t.crc) s.bad_crc.store(true);
            }
            std::lock_guard<std::mutex> lk(s.mu);
            if (--s.open == 0) s.done_cv.notify_all();
        }
    }

    std::shared_ptr<State> st_;
    uint8_t* staging_ = nullptr;
    std::vector<std::thread> th_;
    bool dead_ = false;
};

// ---------------------------------------------------------------------------- rank-0 index
// Token hash chains of the stored records, for choosing a candidate without reading the disk.
class Index {
public:
    struct Entry { RecordMeta m; std::vector<uint64_t> chain; };
    void put(const RecordMeta& m, std::vector<uint64_t> chain) { e_[m.uid] = {m, std::move(chain)}; }
    void erase(uint64_t uid) { e_.erase(uid); }
    void clear() { e_.clear(); }
    size_t size() const noexcept { return e_.size(); }
    // Keep only records the store still holds.
    void retain(const std::vector<uint64_t>& uids) {
        for (auto it = e_.begin(); it != e_.end();) {
            if (std::binary_search(uids.begin(), uids.end(), it->first)) ++it; else it = e_.erase(it);
        }
    }
    struct Best { uint64_t uid = 0; int32_t rows = 0; int32_t len = 0; };
    // Record leaving the fewest rows to prefill; ties go to the shorter record.
    Best best(const int32_t* prompt, int32_t prompt_len, const std::vector<uint64_t>& prompt_chain, uint64_t ns,
              int32_t level, int32_t chunk, const prefix_resume::DispatchThresholds& th,
              bool micro_cont_enabled = false) const {
        Best b;
        b.rows = prompt_len;
        for (const auto& kv : e_) {
            const RecordMeta& m = kv.second.m;
            if (m.namespace_id != ns) continue;
            const int32_t lcp = chain_lcp(kv.second.chain, prompt_chain);
            if (lcp <= 0) continue;
            std::pair<int32_t, int32_t> ck{0, m.ckpt_len};
            const bool ck_ok = m.ckpt_len > 0 && m.ckpt_len <= prompt_len && lcp >= m.ckpt_len / kChainStep * kChainStep &&
                               prefix_hash(prompt_chain, prompt, m.ckpt_len) == m.ckpt_hash;
            const int32_t rows = rows_left(
                level, prompt_len, lcp, m.len, &ck, ck_ok ? 1u : 0u, chunk, provenance_of(m), th, micro_cont_enabled);
            if (rows < b.rows || (b.uid != 0 && rows == b.rows && m.len < b.len)) b = {m.uid, rows, m.len};
        }
        return b;
    }
    // Records of the same conversation line as `chain` (one is a prefix of the other): the ones a hit
    // on an in-memory donor of `len` tokens keeps alive.
    std::vector<uint64_t> same_line(const std::vector<uint64_t>& chain, int32_t len, uint64_t ns) const {
        std::vector<uint64_t> out;
        for (const auto& kv : e_) {
            const RecordMeta& m = kv.second.m;
            if (m.namespace_id == ns && chain_lcp(kv.second.chain, chain) >= std::min(m.len, len) / kChainStep * kChainStep) {
                out.push_back(m.uid);
            }
        }
        return out;
    }
    // A stored record already offers everything donor (chain, len, relaxed_end) offers for resumes
    // of the same tokens.
    bool covers(const std::vector<uint64_t>& chain, int32_t len, int32_t relaxed_end, int32_t ckpt_len, uint64_t ns) const {
        for (const auto& kv : e_) {
            const RecordMeta& m = kv.second.m;
            if (m.namespace_id == ns && m.len >= len && m.relaxed_end >= relaxed_end &&
                (m.len > len || m.ckpt_len >= ckpt_len) &&
                chain_lcp(kv.second.chain, chain) >= len / kChainStep * kChainStep) return true;
        }
        return false;
    }
    // Stored records that a new donor makes redundant.
    std::vector<uint64_t> covered_by(const std::vector<uint64_t>& chain, int32_t len, int32_t relaxed_end, uint64_t ns,
                                     size_t max) const {
        std::vector<uint64_t> out;
        for (const auto& kv : e_) {
            const RecordMeta& m = kv.second.m;
            if (out.size() < max && m.namespace_id == ns && m.len <= len && m.relaxed_end <= relaxed_end &&
                chain_lcp(kv.second.chain, chain) >= m.len / kChainStep * kChainStep) out.push_back(m.uid);
        }
        return out;
    }
private:
    std::map<uint64_t, Entry> e_;
};

} // namespace ds41::nvme_kv
