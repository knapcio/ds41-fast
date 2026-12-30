#pragma once
// The host side of ds41_dspark_expert_cache.hpp: a pool of slots for the routed experts of the draft model, and the thread
// that reads a missing expert from rank0.ds41 while the GPU waits for it.
//
//   boot     PackVmmLoader streams all 1,152 expert tensors through absorb() while it checks their SHA-256. The first
//            experts of every layer go into the slots, and every tensor leaves a 64-bit checksum.
//   request  The experts that were not used for the longest time give up their slots, never one of the current call. The
//            tensors are read with O_DIRECT straight into the slots and checked before the GPU may use them.
//   errors   A failed, short or late read, a changed tensor or a stop sets a sticky fault. The GPU stops waiting and the
//            step fails, the same as after a failed read of the main model. Nothing is left out or guessed.
//   end      Every request has one time limit for all it does, so stop() returns soon even if the drive never answers.
//            The memory of a read that is still on its way then stays until the process ends.
//
// The thread needs neither the engine's lock nor a CUDA call. Its lists and its messages have a fixed size, because a
// refused heap request would cost the answer. An exception ends the thread with a fault, not the process. Reads of the
// main model that the GPU waits for go first.

#include "ds41_arm64_wfet.hpp"
#include "ds41_dspark_expert_cache.hpp"
#include "ds41_embed_nvme_cache.hpp"
#include "ds41_engram_uring.hpp"
#include "ds41_pack.h"
#include "ds41_tp2_nvme_uring.hpp"
#include "ds41_vmm_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sys/prctl.h>
#endif

namespace ds41::dspark_expert_cache {

inline constexpr int kAllExperts = kLayers * kExperts; // 384
inline constexpr int kMinSlots   = kExperts;           // one call can ask for every expert of its layer

// ---- Policy ----------------------------------------------------------------------------------------------
struct Decision {
    int         slots = 0;       // 0: every expert stays in memory
    bool        fatal = false;   // the setting cannot be used
    const char* note  = nullptr; // why the answer differs from what the setting says
};

inline constexpr int kDefaultPercent = 50; // one node with experts of the main model on NVMe

// `env` is DS41_TP1_DSPARK_EXPERT_CACHE: how many percent of the draft experts stay in memory.
inline Decision decide(int world_size, bool nvme_offload, const char* env) noexcept {
    long pct = kDefaultPercent;
    bool valid = true;
    if (env_is_explicitly_set(env)) {
        char* end = nullptr;
        pct   = std::strtol(env, &end, 10);
        valid = end != env && *end == '\0' && pct >= 0 && pct <= 100;
    } else if (world_size != 1 || !nvme_offload) {
        return {};
    }
    if (valid && (pct == 0 || pct == 100)) return {};
    if (world_size != 1 || !nvme_offload) {
        return {0, false, "applies to one node that reads experts of the main model from NVMe"};
    }
    if (!valid) return {0, true, "is a percentage from 0 to 100"};
    const int slots = static_cast<int>((kAllExperts * pct + 99) / 100);
    if (slots < kMinSlots) return {0, true, "must be 0 or at least 34, so that all experts of one layer fit"};
    return {slots, false, nullptr};
}

// ---- Reads -----------------------------------------------------------------------------------------------
// Reads that overlap and never make the caller wait. Tests put a drive here that is slow or does not answer.
class ExpertReads {
public:
    enum class State { Pending, Done, Failed };
    static constexpr int kSlots = static_cast<int>(ds41::engram::RawUringEngramReader::kMaxAsyncBatches);

    virtual ~ExpertReads() = default;
    virtual bool     open(const std::string& path) = 0; // false: no such file, or reads would block
    virtual uint64_t file_size() const = 0;
    virtual bool     submit(int slot, uint64_t offset, void* dst, uint32_t bytes) = 0;
    virtual State    poll(int slot) = 0;                // Done and Failed free the slot
    virtual bool     settled() const = 0;               // false: a read that was given up may still write
};

class UringExpertReads final : public ExpertReads {
public:
    bool open(const std::string& path) override {
        ds41::engram::ReaderOptions opts{};
        opts.slab_bytes      = 0u; // reads go straight into the slots
        opts.never_pad       = true; // a padding read that never ends could lose its buffer
        opts.submit_retry_ms = 1000u;
        opts.enforce_o_direct_alignment = true;
        if (!reader_.open(path, opts) || !reader_.supports_async()) return false;
        reader_.reserve_async();
        return true;
    }
    uint64_t file_size() const override { return reader_.file_size(); }
    bool submit(int slot, uint64_t offset, void* dst, uint32_t bytes) override {
        const ds41::engram::ReadRequest req{offset, dst, bytes};
        return reader_.submit_async(static_cast<uint32_t>(slot), &req, 1u);
    }
    State poll(int slot) override {
        using S = ds41::engram::RawUringEngramReader::AsyncState;
        const S st = reader_.poll_async(static_cast<uint32_t>(slot));
        return st == S::Pending ? State::Pending : st == S::Done ? State::Done : State::Failed;
    }
    bool settled() const override { return !reader_.is_ring_poisoned(); }
    bool pads() const noexcept { return reader_.pad_mod8_active(); }

private:
    ds41::engram::RawUringEngramReader reader_;
};

// ---- Store -----------------------------------------------------------------------------------------------
struct Geometry {
    int inter  = ds41::kMoeInterSize;
    int hidden = ds41::kHiddenSize;
    constexpr uint64_t part_bytes() const { return static_cast<uint64_t>(inter) * static_cast<uint64_t>(hidden) / 2u; }
    // A tensor at any offset of the file, read in whole pages
    constexpr uint64_t part_room() const { return (part_bytes() + 2u * kPage - 1u) / kPage * kPage; }
    constexpr uint64_t slot_bytes() const { return part_room() * kParts; }
    static constexpr uint64_t kPage = 4096u;
};

struct Stats {
    uint64_t requests = 0u; // waits of the GPU
    uint64_t experts  = 0u; // experts read
    uint64_t busy_ns  = 0u; // from a request seen to its answer
    uint64_t worst_ns = 0u;
};

class DsparkExpertStore final : public ds41::pack::ExternalTensorSink {
public:
    explicit DsparkExpertStore(Geometry g = Geometry{}, std::unique_ptr<ExpertReads> reads = nullptr)
        : g_(g), reads_(std::move(reads)) {}
    ~DsparkExpertStore() {
        stop();
        if (reads_lost_) (void)reads_.release(); // closing the ring could wait for the drive
        if (reads_lost_ || keep_memory_) {       // the drive or the GPU may still use it
            pool_.quarantine();
            page_mem_.quarantine();
        }
    }
    DsparkExpertStore(const DsparkExpertStore&) = delete;
    DsparkExpertStore& operator=(const DsparkExpertStore&) = delete;

    // For one request, with all its reads and the time it leaves the drive to others. The last submission can add
    // submit_retry_ms (1 s). Less than the GPU waits, so that a drive that does not answer is reported as what it is.
    static constexpr uint32_t kReadLimitMs = 8000u;

    // Before the pack is loaded. False: this node cannot read without blocking, so all experts have to stay in memory.
    bool configure(const std::string& path, int slots, uint32_t read_limit_ms = kReadLimitMs) {
        if (!reads_) reads_ = std::make_unique<UringExpertReads>();
        if (slots < kMinSlots || slots >= kAllExperts || !reads_->open(path)) return false;
        path_     = path;
        slots_    = slots;
        limit_ms_ = read_limit_ms;
        return true;
    }
    int  slots() const noexcept { return slots_; }
    const Geometry& geometry() const noexcept { return g_; }
    uint64_t pool_bytes() const noexcept { return static_cast<uint64_t>(slots_) * g_.slot_bytes(); }

    // ---- boot: called by PackVmmLoader ----
    bool wants(const ds41::pack::TensorEntry& e) const noexcept override {
        int id = 0;
        return slots_ > 0 && !ready_ && parse(e, id);
    }

    // Consecutive bytes of one tensor after the other. They count only once open() has succeeded, which the engine calls
    // after the loader has accepted the SHA-256 of all tensors.
    bool absorb(const ds41::pack::TensorEntry& e, uint64_t off, const uint8_t* src, size_t n) override {
        int id = 0;
        if (slots_ <= 0 || ready_ || !src || !parse(e, id)) return false;
        if (!pool_ && !allocate()) return false;
        if (off == 0u) filled_ = 0u;
        const uint64_t size = g_.part_bytes();
        if (off != filled_ || n > size - off) return false;
        std::memcpy(scratch_.data() + off, src, n);
        filled_ += n;
        if (filled_ < size) return true;
        Part& p = parts_[static_cast<size_t>(id)];
        if (p.nbytes != 0u) return false; // twice in the pack
        p = {e.data_offset, size, embed_offload::row_checksum(scratch_.data(), scratch_.size())};
        ++absorbed_;
        const int s = slot_of_[static_cast<size_t>(id / kParts)];
        if (s >= 0) std::memcpy(address(s, id), scratch_.data(), scratch_.size());
        return true;
    }

    // The pack has no draft experts, so there is nothing to serve.
    bool empty() const noexcept { return absorbed_ == 0; }
    uint64_t absorbed_bytes() const noexcept { return static_cast<uint64_t>(absorbed_) * g_.part_bytes(); }
    bool ready() const noexcept { return ready_; }

    // After the pack was loaded.
    bool open(std::string* err_out = nullptr) {
        const auto fail = [&](const std::string& why) {
            if (err_out) *err_out = "draft experts: " + why;
            return false;
        };
        if (ready_ || slots_ == 0) return fail("not configured, or open already");
        if (absorbed_ != kAllExperts * kParts) {
            return fail("the pack has " + std::to_string(absorbed_) + " of " + std::to_string(kAllExperts * kParts) + " tensors");
        }
        for (const Part& p : parts_) {
            if (p.offset % kUnit != 0u) return fail("a tensor is not aligned to 256 bytes");
            if (last_page(p) > reads_->file_size()) return fail("'" + path_ + "' ends too early");
        }
        scratch_ = {};
        ready_ = true;
        return true;
    }

    // ---- what the GPU side needs ----
    DsparkExpertPage* page() const noexcept { return page_; }
    const uint8_t*    pool() const noexcept { return pool_.bytes_ptr(); }
    // The address of a tensor, null if its expert has no slot. Only before start().
    const uint8_t* resident(int layer, int expert, int part) const noexcept {
        const int x = layer * kExperts + expert;
        const int s = slot_of_[static_cast<size_t>(x)];
        return s < 0 ? nullptr : address(s, x * kParts + part);
    }

    // ---- serving ----
    // Once: a stop is final.
    bool start(ds41::tp2::NvmeArbiter* arbiter) {
        if (!ready_ || started_) return false;
        started_ = true;
        arbiter_ = arbiter;
        thread_ = std::thread([this] {
            try {
                run();
            } catch (...) {
                reads_lost_ = true; // some may still be on their way
                fail("the thread that reads them has failed");
            }
        });
        return true;
    }

    // Ends the thread after the request it works on, which has a time limit. A GPU that asks later gets a fault at once.
    void stop() noexcept {
        stop_.store(true, std::memory_order_release);
        if (!thread_.joinable()) return;
        thread_.join();
        latch(kFaultStopped);
    }

    // The GPU state is unknown: wake a waiter now. `keep_memory`: never free what the GPU may still read.
    void abort(bool keep_memory) noexcept {
        if (page_) latch(kFaultStopped);
        keep_memory_ = keep_memory_ || keep_memory;
    }

    // Any fault of either side. After a normal stop() it is set as well.
    uint32_t fault() const noexcept {
        if (!page_) return kFaultNone;
        return __atomic_load_n(&page_->fault, __ATOMIC_ACQUIRE) | __atomic_load_n(&page_->gpu_fault, __ATOMIC_ACQUIRE);
    }

    Stats stats() const noexcept {
        return {n_requests_.load(std::memory_order_relaxed), n_experts_.load(std::memory_order_relaxed),
                busy_ns_.load(std::memory_order_relaxed), worst_ns_.load(std::memory_order_relaxed)};
    }

private:
    struct Part {
        uint64_t offset = 0u; // in the file
        uint64_t nbytes = 0u;
        uint64_t sum    = 0u;
    };
    struct Job {
        int id   = 0; // (layer * kExperts + expert) * kParts + part
        int slot = 0;
    };
    using Clock = std::chrono::steady_clock;

    // "mtp.<layer>.ffn.experts.<expert>.w<1|3|2>.weight" of the usual shape. Anything else stays an ordinary tensor.
    bool parse(const ds41::pack::TensorEntry& e, int& id) const noexcept {
        if (std::strncmp(e.name, "mtp.", 4) != 0 || ::strnlen(e.name, sizeof(e.name)) == sizeof(e.name)) return false;
        int m = -1, x = -1, w = -1, end = -1;
        if (std::sscanf(e.name, "mtp.%d.ffn.experts.%d.w%d.weight%n", &m, &x, &w, &end) != 3 || end < 0 || e.name[end] != '\0' ||
            m < 0 || m >= kLayers || x < 0 || x >= kExperts || w < 1 || w > 3) {
            return false;
        }
        const int part = w == 1 ? 0 : w == 3 ? 1 : 2;
        const uint64_t rows = static_cast<uint64_t>(part == 2 ? g_.hidden : g_.inter);
        const uint64_t cols = static_cast<uint64_t>(part == 2 ? g_.inter : g_.hidden) / 2u;
        id = (m * kExperts + x) * kParts + part;
        return e.dtype == ds41::pack::DTYPE_MXFP4_I8 && e.ndim == 2u && e.shape[0] == rows && e.shape[1] == cols &&
               e.data_nbytes == g_.part_bytes();
    }

    bool allocate() {
        if (!page_mem_.alloc(sizeof(DsparkExpertPage), true) || !pool_.alloc(static_cast<size_t>(pool_bytes()), false)) {
            std::fprintf(stderr, "[ds41_dspark] no memory for %d draft experts (%.1f MiB)\n", slots_,
                         static_cast<double>(pool_bytes()) / 1048576.0);
            return false;
        }
        page_ = reinterpret_cast<DsparkExpertPage*>(page_mem_.data());
        scratch_.resize(static_cast<size_t>(g_.part_bytes()));
        parts_.assign(static_cast<size_t>(kAllExperts * kParts), Part{});
        slot_of_.assign(static_cast<size_t>(kAllExperts), -1);
        owner_.assign(static_cast<size_t>(slots_), -1);
        for (int l = 0, s = 0; l < kLayers; ++l) {
            for (int e = 0; s < slots_ * (l + 1) / kLayers; ++e, ++s) {
                owner_[static_cast<size_t>(s)] = l * kExperts + e;
                slot_of_[static_cast<size_t>(l * kExperts + e)] = s;
            }
        }
        return true;
    }

    // Where a tensor starts inside the pool. Its place in the page is the same as in the file, as O_DIRECT needs it.
    uint64_t place(int slot, int id) const noexcept {
        return static_cast<uint64_t>(slot) * g_.slot_bytes() + static_cast<uint64_t>(id % kParts) * g_.part_room() +
               parts_[static_cast<size_t>(id)].offset % Geometry::kPage;
    }
    uint8_t* address(int slot, int id) const noexcept { return const_cast<uint8_t*>(pool_.bytes_ptr()) + place(slot, id); }
    static uint64_t last_page(const Part& p) noexcept { // end of the last page of a tensor
        return (p.offset + p.nbytes + Geometry::kPage - 1u) / Geometry::kPage * Geometry::kPage;
    }

    void latch(uint32_t f) noexcept {
        __atomic_fetch_or(&page_->fault, f, __ATOMIC_RELEASE);
        ds41::arm64_dsb_sy();
    }
    void fail(const char* why, const char* what = "", const char* then = "") noexcept {
        std::fprintf(stderr, "[ds41_dspark] FATAL: %s%s%s ('%s')\n", why, what, then, path_.c_str());
        latch(kFaultRead);
    }
    struct Name { char text[64]; };
    static Name name(int id) noexcept {
        static constexpr const char* kPart[kParts] = {"w1", "w3", "w2"};
        Name n;
        std::snprintf(n.text, sizeof(n.text), "mtp.%d.ffn.experts.%d.%s.weight", id / kParts / kExperts, id / kParts % kExperts,
                      kPart[id % kParts]);
        return n;
    }

    void run() {
#if defined(__linux__)
        (void)::prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL); // the default makes every short sleep 50 us longer
#endif
        uint64_t served = 0u;
        uint32_t live = 0u;
        Clock::time_point busy_until{};
        while (!stop_.load(std::memory_order_acquire) && fault() == kFaultNone) {
            const uint64_t seq = __atomic_load_n(&page_->req_seq, __ATOMIC_ACQUIRE);
            if (seq != served) {
                if (!serve(seq)) return;
                served = seq;
                continue;
            }
            const uint32_t now_live = __atomic_load_n(&page_->live, __ATOMIC_RELAXED);
            const auto now = Clock::now();
            if (now_live != live) {
                live = now_live;
                busy_until = now + std::chrono::milliseconds(500);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(now < busy_until ? 50 : 1000));
        }
    }

    // Slots for `n` experts of `layer`: the ones not used for the longest time, never one of the current call.
    bool pick_slots(int layer, uint32_t call, int n, int* out) const {
        std::array<std::pair<uint32_t, int>, kAllExperts> age; // calls since the last use, slot
        int used = 0;
        for (int s = 0; s < slots_; ++s) {
            const int x = owner_[static_cast<size_t>(s)];
            const uint32_t last = __atomic_load_n(&page_->last_call[x / kExperts][x % kExperts], __ATOMIC_RELAXED);
            if (x / kExperts == layer && last == call) continue;
            age[static_cast<size_t>(used++)] = {call - last, s};
        }
        if (used < n) return false;
        std::partial_sort(age.begin(), age.begin() + n, age.begin() + used,
                          [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        for (int i = 0; i < n; ++i) out[i] = age[static_cast<size_t>(i)].second;
        return true;
    }

    bool serve(uint64_t seq) {
        const auto t0 = Clock::now();
        const uint32_t call  = page_->call;
        const uint32_t layer = page_->layer;
        std::array<int, kExperts> want{}, slot{};
        int n = 0;
        for (int x = 0; layer < static_cast<uint32_t>(kLayers) && x < kExperts; ++x) {
            if (((page_->miss[x / 64] >> (x % 64)) & 1u) == 0u) continue;
            want[static_cast<size_t>(n++)] = static_cast<int>(layer) * kExperts + x;
        }
        bool known = n > 0;
        for (int i = 0; i < n; ++i) known = known && slot_of_[static_cast<size_t>(want[static_cast<size_t>(i)])] < 0;
        if (!known || !pick_slots(static_cast<int>(layer), call, n, slot.data())) {
            fail("a request of the GPU makes no sense");
            return false;
        }
        std::array<Job, kExperts * kParts> jobs;
        for (int i = 0; i < n * kParts; ++i) {
            jobs[static_cast<size_t>(i)] = {want[static_cast<size_t>(i / kParts)] * kParts + i % kParts, slot[static_cast<size_t>(i / kParts)]};
        }
        if (!read(jobs.data(), n * kParts)) return false;

        std::memset(page_->evict, 0, sizeof(page_->evict));
        for (int i = 0; i < n; ++i) {
            const int s = slot[static_cast<size_t>(i)], x = want[static_cast<size_t>(i)];
            const int old = owner_[static_cast<size_t>(s)];
            page_->evict[old / kExperts][old % kExperts / 64] |= 1ull << (old % kExperts % 64);
            slot_of_[static_cast<size_t>(old)] = -1;
            slot_of_[static_cast<size_t>(x)]   = s;
            owner_[static_cast<size_t>(s)]     = x;
            for (int k = 0; k < kParts; ++k) page_->at[k][x % kExperts] = static_cast<uint32_t>(place(s, x * kParts + k) / kUnit);
        }
        ds41::engram::host_to_gpu_dma_fence();
        __atomic_store_n(&page_->done_seq, seq, __ATOMIC_RELEASE);
        ds41::arm64_dsb_sy();

        const uint64_t ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count());
        n_requests_.fetch_add(1u, std::memory_order_relaxed);
        n_experts_.fetch_add(static_cast<uint64_t>(n), std::memory_order_relaxed);
        busy_ns_.fetch_add(ns, std::memory_order_relaxed);
        if (ns > worst_ns_.load(std::memory_order_relaxed)) worst_ns_.store(ns, std::memory_order_relaxed);
        return true;
    }

    // What the reads on their way have taken from the arbiter. All of it goes back at the end, also after an exception.
    struct Credits {
        ds41::tp2::NvmeArbiter* arbiter;
        uint64_t                room;
        int                     held = 0;
        static constexpr auto   kPrio = ds41::tp2::NvmePriority::P1_W2_L1Engram;
        ~Credits() { while (held > 0) give(); }
        bool take() noexcept {
            if (arbiter && !arbiter->try_acquire_bytes(kPrio, room)) return false;
            ++held;
            return true;
        }
        void give() noexcept {
            if (arbiter) arbiter->release_bytes(kPrio, room);
            --held;
        }
    };

    // Reads and checks `n` jobs. The next tensors are on their way while one is checked. On false a fault is set. A read
    // that is still on its way at the time limit is left alone, and its memory is never used again.
    bool read(const Job* jobs, int n) {
        const auto limit = Clock::now() + std::chrono::milliseconds(limit_ms_);
        Credits    credits{arbiter_, g_.part_room()};
        int  sent = 0, done = 0;
        bool ok = true;
        const auto give_up = [&](const char* why, const char* what, const char* then = "") {
            if (ok) fail(why, what, then);
            ok = false;
        };
        const auto nap = [] { std::this_thread::sleep_for(std::chrono::microseconds(10)); };
        while (done < sent || (ok && sent < n)) {
            if (Clock::now() > limit) {
                const Name what = name(jobs[done].id);
                if (sent > done) give_up("the drive did not deliver ", what.text, " in time");
                else give_up("other reads left no room for ", what.text);
                if (sent > done) reads_lost_ = true;
                break;
            }
            if (ok && sent < n && sent - done < ExpertReads::kSlots) {
                if (credits.take()) {
                    const Job&  j = jobs[sent];
                    const Part& p = parts_[static_cast<size_t>(j.id)];
                    const uint64_t first = p.offset / Geometry::kPage * Geometry::kPage;
                    if (reads_->submit(sent % ExpertReads::kSlots, first, address(j.slot, j.id) - (p.offset - first),
                                       static_cast<uint32_t>(last_page(p) - first))) {
                        ++sent;
                    } else {
                        credits.give();
                        give_up("cannot read ", name(j.id).text);
                    }
                    continue;
                }
                if (done == sent) { // nothing is in flight
                    if (stop_.load(std::memory_order_acquire) || fault() != kFaultNone) {
                        latch(kFaultStopped);
                        return false;
                    }
                    nap();
                    continue;
                }
            }
            const Job& j = jobs[done];
            const auto st = reads_->poll(done % ExpertReads::kSlots);
            if (st == ExpertReads::State::Pending) {
                nap();
                continue;
            }
            credits.give();
            ++done;
            if (st == ExpertReads::State::Failed) {
                give_up("cannot read ", name(j.id).text);
            } else if (ok && embed_offload::row_checksum(address(j.slot, j.id), static_cast<size_t>(g_.part_bytes())) !=
                                 parts_[static_cast<size_t>(j.id)].sum) {
                give_up("", name(j.id).text, " changed since the start");
            }
        }
        if (!reads_->settled()) reads_lost_ = true;
        return ok;
    }

    Geometry                  g_{};
    int                       slots_ = 0;
    uint32_t                  limit_ms_ = kReadLimitMs;
    bool                      ready_ = false;
    bool                      started_ = false;
    bool                      keep_memory_ = false;
    bool                      reads_lost_ = false; // written by the thread, read after it has ended
    int                       absorbed_ = 0; // complete tensors
    uint64_t                  filled_   = 0u;
    std::vector<uint8_t>      scratch_;      // the tensor that the loader streams right now
    std::vector<Part>         parts_;        // [384 * 3]
    std::vector<int>          slot_of_;      // [384], -1: not resident
    std::vector<int>          owner_;        // [slots]
    ds41::tp2::Tp2HostNumaSlab pool_, page_mem_;
    DsparkExpertPage*         page_ = nullptr;
    std::string               path_;
    std::unique_ptr<ExpertReads> reads_;
    ds41::tp2::NvmeArbiter*   arbiter_ = nullptr;
    std::thread               thread_;
    std::atomic<bool>         stop_{false};
    std::atomic<uint64_t>     n_requests_{0u}, n_experts_{0u}, busy_ns_{0u}, worst_ns_{0u};
};

} // namespace ds41::dspark_expert_cache
