#pragma once

// ============================================================================
// include/ds41_tp2_prefill_stream.hpp — the cold experts of a prefill as one stream (one and two nodes)
//
// The two banks of a wave sweep (ds41_tp2_prefill_wave_lm.cuh) are filled and computed one after the other. The drive
// then has nothing to do while the last wave of a layer and the attention of the next one run, and the GPU waits for a
// whole bank before it starts.
//
// Here the slots of both banks are one pool. A thread keeps the drive busy: it reads the experts of the running layer
// in the order in which the waves use them, then those that the next layer will probably use, and takes a slot back
// as soon as the GPU has finished the wave that read it. The sweep asks how many experts have arrived in order and
// makes its waves from those.
//
// Everything here decides when bytes are read, never which bytes the GPU uses: a wave starts only with the experts it
// needs, and the sums keep the order of the expert ids. The two nodes may cut their waves differently.
//
// No CUDA in this header. The runtime passes in how to see that a wave is done.
// ============================================================================

#include "ds41_tp2_compact_slot.hpp"
#include "ds41_tp2_nvme_uring.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace ds41::tp2 {

inline constexpr uint32_t kStreamChunkBytes  = 3u * 1024u * 1024u;  // one request to the drive
inline constexpr uint32_t kStreamWindowBytes = 48u * 1024u * 1024u; // on the drive at a time: 4 ms
static_assert(kStreamWindowBytes / kStreamChunkBytes <= kReadAheadLane);

// How many experts the next wave takes: at most `full`, so that slots come back one part after the other, and at least
// `idle`, unless the layer ends. In between it goes as soon as the GPU has nothing else to do.
struct StreamWaveRule {
    uint32_t full = 32u;
    uint32_t idle = 8u;
};

class PrefillStream {
public:
    struct Slot {
        uint8_t* ptr       = nullptr;
        uint16_t buf_index = 0u;
    };
    struct Config {
        std::vector<Slot> slots;
        uint64_t          slot_bytes = 0ULL; // one expert in the file, raw or compact
        std::function<uint64_t(uint32_t layer, uint16_t eid)> file_offset;
        std::function<bool(uint64_t wave)> wave_done; // has the GPU finished this wave and all before it?
        std::function<void()> on_thread_start;        // CPU affinity
        NvmeArbiter* arbiter = nullptr;
    };
    struct Stats {
        uint64_t read = 0ULL, guessed = 0ULL, guess_used = 0ULL, dropped = 0ULL, evicted = 0ULL;
        uint64_t wait_ns = 0ULL; // the sweep waited with an idle GPU
        uint64_t busy_ns = 0ULL; // reads were on the drive
        uint64_t full_ns = 0ULL; // none were, because every slot was taken
    };

    static constexpr uint32_t kMinSlots = 4u;

    PrefillStream() = default;
    ~PrefillStream() { shutdown(); }
    PrefillStream(const PrefillStream&) = delete;
    PrefillStream& operator=(const PrefillStream&) = delete;

    // `engine` needs a read-ahead lane of kStreamWindowBytes, and nothing else may use its ring while the stream runs.
    bool init(Config cfg, Tp2NvmeUringEngine* engine, bool own_thread = true) {
        shutdown();
        if (!engine || cfg.slots.size() < kMinSlots || cfg.slot_bytes == 0ULL || (cfg.slot_bytes % kPageBytes) != 0ULL ||
            !cfg.file_offset || !cfg.wave_done) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu_);
        cfg_    = std::move(cfg);
        engine_ = engine;
        slots_.assign(cfg_.slots.size(), State{});
        // Later calls need no memory for one layer, so the idle load cannot run out of it with reads open.
        queue_.reserve(2u * kNumExperts);
        needed_.reserve(kNumExperts);
        results_.reserve(kReadAheadLane);
        queue_.clear();
        next_ = 0u;
        cur_ = -1;
        layer_ = -1;
        in_flight_ = 0u;
        launched_ = done_ = 0ULL;
        failed_ = stop_ = fail_next_ = false;
        stats_ = Stats{};
        if (own_thread) thread_ = std::thread([this] { run(); });
        return true;
    }

    void shutdown() noexcept {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        work_.notify_all();
        landed_.notify_all();
        if (thread_.joinable()) thread_.join();
        std::lock_guard<std::mutex> lk(mu_);
        // The ring still writes into the slots until its reads are in.
        if (engine_ && in_flight_ > 0u) {
            results_.clear();
            (void)engine_->collect_read_ahead(results_, /*wait=*/true);
            in_flight_ = 0u;
        }
        set_busy_locked(false);
        engine_ = nullptr;
        slots_.clear();
        failed_ = false; // the next init() of the runtime may leave the stream off
    }

    bool ready() const noexcept { return engine_ != nullptr; }
    bool failed() const noexcept { return failed_.load(std::memory_order_acquire); }
    Stats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }
    uint32_t slot_count() const noexcept { return static_cast<uint32_t>(slots_.size()); }

    // The routing of `layer` is known: `needed` are its cold experts in ascending order. Guesses that were wrong lose
    // their slots.
    void begin_layer(int layer, const std::vector<uint16_t>& needed) {
        std::lock_guard<std::mutex> lk(mu_);
        layer_ = layer;
        if (cfg_.arbiter) cfg_.arbiter->set_prefill_layer(layer);
        needed_ = needed;
        for (size_t i = 0u; i < slots_.size(); ++i) {
            State& s = slots_[i];
            // The slot goes away with its wave. If the same layer runs again, it has to read the expert again.
            if (s.use == Use::Computing && s.wave != kHeld) s.layer = -1;
            if (s.drop || (s.use != Use::Reading && s.use != Use::Ready)) continue;
            const bool keep = s.layer == layer && std::binary_search(needed.begin(), needed.end(), s.eid);
            if (keep && s.guess) ++stats_.guess_used;
            s.guess = false;
            if (!keep) {
                ++stats_.dropped;
                drop_locked(i);
            }
        }
        queue_.clear();
        next_ = 0u;
        for (const uint16_t e : needed) {
            if (find_locked(layer, e) < 0) queue_.push_back({layer, e});
        }
        certain_ = queue_.size();
        wake_locked();
    }

    // Experts that a later layer will probably need, read once those of the running layer are on their way. A few
    // slots stay free for the ones that the guess misses.
    void guess(int layer, const std::vector<uint16_t>& eids) {
        std::lock_guard<std::mutex> lk(mu_);
        for (const uint16_t e : eids) {
            if (find_locked(layer, e) < 0) queue_.push_back({layer, e});
        }
        wake_locked();
    }

    // Waits for the next wave. `at`: how many of `needed` earlier waves have taken. Returns how many this one gets, 0 if
    // the stream has failed. rule.idle and the held slots together have to fit into the pool.
    uint32_t next_wave(size_t at, const StreamWaveRule& rule) {
        std::unique_lock<std::mutex> lk(mu_);
        const uint64_t t0 = steady_now_ns();
        uint64_t idle_since = 0ULL;
        while (true) {
            if (failed_ || stop_ || at >= needed_.size()) return 0u;
            if (!thread_.joinable()) pump_locked(); // host tests
            size_t n = 0u;
            while (at + n < needed_.size() && ready_locked(needed_[at + n])) ++n;
            const bool idle = done_ == launched_;
            if (idle && idle_since == 0ULL) idle_since = steady_now_ns();
            const bool all = at + n == needed_.size();
            if (n > 0u && (all || n >= rule.full || (idle && n >= rule.idle))) {
                if (idle_since != 0ULL) stats_.wait_ns += steady_now_ns() - idle_since;
                return std::min(static_cast<uint32_t>(n), std::max(1u, rule.full));
            }
            if (steady_now_ns() - t0 > kStallNs) {
                failed_ = true;
                return 0u;
            }
            if (thread_.joinable()) landed_.wait_for(lk, std::chrono::microseconds(200));
        }
    }

    // Slot reference of an expert that has arrived, nullptr for any other.
    const uint8_t* slot_ref(int layer, uint16_t eid) const {
        std::lock_guard<std::mutex> lk(mu_);
        const int i = find_locked(layer, eid);
        if (i < 0 || slots_[static_cast<size_t>(i)].use == Use::Reading) return nullptr;
        return make_slot_ref(cfg_.slots[static_cast<size_t>(i)].ptr, ds41::tp::expert_blob_form(cfg_.slot_bytes).compact);
    }

    // The next wave number. The stream asks for a wave with wave_done() only after launched().
    uint64_t next_id() const {
        std::lock_guard<std::mutex> lk(mu_);
        return launched_ + 1ULL;
    }

    // `wave` is on the GPU and reads needed[at, at + n). `record` makes it visible for wave_done(). Experts in `hold`
    // keep their slots until release_hold().
    template <typename Record>
    bool launched(uint64_t wave, size_t at, size_t n, const std::vector<uint16_t>& hold, Record&& record) {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = at; i < at + n; ++i) {
            const int s = find_locked(layer_, needed_[i]);
            if (s < 0) return false;
            State& st = slots_[static_cast<size_t>(s)];
            st.use  = Use::Computing;
            st.wave = std::find(hold.begin(), hold.end(), st.eid) != hold.end() ? kHeld : wave;
        }
        // A held slot whose copy went out with this wave or an earlier one is free after it.
        for (State& st : slots_) {
            if (st.use == Use::Computing && st.wave == kReleased) st.wave = wave;
        }
        if (!record()) {
            failed_ = true; // nothing will ever say that this wave is over: drain() must not wait for it
            landed_.notify_all();
            return false;
        }
        launched_ = wave;
        wake_locked();
        return true;
    }

    // The copy of a held expert is on the GPU. Its slot is free after the next launched() wave.
    void release_hold(int layer, uint16_t eid) {
        std::lock_guard<std::mutex> lk(mu_);
        const int s = find_locked(layer, eid);
        if (s >= 0 && slots_[static_cast<size_t>(s)].wave == kHeld) slots_[static_cast<size_t>(s)].wave = kReleased;
    }

    // The last layer of a prefill is on the GPU. Forgets the guesses that no layer took and waits for their reads: one
    // that fails has to fail this prefill, not the next one. The slots of running waves come back later.
    bool finish_reads() {
        std::unique_lock<std::mutex> lk(mu_);
        if (!engine_) return true;
        queue_.clear();
        next_ = certain_ = 0u;
        for (size_t i = 0u; i < slots_.size(); ++i) {
            if (slots_[i].use == Use::Reading || slots_[i].use == Use::Ready) drop_locked(i);
        }
        const uint64_t t0 = steady_now_ns();
        while (!failed_ && in_flight_ > 0u) {
            if (steady_now_ns() - t0 > kStallNs) failed_ = true;
            else if (thread_.joinable()) landed_.wait_for(lk, std::chrono::microseconds(200));
            else pump_locked();
        }
        return !failed_;
    }

    // Forgets every read and waits until neither the drive nor the GPU uses a slot. Before anything else uses them.
    bool drain() {
        std::unique_lock<std::mutex> lk(mu_);
        if (!engine_) return true;
        queue_.clear();
        next_ = certain_ = 0u;
        needed_.clear();
        layer_ = -1;
        const uint64_t t0 = steady_now_ns();
        while (true) {
            bool used = false;
            for (size_t i = 0u; i < slots_.size(); ++i) {
                State& s = slots_[i];
                if (s.use == Use::Computing && (s.wave == kReleased || s.wave == kHeld)) s.wave = launched_;
                if (s.use == Use::Reading || s.use == Use::Ready) drop_locked(i);
                used = used || s.use != Use::Free;
            }
            if (failed_ || !used) return !failed_;
            if (steady_now_ns() - t0 > kStallNs) {
                failed_ = true;
                return false;
            }
            if (thread_.joinable()) {
                wake_locked();
                landed_.wait_for(lk, std::chrono::microseconds(200));
            } else {
                pump_locked();
            }
        }
    }

    // Empties every slot and takes back a failed read, for reads that no request asked for (DS41_TP2_IDLE_LOAD). The
    // caller has waited for the GPU. Waits for the reads that are still open. False if they do not come back or the ring
    // is faulted: the drive may still write into the slots, and the stream stays failed.
    bool reset() {
        std::lock_guard<std::mutex> lk(mu_);
        if (!engine_) return true;
        while (in_flight_ > 0u) {
            results_.clear();
            if (!engine_->collect_read_ahead(results_, /*wait=*/true) || results_.empty()) break;
            in_flight_ -= std::min(in_flight_, static_cast<uint32_t>(results_.size()));
        }
        if (in_flight_ > 0u || engine_->is_faulted()) {
            failed_ = true;
            return false;
        }
        queue_.clear();
        needed_.clear();
        next_ = certain_ = 0u;
        cur_ = layer_ = -1;
        slots_.assign(slots_.size(), State{});
        done_ = launched_;
        failed_ = fail_next_ = false;
        set_busy_locked(false);
        return true;
    }

    // Test hook: the next request that lands counts as failed.
    void fail_next_read() {
        std::lock_guard<std::mutex> lk(mu_);
        fail_next_ = true;
    }

    // Test hook: reads an expert that no wave takes, and that read counts as failed. Returns once it is on the drive.
    bool start_unused_read_that_fails(int layer, uint16_t eid) {
        std::unique_lock<std::mutex> lk(mu_);
        for (int i = 0; i < 20000 && !failed_; ++i) {
            pump_locked(); // lands and forgets what was there before
            if (in_flight_ == 0u && cur_ < 0 && next_ >= queue_.size() && free_locked() > 0u) {
                queue_.assign(1u, Want{layer, eid});
                next_ = 0u;
                certain_ = 1u; // not held back by the slots that stay free for certain experts
                fail_next_ = true;
                pump_locked();
                wake_locked();
                return in_flight_ > 0u;
            }
            lk.unlock();
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            lk.lock();
        }
        return false;
    }

    // One round of the reader without its thread, for host tests.
    void pump() {
        std::lock_guard<std::mutex> lk(mu_);
        pump_locked();
    }

private:
    enum class Use : uint8_t { Free, Reading, Ready, Computing };
    static constexpr uint64_t kHeld     = ~0ULL;
    static constexpr uint64_t kReleased = ~0ULL - 1ULL;
    static constexpr uint64_t kStallNs  = 20000000000ULL;

    struct State {
        Use      use     = Use::Free;
        bool     drop    = false; // nobody needs it any more, see drop_locked()
        bool     guess   = false;
        int      layer   = -1;
        uint16_t eid     = 0u;
        uint64_t asked   = 0ULL; // bytes sent to the drive
        uint64_t landed  = 0ULL;
        uint64_t wave    = 0ULL;
    };
    struct Want {
        int      layer;
        uint16_t eid;
    };

    // Nobody needs this expert any more. No further request goes out for it. The slot is free once those on the drive
    // have landed, and until then it stays taken.
    void drop_locked(size_t i) noexcept {
        State& s = slots_[i];
        if (cur_ == static_cast<int>(i)) cur_ = -1;
        if (s.landed == s.asked) s = State{};
        else s.drop = true;
    }

    int find_locked(int layer, uint16_t eid) const noexcept {
        for (size_t i = 0u; i < slots_.size(); ++i) {
            const State& s = slots_[i];
            if (s.use != Use::Free && !s.drop && s.eid == eid && s.layer == layer) return static_cast<int>(i);
        }
        return -1;
    }
    bool ready_locked(uint16_t eid) const noexcept {
        const int i = find_locked(layer_, eid);
        return i >= 0 && slots_[static_cast<size_t>(i)].use == Use::Ready;
    }
    uint32_t free_locked() const noexcept {
        return static_cast<uint32_t>(std::count_if(slots_.begin(), slots_.end(), [](const State& s) noexcept { return s.use == Use::Free; }));
    }
    bool busy_locked() const noexcept { return in_flight_ > 0u || cur_ >= 0; }
    // Will a slot come free without the sweep?
    bool slot_coming_locked() const noexcept {
        return std::any_of(slots_.begin(), slots_.end(), [](const State& s) noexcept {
            return (s.use == Use::Computing && s.wave < kReleased) || (s.use == Use::Reading && s.drop);
        });
    }

    void wake_locked() { work_.notify_one(); }
    void set_busy_locked(bool busy) noexcept {
        if (busy != drive_busy_) {
            const uint64_t now = steady_now_ns();
            if (since_ns_ != 0ULL && drive_busy_) stats_.busy_ns += now - since_ns_;
            if (since_ns_ != 0ULL && !drive_busy_ && idle_full_) stats_.full_ns += now - since_ns_;
            since_ns_   = now;
            drive_busy_ = busy;
            idle_full_  = !busy && next_ < queue_.size();
        }
        if (busy == arbiter_busy_ || !cfg_.arbiter) return;
        arbiter_busy_ = busy;
        if (busy) cfg_.arbiter->enter_prefill();
        else      cfg_.arbiter->exit_prefill();
    }

    int take_slot_locked(bool certain) {
        const uint32_t spare = static_cast<uint32_t>(slots_.size()) / 10u;
        if (!certain && free_locked() <= spare) return -1;
        for (size_t i = 0u; i < slots_.size(); ++i) {
            if (slots_[i].use == Use::Free) return static_cast<int>(i);
        }
        if (!certain) return -1;
        // Everything is taken. If no slot comes back by itself, the expert that is needed last goes: the sweep cannot go
        // on without the one we want now.
        if (slot_coming_locked()) return -1;
        int last = -1;
        for (size_t i = 0u; i < slots_.size(); ++i) {
            const State& s = slots_[i];
            if (s.use != Use::Ready) continue;
            const State* b = last < 0 ? nullptr : &slots_[static_cast<size_t>(last)];
            if (!b || (s.layer != layer_) > (b->layer != layer_) || ((s.layer != layer_) == (b->layer != layer_) && s.eid > b->eid)) {
                last = static_cast<int>(i);
            }
        }
        if (last < 0) return -1;
        const State s = slots_[static_cast<size_t>(last)];
        const Want  w = queue_[next_];
        if (s.layer == layer_) {
            if (s.eid < w.eid) return -1; // everything here comes first, enough for a wave
            const auto at = std::lower_bound(queue_.begin() + static_cast<std::ptrdiff_t>(next_),
                                             queue_.begin() + static_cast<std::ptrdiff_t>(certain_), s.eid,
                                             [](const Want& q, uint16_t e) noexcept { return q.eid < e; });
            queue_.insert(at, Want{s.layer, s.eid});
            ++certain_;
        }
        ++stats_.evicted;
        slots_[static_cast<size_t>(last)] = State{};
        return last;
    }

    // Returns true if something happened.
    bool pump_locked() {
        if (failed_ || !engine_) return false;
        bool moved = false;
        results_.clear();
        if (!engine_->collect_read_ahead(results_)) {
            failed_ = true;
            landed_.notify_all();
            return true;
        }
        for (const ReadAheadResult& r : results_) {
            --in_flight_;
            State& s = slots_[r.slot_tag];
            s.landed += r.bytes;
            if (!r.ok || fail_next_) failed_ = true;
            if (s.drop) {
                if (s.landed == s.asked) s = State{};
            } else if (s.landed == cfg_.slot_bytes) {
                ++stats_.read;
                s.use = Use::Ready;
            }
            moved = true;
        }
        const uint64_t before = done_;
        while (done_ < launched_ && cfg_.wave_done(done_ + 1ULL)) ++done_;
        if (done_ != before) {
            for (State& s : slots_) {
                if (s.use == Use::Computing && s.wave <= done_) s = State{};
            }
            moved = true;
        }
        while (!failed_) {
            if (cur_ < 0) {
                while (next_ < queue_.size() && find_locked(queue_[next_].layer, queue_[next_].eid) >= 0) ++next_;
                if (next_ >= queue_.size()) break;
                const bool certain = next_ < certain_;
                const int i = take_slot_locked(certain);
                if (i < 0) break;
                State& s = slots_[static_cast<size_t>(i)];
                s = State{};
                s.use   = Use::Reading;
                s.guess = !certain;
                s.layer = queue_[next_].layer;
                s.eid   = queue_[next_].eid;
                stats_.guessed += certain ? 0u : 1u;
                ++next_;
                cur_ = i;
            }
            State& s = slots_[static_cast<size_t>(cur_)];
            const Slot& to = cfg_.slots[static_cast<size_t>(cur_)];
            ExpertReadOp op{};
            op.file_offset = cfg_.file_offset(static_cast<uint32_t>(s.layer), s.eid) + s.asked;
            op.dst         = to.ptr + s.asked;
            op.byte_len    = static_cast<uint32_t>(std::min<uint64_t>(kStreamChunkBytes, cfg_.slot_bytes - s.asked));
            op.buf_index   = to.buf_index;
            op.slot_tag    = static_cast<uint32_t>(cur_);
            if (!engine_->try_read_ahead(op)) {
                if (engine_->is_faulted()) failed_ = true;
                break;
            }
            ++in_flight_;
            s.asked += op.byte_len;
            if (s.asked == cfg_.slot_bytes) cur_ = -1;
            moved = true;
        }
        set_busy_locked(in_flight_ > 0u);
        if (moved) landed_.notify_all();
        return moved;
    }

    void run() {
        if (cfg_.on_thread_start) cfg_.on_thread_start();
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_) {
            const bool moved = pump_locked();
            if (stop_) break;
            if (failed_ || (!moved && !busy_locked() && done_ == launched_)) {
                work_.wait(lk); // whatever happens next starts with a call of the sweep, and that wakes us
                continue;
            }
            lk.unlock();
            if (moved) cpu_relax();
            else std::this_thread::sleep_for(std::chrono::microseconds(20));
            lk.lock();
        }
    }

    Config                    cfg_{};
    Tp2NvmeUringEngine*       engine_ = nullptr;
    mutable std::mutex        mu_;
    std::condition_variable   work_, landed_;
    std::thread               thread_;
    std::vector<State>        slots_;
    std::vector<Want>         queue_;   // [next_, certain_) of the running layer, guesses behind them
    std::vector<uint16_t>     needed_;
    std::vector<ReadAheadResult> results_;
    size_t                    next_ = 0u, certain_ = 0u;
    int                       cur_ = -1;   // the slot whose requests are not all out yet
    int                       layer_ = -1;
    uint32_t                  in_flight_ = 0u;
    uint64_t                  launched_ = 0ULL, done_ = 0ULL;
    std::atomic<bool>         failed_{false}; // stays set, except for reset(): the runtime reports it as a fault of the offload
    bool                      stop_ = false, fail_next_ = false, arbiter_busy_ = false;
    bool                      drive_busy_ = false, idle_full_ = false; // since since_ns_
    uint64_t                  since_ns_ = 0ULL;
    Stats                     stats_{};
};

} // namespace ds41::tp2
