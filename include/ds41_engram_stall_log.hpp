#pragma once
// Host-side helpers for two opt-in Engram switches. Neither changes a token: one moves the page the
// NVMe keepalive reads, the other only measures.
//
// DS41_ENGRAM_KEEPALIVE_ROTATE=1: the keepalive reads a different 4 KiB page of the shard on every
// tick instead of page 0 each time, so the drive cannot answer from its own cache while the flash
// behind it sleeps.
//
// DS41_ENGRAM_STALL_LOG=1: one line per rank for each of the first 50 decode passes of a response,
// saying how long the pass waited for its layer 1 rows and what the reads were doing, and one line per
// prefill pass with everything the engine thread waited for.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <numeric>

namespace ds41::engram_stall {

inline constexpr int kSteps = 50;     // decode passes logged per response
inline constexpr int kMaxSlotIds = 128; // kMaxSlots of ds41_config.h, checked where both are visible

inline uint64_t now_ns() noexcept {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

// For the submit callback of a reader: writes the time into the uint64_t behind `at_ns`.
inline void stamp_now(void* at_ns) noexcept { *static_cast<uint64_t*>(at_ns) = now_ns(); }

inline void store_max(std::atomic<uint64_t>& a, uint64_t v) noexcept {
    uint64_t cur = a.load(std::memory_order_relaxed);
    while (cur < v && !a.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
}

// Order in which a rotating keepalive visits the pages of a file: starts at page 0 and takes steps of
// about 0.618 of the file. The step has no common factor with the page count, so every page is read
// once before any is read again. A 24 GiB shard at one page per 7 ms repeats after about 12 hours.
class PageRotation {
public:
    explicit PageRotation(uint64_t pages) noexcept
        : pages_(std::max<uint64_t>(pages, 1u)), stride_(stride_for(pages_)) {}

    uint64_t next() noexcept {
        const uint64_t p = page_;
        const uint64_t left = pages_ - stride_;
        page_ = page_ >= left ? page_ - left : page_ + stride_;
        return p;
    }
    uint64_t stride() const noexcept { return stride_; }

    static uint64_t stride_for(uint64_t pages) noexcept {
        uint64_t s = std::max<uint64_t>(pages / 1000u * 618u + pages % 1000u * 618u / 1000u, 1u);
        while (std::gcd(s, pages) != 1u) ++s;
        return s;
    }

private:
    uint64_t pages_;
    uint64_t stride_;
    uint64_t page_ = 0u;
};

// How late the keepalive ran and how long its reads took, since the last take().
class KeepaliveClock {
public:
    struct Window {
        uint64_t late_ns = 0u; // latest tick, counting one that is overdue right now
        uint64_t read_ns = 0u; // slowest keepalive read
    };
    // Keepalive thread.
    void arm(uint64_t due_ns) noexcept { due_ns_.store(due_ns, std::memory_order_relaxed); }
    void fired(uint64_t at_ns) noexcept {
        const uint64_t due = due_ns_.load(std::memory_order_relaxed);
        if (at_ns > due) store_max(late_ns_, at_ns - due);
        disarm();
    }
    void disarm() noexcept { due_ns_.store(kNotArmed, std::memory_order_relaxed); }
    void read_took(uint64_t ns) noexcept { store_max(read_ns_, ns); }
    // Any thread.
    Window take(uint64_t at_ns) noexcept {
        const uint64_t due = due_ns_.load(std::memory_order_relaxed);
        Window w;
        w.late_ns = std::max(late_ns_.exchange(0u, std::memory_order_relaxed), at_ns > due ? at_ns - due : 0u);
        w.read_ns = read_ns_.exchange(0u, std::memory_order_relaxed);
        return w;
    }

private:
    static constexpr uint64_t kNotArmed = ~uint64_t{0};
    std::atomic<uint64_t> due_ns_{kNotArmed};
    std::atomic<uint64_t> late_ns_{0u};
    std::atomic<uint64_t> read_ns_{0u};
};

// Counts decode passes per slot since that slot's last prefill pass. A slot that never saw one, or a
// fork that copied another slot's KV, has no count of its own and is not logged as a new response.
class ResponseSteps {
public:
    struct Pass {
        int step = -1; // -1: nothing to log
        int slot = -1;
    };
    ResponseSteps() noexcept { next_.fill(kSteps); }

    void prefill(const int32_t* slots, int rows) noexcept {
        for (int i = 0; i < rows; ++i) {
            if (valid(slots[i])) next_[static_cast<size_t>(slots[i])] = 0;
        }
    }
    // Advances every slot of the pass by one and returns the one that is earliest in its response.
    Pass decode(const int32_t* slots, int rows) noexcept {
        std::array<bool, kMaxSlotIds> seen{};
        Pass best;
        for (int i = 0; i < rows; ++i) {
            if (!valid(slots[i]) || seen[static_cast<size_t>(slots[i])]) continue;
            seen[static_cast<size_t>(slots[i])] = true;
            int& n = next_[static_cast<size_t>(slots[i])];
            if (n >= kSteps) continue;
            if (best.step < 0 || n < best.step) best = {n, slots[i]};
            ++n;
        }
        return best;
    }

private:
    static bool valid(int32_t slot) noexcept { return slot >= 0 && slot < kMaxSlotIds; }
    std::array<int, kMaxSlotIds> next_{};
};

struct Line {
    int      step = 0;
    int      slot = 0;             // the slot `step` belongs to
    int      rows = 0;             // rows of the pass, all slots
    double   wait_ms = 0.0;        // engine thread inside the layer 1 fetch; layer 0 may still run meanwhile
    double   local_ms = 0.0;       // batch start until this rank's own rows are in memory, before the exchange
    uint64_t misses = 0u;          // rows read from NVMe after the draft phase
    uint64_t draft_misses = 0u;    // rows read from NVMe while drafting
    uint64_t slowest_read_us = 0u; // slowest layer 1 read batch, first submit to last completion
    uint64_t keepalive_late_us = 0u;
    uint64_t keepalive_read_us = 0u;
    uint64_t draft_to_submit_us = 0u; // longest time from a drafted token to the submission of its read, upper bound
};

inline int format_line(char* out, size_t cap, int rank, const Line& l) noexcept {
    return std::snprintf(out, cap,
        "[ds41_engram] rank=%d stall step=%d slot=%d M=%d wait_ms=%.3f local_ms=%.3f misses=%llu "
        "draft_misses=%llu slowest_read_us=%llu keepalive_late_us=%llu keepalive_read_us=%llu "
        "draft_to_submit_us=%llu\n",
        rank, l.step, l.slot, l.rows, l.wait_ms, l.local_ms,
        static_cast<unsigned long long>(l.misses), static_cast<unsigned long long>(l.draft_misses),
        static_cast<unsigned long long>(l.slowest_read_us), static_cast<unsigned long long>(l.keepalive_late_us),
        static_cast<unsigned long long>(l.keepalive_read_us), static_cast<unsigned long long>(l.draft_to_submit_us));
}

// Waits of the engine thread for Engram during one prefill pass, index 0 = layer 1, index 1 = layer 14.
struct PrefillLine {
    int                     rows = 0;
    uint64_t                handover_ns = 0u; // until the readers of the pass or chunk before were idle
    std::array<uint64_t, 2> wait_ns{};        // inside the fetch of the rows, while the GPU may still have work
    std::array<uint64_t, 2> read_ns{};        // the reader from the first to the last read
    std::array<uint64_t, 2> missing{};        // table rows that no cache had
    std::array<uint64_t, 2> pages{};          // 4 KiB pages read for them
};

inline int format_prefill_line(char* out, size_t cap, int rank, const PrefillLine& l) noexcept {
    const auto ms = [](uint64_t ns) { return static_cast<double>(ns) * 1e-6; };
    const auto n = [](uint64_t v) { return static_cast<unsigned long long>(v); };
    return std::snprintf(out, cap,
        "[ds41_engram] rank=%d prefill M=%d handover_ms=%.1f wait_ms=%.1f,%.1f read_ms=%.1f,%.1f missing=%llu,%llu "
        "pages=%llu,%llu\n",
        rank, l.rows, ms(l.handover_ns), ms(l.wait_ns[0]), ms(l.wait_ns[1]), ms(l.read_ns[0]), ms(l.read_ns[1]),
        n(l.missing[0]), n(l.missing[1]), n(l.pages[0]), n(l.pages[1]));
}

// Collects the line above. The engine thread calls everything but read(), which runs on the reader of its layer.
class PrefillWaits {
public:
    void handover(uint64_t ns) noexcept { handover_ns_ += ns; }
    void waited(int li, uint64_t ns) noexcept { wait_ns_[static_cast<size_t>(li & 1)] += ns; }
    void read(int li, uint64_t ns, uint64_t missing, uint64_t pages) noexcept {
        Reads& r = reads_[static_cast<size_t>(li & 1)];
        r.ns.fetch_add(ns, std::memory_order_relaxed);
        r.missing.fetch_add(missing, std::memory_order_relaxed);
        r.pages.fetch_add(pages, std::memory_order_relaxed);
    }
    // A forward pass starts. True if the one before was a prefill, whose line is then in `out`.
    bool begin_pass(int rows, bool prefill, PrefillLine& out) noexcept {
        const int before = rows_;
        out = PrefillLine{};
        out.rows = before;
        out.handover_ns = handover_ns_;
        out.wait_ns = wait_ns_;
        for (size_t i = 0u; i < reads_.size(); ++i) {
            out.read_ns[i]  = reads_[i].ns.exchange(0u, std::memory_order_relaxed);
            out.missing[i]  = reads_[i].missing.exchange(0u, std::memory_order_relaxed);
            out.pages[i]    = reads_[i].pages.exchange(0u, std::memory_order_relaxed);
        }
        handover_ns_ = 0u;
        wait_ns_ = {};
        rows_ = prefill ? rows : 0;
        return before > 0;
    }

private:
    struct Reads {
        std::atomic<uint64_t> ns{0u}, missing{0u}, pages{0u};
    };
    int                     rows_ = 0;
    uint64_t                handover_ns_ = 0u;
    std::array<uint64_t, 2> wait_ns_{};
    std::array<Reads, 2>    reads_{};
};

// Collects one line per decode pass. The engine thread calls everything except rows_local() and
// draft_read(), which run on the layer 1 worker, and the read sink, which any reader may update.
class Recorder {
public:
    // A draft phase starts. The workers are idle. Its reads count towards the pass that follows.
    void begin_draft(KeepaliveClock& keepalive, uint64_t at_ns) noexcept {
        clear(keepalive, at_ns);
        drafted_ = true;
        draft_start_ns_ = at_ns;
    }
    // The reads for a whole batch start, straight after a draft phase or without one. In the first
    // case the worker may still be finishing its last draft read, so nothing is cleared. A fetch on the
    // engine thread (DS41_ENGRAM_PREFETCH=0, or no matching batch) starts here too, after begin_pass().
    // Otherwise the first decode pass would report the reads of the prefill before it.
    void begin_batch(KeepaliveClock& keepalive, uint64_t at_ns) noexcept {
        if (!drafted_) clear(keepalive, at_ns);
        drafted_ = false;
        batch_start_ns_ = at_ns;
    }

    uint64_t draft_start_ns() const noexcept { return draft_start_ns_; }
    // A finished draft read of `misses` rows. `drafted_ns` is a time at which the token was not there
    // yet; 0 leaves the delay out. `submitted_ns`: when the drive got the read, from stamp_now().
    void draft_read(uint64_t drafted_ns, uint64_t submitted_ns, uint64_t misses) noexcept {
        draft_misses_.fetch_add(misses, std::memory_order_relaxed);
        if (drafted_ns != 0u && submitted_ns > drafted_ns) store_max(draft_to_submit_ns_, submitted_ns - drafted_ns);
    }
    void rows_local(uint64_t at_ns, uint64_t misses) noexcept {
        misses_.fetch_add(misses, std::memory_order_relaxed);
        if (batch_start_ns_ != 0u && at_ns > batch_start_ns_) store_max(local_ns_, at_ns - batch_start_ns_);
    }
    std::atomic<uint64_t>* read_sink() noexcept { return &slowest_read_ns_; }

    // A forward pass starts.
    void begin_pass(const int32_t* slots, int rows, bool prefill) noexcept {
        pass_ = {};
        wait_ns_ = 0u;
        rows_ = rows;
        if (!slots || rows <= 0) return;
        if (prefill) steps_.prefill(slots, rows);
        else pass_ = steps_.decode(slots, rows);
    }
    void waited(uint64_t ns) noexcept { wait_ns_ += ns; }

    // True once per logged pass, after its layer 1 rows arrived.
    bool take(KeepaliveClock& keepalive, uint64_t at_ns, Line& out) noexcept {
        if (pass_.step < 0) return false;
        const KeepaliveClock::Window k = keepalive.take(at_ns);
        out = Line{};
        out.step = pass_.step;
        out.slot = pass_.slot;
        out.rows = rows_;
        out.wait_ms = static_cast<double>(wait_ns_) * 1e-6;
        out.local_ms = static_cast<double>(local_ns_.load(std::memory_order_relaxed)) * 1e-6;
        out.misses = misses_.load(std::memory_order_relaxed);
        out.draft_misses = draft_misses_.load(std::memory_order_relaxed);
        out.slowest_read_us = slowest_read_ns_.load(std::memory_order_relaxed) / 1000u;
        out.keepalive_late_us = k.late_ns / 1000u;
        out.keepalive_read_us = k.read_ns / 1000u;
        out.draft_to_submit_us = draft_to_submit_ns_.load(std::memory_order_relaxed) / 1000u;
        clear_counters();
        batch_start_ns_ = 0u;
        pass_ = {};
        return true;
    }

private:
    void clear_counters() noexcept {
        for (auto* c : {&misses_, &draft_misses_, &local_ns_, &slowest_read_ns_, &draft_to_submit_ns_}) {
            c->store(0u, std::memory_order_relaxed);
        }
    }
    void clear(KeepaliveClock& keepalive, uint64_t at_ns) noexcept {
        clear_counters();
        (void)keepalive.take(at_ns);
    }

    ResponseSteps steps_;
    ResponseSteps::Pass pass_;
    int      rows_ = 0;
    bool     drafted_ = false;
    uint64_t wait_ns_ = 0u;
    uint64_t draft_start_ns_ = 0u;
    uint64_t batch_start_ns_ = 0u;
    std::atomic<uint64_t> misses_{0u};
    std::atomic<uint64_t> draft_misses_{0u};
    std::atomic<uint64_t> local_ns_{0u};
    std::atomic<uint64_t> slowest_read_ns_{0u};
    std::atomic<uint64_t> draft_to_submit_ns_{0u};
};

} // namespace ds41::engram_stall
