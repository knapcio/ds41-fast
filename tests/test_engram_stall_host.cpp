// Host test for DS41_ENGRAM_KEEPALIVE_ROTATE and DS41_ENGRAM_STALL_LOG: page rotation, keepalive
// timing, decode passes per response, and the counters behind one log line.
#include "ds41_config.h"
#include "ds41_engram_read_rings.hpp"
#include "ds41_engram_stall_log.hpp"
#include "ds41_engram_uring.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace es = ds41::engram_stall;
namespace eg = ds41::engram;

#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

static_assert(es::kMaxSlotIds == ds41::kMaxSlots);

static void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// Waits until `done` holds. Slow machines get 10 s before the test fails.
template <typename F>
static bool eventually(F&& done) {
    for (int i = 0; i < 10000; ++i) {
        if (done()) return true;
        sleep_ms(1);
    }
    return false;
}

static void rotation_visits_every_page_once() {
    for (uint64_t n = 1; n <= 600; ++n) {
        es::PageRotation r(n);
        CHECK(r.stride() >= 1 && (n == 1 || r.stride() < n));
        std::vector<char> seen(n, 0);
        for (int round = 0; round < 2; ++round) {
            for (uint64_t i = 0; i < n; ++i) {
                const uint64_t p = r.next();
                CHECK(i != 0 || p == 0); // every round starts at page 0
                CHECK(p < n && seen[p] == round);
                ++seen[p];
            }
        }
    }
    // Real shard sizes: neighbouring ticks are far apart and an hour of ticks has no repeat.
    for (uint64_t n : {uint64_t{6399000}, uint64_t{6400000}, uint64_t{6553600}, uint64_t{24903680}}) {
        es::PageRotation r(n);
        std::vector<bool> seen(n, false);
        uint64_t prev = r.next();
        seen[prev] = true;
        for (int i = 1; i < 3600 * 1000 / 7; ++i) {
            const uint64_t p = r.next();
            CHECK(p < n && !seen[p]);
            CHECK((p > prev ? p - prev : prev - p) > n / 3);
            seen[p] = true;
            prev = p;
        }
    }
    CHECK(es::PageRotation(0).next() == 0);
    // No overflow on absurd sizes.
    es::PageRotation big(~uint64_t{0} / 4096u);
    for (int i = 0; i < 1000; ++i) CHECK(big.next() < ~uint64_t{0} / 4096u);
}

static void keepalive_clock() {
    es::KeepaliveClock c;
    auto w = c.take(1000);
    CHECK(w.late_ns == 0 && w.read_ns == 0); // never armed
    c.arm(500);
    w = c.take(400);
    CHECK(w.late_ns == 0); // not due yet
    w = c.take(900);
    CHECK(w.late_ns == 400); // overdue right now
    c.fired(1200);
    c.read_took(80);
    c.arm(2000);
    c.fired(2010);
    c.read_took(30);
    w = c.take(5000);
    CHECK(w.late_ns == 700 && w.read_ns == 80); // the worst of both ticks, and nothing overdue
    w = c.take(6000);
    CHECK(w.late_ns == 0 && w.read_ns == 0); // cleared
    c.arm(7000);
    c.fired(6990); // early is not late
    c.arm(8000);
    c.disarm();
    CHECK(c.take(9000).late_ns == 0);
}

static void keepalive_thread(const std::string& path, uint64_t bytes) {
    {   // Default: always page 0, nothing recorded.
        eg::EngramApstKeepalive ka;
        CHECK(ka.start(path, 5, true));
        for (uint64_t t = 1; t <= 6; ++t) {
            CHECK(eventually([&] { return ka.ticks_completed() >= t; }));
            CHECK(ka.last_offset() == 0);
        }
        ka.stop();
        const auto w = ka.clock().take(es::now_ns());
        CHECK(w.late_ns == 0 && w.read_ns == 0);
        CHECK(ka.read_errors() == 0);
    }
    {   // Rotating: whole pages of the file only, and different ones.
        eg::EngramApstKeepalive ka;
        CHECK(ka.start(path, 5, true, -1, /*rotate=*/true, /*record=*/true));
        std::set<uint64_t> seen;
        CHECK(eventually([&] {
            const uint64_t off = ka.last_offset();
            CHECK(off % eg::kPageBytes == 0 && off + eg::kPageBytes <= bytes);
            seen.insert(off);
            return seen.size() >= 6;
        }));
        CHECK(ka.read_errors() == 0);
        ka.stop();
        CHECK(ka.clock().take(es::now_ns()).read_ns > 0);
        const auto w = ka.clock().take(es::now_ns() + 1000000000ull);
        CHECK(w.late_ns == 0 && w.read_ns == 0); // a stopped keepalive is not overdue

        // Restarting without the switches goes back to page 0.
        CHECK(ka.start(path, 5, true));
        CHECK(eventually([&] { return ka.ticks_completed() >= 3; }));
        CHECK(ka.last_offset() == 0);
        ka.stop();
        CHECK(ka.clock().take(es::now_ns()).read_ns == 0);
    }
    {   // start(), stop() and take() from several threads.
        eg::EngramApstKeepalive ka;
        std::vector<std::thread> ts;
        for (int t = 0; t < 4; ++t) {
            ts.emplace_back([&, t] {
                for (int i = 0; i < 25; ++i) {
                    if ((t + i) & 1) ka.stop();
                    else (void)ka.start(path, 5, true, -1, (i & 2) != 0, (i & 4) != 0);
                    (void)ka.clock().take(es::now_ns());
                    (void)ka.last_offset();
                }
            });
        }
        for (auto& t : ts) t.join();
        ka.stop();
        CHECK(ka.read_errors() == 0);
    }
}

static void slowest_read(const std::string& path) {
    eg::RawUringEngramReader r;
    eg::ReadRings rings;
    eg::ReaderOptions o;
    o.slab_bytes = 256u * 1024u;
    CHECK(r.open(path, o));
    rings.open(path, o, 3, 1);
    std::vector<uint8_t> plain(eg::kPageBytes), timed(eg::kPageBytes);
    auto read = [&](std::vector<uint8_t>& dst) {
        CHECK(r.read_one(8 * eg::kPageBytes, r.slab_slice(0, eg::kPageBytes), eg::kPageBytes));
        std::memcpy(dst.data(), r.slab_data(), dst.size());
    };
    std::atomic<uint64_t> worst{0};
    read(plain);
    CHECK(worst.load() == 0); // off by default
    r.set_slowest_batch_sink(&worst);
    rings.set_slowest_batch_sink(&worst);
    read(timed);
    CHECK(worst.load() > 0 && plain == timed);
    worst = ~uint64_t{0};
    read(timed);
    CHECK(worst.load() == ~uint64_t{0}); // keeps the maximum
    worst = 0;
    r.set_slowest_batch_sink(nullptr);
    read(timed);
    CHECK(worst.load() == 0);
    rings.set_slowest_batch_sink(nullptr);

    // stamp_now() as submit callback, as the store passes it: the time lies within the call. A batch that
    // is rejected before it is submitted leaves no time.
    eg::ReadRequest q{8 * eg::kPageBytes, r.slab_slice(0, eg::kPageBytes), eg::kPageBytes};
    uint64_t at = 0;
    const uint64_t before = es::now_ns();
    CHECK(r.read_batch(&q, 1, eg::ReadMode::Auto, &es::stamp_now, &at));
    CHECK(at >= before && at <= es::now_ns());
    at = 0;
    q.dst_buf = nullptr;
    CHECK(!r.read_batch(&q, 1, eg::ReadMode::Auto, &es::stamp_now, &at) && at == 0);
}

static void steps_per_response() {
    es::ResponseSteps s;
    const int32_t a[] = {3, 3, 3, 3};
    CHECK(s.decode(a, 4).step == -1); // no prefill seen
    s.prefill(a, 4);
    for (int i = 0; i < es::kSteps; ++i) {
        const auto p = s.decode(a, 4); // four rows of one slot are one step
        CHECK(p.step == i && p.slot == 3);
    }
    CHECK(s.decode(a, 4).step == -1);
    CHECK(s.decode(a, 4).step == -1);
    s.prefill(a, 1); // the next response in the same slot
    CHECK(s.decode(a, 4).step == 0);

    // Several responses in one pass: the youngest one names the line, all of them advance.
    const int32_t b[] = {7};
    const int32_t both[] = {3, 3, 7, 7, 3};
    s.prefill(b, 1);
    auto p = s.decode(both, 5);
    CHECK(p.step == 0 && p.slot == 7);
    p = s.decode(a, 4);
    CHECK(p.step == 2 && p.slot == 3);
    p = s.decode(b, 1);
    CHECK(p.step == 1 && p.slot == 7);

    // Slots outside the table are skipped, the last one is not.
    const int32_t odd[] = {-1, es::kMaxSlotIds, es::kMaxSlotIds - 1};
    s.prefill(odd, 3);
    p = s.decode(odd, 3);
    CHECK(p.step == 0 && p.slot == es::kMaxSlotIds - 1);
}

static void recorder() {
    es::KeepaliveClock k;
    es::Recorder r;
    es::Line l;
    const int32_t slots[] = {0, 0, 0};
    CHECK(!r.take(k, 1, l)); // no pass yet

    // Prefill never prints, and what it read does not count towards the first step.
    r.begin_batch(k, 1000);
    r.begin_pass(slots, 3, /*prefill=*/true);
    r.rows_local(900000, 77);
    r.waited(5000000);
    es::store_max(*r.read_sink(), 123456789);
    k.arm(10);
    k.fired(500000);
    CHECK(!r.take(k, 950000, l));

    // Draft phase, then the batch: draft reads belong to the pass that follows.
    r.begin_draft(k, 1000000);
    CHECK(r.draft_start_ns() == 1000000);
    r.draft_read(1000000, 1040000, 4);
    r.draft_read(1500000, 1590000, 3);
    r.draft_read(0, 9999999, 2); // forks: counted, no delay
    r.begin_batch(k, 2000000);
    r.draft_read(1900000, 2010000, 1); // the worker's last draft read may end after the handoff
    k.read_took(95000);
    k.arm(2000000);
    k.fired(2080000);
    r.begin_pass(slots, 3, false);
    r.rows_local(4500000, 12);
    es::store_max(*r.read_sink(), 2400999);
    r.waited(1500000);
    r.waited(1000000);
    CHECK(r.take(k, 5000000, l));
    CHECK(l.step == 0 && l.slot == 0 && l.rows == 3);
    CHECK(l.wait_ms == 2.5 && l.local_ms == 2.5);
    CHECK(l.misses == 12 && l.draft_misses == 10);
    CHECK(l.slowest_read_us == 2400 && l.draft_to_submit_us == 110);
    CHECK(l.keepalive_late_us == 80 && l.keepalive_read_us == 95);
    CHECK(!r.take(k, 5000001, l)); // one line per pass

    // A step without a draft phase or a background batch starts from zero.
    r.begin_pass(slots, 1, false);
    r.rows_local(6000000, 2);
    r.waited(100);
    CHECK(r.take(k, 6100000, l));
    CHECK(l.step == 1 && l.rows == 1 && l.misses == 2 && l.draft_misses == 0);
    CHECK(l.local_ms == 0.0 && l.slowest_read_us == 0 && l.draft_to_submit_us == 0);
    CHECK(l.keepalive_late_us == 0 && l.keepalive_read_us == 0);

    // A read without a submission time is counted, without a delay.
    r.begin_draft(k, 6200000);
    r.draft_read(6200000, 0, 5);
    r.begin_batch(k, 6300000);
    r.begin_pass(slots, 1, false);
    CHECK(r.take(k, 6400000, l));
    CHECK(l.step == 2 && l.draft_misses == 5 && l.draft_to_submit_us == 0);

    // A draft phase whose pass never came must not leak into the next one.
    r.begin_draft(k, 7000000);
    r.draft_read(7000000, 9000000, 50);
    r.begin_draft(k, 10000000);
    r.begin_batch(k, 10000000);
    r.begin_pass(slots, 2, false);
    CHECK(r.take(k, 10000001, l));
    CHECK(l.step == 3 && l.draft_misses == 0 && l.draft_to_submit_us == 0);

    // Past the first 50 steps nothing is printed.
    for (int i = 4; i < es::kSteps; ++i) {
        r.begin_pass(slots, 1, false);
        CHECK(r.take(k, 10000002, l) && l.step == i);
    }
    r.begin_pass(slots, 1, false);
    CHECK(!r.take(k, 10000003, l));
    r.begin_pass(nullptr, 1, false);
    r.begin_pass(slots, 0, true);
    CHECK(!r.take(k, 10000004, l));
}

static void recorder_synchronous_fetch() {
    // DS41_ENGRAM_PREFETCH=0: there are no draft or batch reads in the background. Each layer 1 fetch
    // begins its batch on the engine thread, after begin_pass().
    es::KeepaliveClock k;
    es::Recorder r;
    es::Line l;
    const int32_t slots[] = {2, 2};
    const auto fetch = [&](uint64_t at, uint64_t took, uint64_t misses) {
        r.begin_batch(k, at);
        es::store_max(*r.read_sink(), took / 2);
        r.rows_local(at + took, misses);
        r.waited(took);
    };
    r.begin_pass(slots, 2, /*prefill=*/true);
    for (uint64_t chunk = 0; chunk < 3; ++chunk) {
        fetch(1000000 + chunk * 90000000, 80000000, 4096);
        k.read_took(7000000);
        CHECK(!r.take(k, 85000000 + chunk * 90000000, l));
    }
    // Steps 0 and 1 report their own reads, and local_ms is measured.
    for (int step = 0; step < 2; ++step) {
        const uint64_t at = 500000000 + static_cast<uint64_t>(step) * 50000000;
        r.begin_pass(slots, 2, false);
        fetch(at, 3000000, 6);
        k.read_took(90000);
        CHECK(r.take(k, at + 4000000, l));
        CHECK(l.step == step && l.slot == 2 && l.rows == 2 && l.misses == 6 && l.draft_misses == 0);
        CHECK(l.wait_ms == 3.0 && l.local_ms == 3.0 && l.slowest_read_us == 1500 && l.draft_to_submit_us == 0);
        CHECK(l.keepalive_read_us == 90 && l.keepalive_late_us == 0);
    }
}

static void recorder_threads() {
    // The worker reports while other readers update the sink, as in the store.
    es::KeepaliveClock k;
    es::Recorder r;
    es::Line l;
    const int32_t slot[] = {5};
    r.begin_pass(slot, 1, true);
    for (int step = 0; step < es::kSteps; ++step) {
        r.begin_draft(k, 100);
        r.begin_batch(k, 200);
        std::vector<std::thread> ts;
        for (int t = 1; t <= 3; ++t) {
            ts.emplace_back([&, t] {
                for (int i = 1; i <= 100; ++i) {
                    r.draft_read(100, 100 + static_cast<uint64_t>(t * i) * 1000u, 1);
                    r.rows_local(200 + static_cast<uint64_t>(t * i), 1);
                    es::store_max(*r.read_sink(), static_cast<uint64_t>(t * i) * 1000u);
                }
            });
        }
        for (auto& t : ts) t.join();
        r.begin_pass(slot, 1, false);
        CHECK(r.take(k, 300, l));
        CHECK(l.step == step && l.misses == 300 && l.draft_misses == 300);
        CHECK(l.slowest_read_us == 300 && l.draft_to_submit_us == 300);
    }
}

static void line_format() {
    es::Line l;
    l.step = 3;
    l.slot = 1;
    l.rows = 5;
    l.wait_ms = 6.2144;
    l.local_ms = 5.981;
    l.misses = 12;
    l.draft_misses = 30;
    l.slowest_read_us = 5120;
    l.keepalive_late_us = 80;
    l.keepalive_read_us = 95;
    l.draft_to_submit_us = 140;
    char s[384];
    const int n = es::format_line(s, sizeof(s), 2, l);
    const std::string want =
        "[ds41_engram] rank=2 stall step=3 slot=1 M=5 wait_ms=6.214 local_ms=5.981 misses=12 "
        "draft_misses=30 slowest_read_us=5120 keepalive_late_us=80 keepalive_read_us=95 draft_to_submit_us=140\n";
    CHECK(s == want && n == static_cast<int>(want.size()));
    // The largest values still fit the store's buffer with their newline.
    l.step = l.slot = l.rows = -2147483647;
    l.wait_ms = l.local_ms = 1.8e13; // 2^64 ns
    l.misses = l.draft_misses = l.slowest_read_us = ~uint64_t{0};
    l.keepalive_late_us = l.keepalive_read_us = l.draft_to_submit_us = ~uint64_t{0};
    CHECK(es::format_line(s, sizeof(s), -2147483647, l) < static_cast<int>(sizeof(s)));
}

static void prefill_line() {
    es::PrefillWaits w;
    es::PrefillLine l;
    CHECK(!w.begin_pass(16, false, l)); // nothing before
    w.waited(0, 5000000u);              // a decode pass is not a prefill
    CHECK(!w.begin_pass(32768, true, l));
    w.handover(1000000u);
    w.handover(500000u);
    w.waited(0, 240000000u);
    w.waited(1, 65000000u);
    std::thread a([&] { w.read(0, 200000000u, 390000u, 300000u); });
    std::thread b([&] { w.read(1, 560000000u, 380000u, 290000u); w.read(1, 1000000u, 1u, 1u); });
    a.join();
    b.join();
    CHECK(w.begin_pass(8, false, l));
    CHECK(l.rows == 32768 && l.handover_ns == 1500000u && l.wait_ns[0] == 240000000u && l.wait_ns[1] == 65000000u);
    CHECK(l.read_ns[1] == 561000000u && l.missing[0] == 390000u && l.missing[1] == 380001u && l.pages[1] == 290001u);
    char text[384];
    CHECK(es::format_prefill_line(text, sizeof(text), 0, l) > 0);
    CHECK(std::string(text) == "[ds41_engram] rank=0 prefill M=32768 handover_ms=1.5 wait_ms=240.0,65.0 read_ms=200.0,561.0 "
                               "missing=390000,380001 pages=300000,290001\n");
    CHECK(!w.begin_pass(8, false, l) && l.rows == 0 && l.read_ns[1] == 0u); // printed once
    es::PrefillLine big;
    big.rows = 1 << 30;
    big.handover_ns = ~0ull;
    big.wait_ns = big.read_ns = big.missing = big.pages = {~0ull, ~0ull};
    CHECK(es::format_prefill_line(text, sizeof(text), 3, big) < static_cast<int>(sizeof(text)));
}

int main() {
    char path[] = "/tmp/ds41_engram_stall_XXXXXX";
    const int fd = ::mkstemp(path);
    CHECK(fd >= 0);
    constexpr size_t kPages = 257; // plus a partial page that must never be read
    std::vector<uint8_t> data(kPages * eg::kPageBytes + 100);
    for (size_t i = 0; i < data.size(); ++i) data[i] = static_cast<uint8_t>(i * 31u + (i >> 12));
    CHECK(::write(fd, data.data(), data.size()) == static_cast<ssize_t>(data.size()));
    ::close(fd);

    rotation_visits_every_page_once();
    keepalive_clock();
    keepalive_thread(path, kPages * eg::kPageBytes);
    slowest_read(path);
    steps_per_response();
    recorder();
    recorder_synchronous_fetch();
    recorder_threads();
    line_format();
    prefill_line();
    ::unlink(path);
    std::puts("test_engram_stall_host: OK");
    return 0;
}
