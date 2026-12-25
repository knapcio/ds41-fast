// Split Engram reads must write exactly the bytes of the single reader, or report failure.
#include "ds41_engram_read_rings.hpp"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <unistd.h>

namespace eg = ds41::engram;
static void check(bool ok, const char* m) { if (!ok) throw std::runtime_error(m); }

struct Pool { // one thread per slice, like HostWorkerPool with enough workers
    template <typename Fn> void parallel_for(size_t n, size_t, Fn&& fn) {
        std::vector<std::thread> t;
        for (size_t i = 1; i < n; ++i) t.emplace_back([&fn, i] { fn(i, i + 1); });
        fn(size_t(0), size_t(1));
        for (auto& x : t) x.join();
    }
};

int main() try {
    check(eg::parse_read_rings(nullptr) == 4 && eg::parse_read_rings("") == 4 && eg::parse_read_rings("x") == 4 &&
          eg::parse_read_rings("2x") == 4 && eg::parse_read_rings("1") == 1 && eg::parse_read_rings("0") == 1 &&
          eg::parse_read_rings("-3") == 1 && eg::parse_read_rings("99") == 6, "parser");
    check(eg::parse_idle_readers(nullptr) == eg::kIdleReadersDefault && eg::parse_idle_readers("") == eg::kIdleReadersDefault && eg::parse_idle_readers("x") == 0 &&
          eg::parse_idle_readers("1x") == 0 && eg::parse_idle_readers("0") == 0 && eg::parse_idle_readers("2") == 2 &&
          eg::parse_idle_readers("-1") == 0 && eg::parse_idle_readers("9") == 4, "idle parser");
    // Without an idle drive the read still ends in front of layer 14, and nothing waits outside layers 0 to 12.
    for (size_t total : {size_t(1), size_t(7), size_t(96), size_t(394680)}) {
        size_t done = 0;
        for (int layer = 0; layer <= 12; ++layer) {
            while (done < total && !eg::may_wait_for_experts(done, total, layer)) ++done;
            check(done * 12u >= total * static_cast<size_t>(layer), "share of the layer");
            check(layer > 0 || done == 0, "layer 0 leaves the drive to the experts");
        }
        check(done == total, "all rows by layer 12");
        for (int layer : {-1, 13, 14, 39}) check(!eg::may_wait_for_experts(0, total, layer), "never waits here");
    }

    constexpr uint32_t kRow = 264; constexpr size_t kPages = 3000;
    char path[] = "/tmp/ds41_read_rings_XXXXXX"; const int fd = ::mkstemp(path); check(fd >= 0, "tmp");
    std::mt19937_64 rng(1214); std::vector<uint8_t> file(kPages * eg::kPageBytes);
    for (size_t i = 0; i < file.size(); i += 8) { const uint64_t v = rng(); std::memcpy(&file[i], &v, 8); }
    check(::write(fd, file.data(), file.size()) == static_cast<ssize_t>(file.size()), "write"); ::close(fd);

    eg::ReaderOptions o{}; o.use_o_direct = false; o.ring_depth = 64; o.slab_bytes = 1u << 20;
    eg::RawUringEngramReader primary; check(primary.open(path, o), "open");
    Pool pool; int cases = 0;
    for (int world = 1; world <= 4; ++world) for (int rings = 1; rings <= 6; ++rings) {
        eg::ReadRings rr; rr.open(path, o, rings, world); check(rr.size() == rings, "size");
        check(rr.use_for(eg::kReadRingsMinRows) == (rings > 1) && !rr.use_for(eg::kReadRingsMinRows - 1), "threshold");
        for (size_t n : {size_t(1), size_t(5), size_t(4096), size_t(20011)}) for (bool ptrs : {false, true}) {
            std::vector<eg::CoalescedPageTask> t(n); std::vector<uint32_t> slot(n);
            for (size_t i = 0; i < n; ++i) slot[i] = static_cast<uint32_t>(i);
            std::shuffle(slot.begin(), slot.end(), rng);
            for (size_t i = 0; i < n; ++i) t[i] = {(rng() % kPages) * eg::kPageBytes, slot[i], static_cast<uint16_t>(kRow * (rng() % 15)), 0}; // repeated pages included
            const auto before = t;
            std::vector<uint8_t> out((n + 1) * kRow, 0xA5); std::vector<uint8_t*> p(n);
            for (size_t i = 0; i < n; ++i) p[i] = out.data() + (n - 1 - i) * kRow; // any disjoint mapping
            auto lease = primary.acquire_slab_lease(); check(bool(lease), "lease");
            std::mutex mu; size_t calls = 0, whole = 0; bool in_range = true;
            const auto gate = [&](size_t done, size_t total) {
                std::lock_guard<std::mutex> lk(mu); ++calls; whole += done == 0; in_range = in_range && done < total;
            };
            check(rr.run(primary, lease, t, ptrs ? p.data() : nullptr, ptrs ? nullptr : out.data(), n, kRow, 1u, pool, gate), "run");
            std::set<uint64_t> distinct; for (const auto& x : before) distinct.insert(x.page_offset);
            size_t parts = 0; // three and four nodes: every reader reads the pages of its part of the list
            for (size_t i = 0; i < size_t(rings); ++i) {
                std::set<uint64_t> d; for (size_t j = n * i / rings; j < n * (i + 1) / rings; ++j) d.insert(before[j].page_offset);
                parts += d.size();
            }
            check(rr.last_pages() == (world <= 2 ? distinct.size() : parts), "pages read");
            check(world <= 2 || rings == 1 || n < 4096 || parts > distinct.size(), "the two ways differ in this test");
            check(in_range && whole >= 1 && whole <= size_t(rings) && calls * (o.slab_bytes / eg::kPageBytes) >= distinct.size(), "gate");
            check(rr.run(primary, lease, t, ptrs ? p.data() : nullptr, ptrs ? nullptr : out.data(), n, kRow, 1u, pool), "run without gate");
            check(calls <= distinct.size() + size_t(rings) && whole <= size_t(rings), "the gate goes away");
            for (const auto& x : before) {
                const uint8_t* got = ptrs ? p[x.raw_idx] : out.data() + size_t(x.raw_idx) * kRow;
                check(!std::memcmp(got, file.data() + x.page_offset + x.in_page, kRow), "row bytes");
            }
            for (size_t i = n * kRow; i < out.size(); ++i) check(out[i] == 0xA5, "overrun");
            check(t.size() == n && !std::memcmp(t.data(), before.data(), n * sizeof(t[0])), "task list must survive for the fallback");
            // One unreadable page in any slice: report failure, and the caller's single-reader retry stays usable.
            if (n == 4096) for (size_t bad : {size_t(0), n / 2, n - 1}) {
                auto b = t; b[bad].page_offset = (kPages + 7) * eg::kPageBytes;
                check(!rr.run(primary, lease, b, ptrs ? p.data() : nullptr, ptrs ? nullptr : out.data(), n, kRow, 1u, pool), "bad page accepted");
                eg::EngramCoalescingPlan plan; plan.mutable_tasks() = t; std::fill(out.begin(), out.end(), uint8_t(0));
                check(plan.build_from_scratch(primary.max_sqe_bytes(), 1u) &&
                      plan.execute_and_scatter(primary, lease, out.data(), kRow, kRow, eg::ReadMode::Auto, n), "fallback");
                for (const auto& x : before) check(!std::memcmp(out.data() + size_t(x.raw_idx) * kRow, file.data() + x.page_offset + x.in_page, kRow), "fallback bytes");
            }
            ++cases;
        }
    }
    // As on a real rank: only every fourth row (or fewer) is owned, and the engine zero-fills the rest. Those rows
    // must still be zero after a split read, and after a failed split that is repeated on the single reader.
    {
        eg::ReadRings rr; rr.open(path, o, 4, 4); check(rr.size() == 4, "size");
        constexpr size_t kOwned = 5000, kStep = 4, kRows = kOwned * kStep;
        for (bool fail : {false, true}) {
            std::vector<uint8_t> out(kRows * kRow, 0); std::vector<uint8_t*> p(kOwned); std::vector<eg::CoalescedPageTask> t(kOwned);
            for (size_t i = 0; i < kOwned; ++i) {
                p[i] = out.data() + (i * kStep + 3) * kRow;
                t[i] = {(rng() % kPages) * eg::kPageBytes, static_cast<uint32_t>(i), static_cast<uint16_t>(kRow * (rng() % 15)), 0};
            }
            auto lease = primary.acquire_slab_lease(); auto run = t; if (fail) run[kOwned - 1].page_offset = (kPages + 7) * eg::kPageBytes;
            check(rr.run(primary, lease, run, p.data(), nullptr, kOwned, kRow, 1u, pool) == !fail, "sparse run");
            if (fail) {
                eg::EngramCoalescingPlan plan; plan.mutable_tasks() = t;
                check(plan.build_from_scratch(primary.max_sqe_bytes(), 1u) &&
                      plan.execute_and_scatter_ptrs(primary, lease, p.data(), kRow, eg::ReadMode::Auto, kOwned), "sparse fallback");
            }
            for (size_t r = 0; r < kRows; ++r) {
                const uint8_t* got = out.data() + r * kRow;
                if (r % kStep == 3) { const auto& x = t[r / kStep]; check(!std::memcmp(got, file.data() + x.page_offset + x.in_page, kRow), "owned row"); }
                else check(std::all_of(got, got + kRow, [](uint8_t b) { return b == 0; }), "unowned row not zero");
            }
            ++cases;
        }
    }
    eg::ReadRings none; none.open("/nonexistent/shard", o, 4, 1); check(none.size() == 1 && !none.use_for(1u << 20), "missing file must mean one reader");
    ::unlink(path); std::printf("test_engram_read_rings_host PASS (%d cases)\n", cases); return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "FAIL: %s\n", e.what()); return 1; }
