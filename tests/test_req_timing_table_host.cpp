// Host test for the lock-free ds41::ReqTimingTable used by ds41_engine_request_timing().
// Covers request ids 0 / UINT64_MAX, collisions, invalidation, and concurrent read/write
// tearing on weakly ordered CPUs (ARM64).
#include "ds41_req_timing_table.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

} // namespace

int main() {
    using ds41::ReqTimingTable;
    constexpr uint64_t kSlots = ReqTimingTable::kSlots;
    ReqTimingTable table;
    uint64_t us = 0;

    // An untouched table must not answer for any id, including 0 and UINT64_MAX.
    expect(!table.lookup(0, &us), "untouched lookup(0) must miss");
    expect(!table.lookup(UINT64_MAX, &us), "untouched lookup(UINT64_MAX) must miss");
    expect(!table.lookup(7, &us), "untouched lookup(7) must miss");

    // Id 0 is a normal key, not a sentinel.
    table.publish(0, 11);
    expect(table.lookup(0, &us) && us == 11, "publish/lookup id 0");
    table.invalidate(1);
    expect(table.lookup(0, &us) && us == 11, "invalidate other id leaves id 0");
    table.invalidate(0);
    expect(!table.lookup(0, &us), "invalidate id 0");

    // UINT64_MAX shares slot 4095 with every id congruent modulo kSlots.
    expect(UINT64_MAX % kSlots == kSlots - 1, "UINT64_MAX lands in the last slot");
    table.publish(UINT64_MAX, 22);
    expect(table.lookup(UINT64_MAX, &us) && us == 22, "publish/lookup UINT64_MAX");
    table.publish(4095, 33);
    expect(!table.lookup(UINT64_MAX, &us), "collision overwrites UINT64_MAX");
    expect(table.lookup(4095, &us) && us == 33, "collision stores the new id");
    table.publish(UINT64_MAX, 44);
    table.invalidate(UINT64_MAX);
    expect(!table.lookup(UINT64_MAX, &us), "invalidate UINT64_MAX clears it");
    expect(!table.lookup(4095, &us), "invalidate UINT64_MAX cleared the shared slot");

    // Invalidating a colliding id that is no longer in the slot must not clear its owner.
    table.publish(4095, 55);
    table.invalidate(UINT64_MAX);
    expect(table.lookup(4095, &us) && us == 55, "stale invalidate leaves slot owner");

    // Ordinary collision: old id misses, new id matches, overwrite works, invalidate clears.
    const uint64_t a = 1;
    const uint64_t b = a + kSlots;
    table.publish(a, 100);
    table.publish(b, 200);
    expect(!table.lookup(a, &us), "collision hides old id");
    expect(table.lookup(b, &us) && us == 200, "collision exposes new id");
    table.publish(a, 300);
    expect(table.lookup(a, &us) && us == 300, "republish overwrites slot");
    expect(!table.lookup(b, &us), "overwrite hides previous id");
    table.invalidate(a);
    expect(!table.lookup(a, &us), "invalidate clears republished id");

    // Concurrent writer alternates two ids in one slot and invalidates; readers must never
    // observe a value belonging to the other id (torn payload/sequence read).
    constexpr uint64_t kMagicA = 0xA5A5A5A500001111ULL;
    constexpr uint64_t kMagicB = 0xB4B4B4B400002222ULL;
    table.publish(a, kMagicA);
    table.publish(b, kMagicB);
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> mismatches{0};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&] {
            uint64_t v = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                if (table.lookup(a, &v) && v != kMagicA) mismatches.fetch_add(1, std::memory_order_relaxed);
                if (table.lookup(b, &v) && v != kMagicB) mismatches.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    constexpr uint64_t kIters = 200000;
    for (uint64_t i = 0; i < kIters; ++i) {
        const uint64_t id = (i & 1u) ? a : b;
        const uint64_t magic = (i & 1u) ? kMagicA : kMagicB;
        table.publish(id, magic);
        if (i % 7u == 0u) table.invalidate(id);
        if (i % 11u == 0u) {
            // Leave the other id in the slot; readers still see a valid pair or a miss.
            table.publish((i & 1u) ? b : a, (i & 1u) ? kMagicB : kMagicA);
        }
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& r : readers) r.join();
    expect(mismatches.load() == 0, "concurrent readers saw a torn/foreign timing");

    if (failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_req_timing_table_host: OK\n");
    return 0;
}
