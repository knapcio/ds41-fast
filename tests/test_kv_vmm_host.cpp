// tests/test_kv_vmm_host.cpp — Host unit & fault-injection tests for Elastic CUDA VMM KV Pool (`DS41_KV_VMM`)
// Uses unconditional REQ_CHECK (never assert) so release builds (-DNDEBUG -Werror) exercise every invariant.
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_engram_prewarm.hpp"
#include "ds41_kv_grow.hpp"
#include "ds41_kv_layout.hpp"
#include "ds41_kv_make_room.hpp"
#include "ds41_kv_vmm.hpp"
#include "ds41_nvme_kv_tier.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_sched.hpp"
#include "ds41_spec.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <new>
#include <poll.h>
#include <sys/socket.h>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

static int g_checks = 0;

#define REQ_CHECK(cond)                                                                         \
    do {                                                                                        \
        ++g_checks;                                                                             \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

// Thread-local heap allocation counter & fault injector for proving zero-allocation and OOM paths!
static thread_local bool     g_track_allocs      = false;
static thread_local uint64_t g_alloc_count       = 0ULL;
static thread_local int      g_fail_alloc_after  = -1; // >=0: throw std::bad_alloc after N allocs

struct ZeroAllocScope {
    bool prev_track;
    uint64_t prev_count;
    ZeroAllocScope() noexcept : prev_track(g_track_allocs), prev_count(g_alloc_count) {
        g_alloc_count = 0ULL;
        g_track_allocs = true;
    }
    ~ZeroAllocScope() noexcept {
        g_track_allocs = prev_track;
        g_alloc_count = prev_count;
    }
    uint64_t count() const noexcept { return g_alloc_count; }
};

struct FailAllocAfterScope {
    int prev;
    explicit FailAllocAfterScope(int n) noexcept : prev(g_fail_alloc_after) {
        g_fail_alloc_after = n;
    }
    ~FailAllocAfterScope() noexcept {
        g_fail_alloc_after = prev;
    }
};

} // namespace

#if defined(__SANITIZE_ADDRESS__)
#define DS41_VMM_TEST_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define DS41_VMM_TEST_ASAN 1
#endif
#endif

#if !defined(DS41_VMM_TEST_ASAN)
void* operator new(std::size_t sz) {
    if (g_track_allocs) ++g_alloc_count;
    if (g_fail_alloc_after >= 0) {
        if (g_fail_alloc_after == 0) {
            g_fail_alloc_after = -1; // one-shot
            throw std::bad_alloc();
        }
        --g_fail_alloc_after;
    }
    if (sz == 0u) sz = 1u;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace {

using namespace ds41::kv_vmm;

struct FakeVmmBackend : public VmmBackend {
    std::array<std::vector<bool>, kMaxVmmBufs> mapped{};
    std::array<std::vector<bool>, kMaxVmmBufs> dirty_retained{};
    int map_calls = 0;
    int zero_calls = 0;
    int sync_calls = 0;
    int unmap_calls = 0;

    int fail_map_clean_after = -1;
    int fail_map_fatal_clean_after = -1;
    int fail_map_dirty_after = -1;
    int fail_zero_after = -1;
    bool fail_sync = false;
    int fail_unmap_after = -1;
    bool zero_seen_before_map_done = false;
    int active_map_count = 0;

    void init_from(const ElasticKvVmm& st) {
        for (int b = 0; b < st.num_bufs(); ++b) {
            mapped[static_cast<size_t>(b)].assign(st.buf_num_granules(b), false);
            dirty_retained[static_cast<size_t>(b)].assign(st.buf_num_granules(b), false);
        }
    }

    GranuleOpResult map_granule(int b, size_t g, size_t /*gran_bytes*/) override {
        ++map_calls;
        if (fail_map_clean_after >= 0 && map_calls > fail_map_clean_after) {
            return GranuleOpResult::kFailedClean;
        }
        if (fail_map_fatal_clean_after >= 0 && map_calls > fail_map_fatal_clean_after) {
            return GranuleOpResult::kFailedFatalClean;
        }
        if (fail_map_dirty_after >= 0 && map_calls > fail_map_dirty_after) {
            dirty_retained[static_cast<size_t>(b)][g] = true;
            return GranuleOpResult::kFailedDirty;
        }
        auto& v = mapped[static_cast<size_t>(b)];
        if (g >= v.size() || v[g]) return GranuleOpResult::kFailedClean;
        v[g] = true;
        ++active_map_count;
        return GranuleOpResult::kOk;
    }

    bool zero_granule(int b, size_t g, size_t /*gran_bytes*/) override {
        ++zero_calls;
        if (fail_zero_after >= 0 && zero_calls > fail_zero_after) return false;
        const auto& v = mapped[static_cast<size_t>(b)];
        return g < v.size() && v[g];
    }

    bool sync_stream() override {
        ++sync_calls;
        return !fail_sync;
    }

    bool unmap_granule(int b, size_t g, size_t /*gran_bytes*/) override {
        ++unmap_calls;
        if (fail_unmap_after >= 0 && unmap_calls > fail_unmap_after) return false;
        auto& v = mapped[static_cast<size_t>(b)];
        if (g >= v.size() || !v[g]) return false;
        v[g] = false;
        --active_map_count;
        return true;
    }

    size_t count_mapped() const noexcept {
        size_t n = 0u;
        for (const auto& v : mapped) {
            for (bool b : v) if (b) ++n;
        }
        return n;
    }

    size_t count_dirty() const noexcept {
        size_t n = 0u;
        for (const auto& v : dirty_retained) {
            for (bool b : v) if (b) ++n;
        }
        return n;
    }
};

static bool sock_send_deadline(int fd, const void* buf, size_t len,
                               std::chrono::steady_clock::time_point deadline) noexcept {
    const auto* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0u;
#ifdef MSG_NOSIGNAL
    constexpr int kFlags = MSG_NOSIGNAL | MSG_DONTWAIT;
#else
    constexpr int kFlags = MSG_DONTWAIT;
#endif
    while (sent < len) {
        const ssize_t n = ::send(fd, p + sent, len - sent, kFlags);
        if (n > 0) { sent += static_cast<size_t>(n); continue; }
        if (n == 0) return false;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        if (rem_ms <= 0) rem_ms = 1;
        struct pollfd pfd{fd, POLLOUT, 0};
        const int pr = ::poll(&pfd, 1, rem_ms);
        if (pr <= 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return false;
    }
    return true;
}

static bool sock_recv_deadline(int fd, void* buf, size_t len,
                               std::chrono::steady_clock::time_point deadline) noexcept {
    auto* p = static_cast<uint8_t*>(buf);
    size_t got = 0u;
    while (got < len) {
        const ssize_t n = ::recv(fd, p + got, len - got, MSG_DONTWAIT);
        if (n > 0) { got += static_cast<size_t>(n); continue; }
        if (n == 0) return false;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return false;
        int rem_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
        if (rem_ms <= 0) rem_ms = 1;
        struct pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, rem_ms);
        if (pr <= 0 || (pfd.revents & (POLLERR | POLLNVAL)) != 0) return false;
    }
    return true;
}

static void test_lowest_free_bitmap() {
    LowestFreeBitmap bm;
    bm.init(10000);
    REQ_CHECK(bm.free_count() == 0);
    REQ_CHECK(bm.alloc_lowest() == -1);

    REQ_CHECK(bm.enable_range(2048, 4096));
    REQ_CHECK(bm.free_count() == 2048);
    REQ_CHECK(!bm.is_free(0));
    REQ_CHECK(bm.is_free(2048));
    REQ_CHECK(bm.is_free(4095));
    REQ_CHECK(!bm.is_free(4096));

    // Lowest free must be 2048 when slab 0 is unmapped
    REQ_CHECK(bm.alloc_lowest() == 2048);
    REQ_CHECK(bm.alloc_lowest() == 2049);
    REQ_CHECK(bm.free_count() == 2046);

    // Enable slab 0 -> lowest free immediately becomes 0
    REQ_CHECK(bm.enable_range(0, 2048));
    REQ_CHECK(bm.alloc_lowest() == 0);
    REQ_CHECK(bm.alloc_lowest() == 1);
    REQ_CHECK(bm.free_page(0));
    REQ_CHECK(!bm.free_page(0)); // double-free rejected
    REQ_CHECK(bm.alloc_lowest() == 0);

    // range_all_free must reject slabs with live pages
    REQ_CHECK(!bm.range_all_free(0, 2048));
    REQ_CHECK(bm.free_page(0));
    REQ_CHECK(bm.free_page(1));
    REQ_CHECK(bm.range_all_free(0, 2048));
    REQ_CHECK(bm.disable_range(0, 2048));
    REQ_CHECK(bm.alloc_lowest() == 2050);
}

static void test_granule_refcounts_and_interior_unmap() {
    // Production packed geometry: 18,432 B/page comp_fp4 + 4,352 B/page idx_packed, 2 MiB gran
    const size_t pbytes[2] = {18432u, 4352u};
    const size_t gran = 2u * 1024u * 1024u;
    ElasticKvVmm st;
    REQ_CHECK(st.init(16384, 2048, gran, 2, pbytes));
    REQ_CHECK(st.num_slabs() == 8);

    FakeVmmBackend be;
    be.init_from(st);

    // Slab 0 idx_packed spans [0, 8.5 MiB) -> granules [0..5), sharing granule 4 with Slab 1 [8.5, 17.0 MiB)!
    REQ_CHECK(st.map_slabs({0, 1, 2}, be) == MapResult::kOk);
    REQ_CHECK(st.mapped_slabs() == 3);
    REQ_CHECK(st.granule_refcount(1, 4) == 2u); // shared boundary between slab 0 and slab 1
    REQ_CHECK(st.granule_refcount(1, 8) == 2u); // shared boundary between slab 1 and slab 2
    REQ_CHECK(st.physical_mapped_bytes() == be.count_mapped() * gran);

    // Allocate live pages in slab 0 and slab 2, keeping slab 1 completely empty
    int32_t p0 = st.alloc_page();
    REQ_CHECK(p0 == 0);
    // Unmap interior cold slab 1 while slabs 0 and 2 remain live
    REQ_CHECK(st.validate_shrink_slabs({1}));
    REQ_CHECK(!st.validate_shrink_slabs({0})); // slab 0 has live page!
    REQ_CHECK(st.unmap_slabs({1}, be));
    REQ_CHECK(st.mapped_slabs() == 2);
    REQ_CHECK(st.granule_refcount(1, 4) == 1u); // boundary granule stays mapped for slab 0!
    REQ_CHECK(st.granule_refcount(1, 8) == 1u); // boundary granule stays mapped for slab 2!
    REQ_CHECK(st.granule_is_mapped(1, 4));
    REQ_CHECK(st.granule_is_mapped(1, 8));
    REQ_CHECK(!st.granule_is_mapped(1, 5));     // interior granules of slab 1 unmapped!
    REQ_CHECK(!st.granule_is_mapped(1, 6));
    REQ_CHECK(!st.granule_is_mapped(1, 7));
    REQ_CHECK(st.physical_mapped_bytes() == be.count_mapped() * gran);
    REQ_CHECK(st.page_is_live(p0));

    // Free live page and unmap remaining slabs -> physical bytes return to 0!
    REQ_CHECK(st.free_page(p0));
    REQ_CHECK(st.unmap_slabs({0, 2}, be));
    REQ_CHECK(st.mapped_slabs() == 0);
    REQ_CHECK(st.physical_mapped_bytes() == 0u);
    REQ_CHECK(be.count_mapped() == 0u);
}

static void test_resident_tokens_with_shared_vmm_pages() {
    using namespace ds41::kv_layout;
    struct Pool {
        ElasticKvVmm vmm;
        int len[2]{};
        std::vector<int32_t> table[2][ds41::kNumKvSources];
        int max_slots() const { return 2; }
        int kv_pool_tokens() const { return 4096; }
        int slot_seq_len(int slot) const { return len[slot]; }
        const auto& slot_page_table(int slot, int src) const { return table[slot][src]; }
        int used_pages() const { return vmm.used_pages(); }
    } pool;
    const size_t bytes[] = {18432, 4352};
    REQ_CHECK(pool.vmm.init(4096, 2048, 2u << 20, 2, bytes));
    FakeVmmBackend backend;
    backend.init_from(pool.vmm);
    REQ_CHECK(pool.vmm.map_slabs({0, 1}, backend) == MapResult::kOk);
    REQ_CHECK(resident_tokens(pool) == 0); // A mapped slab alone holds no tokens.

    int shared[ds41::kNumKvSources]{};
    auto fork_at = [&](int tokens) {
        for (int src = 0; src < ds41::kNumKvSources; ++src) {
            const auto& donor = pool.table[0][src];
            auto& child = pool.table[1][src];
            kv_release_fork_table(child, shared[src], [&](int32_t p) { REQ_CHECK(pool.vmm.free_page(p)); });
            const auto plan = kv_fork_pages(tokens, tokens, ds41::kKvCompressRatios[src], static_cast<int>(donor.size()));
            REQ_CHECK(kv_build_fork_table(child, donor, plan, shared[src], [&] { return pool.vmm.alloc_page(); }));
            if (plan.copy_tail) REQ_CHECK(child.back() != donor[plan.shared]);
        }
        pool.len[1] = tokens;
    };
    pool.len[0] = 256;
    for (int src = 0; src < ds41::kNumKvSources; ++src) {
        const int pages = pool.len[0] / ds41::kKvCompressRatios[src] / kKvPageTokens;
        for (int i = 0; i < pages; ++i) pool.table[0][src].push_back(pool.vmm.alloc_page());
    }
    fork_at(256);
    REQ_CHECK(pool.used_pages() == 10 && resident_tokens(pool) == 256);
    fork_at(130); // Share 128 tokens. Each source copies its partial tail to a private page.
    REQ_CHECK(pool.used_pages() == 14 && resident_tokens(pool) == 258);
    REQ_CHECK(pool.vmm.unmap_slabs({1}, backend));
    REQ_CHECK(resident_tokens(pool) == 258);
    fork_at(0);
    REQ_CHECK(pool.used_pages() == 10 && resident_tokens(pool) == 256);
}

static void test_driver_fault_injection_and_quarantine() {
    const size_t pbytes[2] = {18432u, 4352u};
    const size_t gran = 2u * 1024u * 1024u;

    // 1. Clean Phase-1 failure -> rolls back cleanly, 0 bytes leaked, not quarantined
    {
        ElasticKvVmm st;
        REQ_CHECK(st.init(8192, 2048, gran, 2, pbytes));
        FakeVmmBackend be;
        be.init_from(st);
        be.fail_map_clean_after = 5;
        REQ_CHECK(st.map_slabs({0}, be) == MapResult::kRejectedClean);
        REQ_CHECK(st.mapped_slabs() == 0);
        REQ_CHECK(st.physical_mapped_bytes() == 0u);
        REQ_CHECK(be.count_mapped() == 0u);
        REQ_CHECK(be.zero_calls == 0); // Phase 2 never started!
        REQ_CHECK(!st.quarantined());
        REQ_CHECK(!st.gpu_sync_lost());
    }

    // 2. Dirty Phase-1 failure (e.g. cuMemSetAccess fail + cuMemUnmap fail) -> accounts dirty bytes + kFatal!
    {
        ElasticKvVmm st;
        REQ_CHECK(st.init(8192, 2048, gran, 2, pbytes));
        FakeVmmBackend be;
        be.init_from(st);
        be.fail_map_dirty_after = 3;
        REQ_CHECK(st.map_slabs({0}, be) == MapResult::kFatal);
        REQ_CHECK(st.mapped_slabs() == 0);
        REQ_CHECK(st.quarantined());
        REQ_CHECK(be.count_mapped() == 0u); // earlier 3 rolled back cleanly
        REQ_CHECK(be.count_dirty() == 1u);  // dirty granule retained
        REQ_CHECK(st.physical_mapped_bytes() == gran); // dirty granule accounted!
    }

    // 2b. Non-capacity driver failure (e.g. CUDA_ERROR_INVALID_CONTEXT -> kFailedFatalClean):
    // MUST roll back earlier mapped granules cleanly (0 leaked bytes/handles) AND return kFatal!
    {
        ElasticKvVmm st;
        REQ_CHECK(st.init(8192, 2048, gran, 2, pbytes));
        FakeVmmBackend be;
        be.init_from(st);
        be.fail_map_fatal_clean_after = 3;
        REQ_CHECK(st.map_slabs({0}, be) == MapResult::kFatal);
        REQ_CHECK(be.zero_calls == 0);
        REQ_CHECK(be.sync_calls == 0);
        REQ_CHECK(st.physical_mapped_bytes() == 0u);
        REQ_CHECK(be.count_mapped() == 0u);
        REQ_CHECK(!st.quarantined()); // cleanly rolled back, not dirty
    }

    // 3. Partial zero_granule failure after granule 0 -> MUST sync_stream BEFORE unmap AND return kFatal!
    {
        ElasticKvVmm st;
        REQ_CHECK(st.init(8192, 2048, gran, 2, pbytes));
        FakeVmmBackend be;
        be.init_from(st);
        be.fail_zero_after = 2; // 2 zeroes queued, 3rd fails
        REQ_CHECK(st.map_slabs({0}, be) == MapResult::kFatal);
        REQ_CHECK(be.sync_calls == 1);      // fenced queued writes before unmap!
        REQ_CHECK(st.physical_mapped_bytes() == 0u);
        REQ_CHECK(be.count_mapped() == 0u);
    }

    // 4. sync_stream failure after queueing zeroes -> MUST NOT unmap! Quarantines + gpu_sync_lost!
    {
        ElasticKvVmm st;
        REQ_CHECK(st.init(8192, 2048, gran, 2, pbytes));
        FakeVmmBackend be;
        be.init_from(st);
        be.fail_sync = true;
        REQ_CHECK(st.map_slabs({0}, be) == MapResult::kFatal);
        REQ_CHECK(be.unmap_calls == 0); // NEVER unmap granules with unresolved GPU writes!
        REQ_CHECK(st.gpu_sync_lost());
        REQ_CHECK(st.quarantined());
        REQ_CHECK(st.mapped_slabs() == 0); // never published to free_bm_!
        REQ_CHECK(st.free_pages() == 0);
        REQ_CHECK(st.physical_mapped_bytes() == be.count_mapped() * gran);
    }

    // 5. Unmap failure during shrink -> retains physical_mapped_bytes for failed granule + quarantined!
    {
        ElasticKvVmm st;
        REQ_CHECK(st.init(8192, 2048, gran, 2, pbytes));
        FakeVmmBackend be;
        be.init_from(st);
        REQ_CHECK(st.map_slabs({0}, be) == MapResult::kOk);
        const size_t total_g = be.count_mapped();
        be.fail_unmap_after = 2; // 2 unmaps succeed, rest fail
        REQ_CHECK(!st.unmap_slabs({0}, be));
        REQ_CHECK(st.quarantined());
        REQ_CHECK(be.count_mapped() == total_g - 2u);
        REQ_CHECK(st.physical_mapped_bytes() == (total_g - 2u) * gran);
    }
}

static void test_zero_heap_allocations_on_hot_tx_path() {
    const size_t pbytes[2] = {18432u, 4352u};
    const size_t gran = 2u * 1024u * 1024u;
    ElasticKvVmm st;
    REQ_CHECK(st.init(16384, 2048, gran, 2, pbytes));
    FakeVmmBackend be;
    be.init_from(st);

    std::vector<int32_t> slabs;
    slabs.reserve(static_cast<size_t>(st.num_slabs()));
    Config cfg{};
    cfg.enabled = true;

    // Build parked slots with share lineages for eviction selector test
    ds41::ParkedSlotPrefixManager pm;
    std::vector<int32_t> tok(16, 42);
    REQ_CHECK(pm.park_slot(1, tok, {}, /*allow_without_checkpoint=*/true));
    const uint64_t ser1 = pm.parked_serial(1);
    REQ_CHECK(pm.park_slot(2, tok, {}, /*allow_without_checkpoint=*/true, {1, ser1, 8}));
    REQ_CHECK(pm.park_slot(3, tok, {}, /*allow_without_checkpoint=*/true));
    pm.touch(2); // Lineage {1,2} becomes newer than {3}!

    static constexpr char kMeminfo[] =
        "MemTotal:       125000000 kB\n"
        "MemFree:         20000000 kB\n"
        "MemAvailable:    98304000 kB\n"
        "Buffers:           123456 kB\n";

    {
        ZeroAllocScope guard;
        st.select_slabs_to_map(4096, 1, slabs);
        REQ_CHECK(slabs.size() == 3u);
        const size_t est = st.estimate_map_additional_bytes(slabs);
        REQ_CHECK(est > 0u);
        REQ_CHECK(st.map_slabs(slabs, be) == MapResult::kOk);
        int32_t p = st.alloc_page();
        REQ_CHECK(p == 0);
        REQ_CHECK(st.free_page(p));
        st.plan_shrink_slabs(cfg, /*under_pressure=*/true, /*idle=*/true, 5000u, slabs, 0);
        REQ_CHECK(!slabs.empty());
        REQ_CHECK(st.validate_shrink_slabs(slabs));
        REQ_CHECK(st.unmap_slabs(slabs, be));

        uint64_t mib = 0ULL;
        REQ_CHECK(parse_memavailable_mib_from_buf(kMeminfo, sizeof(kMeminfo) - 1u, mib));
        REQ_CHECK(mib == 96000ULL);

        // Lineage-aware LRU eviction selection MUST perform 0 heap allocations!
        const int32_t victim = pm.select_lru_evict_slot(/*exclude=*/-1);
        REQ_CHECK(victim == 3); // lineage {1,2} touched at tick 4 > slot 3 at tick 3!
        pm.set_branches(true); // DS41_PREFIX_BRANCHES: neither does the other choice
        REQ_CHECK(pm.select_lru_evict_slot(-1) >= 0);

        REQ_CHECK(guard.count() == 0ULL);
    }
}

// Pages that take long: each try ends in time with nothing mapped, keeps its pages, and the tries add up.
static void test_slow_pages_refuse_in_time_and_get_further() {
    struct SlowPages : FakeVmmBackend {
        int kept = 0, asked = 0;
        GranuleOpResult map_granule(int b, size_t g, size_t bytes) override {
            if (kept > 0) --kept;
            else { ++asked; std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
            return FakeVmmBackend::map_granule(b, g, bytes);
        }
        bool unmap_granule(int b, size_t g, size_t bytes) override { ++kept; return FakeVmmBackend::unmap_granule(b, g, bytes); }
    } be;
    const size_t pbytes[2] = {18432u, 4352u};
    ElasticKvVmm st;
    REQ_CHECK(st.init(65536, 2048, 2u << 20, 2, pbytes));
    be.init_from(st);
    const std::vector<int32_t> slabs = {0, 1, 2};
    const size_t pages = st.estimate_map_additional_bytes(slabs) >> 21;
    REQ_CHECK(st.map_slabs(slabs, be, std::chrono::steady_clock::now()) == MapResult::kRejectedClean && be.asked == 0);
    int refused = 0;
    while (st.map_slabs(slabs, be, std::chrono::steady_clock::now() + std::chrono::milliseconds(30)) != MapResult::kOk) {
        REQ_CHECK(st.mapped_slabs() == 0 && st.physical_mapped_bytes() == 0u && !st.quarantined());
        REQ_CHECK(++refused < 200);
        if (refused >= 200) return;
    }
    REQ_CHECK(refused >= 2 && be.kept == 0 && be.asked == static_cast<int>(pages));
    REQ_CHECK(st.mapped_slabs() == 3);
}

// A request that needs `need` more pages, admitted as the engine does it: grow, else drop a parked slot of 100 pages (it
// takes drop_ms) and try again. `cost_ms` is the time of a refused try, `ok` the largest size that Linux gives.
static void test_slow_growth_is_not_repeated() {
    using std::chrono::milliseconds;
    using Sizes = std::vector<int>;
    GrowPace pace;
    GrowPace::TimePoint now{std::chrono::hours(1)};
    Sizes asked;
    int64_t drop_ms = 0;
    auto admit = [&](int need, int parked, int ok, int64_t cost_ms) {
        int free_pages = 0;
        asked.clear();
        for (;;) {
            pace.slow = false; // as at the start of ensure_kv_vmm_pages_lockstep_locked
            auto try_grow = [&](int target, int headroom, bool& grew) {
                const int size = target - free_pages + headroom * 2048;
                const auto t0 = now;
                asked.push_back(size);
                grew = size <= ok;
                now += milliseconds(grew ? 5 : cost_ms);
                pace.note(grew, t0, now);
                if (grew) free_pages += size;
                return true;
            };
            bool grew = false;
            REQ_CHECK(grow_by_size(pace, now, need + 64, need, 2, try_grow, grew));
            if (free_pages >= need) return true;
            REQ_CHECK(!grew);
            if (parked-- == 0) return false;
            free_pages += 100;
            now += milliseconds(drop_ms);
        }
    };
    auto wait = [&] { now += milliseconds(kGrowPauseMs); };
    auto start = now;
    REQ_CHECK(!admit(10000, 64, 0, kGrowMapMs) && asked == (Sizes{10000 + 64 + 4096, 10000}));
    REQ_CHECK(now - start == milliseconds(2 * kGrowMapMs));
    // During the pause nobody waits: parked slots make room, or the request is refused.
    REQ_CHECK(admit(300, 64, 0, kGrowMapMs) && asked.empty());
    REQ_CHECK(!admit(300, 2, 0, kGrowMapMs) && asked.empty());
    wait();
    REQ_CHECK(admit(300, 0, 5000, kGrowMapMs) && asked == (Sizes{300 + 64 + 4096}));
    // What is needed comes in time although the extra pages did not: only the extra pages pause.
    REQ_CHECK(admit(300, 0, 300, kGrowMapMs) && asked == (Sizes{300 + 64 + 4096, 300}));
    REQ_CHECK(admit(200, 0, 300, kGrowMapMs) && asked == (Sizes{200}));
    // The needed size is the first slow one here, so it gets a second try. The kept pages can make it work.
    REQ_CHECK(!admit(400, 1, 200, kGrowMapMs) && asked == (Sizes{400, 400}));
    REQ_CHECK(!admit(200, 0, 300, kGrowMapMs) && asked.empty());
    wait();
    // Tries that take a little less than kSlowGrowMs count together, also over dropped slots.
    start = now;
    REQ_CHECK(!admit(10000, 64, 0, kSlowGrowMs - 1) && asked.size() == 3u && now - start == milliseconds(3 * (kSlowGrowMs - 1)));
    wait();
    drop_ms = 20;
    REQ_CHECK(!admit(10000, 64, 0, 300) && asked.size() <= 8u);
    wait();
    // Only what is needed is slow, after quick refusals of the larger sizes: it gets its second try.
    {
        bool grew = true;
        int tries = 0;
        const auto late_slow = [&](int target, int headroom, bool& g) {
            const auto t0 = now;
            now += milliseconds(target == 300 && headroom == 0 ? kGrowMapMs : 10);
            pace.note(g = ++tries == 4, t0, now);
            return true;
        };
        pace.slow = false;
        REQ_CHECK(grow_by_size(pace, now, 300 + 64, 300, 2, late_slow, grew) && grew && tries == 4 && now >= pace.paused_until);
        wait();
        tries = -100;
        pace.slow = false;
        REQ_CHECK(grow_by_size(pace, now, 300 + 64, 300, 2, late_slow, grew) && !grew && tries == -96 && now < pace.paused_until);
        wait();
    }
    // Refused at once, for lack of memory: every size for every parked slot, as before.
    REQ_CHECK(!admit(10000, 4, 0, 1) && asked.size() == 5u * 3u && !pace.slow && now >= pace.extras_after);
    bool grew = true;
    REQ_CHECK(!grow_by_size(pace, now, 2, 1, 1, [](int, int, bool&) { return false; }, grew) && !grew);
}

// Rank 0 with up to three workers. Each gets `per_try` pages in one try up to the limit and keeps them after a refusal,
// as Ds41KvPool::vmm_map_slabs does. A slab has 22 pages and gives 10 free ones.
struct GrowNodes {
    struct Node { int per_try; int kept = 0; int late_ms = 0; }; // late_ms: from the start on rank 0 to the one here
    std::vector<Node> nodes;
    int free = 0, left = 400;               // free pages in mapped slabs, and in those that are not mapped
    int parked = 0, per_parked = 1;         // parked prompts, and the free pages that come with each
    int no_memory_after = INT_MAX;          // tries after which every rank refuses at once
    bool only_needed_is_slow = false;       // larger sizes are refused at once, for lack of memory
    bool fatal = false;                     // the server has to stop
    GrowPace pace{};
    GrowPace::TimePoint clock{std::chrono::hours(1)};
    int tries = 0, releases = 0, slow_lines = 0, needed = 0;

    GrowPace::TimePoint now() const { return clock; }
    int free_mapped() const { return free; }
    int free_total() const { return free + left; }
    GrowTry grow(int pages, int headroom) {
        const int slabs = pages <= free ? 0 : std::min(left / 10, (pages - free + 9) / 10 + headroom);
        if (slabs == 0) return GrowTry::kNothing;
        ++tries;
        if (fatal) return GrowTry::kFatal;
        clock += std::chrono::milliseconds(4);
        if (tries > no_memory_after || (only_needed_is_slow && headroom + pages > needed)) return GrowTry::kRefused;
        bool all = true;
        int late_ms = 0;
        for (Node& n : nodes) {
            n.kept = std::min(22 * slabs, n.kept + n.per_try);
            all = all && n.kept == 22 * slabs;
        }
        for (const Node& n : nodes) if (n.kept < 22 * slabs) late_ms = std::max(late_ms, n.late_ms);
        if (!all) clock += std::chrono::milliseconds(late_ms + kGrowMapMs + 3700); // the slowest page measured comes last
        // With 1.5 s for the rollback and the votes: a rank that is later than the deadline ends the engine on all nodes.
        REQ_CHECK(all || late_ms + kGrowMapMs + 3700 + 1500 < kDefaultTxTimeoutMs);
        for (Node& n : nodes) if (all || n.kept == 22 * slabs) n.kept = 0; // mapped, or given back after the vote
        if (!all) return GrowTry::kRefused;
        free += 10 * slabs;
        left -= 10 * slabs;
        return GrowTry::kCommitted;
    }
    void slow_refusal(GrowPace::TimePoint t0) { ++slow_lines; REQ_CHECK(clock > t0); }
    int evict() { return 0; }               // the callers do it, see admit
    bool release() { ++releases; for (Node& n : nodes) n.kept = 0; return true; }
    bool nothing_kept() const { return std::all_of(nodes.begin(), nodes.end(), [](const Node& n) { return n.kept == 0; }); }
    Ensure ensure(int hard, int reserve = 10, int headroom = 2) {
        needed = hard;
        const Ensure r = ensure_free_pages(*this, pace, hard, reserve, headroom);
        REQ_CHECK(r == Ensure::kFatal || nothing_kept()); // nothing else would give the pages back
        REQ_CHECK((r == Ensure::kOk) == (r != Ensure::kFatal && free >= hard));
        return r;
    }
    // As a request is admitted: grow, else drop a parked prompt and ask again.
    bool admit(int hard) {
        while (ensure(hard) != Ensure::kOk) {
            if (parked == 0) return false;
            --parked;
            free += per_parked;
        }
        return true;
    }
};

static void test_slow_growth_ends_and_keeps_nothing() {
    using std::chrono::milliseconds;
    const milliseconds longest(2 * (kGrowMapMs + 3700 + 4)); // of one growth: 17.4 s
    const milliseconds pause(kGrowPauseMs);
    { // Enough pages: one try for everything, nothing to give back.
        GrowNodes c{{{1000}, {1000}}};
        REQ_CHECK(c.ensure(40) == Ensure::kOk && c.tries == 1 && c.releases == 0 && c.free == 70);
    }
    for (int ranks = 1; ranks <= 4; ++ranks) { // The last rank gets no pages any more after its first ones.
        const std::vector<GrowNodes::Node> fast(static_cast<size_t>(ranks), {1000});
        GrowNodes c{fast};
        c.nodes.back() = {0, 30};
        c.parked = 195;
        // One try with the extras, one for what is needed, and then only parked prompts make room.
        auto t0 = c.clock;
        REQ_CHECK(c.admit(100) && c.parked == 95 && c.tries == 2 && c.releases == 1 && c.slow_lines == 2);
        REQ_CHECK(c.clock - t0 == longest);
        // During the pause a request that fits into the free pages is served at once and notices nothing. Nobody waits.
        t0 = c.clock;
        for (int hard : {1, 50, 100}) REQ_CHECK(c.ensure(hard) == Ensure::kOk);
        REQ_CHECK(c.parked == 95 && c.free == 100);
        // One that does not fit is refused at once, and the free pages stay for others.
        c.parked = 0;
        REQ_CHECK(!c.admit(101) && c.free == 100 && c.ensure(100) == Ensure::kOk);
        REQ_CHECK(c.tries == 2 && c.clock == t0);
        // After the pause it is tried again, and as often as needed. There is no state that needs a restart.
        for (int round = 1; round <= 3; ++round) {
            c.clock += pause;
            REQ_CHECK(!c.admit(120) && c.tries == 2 + 2 * round && c.free == 100);
        }
        // Slow at first, and then the needed size maps.
        c.clock += pause;
        c.nodes.back() = {22};
        const int tries = c.tries;
        REQ_CHECK(c.admit(120) && c.tries == tries + 2 && c.free == 120);
        // Only the extras wait for the rest of the pause.
        REQ_CHECK(c.admit(130) && c.tries == tries + 3 && c.free == 130);
        c.clock += pause;
        c.nodes = fast;
        REQ_CHECK(c.admit(140) && c.tries == tries + 4 && c.free == 170);
    }
    { // The second try uses the pages of the first: 11 of the 22 that are needed come with each.
        GrowNodes c{{{11}}};
        REQ_CHECK(c.ensure(10) == Ensure::kOk && c.tries == 2 && c.free == 10 && c.releases == 0);
    }
    for (int per_try : {11, 10}) { // The same if the larger sizes are refused at once. With 10 the second try fails too.
        GrowNodes c{{{1000}, {per_try}}}; c.only_needed_is_slow = true; c.parked = 195;
        REQ_CHECK(c.admit(10) && c.tries == 4 && c.releases == (per_try == 11 ? 0 : 1) && c.parked == (per_try == 11 ? 195 : 185));
        REQ_CHECK(c.clock - GrowPace::TimePoint(std::chrono::hours(1)) < longest + milliseconds(100));
    }
    { // A worker that begins 3 s late is still in time, see the check in grow.
        GrowNodes c{{{1000}, {1000}, {1000}, {5, 0, 3000}}};
        REQ_CHECK(c.ensure(40) == Ensure::kShort && c.tries == 2 && c.releases == 1);
    }
    { // The growth on top is optional. If it is slow, the request goes on, and nothing stays kept.
        GrowNodes c{{{1000}, {0}}}; c.free = 40;
        REQ_CHECK(c.ensure(40) == Ensure::kOk && c.releases == 1 && c.tries == 1);
        REQ_CHECK(c.ensure(40) == Ensure::kOk && c.releases == 1 && c.tries == 1);
    }
    { // Pages from a slow try, then no memory: these pages go back too.
        GrowNodes c{{{1000}, {5}}}; c.no_memory_after = 1;
        REQ_CHECK(c.ensure(40) == Ensure::kShort && c.tries == 2 && c.releases == 1);
    }
    { // No memory: every size for every parked prompt as before, without a pause.
        GrowNodes c{{{1000}, {1000}, {1000}, {1000}}}; c.no_memory_after = 0; c.parked = 5; c.per_parked = 15;
        REQ_CHECK(c.admit(40) && c.parked == 2 && c.tries == 3 * 3 + 2 && c.releases == 0 && c.slow_lines == 0);
        c.no_memory_after = INT_MAX;
        REQ_CHECK(c.admit(60) && c.tries == 3 * 3 + 2 + 1 && c.free == 95);
    }
    { GrowNodes c{{{1000}}}; c.fatal = true; REQ_CHECK(c.ensure(40) == Ensure::kFatal && c.releases == 0); }
}

static void test_vmm_env_defaults_and_rollback() {
    const char* keys[] = {
        "DS41_KV_VMM",
        "DS41_KV_VMM_SLAB_PAGES",
        "DS41_KV_VMM_INIT_SLABS",
        "DS41_KV_VMM_MIN_SLABS",
        "DS41_KV_VMM_HEADROOM_SLABS",
        "DS41_KV_VMM_SHRINK_HYSTERESIS",
        "DS41_KV_VMM_SHRINK_COOLDOWN_MS",
        "DS41_KV_VMM_PRESSURE_MARGIN_MIB",
        "DS41_KV_VMM_ENGRAM_RESERVE_MIB",
    };
    for (const char* k : keys) ::unsetenv(k);

    // Unset -> promoted default ON with non-zero startup digest and preserved memory floors.
    {
        const Config c = Config::from_env();
        REQ_CHECK(c.enabled);
        REQ_CHECK(c.slab_pages == kDefaultSlabPages);
        REQ_CHECK(c.init_slabs == kDefaultInitSlabs);
        REQ_CHECK(c.min_slabs == kDefaultMinSlabs);
        REQ_CHECK(c.pressure_margin_mib == kDefaultPressureMarginMiB);
        REQ_CHECK(c.engram_reserve_mib == kDefaultEngramReserveMiB);
        REQ_CHECK(startup_proto_tag(c) != 0ULL);
    }
    // Empty string -> promoted default ON
    ::setenv("DS41_KV_VMM", "", 1);
    REQ_CHECK(Config::from_env().enabled);
    // Explicit "1" -> ON
    ::setenv("DS41_KV_VMM", "1", 1);
    REQ_CHECK(Config::from_env().enabled);
    // Explicit "0" rollback -> OFF and exact 0ULL startup tag
    ::setenv("DS41_KV_VMM", "0", 1);
    {
        const Config c = Config::from_env();
        REQ_CHECK(!c.enabled);
        REQ_CHECK(startup_proto_tag(c) == 0ULL);
    }
    // Malformed values -> conservative fallback OFF and exact 0ULL startup tag
    for (const char* bad : {"2", "-1", "true", "01", "1 ", "abc"}) {
        ::setenv("DS41_KV_VMM", bad, 1);
        const Config c = Config::from_env();
        REQ_CHECK(!c.enabled);
        REQ_CHECK(startup_proto_tag(c) == 0ULL);
    }
    // Unsupported-driver fail-closed path: map failure during boot init rejects cleanly with 0 mapped bytes
    {
        const size_t pbytes[2] = {18432u, 4352u};
        ElasticKvVmm st;
        REQ_CHECK(st.init(8192, 2048, 2u << 20, 2, pbytes));
        FakeVmmBackend be;
        be.init_from(st);
        be.fail_map_fatal_clean_after = 0; // immediate driver capability/context failure
        REQ_CHECK(st.map_slabs({0, 1}, be) == MapResult::kFatal);
        REQ_CHECK(st.mapped_slabs() == 0);
        REQ_CHECK(st.physical_mapped_bytes() == 0u);
    }
    for (const char* k : keys) ::unsetenv(k);
}

// What EngramStore::init_hot_cache() grants: the engine's own rule for the setting, its fresh cap, and the 4-way cache's rule.
static size_t hot_cache_grant_mib(const char* setting, size_t avail_mib, uint64_t floor_mib, size_t behind_mib, bool readable = true) {
    const auto r = ds41::engram_pw::parse_engram_cache_mib_spec(setting, avail_mib, readable, behind_mib, 3072u,
                                                               static_cast<size_t>(floor_mib));
    const size_t mib = std::min(r.cache_mib, compute_vmm_engram_hard_cap_mib(avail_mib, readable, floor_mib, behind_mib));
    const size_t rc4 = ds41::engram_pw::rowcache_4way_mib(mib, r.used_auto_mode);
    return rc4 > 0u ? rc4 : mib;
}

static void test_hot_cache_leaves_the_startup_buffers() {
    // Static KV: the Engram buffers of the pre-touch (one node, two nodes with 16,384 and 18,432 rows, none) come behind the cache.
    for (const size_t later : {624u, 217u, 244u, 0u}) {
        for (const uint64_t floor : {3072ULL, 3584ULL, 8192ULL}) {
            for (const char* setting : {"0", "384", "4096", "auto"}) {
                for (size_t avail = 0u; avail < 24000u; avail += 13u) {
                    const size_t got = hot_cache_grant_mib(setting, avail, floor, later);
                    REQ_CHECK(got == 0u || avail >= floor + later + got);
                    // An explicit size that fits together with them is granted in full, as before.
                    const size_t before = hot_cache_grant_mib(setting, avail, floor, 0u);
                    if (std::strcmp(setting, "auto") != 0 && avail >= floor + later + before) REQ_CHECK(got == before);
                }
            }
        }
    }
    // 800 MiB above the floor: 384 and 624 would end 208 MiB below it.
    REQ_CHECK(hot_cache_grant_mib("384", 3584u + 800u, 3584ULL, 0u) == 384u);
    REQ_CHECK(hot_cache_grant_mib("384", 3584u + 800u, 3584ULL, 624u) == 176u);
    // Nobody knows the free RAM: no cache.
    for (const char* setting : {"384", "4096", "auto"}) REQ_CHECK(hot_cache_grant_mib(setting, 0u, 3584ULL, 624u, false) == 0u);

    // Elastic KV, the default: only the floor and the KV reserve count. Free RAM and reserve of v0.19.0 on one and two nodes.
    REQ_CHECK(compute_vmm_engram_hard_cap_mib(7457u, true, 3584ULL, 3208u) == 665u);
    REQ_CHECK(hot_cache_grant_mib("384", 7457u, 3584ULL, 3208u) == 384u);
    REQ_CHECK(compute_vmm_engram_hard_cap_mib(8172u, true, 3584ULL, 3208u) == 1380u);
    REQ_CHECK(hot_cache_grant_mib("384", 8172u, 3584ULL, 3208u) == 384u);

    // The last check: one rank below the floor (0 = the coordinator) or one that does not answer, and every rank stops.
    const auto sent = [](const WireVmmMsg&) noexcept { return true; };
    for (int bad = 0; bad <= 3; ++bad) {
        WireVmmMsg fin[3]{};
        REQ_CHECK(!run_coord_ack_barrier(7u, 3, bad != 0, 0u,
            [&](int w, const WireVmmMsg& m) noexcept { fin[w] = m; return true; },
            [&](int w, WireVmmMsg& m) noexcept {
                m = WireVmmMsg{kVmmMsgMagic, 7u, 1u, w + 1 != bad ? uint8_t{1} : uint8_t{0}, 0u, 0u};
                return true;
            }));
        for (int w = 0; w < 3; ++w) {
            REQ_CHECK(fin[w].magic == kVmmMsgMagic && fin[w].phase == 2u && fin[w].ok == 0u);
            REQ_CHECK(!run_worker_ack_barrier(7u, w + 1 != bad, 0u, sent,
                                              [&](WireVmmMsg& m) noexcept { m = fin[w]; return true; }));
        }
    }
    REQ_CHECK(!run_coord_ack_barrier(7u, 1, true, 0u, [](int, const WireVmmMsg&) noexcept { return true; },
                                     [](int, WireVmmMsg&) noexcept { return false; }));
    REQ_CHECK(!run_worker_ack_barrier(7u, true, 0u, sent, [](WireVmmMsg&) noexcept { return false; }));

    // The rest reads the engine's source only: each kind of KV has its own reserve, static KV the one of the pre-touch, that
    // reserve reaches the cache with the fresh cap on, and the last check has no condition.
    std::ifstream in("src/engine/14_c_api.cuh");
    std::string api((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    api.erase(std::remove_if(api.begin(), api.end(), [](char c) { return c == ' ' || c == '\n'; }), api.end());
    const std::string rows = "(std::max({eng->max_prefill_chunk,eng->prefill_chunks.long_rows,fcfg.max_batch_tokens}))";
    const auto has = [&](const std::string& text) { return api.find(text) != std::string::npos; };
    REQ_CHECK(has("kv_pending_reserve_mib=std::min<size_t>(unmapped_mib,vcfg.engram_reserve_mib);"));
    REQ_CHECK(has("compute_vmm_engram_hard_cap_mib(boot_avail_mib,has_boot_avail,eff_min_free_mib,kv_pending_reserve_mib);"));
    REQ_CHECK(has("behindthecache.kv_pending_reserve_mib=(eng->engram_store.startup_bytes" + rows + "+1048575u)/1048576u;}"));
    REQ_CHECK(has("init_hot_cache(/*kv_budget_mib=*/kv_pending_reserve_mib,"));
    REQ_CHECK(has("engram_hard_cap_mib,/*vmm_enforce_floor=*/true,/*vmm_hard_floor_mib=*/eff_min_free_mib);"));
    REQ_CHECK(has("constint32_tpretouch_rows=std::max({eng->max_prefill_chunk,eng->prefill_chunks.long_rows,fcfg.max_batch_tokens});"
                  "constsize_tengram_touched_bytes=eng->engram_store.pretouch_for_max_batch(pretouch_rows);"));
    REQ_CHECK(has("beforeemittingREADY!{size_tready_avail_mib=0u;"));
}

static void test_meminfo_engram_floor_and_startup_digest() {
    uint64_t mib = 0ULL;
    const char* s1 = "MemTotal: 1024 kB\nMemAvailable:   16384000 kB\n";
    REQ_CHECK(parse_memavailable_mib_from_buf(s1, std::strlen(s1), mib));
    REQ_CHECK(mib == 16000ULL);

    const char* s_missing = "MemTotal: 1024 kB\nMemFree: 512 kB\n";
    REQ_CHECK(!parse_memavailable_mib_from_buf(s_missing, std::strlen(s_missing), mib));
    const char* s_bad = "MemAvailable: abc kB\n";
    REQ_CHECK(!parse_memavailable_mib_from_buf(s_bad, std::strlen(s_bad), mib));

    // Fail-closed fits_mem_floor + 5% UMA overhead
    REQ_CHECK(!fits_mem_floor(100000ULL, /*has_avail=*/false, 3072ULL, 4u << 20));
    REQ_CHECK(fits_mem_floor(0ULL, /*has_avail=*/false, 3072ULL, 0u));
    REQ_CHECK(estimate_required_mem_mib(100u << 20) == 105ULL);
    REQ_CHECK(fits_mem_floor(3177ULL, true, 3072ULL, 100u << 20));
    REQ_CHECK(!fits_mem_floor(3176ULL, true, 3072ULL, 100u << 20));

    // Engram hard cap: fresh-read clamping + fail-closed when unreadable
    REQ_CHECK(compute_vmm_engram_hard_cap_mib(65536u, /*has_avail=*/false, 8192ULL, 4096u) == 0u);
    REQ_CHECK(compute_vmm_engram_hard_cap_mib(22528u, true, 16384ULL, 4096u) == 2048u);
    REQ_CHECK(compute_vmm_engram_hard_cap_mib(10000u, true, 16384ULL, 4096u) == 0u);

    // StartupAgreement disabled parity: unset and explicit 0 BOTH produce exact 0ULL
    Config c_off{};
    c_off.enabled = false;
    REQ_CHECK(startup_proto_tag(c_off) == 0ULL);
    Config c_on{};
    c_on.enabled = true;
    const uint64_t t0 = startup_proto_tag(c_on);
    REQ_CHECK(t0 != 0ULL);
    Config c_mod = c_on;
    c_mod.slab_pages = 4096;
    REQ_CHECK(startup_proto_tag(c_mod) != t0);
    c_mod = c_on;
    c_mod.engram_reserve_mib = 2048u;
    REQ_CHECK(startup_proto_tag(c_mod) != t0);
}

// Helper for 4-rank real POSIX socketpair cluster harness
struct FourRankCluster {
    int coord_fds[3]{-1, -1, -1};
    int worker_fds[3]{-1, -1, -1};
    ds41::ctrl::CtrlRxBuffer worker_rx[3];
    ElasticKvVmm vmm[4];
    FakeVmmBackend be[4];

    void init(int total_pages = 8192, int slab_pages = 2048) {
        const size_t pbytes[2] = {18432u, 4352u};
        const size_t gran = 2u * 1024u * 1024u;
        for (int r = 0; r < 4; ++r) {
            REQ_CHECK(vmm[r].init(total_pages, slab_pages, gran, 2, pbytes));
            be[r].init_from(vmm[r]);
        }
        for (int w = 0; w < 3; ++w) {
            int sv[2]{-1, -1};
            REQ_CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
            coord_fds[w] = sv[0];
            worker_fds[w] = sv[1];
        }
    }

    ~FourRankCluster() {
        for (int w = 0; w < 3; ++w) {
            if (coord_fds[w] >= 0) ::close(coord_fds[w]);
            if (worker_fds[w] >= 0) ::close(worker_fds[w]);
        }
    }
};

// The votes of two to four ranks, message by message as on the links (hypercube_allgather_host_small, ring3_host_allgather),
// so a fault can reach one rank and not another.
struct RingVote {
    static constexpr int64_t kUsualWaitMs = 5000; // DualRailRoceLink::kDefaultWaitMs
    struct Seen { unsigned cast = 0u, yes = 0u; }; // a bit for each rank
    // What one rank passes to run_ring_*.
    struct Rank {
        RingVote& ring;
        int r;
        bool vote(bool yes, bool* all_yes) { return ring.cast(r, yes, all_yes); }
        void set_wait_ms(int64_t ms) { ring.wait_ms[r] = ms > 0 ? ms : kUsualWaitMs; }
    };

    const int world;
    const int64_t speedup;             // divides all times
    int fail_rank = -1, fail_step = 0; // this rank fails before its n-th send or receive
    std::mutex m;
    std::condition_variable cv;
    std::deque<Seen> box[4][4]; // [from][to]
    bool gone[4]{};             // never answers again
    int steps[4]{}, votes[4]{};
    int64_t wait_ms[4]{kUsualWaitMs, kUsualWaitMs, kUsualWaitMs, kUsualWaitMs};

    explicit RingVote(int w = 4, int64_t times = 1) : world(w), speedup(times) {}
    std::chrono::milliseconds scaled(int64_t ms) const { return std::chrono::milliseconds(ms / speedup); }
    bool send(int r, int to, Seen s) {
        const std::lock_guard<std::mutex> lk(m);
        if (++steps[r] == fail_step && r == fail_rank) return false;
        box[r][to].push_back(s);
        cv.notify_all();
        return true;
    }
    bool recv(int r, int from, Seen& s) {
        std::unique_lock<std::mutex> lk(m);
        if (++steps[r] == fail_step && r == fail_rank) return false;
        auto& b = box[from][r];
        (void)cv.wait_for(lk, scaled(wait_ms[r]), [&] { return !b.empty() || gone[from]; });
        if (b.empty()) return false;
        s.cast |= b.front().cast;
        s.yes |= b.front().yes;
        b.pop_front();
        return true;
    }
    bool cast(int r, bool yes, bool* all_yes) {
        ++votes[r];
        Seen s{1u << r, yes ? 1u << r : 0u};
        bool ok = true;
        if (world == 3) {
            const int next = (r + 1) % 3, prev = (r + 2) % 3;
            const Seen mine = s;
            ok = send(r, next, mine) && send(r, prev, mine) && recv(r, next, s) && recv(r, prev, s);
        } else {
            for (int hop = 1; ok && hop < world; hop *= 2) ok = send(r, r ^ hop, s) && recv(r, r ^ hop, s);
        }
        if (!ok) leave(r);
        *all_yes = ok && s.yes == (1u << world) - 1u;
        return ok && s.cast == (1u << world) - 1u;
    }
    void leave(int r) {
        const std::lock_guard<std::mutex> lk(m);
        gone[r] = true;
        cv.notify_all();
    }
    template<class Fn>
    void on_all(Fn&& rank_fn) {
        std::thread t[4];
        for (int r = 0; r < world; ++r) t[r] = std::thread([&, r]() { rank_fn(r); });
        for (int r = 0; r < world; ++r) t[r].join();
    }
};

// The pools of all ranks, which grow and shrink together through the votes.
struct RankPools {
    const int world;
    ElasticKvVmm vmm[4];
    FakeVmmBackend be[4];
    TxOutcome out[4]{};
    bool press[4]{};
    std::function<bool(int)> pressed = [](int) { return false; }; // is rank r short of memory now

    explicit RankPools(int w = 4) : world(w) {
        const size_t pbytes[2] = {18432u, 4352u};
        for (int r = 0; r < world; ++r) {
            REQ_CHECK(vmm[r].init(8192, 2048, 2u * 1024u * 1024u, 2, pbytes));
            be[r].init_from(vmm[r]);
        }
    }
    void grow(RingVote& v, const std::vector<int32_t>& slabs, int slow_rank = -1, int64_t slow_ms = 0) {
        v.on_all([&](int r) {
            out[r] = run_ring_grow(
                [&]() noexcept { return pressed(r); },
                [&]() noexcept {
                    if (r == slow_rank) std::this_thread::sleep_for(v.scaled(slow_ms));
                    return vmm[r].map_slabs(slabs, be[r]);
                },
                [&]() noexcept { return vmm[r].unmap_slabs(slabs, be[r]); }, RingVote::Rank{v, r}, &press[r]);
        });
    }
    void shrink(RingVote& v, const std::vector<int32_t>& slabs, int fatal_rank = -1, int slow_rank = -1, int64_t slow_ms = 0) {
        v.on_all([&](int r) {
            out[r] = run_ring_shrink(
                [&]() noexcept { return pressed(r); },
                [&]() noexcept {
                    if (r == fatal_rank) return ShrinkValResult::kFatal;
                    return vmm[r].validate_shrink_slabs(slabs) ? ShrinkValResult::kValid : ShrinkValResult::kRejectClean;
                },
                [&]() noexcept {
                    if (r == slow_rank) std::this_thread::sleep_for(v.scaled(slow_ms));
                    return vmm[r].unmap_slabs(slabs, be[r]);
                },
                RingVote::Rank{v, r}, &press[r]);
        });
    }
    void expect(TxOutcome want, int mapped) const {
        for (int r = 0; r < world; ++r) {
            REQ_CHECK(out[r] == want);
            REQ_CHECK(vmm[r].mapped_slabs() == mapped);
            REQ_CHECK(vmm[r].physical_mapped_bytes() == be[r].count_mapped() * (2u << 20));
        }
    }
};

static void test_ring_grow_and_shrink() {
    const auto expect_votes = [](const RingVote& v, int n) { for (const int got : v.votes) REQ_CHECK(got == n); };
    {
        RankPools p;
        p.pressed = [](int r) { return r == 2; };
        { RingVote v; p.grow(v, {0, 1}); p.expect(TxOutcome::kCommitted, 2); expect_votes(v, 2); }
        for (const bool pr : p.press) REQ_CHECK(pr); // every rank learns that rank 2 is short of memory
        p.pressed = [](int) { return false; };
        const int32_t live = p.vmm[1].alloc_page();
        REQ_CHECK(live == 0);
        { RingVote v; p.shrink(v, {0}); p.expect(TxOutcome::kRejected, 2); expect_votes(v, 3); } // rank 1 needs slab 0: no rank unmaps
        for (const bool pr : p.press) REQ_CHECK(!pr);
        REQ_CHECK(p.vmm[1].free_page(live));
        { RingVote v; p.shrink(v, {0}); p.expect(TxOutcome::kCommitted, 1); expect_votes(v, 4); }
        { RingVote v; p.shrink(v, {1}, /*fatal_rank=*/2); p.expect(TxOutcome::kFatal, 1); expect_votes(v, 1); } // a lost GPU fence
        p.be[3].fail_unmap_after = 0;
        { RingVote v; p.shrink(v, {1}); expect_votes(v, 3); } // rank 3 cannot unmap
        for (const TxOutcome o : p.out) REQ_CHECK(o == TxOutcome::kFatal);
        REQ_CHECK(p.vmm[3].quarantined());
    }
    { // Rank 2 has no memory: all ranks undo the growth.
        RankPools p;
        p.be[2].fail_map_clean_after = 2;
        RingVote v;
        p.grow(v, {0, 1});
        p.expect(TxOutcome::kRejected, 0);
        expect_votes(v, 3);
    }
    { // Rank 2 has no memory and rank 3 cannot undo its part.
        RankPools p;
        p.be[2].fail_map_clean_after = 2;
        p.be[3].fail_unmap_after = 0;
        RingVote v;
        p.grow(v, {0});
        for (const TxOutcome o : p.out) REQ_CHECK(o == TxOutcome::kFatal);
        expect_votes(v, 2);
        REQ_CHECK(p.vmm[3].quarantined());
    }
}

// Rank 2 is short of memory only while it holds the slab. Each rank looks once, when just its last vote is missing, so every rank
// learns how things stand after the change and not before it.
static void test_ring_pressure_after_the_change() {
    RankPools p;
    const auto run = [&p](bool shrink, TxOutcome want, int mapped, int votes, bool short_now) {
        RingVote v;
        int looks[4]{};
        p.pressed = [&](int r) {
            REQ_CHECK(v.votes[r] == votes - 1 && ++looks[r] == 1);
            return r == 2 && p.vmm[r].mapped_slabs() > 0;
        };
        if (shrink) p.shrink(v, {0}); else p.grow(v, {0});
        p.expect(want, mapped);
        for (int r = 0; r < p.world; ++r) REQ_CHECK(looks[r] == 1 && v.votes[r] == votes && p.press[r] == short_now);
    };
    run(false, TxOutcome::kCommitted, 1, 2, true);
    run(true, TxOutcome::kCommitted, 0, 4, false);
    p.be[1].fail_map_clean_after = p.be[1].map_calls;
    run(false, TxOutcome::kRejected, 0, 3, false); // rank 1 refuses, so rank 2 has given its slab back
}

// One rank fails before any one of its messages, so that some ranks may have a result and others not. With two, three and four
// ranks, in a growth, a shrink and both when a rank refuses: a rank that reports success or refusal is right about all ranks,
// and no later vote succeeds.
static void test_ring_fault_between_two_messages() {
    int split = 0; // cases in which rank 0 had a result and another live rank had none
    for (int world = 2; world <= 4; ++world) {
        for (const bool shrink : {false, true}) {
            for (const bool refused : {false, true}) {
                for (int bad = 0; bad < world; ++bad) {
                    for (int step = 1;; ++step) {
                        RankPools p(world);
                        const std::vector<int32_t> slabs = {0};
                        const int refuser = (bad + 1) % world;
                        if (shrink) {
                            for (int r = 0; r < world; ++r) REQ_CHECK(p.vmm[r].map_slabs(slabs, p.be[r]) == MapResult::kOk);
                            if (refused) REQ_CHECK(p.vmm[refuser].alloc_page() == 0);
                        } else if (refused) {
                            p.be[refuser].fail_map_clean_after = 0;
                        }
                        RingVote v(world);
                        v.fail_rank = bad;
                        v.fail_step = step;
                        if (shrink) p.shrink(v, slabs); else p.grow(v, slabs);
                        if (v.steps[bad] < step) break; // the rank was through before: no fault
                        REQ_CHECK(p.out[bad] == TxOutcome::kFatal);
                        for (int r = 0; r < world; ++r) {
                            if (p.out[r] == TxOutcome::kFatal) continue;
                            REQ_CHECK(p.out[r] == (refused ? TxOutcome::kRejected : TxOutcome::kCommitted));
                            const int mapped = (shrink == refused) ? 1 : 0;
                            for (int q = 0; q < world; ++q) REQ_CHECK(p.vmm[q].mapped_slabs() == mapped);
                            if (r != 0) continue;
                            for (int q = 1; q < world; ++q) split += (q != bad && p.out[q] == TxOutcome::kFatal) ? 1 : 0;
                        }
                        // The ranks with a result go on, the others have latched their fault: the next command fails everywhere.
                        bool next[4]{};
                        for (int r = 0; r < world; ++r) if (p.out[r] == TxOutcome::kFatal) v.leave(r);
                        v.on_all([&](int r) {
                            if (p.out[r] != TxOutcome::kFatal) next[r] = run_ring_probe(true, [] { return false; }, RingVote::Rank{v, r});
                        });
                        for (const bool n : next) REQ_CHECK(!n);
                    }
                }
            }
        }
    }
    REQ_CHECK(split > 0);
    // The last vote of four ranks: rank 3 has talked to rank 2 and fails before it talks to rank 1.
    RankPools p;
    RingVote v;
    v.fail_rank = 3;
    v.fail_step = 4 + 3; // two votes with two sends and two receives each
    p.grow(v, {0});
    REQ_CHECK(p.out[0] == TxOutcome::kCommitted && p.out[2] == TxOutcome::kCommitted);
    REQ_CHECK(p.out[1] == TxOutcome::kFatal && p.out[3] == TxOutcome::kFatal);
    for (const auto& pool : p.vmm) REQ_CHECK(pool.mapped_slabs() == 1);
}

// Votes in a transaction wait longer than others: a rank may cancel a write to the SSD, give back pages or map for seconds.
static void test_ring_waits_for_a_slow_rank() {
    constexpr int64_t kSlowMs = 10000; // more than RingVote::kUsualWaitMs, less than kDefaultTxTimeoutMs
    const auto ready_again = [](const RingVote& v) { for (const int64_t ms : v.wait_ms) REQ_CHECK(ms == RingVote::kUsualWaitMs); };
    const auto slow = [](const RingVote& v) { std::this_thread::sleep_for(v.scaled(kSlowMs)); };
    { // The usual wait is not enough.
        RingVote v(4, 20);
        bool ok[4]{};
        v.on_all([&](int r) { bool all = false; if (r == 1) slow(v); ok[r] = v.cast(r, true, &all); });
        REQ_CHECK(!ok[0]);
    }
    { // Eviction and probe.
        RingVote v(4, 20);
        bool ok[4]{};
        v.on_all([&](int r) { if (r == 1) slow(v); ok[r] = run_ring_probe(true, [] { return false; }, RingVote::Rank{v, r}); });
        for (const bool o : ok) REQ_CHECK(o);
        ready_again(v);
    }
    RankPools p;
    { RingVote v(4, 20); p.grow(v, {0}, /*slow_rank=*/1, kSlowMs); p.expect(TxOutcome::kCommitted, 1); ready_again(v); }
    { RingVote v(4, 20); p.shrink(v, {0}, -1, /*slow_rank=*/1, kSlowMs); p.expect(TxOutcome::kCommitted, 0); ready_again(v); }
    // Rank 3 stays silent before its first vote, or before the last one: no rank hangs, and rank 0 does not report success.
    for (const int silent_after : {0, 1}) {
        RankPools q;
        RingVote v(4, 20);
        const std::vector<int32_t> slabs = {0};
        const auto t0 = std::chrono::steady_clock::now();
        v.on_all([&](int r) {
            if (r == 3) {
                bool all = false;
                if (silent_after == 1) (void)(q.vmm[r].map_slabs(slabs, q.be[r]) == MapResult::kOk && v.cast(r, true, &all));
                return;
            }
            q.out[r] = run_ring_grow(
                [] { return false; }, [&]() noexcept { return q.vmm[r].map_slabs(slabs, q.be[r]); },
                [&]() noexcept { return q.vmm[r].unmap_slabs(slabs, q.be[r]); }, RingVote::Rank{v, r});
        });
        REQ_CHECK(std::chrono::steady_clock::now() - t0 < 4 * v.scaled(kDefaultTxTimeoutMs));
        for (int r = 0; r < 3; ++r) {
            REQ_CHECK(q.out[r] == TxOutcome::kFatal);
            REQ_CHECK(q.vmm[r].mapped_slabs() == silent_after); // a growth that no rank has agreed to is undone
        }
    }
}

static void test_control_channel_and_nvme_faults() {
    // 5. Partial TCP frame timeout on CtrlRxBuffer::read_exact_deadline
    {
        int sv[2]{-1, -1};
        REQ_CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        ds41::ctrl::CtrlRxBuffer rx;
        const uint8_t partial[5] = {0x4D, 0x43, 0x53, 0x44, 0x15};
        REQ_CHECK(::send(sv[0], partial, sizeof(partial), 0) == 5);
        uint8_t out[20]{};
        const auto t0 = std::chrono::steady_clock::now();
        REQ_CHECK(!rx.read_exact_deadline(sv[1], out, sizeof(out), 60));
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        REQ_CHECK(ms >= 40 && ms < 400);
        ::close(sv[0]);
        ::close(sv[1]);
    }

    // 5b. Already-expired deadline MUST fail even when complete bytes are already readable in socket!
    {
        int sv[2]{-1, -1};
        REQ_CHECK(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
        ds41::ctrl::CtrlRxBuffer rx;
        const uint8_t full[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        REQ_CHECK(::send(sv[0], full, sizeof(full), 0) == 8);
        uint8_t out[8]{};
        const auto past = std::chrono::steady_clock::now() - std::chrono::milliseconds(10);
        REQ_CHECK(!rx.read_exact_until(sv[1], out, sizeof(out), past));
        ::close(sv[0]);
        ::close(sv[1]);
    }

    // 5c. Monotonic tx_id progression check (wrap-safe seq_is_behind rejects 0, duplicate, or older IDs)
    {
        uint32_t last_tx = 0u;
        auto accept_tx = [&](uint32_t id) -> bool {
            if (id == 0u) return false;
            if (last_tx != 0u && !ds41::ctrl::seq_is_behind(last_tx, id)) return false;
            last_tx = id;
            return true;
        };
        REQ_CHECK(!accept_tx(0u));
        REQ_CHECK(accept_tx(1u));
        REQ_CHECK(!accept_tx(1u)); // replay rejected
        REQ_CHECK(accept_tx(2u));
        REQ_CHECK(!accept_tx(1u)); // stale rejected
    }

    // 5d. Live NVMe Writer: GPU fence loss IMMEDIATELY halts queued Job 2 & sweep() without
    // touching the staging buffer, AND cancel_slot on a live queue performs ZERO heap allocs!
    {
        namespace nvk = ds41::nvme_kv;
        char dir_tmpl[] = "/tmp/ds41_vmm_nvme_test_XXXXXX";
        char* dir = ::mkdtemp(dir_tmpl);
        REQ_CHECK(dir != nullptr);
        auto store = std::make_shared<nvk::Store>();
        nvk::StoreConfig sc{};
        sc.dir = dir;
        sc.rank = 0;
        sc.file_bytes = nvk::kDataOffset + 16ULL * nvk::kBlockBytes;
        sc.min_free_bytes = 0ULL;
        sc.ttl_s = 3600;
        nvk::Digest id{};
        id[0] = 0xA5u;
        std::string err, fresh;
        REQ_CHECK(store->open(sc, id, &err, &fresh));

        // 4 KiB-aligned 1 MiB staging buffer filled with sentinel 0x5A (sweep() would memset to 0x00!)
        void* raw_staging = nullptr;
        REQ_CHECK(::posix_memalign(&raw_staging, 4096u, nvk::kBlockBytes) == 0 && raw_staging != nullptr);
        uint8_t* staging = static_cast<uint8_t*>(raw_staging);
        std::memset(staging, 0x5Au, nvk::kBlockBytes);
        auto gpu_fault = std::make_shared<std::atomic<bool>>(false);
        nvk::TierConfig tc{};
        tc.write_mbps = 10000.0;
        tc.busy_write_mbps = 10000.0;

        nvk::Writer w;
        w.start(store, tc, staging, {}, {}, gpu_fault);

        // First verify allocation-free cancel_slot on a LIVE paused writer with queued jobs!
        w.pause(true);
        for (int k = 0; k < 4; ++k) {
            nvk::RecordMeta m{};
            m.uid = static_cast<uint64_t>(100 + k);
            m.payload_bytes = nvk::kBlockBytes;
            m.len = 1024;
            nvk::SpillJob j{};
            REQ_CHECK(store->reserve(m, &j.rec));
            j.slot = 7;
            j.read = [](uint64_t, size_t, uint8_t*) { return true; };
            w.submit(std::move(j));
        }
        {
            ZeroAllocScope guard;
            w.cancel_slot(7);
            REQ_CHECK(guard.count() == 0ULL);
        }

        // Now inject GPU fence loss during Job 1 while Job 2 AND housekeeping sweep() are GUARANTEED
        // queued via an explicit synchronization gate, and join the writer BEFORE inspecting staging!
        std::atomic<int> job1_calls{0};
        std::atomic<int> job2_calls{0};
        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool job1_entered = false;
        bool allow_job1_fault = false;

        nvk::RecordMeta m1{}, m2{};
        m1.uid = 201ULL;
        m1.payload_bytes = nvk::kBlockBytes;
        m1.len = 1024;
        m2.uid = 202ULL;
        m2.payload_bytes = nvk::kBlockBytes;
        m2.len = 1024;
        nvk::SpillJob j1{}, j2{};
        REQ_CHECK(store->reserve(m1, &j1.rec));
        REQ_CHECK(store->reserve(m2, &j2.rec));
        j1.slot = 1;
        j2.slot = 2;
        j1.read = [&](uint64_t, size_t, uint8_t*) {
            job1_calls.fetch_add(1);
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                job1_entered = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&] { return allow_job1_fault; });
            }
            // Simulate failed cudaStreamSynchronize(spill_stream) publishing terminal GPU fence loss!
            gpu_fault->store(true, std::memory_order_release);
            return false;
        };
        j2.read = [&](uint64_t, size_t, uint8_t*) {
            job2_calls.fetch_add(1);
            return true;
        };
        w.pause(false);
        w.submit(std::move(j1));
        {
            std::unique_lock<std::mutex> lk(gate_mu);
            REQ_CHECK(gate_cv.wait_for(lk, std::chrono::milliseconds(2000), [&] { return job1_entered; }));
        }
        // Queue Job 2 AND request sweep() while Job 1 is actively paused inside read()!
        w.submit(std::move(j2));
        w.kick();
        {
            std::lock_guard<std::mutex> lk(gate_mu);
            allow_job1_fault = true;
        }
        gate_cv.notify_all();

        REQ_CHECK(w.drain(2000, /*fast=*/true));
        REQ_CHECK(w.is_gpu_faulted());
        REQ_CHECK(w.stop(2000)); // Join writer thread BEFORE inspecting final staging memory!
        REQ_CHECK(job1_calls.load() == 1);
        REQ_CHECK(job2_calls.load() == 0); // Job 2 NEVER ran after GPU fence loss!
        // Staging sentinel 0x5A MUST remain 100% untouched (sweep() never memset it to 0)!
        bool sentinel_intact = true;
        for (size_t i = 0u; i < nvk::kBlockBytes; ++i) {
            if (staging[i] != 0x5Au) { sentinel_intact = false; break; }
        }
        REQ_CHECK(sentinel_intact);
        std::free(raw_staging);
        store->close();
        const std::string fpath = nvk::Store::file_path(dir, 0);
        (void)::unlink(fpath.c_str());
        (void)::rmdir(dir);
    }

    // 5e. Live NVMe Writer exception containment: std::bad_alloc / exception thrown during a
    // spill job MUST NOT call std::terminate(), MUST release unpublished reservations, and MUST
    // allow subsequent jobs and clean stop() exit notification!
    {
        namespace nvk = ds41::nvme_kv;
        char dir_tmpl[] = "/tmp/ds41_vmm_nvme_exc_XXXXXX";
        char* dir = ::mkdtemp(dir_tmpl);
        REQ_CHECK(dir != nullptr);
        auto store = std::make_shared<nvk::Store>();
        nvk::StoreConfig sc{};
        sc.dir = dir;
        sc.rank = 0;
        sc.file_bytes = nvk::kDataOffset + 16ULL * nvk::kBlockBytes;
        sc.min_free_bytes = 0ULL;
        sc.ttl_s = 3600;
        nvk::Digest id{};
        id[0] = 0x5Au;
        std::string err, fresh;
        REQ_CHECK(store->open(sc, id, &err, &fresh));

        void* raw_staging = nullptr;
        REQ_CHECK(::posix_memalign(&raw_staging, 4096u, nvk::kBlockBytes) == 0 && raw_staging != nullptr);
        uint8_t* staging = static_cast<uint8_t*>(raw_staging);
        std::memset(staging, 0x33u, nvk::kBlockBytes);
        nvk::TierConfig tc{};
        tc.write_mbps = 10000.0;
        tc.busy_write_mbps = 10000.0;

        nvk::Writer w;
        w.start(store, tc, staging);

        const uint32_t free_before = store->free_blocks();
        // Job 1 throws std::bad_alloc before publish -> reservation must be released, writer stays alive!
        nvk::RecordMeta m1{};
        m1.uid = 301ULL;
        m1.payload_bytes = nvk::kBlockBytes;
        m1.len = 1024;
        nvk::SpillJob j1{};
        REQ_CHECK(store->reserve(m1, &j1.rec));
        j1.slot = 1;
        j1.read = [](uint64_t, size_t, uint8_t*) -> bool { throw std::bad_alloc(); };
        w.submit(std::move(j1));
        REQ_CHECK(w.drain(2000, /*fast=*/true));
        REQ_CHECK(store->free_blocks() == free_before);
        REQ_CHECK(w.stats().failed == 1ULL);

        // Job 2 after exception succeeds and publishes durably!
        nvk::RecordMeta m2{};
        m2.uid = 302ULL;
        m2.payload_bytes = nvk::kBlockBytes;
        m2.len = 1024;
        nvk::SpillJob j2{};
        REQ_CHECK(store->reserve(m2, &j2.rec));
        j2.slot = 2;
        j2.read = [](uint64_t, size_t n, uint8_t* dst) -> bool {
            std::memset(dst, 0x77u, n);
            return true;
        };
        w.submit(std::move(j2));
        REQ_CHECK(w.drain(2000, /*fast=*/true));
        REQ_CHECK(w.stats().spilled == 1ULL);
        REQ_CHECK(w.stop(2000));

        // 5f. Durable dirty-bitmap persistence + block-reuse + crash + reopen regression (R7-P1-5):
        // Simulate mark_dirty() whose bitmap write was lost / unsynced before release(), then reuse
        // the in-memory-dirty block in Job 2, persist via mark_dirty()+sync(), write payload without
        // publishing directory entry, crash/reopen, and verify to_erase() MUST contain the reused block!
        {
            nvk::RecordMeta bm1{};
            bm1.uid = 401ULL;
            bm1.payload_bytes = nvk::kBlockBytes;
            bm1.len = 1024;
            nvk::Record br1{};
            REQ_CHECK(store->reserve(bm1, &br1));
            REQ_CHECK(br1.blocks.size() == 1u);
            const uint32_t target_blk = br1.blocks[0];
            REQ_CHECK(store->mark_dirty(br1.blocks));
            // Deliberately do NOT call store->sync(), and zero the on-disk bitmap sector to simulate
            // a failed write_bitmap() / unsynced write while block_dirty_[target_blk] remains 1 in RAM!
            const std::string fp = nvk::Store::file_path(dir, 0);
            int raw_fd = ::open(fp.c_str(), O_RDWR);
            REQ_CHECK(raw_fd >= 0);
            std::vector<uint8_t> zeros(nvk::kSectorBytes, 0u);
            REQ_CHECK(::pwrite(raw_fd, zeros.data(), zeros.size(), static_cast<off_t>(nvk::kBitmapOffset)) ==
                      static_cast<ssize_t>(zeros.size()));
            REQ_CHECK(::fsync(raw_fd) == 0);
            ::close(raw_fd);
            store->release(br1);

            // Job 2 preferentially reuses the in-memory-dirty block `target_blk`.
            nvk::RecordMeta bm2{};
            bm2.uid = 402ULL;
            bm2.payload_bytes = nvk::kBlockBytes;
            bm2.len = 1024;
            nvk::Record br2{};
            REQ_CHECK(store->reserve(bm2, &br2));
            REQ_CHECK(br2.blocks.size() == 1u && br2.blocks[0] == target_blk);
            // Because bitmap_gen_ != bitmap_synced_gen_, mark_dirty() MUST rewrite the bitmap!
            REQ_CHECK(store->mark_dirty(br2.blocks));
            REQ_CHECK(store->sync());
            // Write payload, crash BEFORE writing directory entry, and reopen from disk!
            REQ_CHECK(store->write_piece(target_blk, 0u, staging, nvk::kBlockBytes));
            REQ_CHECK(store->sync());
            store->close();

            auto store2 = std::make_shared<nvk::Store>();
            REQ_CHECK(store2->open(sc, id, &err, &fresh));
            const auto erase_list = store2->to_erase(64u);
            bool found_target = false;
            for (uint32_t b : erase_list) if (b == target_blk) found_target = true;
            REQ_CHECK(found_target);

            // 5g. Two-phase prepare_publish / publish_prepared & post-publish OOM regression (R7-P2-1):
            // (a) OOM inside prepare_publish BEFORE write_entry leaves zero directory entry on disk!
#if !defined(DS41_VMM_TEST_ASAN)
            {
                nvk::RecordMeta pm1{};
                pm1.uid = 501ULL;
                pm1.payload_bytes = nvk::kBlockBytes;
                pm1.len = 1024;
                nvk::Record pr1{};
                REQ_CHECK(store2->reserve(pm1, &pr1));
                nvk::Store::PublishStage stage{};
                bool threw = false;
                try {
                    FailAllocAfterScope fail_alloc(0);
                    store2->prepare_publish(pr1, &stage);
                } catch (const std::bad_alloc&) {
                    threw = true;
                }
                REQ_CHECK(threw);
                REQ_CHECK(!stage.valid());
                store2->release(pr1);
                REQ_CHECK(!store2->find(501ULL, nullptr));
            }
#endif
            // (b) Live Writer: prepare_publish + noexcept publish_prepared + post-publish supersede OOM!
            {
                nvk::Writer w2;
                w2.start(store2, tc, staging);
                // Spill uid=601 first
                nvk::RecordMeta pm2{};
                pm2.uid = 601ULL;
                pm2.payload_bytes = nvk::kBlockBytes;
                pm2.len = 1024;
                nvk::SpillJob pj2{};
                REQ_CHECK(store2->reserve(pm2, &pj2.rec));
                pj2.slot = 3;
                pj2.read = [](uint64_t, size_t n, uint8_t* dst) { std::memset(dst, 0x42u, n); return true; };
                w2.submit(std::move(pj2));
                REQ_CHECK(w2.drain(2000, /*fast=*/true));
                REQ_CHECK(store2->find(601ULL, nullptr));

                // Spill uid=602 superseding uid=601; inject post-publish crash/exception boundary via
                // throwing inside crash("supersede") (after publish_prepared already ran!) — writer must
                // NOT terminate, uid=602 MUST remain published (never released!), and stop() must succeed!
                REQ_CHECK(w2.stop(2000));
                nvk::Writer w3;
                w3.start(store2, tc, staging, {}, [](const char* stage, uint32_t) -> bool {
                    if (std::strcmp(stage, "supersede") == 0) throw std::bad_alloc();
                    return true;
                });
                nvk::RecordMeta pm3{};
                pm3.uid = 602ULL;
                pm3.payload_bytes = nvk::kBlockBytes;
                pm3.len = 1024;
                nvk::SpillJob pj3{};
                REQ_CHECK(store2->reserve(pm3, &pj3.rec));
                pj3.slot = 4;
                pj3.supersede.push_back(601ULL);
                pj3.read = [](uint64_t, size_t n, uint8_t* dst) { std::memset(dst, 0x43u, n); return true; };
                w3.submit(std::move(pj3));
                REQ_CHECK(w3.drain(2000, /*fast=*/true));
                REQ_CHECK(store2->find(602ULL, nullptr)); // published record preserved, NOT released!
                REQ_CHECK(w3.stats().spilled == 1ULL);
                REQ_CHECK(w3.stop(2000));
            }

            // (c) Recovered dirty-bitmap repair durability regression (R8-P1-4):
            // Zero the on-disk bitmap while uid=602's directory entry exists on disk -> reopen repairs
            // block_dirty_[b] = 1 AND sets bitmap_gen_ = 1 != bitmap_synced_gen_ (0) -> drop uid=602,
            // reuse its block in a new job, call mark_dirty()+sync(), crash before entry, reopen ->
            // to_erase() MUST contain the reused block!
            {
                nvk::Record r602{};
                REQ_CHECK(store2->find(602ULL, &r602));
                const uint32_t blk602 = r602.blocks[0];
                store2->close();
                // Zero on-disk bitmap while uid=602's directory entry stays valid!
                const std::string fp = nvk::Store::file_path(dir, 0);
                int raw_fd = ::open(fp.c_str(), O_RDWR);
                REQ_CHECK(raw_fd >= 0);
                std::vector<uint8_t> zeros(nvk::kSectorBytes, 0u);
                REQ_CHECK(::pwrite(raw_fd, zeros.data(), zeros.size(), static_cast<off_t>(nvk::kBitmapOffset)) ==
                          static_cast<ssize_t>(zeros.size()));
                REQ_CHECK(::fsync(raw_fd) == 0);
                ::close(raw_fd);

                auto store3 = std::make_shared<nvk::Store>();
                REQ_CHECK(store3->open(sc, id, &err, &fresh));
                // (c1) R9-P1-5 early crash boundary: expire/drop uid=602, flush_clears()+sync()
                // WITHOUT any subsequent mark_dirty(), then crash & reopen -> blk602 MUST STILL
                // be durable in the bitmap and visible in to_erase()!
                REQ_CHECK(store3->drop(602ULL));
                REQ_CHECK(store3->flush_clears());
                REQ_CHECK(store3->sync());
                store3->close();

                auto store3b = std::make_shared<nvk::Store>();
                REQ_CHECK(store3b->open(sc, id, &err, &fresh));
                REQ_CHECK(!store3b->find(602ULL, nullptr));
                const auto er3b = store3b->to_erase(64u);
                bool found_blk602_early = false;
                for (uint32_t b : er3b) if (b == blk602) found_blk602_early = true;
                REQ_CHECK(found_blk602_early);

                // (c2) Reserve a new record reusing blk602, mark_dirty()+sync(), write payload,
                // crash before directory entry, reopen -> to_erase() still sees both blocks!
                nvk::RecordMeta rm{};
                rm.uid = 603ULL;
                rm.payload_bytes = nvk::kBlockBytes;
                rm.len = 1024;
                nvk::Record rr{};
                REQ_CHECK(store3b->reserve(rm, &rr));
                REQ_CHECK(store3b->mark_dirty(rr.blocks));
                REQ_CHECK(store3b->sync());
                const uint32_t reused_blk = rr.blocks[0];
                REQ_CHECK(store3b->write_piece(reused_blk, 0u, staging, nvk::kBlockBytes));
                REQ_CHECK(store3b->sync());
                store3b->close();

                auto store4 = std::make_shared<nvk::Store>();
                REQ_CHECK(store4->open(sc, id, &err, &fresh));
                const auto er4 = store4->to_erase(64u);
                bool found_reused = false;
                bool found_blk602 = false;
                for (uint32_t b : er4) {
                    if (b == reused_blk) found_reused = true;
                    if (b == blk602) found_blk602 = true;
                }
                REQ_CHECK(found_reused && found_blk602);
                store4->close();
            }
        }

        std::free(raw_staging);
        const std::string fpath = nvk::Store::file_path(dir, 0);
        (void)::unlink(fpath.c_str());
        (void)::rmdir(dir);
    }

    // 5h. Production-shared run_vmm_guarded_admission() regression (R7-P1-1 + R8-P2-4):
    // Exercises ALL 3 distinct admission pipelines + clean recoverable rollback directly through
    // ds41::kv_vmm::run_vmm_guarded_admission():
    //   0: consuming adopt — truncate_slot succeeds, restore_slot_state final sync fails on rank 2
    //   1: prefix resume   — share_prefix_pages succeeds, arm_resume_redirect sync fails on rank 2
    //   2: prefix share    — clone_prefix_pages copies tail pages, final sync fails on rank 2
    //   3: clean recoverable local rejection (no GPU sync loss) -> all 4 ranks roll back cleanly!
    for (int scenario = 0; scenario < 4; ++scenario) {
        std::atomic<bool> rank_vmm_faulted[4]{false, false, false, false};
        std::atomic<int>  rank_fatal_latched[4]{0, 0, 0, 0};
        std::atomic<int>  rank_reset_calls[4]{0, 0, 0, 0};
        bool rank_ok[4]{false, false, false, false};
        bool rank_committed[4]{false, false, false, false};

        std::mutex vmu;
        std::condition_variable vcv;
        int vround = 0;
        int varrived[2] = {0, 0};
        bool vall_ok[2] = {true, true};
        auto vote4 = [&](bool mine, bool* all_ok) -> bool {
            std::unique_lock<std::mutex> lk(vmu);
            const int rd = vround;
            if (!mine) vall_ok[rd] = false;
            if (++varrived[rd] == 4) {
                ++vround;
                vcv.notify_all();
            } else {
                vcv.wait(lk, [&] { return vround > rd; });
            }
            *all_ok = vall_ok[rd];
            return true;
        };

        std::thread ranks[4];
        for (int r = 0; r < 4; ++r) {
            ranks[r] = std::thread([&, r]() {
                int one_shot_fail = (r == 2 && scenario < 3) ? 1 : 0;
                auto sync_fence = [&]() -> bool {
                    if (one_shot_fail > 0) {
                        --one_shot_fail;
                        rank_vmm_faulted[r].store(true, std::memory_order_release);
                        return false;
                    }
                    return true; // subsequent CUDA calls succeed!
                };
                auto apply_scenario = [&]() -> bool {
                    if (scenario == 0) {
                        // Consuming adopt: truncate ok, H2D ok, final restore_slot_state sync fails
                        return sync_fence();
                    } else if (scenario == 1) {
                        // Prefix resume: share_prefix_pages sync ok, arm_resume_redirect sync fails
                        if (r != 2) return true;
                        return sync_fence();
                    } else if (scenario == 2) {
                        // Prefix share: clone_prefix_pages D2D ok, final sync fails
                        return sync_fence();
                    } else {
                        // Clean recoverable rejection (e.g. checkpoint mismatch on rank 2, no GPU sync loss)
                        return r != 2;
                    }
                };
                rank_ok[r] = run_vmm_guarded_admission(
                    /*vmm_enabled=*/true,
                    [&]() noexcept { return rank_vmm_faulted[r].load(std::memory_order_acquire); },
                    apply_scenario,
                    vote4,
                    [&]() -> bool {
                        rank_reset_calls[r].fetch_add(1);
                        return true;
                    },
                    [&]() noexcept { rank_fatal_latched[r].fetch_add(1); },
                    &rank_committed[r]);
            });
        }
        for (int r = 0; r < 4; ++r) ranks[r].join();
        if (scenario < 3) {
            REQ_CHECK(rank_vmm_faulted[2].load());
            REQ_CHECK(rank_reset_calls[2].load() == 0); // production helper refused rollback on rank 2!
            for (int r = 0; r < 4; ++r) {
                REQ_CHECK(!rank_ok[r]);
                REQ_CHECK(!rank_committed[r]);
                REQ_CHECK(rank_fatal_latched[r].load() >= 1); // ALL 4 ranks latched fatal!
            }
        } else {
            // Clean local rejection without GPU fence loss -> recoverable rollback on all 4 ranks!
            for (int r = 0; r < 4; ++r) {
                REQ_CHECK(rank_ok[r]);
                REQ_CHECK(!rank_committed[r]);
                REQ_CHECK(rank_reset_calls[r].load() == 1);
                REQ_CHECK(rank_fatal_latched[r].load() == 0);
            }
        }
    }

    // 6. The RAM floor at the start: ACK barrier over TCP + worker pressure
    {
        FourRankCluster cl;
        cl.init();
        const uint32_t tx = 501u;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
        bool w_res[3]{};
        std::thread workers[3];
        for (int w = 0; w < 3; ++w) {
            workers[w] = std::thread([&, w]() {
                w_res[w] = run_worker_ack_barrier(
                    tx, true, (w == 1) ? uint8_t{1} : uint8_t{0},
                    [&](const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.worker_fds[w], &m, sizeof(m), dl); },
                    [&](WireVmmMsg& m) noexcept { return cl.worker_rx[w].read_exact_deadline(cl.worker_fds[w], &m, sizeof(m), 2000); });
            });
        }
        bool worker_press = false;
        const bool c_res = run_coord_ack_barrier(
            tx, 3, true, 0u,
            [&](int w, const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.coord_fds[w], &m, sizeof(m), dl); },
            [&](int w, WireVmmMsg& m) noexcept { return sock_recv_deadline(cl.coord_fds[w], &m, sizeof(m), dl); },
            &worker_press);
        for (int w = 0; w < 3; ++w) workers[w].join();
        REQ_CHECK(c_res);
        REQ_CHECK(worker_press);
        for (int w = 0; w < 3; ++w) REQ_CHECK(w_res[w]);
    }
}

static void test_make_room_idle() {
    using ds41::kv_vmm::MakeRoom;
    // `free` MiB of RAM, `empty` MiB in empty slabs, parked prompts of the given sizes.
    struct Box { uint64_t free; uint64_t empty; std::vector<uint64_t> parked; int shrinks = 0; int evicts = 0; };
    const auto run = [](Box& b, uint64_t need, uint64_t spare, bool known = true, int fatal_evict = -2,
                        bool fatal_shrink = false) {
        uint64_t mapped = b.empty;
        for (const uint64_t p : b.parked) mapped += p;
        return ds41::kv_vmm::make_room_idle(
            need, spare, mapped, [&](uint64_t& m) { m = b.free; return known; },
            [&] { ++b.shrinks; b.free += b.empty; b.empty = 0u; return !fatal_shrink; },
            [&]() -> int {
                if (b.evicts == fatal_evict) return -1;
                if (b.parked.empty()) return 0;
                b.empty += b.parked.front(); b.parked.erase(b.parked.begin()); ++b.evicts;
                return 1;
            });
    };
    { Box b{5000u, 90u, {300u}}; REQ_CHECK(run(b, 4682u, 100u) == MakeRoom::kEnough && b.shrinks == 0); }
    { Box b{4597u, 190u, {300u}}; REQ_CHECK(run(b, 4682u, 100u) == MakeRoom::kEnough && b.shrinks == 1 && b.evicts == 0); }
    { Box b{4597u, 0u, {45u, 45u, 45u}}; REQ_CHECK(run(b, 4682u, 0u) == MakeRoom::kEnough && b.evicts == 2); }
    // Enough, but not the whole spare: every parked prompt goes, and the request is tried again.
    { Box b{4597u, 0u, {45u, 45u, 45u}}; REQ_CHECK(run(b, 4682u, 100u) == MakeRoom::kEnough && b.parked.empty()); }
    { Box b{4700u, 0u, {45u, 45u, 45u}}; REQ_CHECK(run(b, 4682u, 50u) == MakeRoom::kEnough && b.evicts == 1); }
    { // Three and four ranks: parked chats have filled the RAM up to one slab above the floor, an image needs 90 MiB there.
        // New chats fill it again between the images, and none of these is refused.
        constexpr uint64_t kFloor = 3584u, kNeed = kFloor + 90u, kSlab = 45u;
        Box b{kFloor + 37u, 0u, std::vector<uint64_t>(34u, 2u * kSlab)};
        for (int image = 0; image < 50; ++image) {
            const int before = b.evicts;
            REQ_CHECK(run(b, kNeed, 3u * kSlab + 32u) == MakeRoom::kEnough && b.evicts - before <= 3 && b.free >= kNeed);
            while (b.free >= kFloor + 2u * kSlab) { b.free -= 2u * kSlab; b.parked.push_back(2u * kSlab); }
            REQ_CHECK(b.free < kNeed);
        }
    }
    { // A request that maps more context memory than the headroom takes the room of its image again. The second time room for
        // both is made (`submit_images_make_room`).
        constexpr uint64_t kFloor = 3584u, kNeed = kFloor + 90u, kSlab = 45u;
        for (const uint64_t own : {1u, 4u, 5u, 7u, 40u}) {
            Box b{kFloor + 37u, 0u, std::vector<uint64_t>(34u, 2u * kSlab)};
            int rounds = 0;
            for (bool fits = false; !fits; ++rounds) {
                REQ_CHECK(rounds < 2);
                const uint64_t spare = ds41::kv_vmm::spare_slabs(2, rounds == 0 ? 0 : static_cast<int>(own) * 2048, 2048);
                REQ_CHECK(run(b, kNeed, spare * kSlab + 32u) == MakeRoom::kEnough);
                fits = b.free >= kNeed + own * kSlab;
                if (!fits) { b.free -= own * kSlab; b.empty += own * kSlab; } // refused, and what it mapped is empty again
            }
            REQ_CHECK(rounds == (own <= 4u ? 1 : 2)); // prompts of two slabs go one by one, so there is a little more
        }
        REQ_CHECK(ds41::kv_vmm::spare_slabs(2, 1, 2048) == 4u && ds41::kv_vmm::spare_slabs(0, 2049, 2048) == 3u);
    }
    // Nothing is dropped when it cannot help.
    { Box b{4000u, 90u, {300u}}; REQ_CHECK(run(b, 4682u, 0u) == MakeRoom::kShort && b.shrinks == 0 && b.evicts == 0); }
    { Box b{4597u, 0u, {45u, 45u}}; REQ_CHECK(run(b, 4682u, 0u, /*known=*/false) == MakeRoom::kShort && b.shrinks == 0); }
    { Box b{4597u, 0u, {45u, 45u}}; REQ_CHECK(run(b, 4682u, 0u, true, /*fatal_evict=*/1) == MakeRoom::kFatal); }
    { Box b{4597u, 0u, {45u, 45u}}; REQ_CHECK(run(b, 4682u, 0u, true, -2, /*fatal_shrink=*/true) == MakeRoom::kFatal); }
}

static void test_engram_trim_fallback() {
    using ds41::kv_vmm::MakeRoom;
    using ds41::kv_vmm::try_engram_trim_fallback;

    // 1. Zero need or unknown availability never invokes trim.
    {
        int calls = 0;
        uint64_t avail = 3500u;
        REQ_CHECK(try_engram_trim_fallback(0u, [&](uint64_t& m) { m = avail; return true; },
                                           [&](size_t) { ++calls; return true; }) == MakeRoom::kShort && calls == 0);
        REQ_CHECK(try_engram_trim_fallback(4000u, [&](uint64_t&) { return false; },
                                           [&](size_t) { ++calls; return true; }) == MakeRoom::kShort && calls == 0);
    }
    // 2. Already enough MemAvailable -> returns kEnough without invoking trim.
    {
        int calls = 0;
        uint64_t before = 0u, after = 0u;
        REQ_CHECK(try_engram_trim_fallback(4000u, [](uint64_t& m) { m = 4050u; return true; },
                                           [&](size_t) { ++calls; return true; }, &before, &after) == MakeRoom::kEnough);
        REQ_CHECK(calls == 0 && before == 4050u && after == 4050u);
    }
    // 3. Deficits 1, 132, 133, 264, 265 MiB against a one-shot 132/264 MiB trimmer.
    constexpr size_t kHalf = 132ULL << 20;
    constexpr size_t kFull = 264ULL << 20;
    for (const uint64_t gap : {uint64_t{1u}, uint64_t{132u}, uint64_t{133u}, uint64_t{264u}, uint64_t{265u}}) {
        uint64_t avail = 3600u;
        const uint64_t need = avail + gap;
        bool trimmed = false;
        size_t cut_bytes = 0u;
        auto do_trim = [&](size_t req_bytes) -> bool {
            if (trimmed) return false;
            if (req_bytes <= kHalf) {
                trimmed = true;
                cut_bytes = kHalf;
                avail += 132u;
                return true;
            }
            if (req_bytes <= kFull) {
                trimmed = true;
                cut_bytes = kFull;
                avail += 264u;
                return true;
            }
            return false;
        };
        uint64_t before = 0u, after = 0u;
        const MakeRoom r = try_engram_trim_fallback(need, [&](uint64_t& m) { m = avail; return true; },
                                                    do_trim, &before, &after);
        if (gap <= 132u) {
            REQ_CHECK(r == MakeRoom::kEnough && trimmed && cut_bytes == kHalf && before == 3600u && after == 3732u);
            // Second attempt is rejected (one-shot) when a fresh deficit appears.
            REQ_CHECK(try_engram_trim_fallback(after + 10u, [&](uint64_t& m) { m = avail; return true; },
                                               do_trim) == MakeRoom::kShort);
        } else if (gap <= 264u) {
            REQ_CHECK(r == MakeRoom::kEnough && trimmed && cut_bytes == kFull && before == 3600u && after == 3864u);
        } else {
            REQ_CHECK(r == MakeRoom::kShort && !trimmed && cut_bytes == 0u);
        }
    }
    // 4. Trim succeeds logically, but post-sample stays unchanged, falls, or is unknown -> kShort.
    {
        int reads = 0;
        uint64_t before = 0u, after = 0u;
        const MakeRoom r_unchanged = try_engram_trim_fallback(
            4000u, [&](uint64_t& m) { ++reads; m = 3950u; return true; },
            [](size_t) { return true; }, &before, &after);
        REQ_CHECK(r_unchanged == MakeRoom::kShort && reads == 2 && before == 3950u && after == 3950u);

        reads = 0;
        const MakeRoom r_falling = try_engram_trim_fallback(
            4000u, [&](uint64_t& m) { m = (reads++ == 0) ? 3950u : 3900u; return true; },
            [](size_t) { return true; }, &before, &after);
        REQ_CHECK(r_falling == MakeRoom::kShort && before == 3950u && after == 3900u);

        reads = 0;
        const MakeRoom r_post_unknown = try_engram_trim_fallback(
            4000u, [&](uint64_t& m) { if (reads++ == 0) { m = 3950u; return true; } return false; },
            [](size_t) { return true; });
        REQ_CHECK(r_post_unknown == MakeRoom::kShort);
    }
}

// The probe while a request runs: four ranks, two votes each.
static void test_ring_probe_votes() {
    for (int faulted = -1; faulted < 4; ++faulted) {
        for (int pressed = 0; pressed < 16; ++pressed) {
            RingVote v;
            bool ok[4]{}, press[4]{};
            v.on_all([&](int r) {
                ok[r] = run_ring_probe(r != faulted, [&] { return ((pressed >> r) & 1) != 0; }, RingVote::Rank{v, r}, &press[r]);
            });
            for (int r = 0; r < 4; ++r) {
                REQ_CHECK(ok[r] == (faulted < 0));
                REQ_CHECK(v.votes[r] == (faulted < 0 ? 2 : 1));
                REQ_CHECK(press[r] == (faulted < 0 && pressed != 0));
            }
        }
    }
    // A transport that fails in either vote fails the probe.
    for (int step = 1; step <= 8; ++step) {
        RingVote v;
        v.fail_rank = 0;
        v.fail_step = step;
        bool ok[4]{}, press[4]{true, true, true, true};
        v.on_all([&](int r) { ok[r] = run_ring_probe(true, [] { return true; }, RingVote::Rank{v, r}, &press[r]); });
        REQ_CHECK(!ok[0] && !press[0]);
    }
}

static void test_shrink_policy_pressure_and_active_reserve() {
    const size_t pbytes[2] = {18432u, 4352u};
    const size_t gran = 2u * 1024u * 1024u;
    ElasticKvVmm st;
    REQ_CHECK(st.init(32768, 2048, gran, 2, pbytes));
    FakeVmmBackend be;
    be.init_from(st);
    REQ_CHECK(st.map_slabs({0, 1, 2, 3, 4, 5, 6, 7}, be) == MapResult::kOk);

    Config cfg{};
    cfg.enabled = true;
    cfg.min_slabs = 4;
    cfg.headroom_slabs = 2;
    cfg.shrink_hysteresis_slabs = 2;
    cfg.shrink_cooldown_ms = 2000;

    std::vector<int32_t> out;
    out.reserve(16);

    // Cooldown suppresses steady-state shrink
    st.plan_shrink_slabs(cfg, /*under_pressure=*/false, /*idle=*/true, /*elapsed=*/500u, out, 0);
    REQ_CHECK(out.empty());

    // After cooldown when idle: shrinks down to min_slabs = 4
    st.plan_shrink_slabs(cfg, false, true, 2500u, out, 0);
    REQ_CHECK(out.size() == 4u);

    // Under pressure (including worker pressure!): bypasses cooldown & min_slabs -> shrinks down to 1 slab!
    st.plan_shrink_slabs(cfg, /*under_pressure=*/true, /*idle=*/true, /*elapsed=*/0u, out, 0);
    REQ_CHECK(out.size() == 7u);

    // Active reserved free pages (e.g. 6,400-token active request + fork reserve) MUST stay mapped even under pressure!
    st.plan_shrink_slabs(cfg, /*under_pressure=*/true, /*idle=*/false, /*elapsed=*/0u, out, /*reserved_free_pages=*/6000);
    // 6000 pages needs at least 3 slabs (6144 pages), so at most 5 slabs may shrink!
    REQ_CHECK(out.size() == 5u);
    REQ_CHECK((8 - static_cast<int>(out.size())) * 2048 >= 6000);
}

static void test_teardown_quarantine_and_transfer_buffer_preservation() {
    // 1. Prior GPU fence loss: NEVER invoke stream sync or release_all; quarantine VMM AND preserve transfer buffers!
    {
        int sync_calls = 0;
        int release_calls = 0;
        const auto td = resolve_vmm_teardown(
            /*has_vmm_cuda=*/true,
            /*prior_gpu_sync_lost=*/true,
            [&]() noexcept { ++sync_calls; return true; },
            [&]() noexcept { ++release_calls; return true; });
        REQ_CHECK(sync_calls == 0);
        REQ_CHECK(release_calls == 0);
        REQ_CHECK(td.quarantine_vmm);
        REQ_CHECK(td.preserve_transfer_buffers);
    }

    // 2. Teardown stream sync fails: NEVER invoke release_all; quarantine VMM AND preserve transfer buffers!
    {
        int sync_calls = 0;
        int release_calls = 0;
        const auto td = resolve_vmm_teardown(
            /*has_vmm_cuda=*/true,
            /*prior_gpu_sync_lost=*/false,
            [&]() noexcept { ++sync_calls; return false; },
            [&]() noexcept { ++release_calls; return true; });
        REQ_CHECK(sync_calls == 1);
        REQ_CHECK(release_calls == 0);
        REQ_CHECK(td.quarantine_vmm);
        REQ_CHECK(td.preserve_transfer_buffers);
    }

    // 3. Stream sync succeeds, but VMM release_all fails: quarantine VMM only; idle transfer buffers may be freed!
    {
        int sync_calls = 0;
        int release_calls = 0;
        const auto td = resolve_vmm_teardown(
            /*has_vmm_cuda=*/true,
            /*prior_gpu_sync_lost=*/false,
            [&]() noexcept { ++sync_calls; return true; },
            [&]() noexcept { ++release_calls; return false; });
        REQ_CHECK(sync_calls == 1);
        REQ_CHECK(release_calls == 1);
        REQ_CHECK(td.quarantine_vmm);
        REQ_CHECK(!td.preserve_transfer_buffers);
    }

    // 4. Clean teardown: sync succeeds, release_all succeeds -> nothing quarantined, all buffers freed!
    {
        int sync_calls = 0;
        int release_calls = 0;
        const auto td = resolve_vmm_teardown(
            /*has_vmm_cuda=*/true,
            /*prior_gpu_sync_lost=*/false,
            [&]() noexcept { ++sync_calls; return true; },
            [&]() noexcept { ++release_calls; return true; });
        REQ_CHECK(sync_calls == 1);
        REQ_CHECK(release_calls == 1);
        REQ_CHECK(!td.quarantine_vmm);
        REQ_CHECK(!td.preserve_transfer_buffers);
    }

    // 5. ElasticKvVmm::gpu_sync_lost() persists until clear() so destroy() always sees it!
    {
        const size_t pbytes[2] = {18432u, 4352u};
        ElasticKvVmm st;
        REQ_CHECK(st.init(8192, 2048, 2u * 1024u * 1024u, 2, pbytes));
        REQ_CHECK(!st.gpu_sync_lost());
        st.set_gpu_sync_lost();
        REQ_CHECK(st.gpu_sync_lost());
        st.clear();
        REQ_CHECK(!st.gpu_sync_lost());
    }

    // 6. Exhaustive table-driven malformed-status tests (ok=2, ok=99) in the ACK barrier!
    for (uint8_t bad_ok : {uint8_t{2}, uint8_t{99}}) {
        // 6a. Coordinator ACK barrier phase 1
        {
            bool wpress = false;
            const bool ok = run_coord_ack_barrier(
                0x771u, 1, true, 0u,
                [](int, const WireVmmMsg&) noexcept { return true; },
                [bad_ok](int, WireVmmMsg& m) noexcept {
                    m = WireVmmMsg{kVmmMsgMagic, 0x771u, 1u, bad_ok, 0u, 0u};
                    return true;
                },
                &wpress);
            REQ_CHECK(!ok);
        }
        // 6b. Worker ACK barrier phase 2
        {
            const bool ok = run_worker_ack_barrier(
                0x772u, true, 0u,
                [](const WireVmmMsg&) noexcept { return true; },
                [bad_ok](WireVmmMsg& m) noexcept {
                    m = WireVmmMsg{kVmmMsgMagic, 0x772u, 2u, bad_ok, 0u, 0u};
                    return true;
                });
            REQ_CHECK(!ok);
        }
    }
}

static void test_map_diag_reasons() {
    REQ_CHECK(std::strcmp(map_reject_reason_str(MapRejectReason::kNone), "none") == 0);
    REQ_CHECK(std::strcmp(map_reject_reason_str(MapRejectReason::kOk), "ok") == 0);
    REQ_CHECK(std::strcmp(map_reject_reason_str(MapRejectReason::kFaulted), "faulted") == 0);
    REQ_CHECK(std::strcmp(map_reject_reason_str(MapRejectReason::kMeminfoUnreadable), "meminfo_unreadable") == 0);
    REQ_CHECK(std::strcmp(map_reject_reason_str(MapRejectReason::kPreFloor), "pre_floor") == 0);
    REQ_CHECK(std::strcmp(map_reject_reason_str(MapRejectReason::kMapTimeout), "map_timeout") == 0);
    REQ_CHECK(std::strcmp(map_reject_reason_str(MapRejectReason::kMapRejected), "map_rejected") == 0);
    REQ_CHECK(std::strcmp(map_reject_reason_str(MapRejectReason::kMapFatal), "map_fatal") == 0);
    REQ_CHECK(std::strcmp(map_reject_reason_str(MapRejectReason::kPostFloor), "post_floor") == 0);
    REQ_CHECK(std::strcmp(map_reject_reason_str(MapRejectReason::kUnmapFatal), "unmap_fatal") == 0);

    constexpr size_t kGran = size_t{2} << 20;
    const size_t pbytes[1] = {size_t{2} << 20};
    ElasticKvVmm vmm;
    REQ_CHECK(vmm.init(8, 2, kGran, 1, pbytes)); // 4 slabs, 4 MiB each

    struct SlowRollbackBackend final : FakeVmmBackend {
        int unmap_sleep_ms = 0;
        bool unmap_granule(int b, size_t g, size_t gran_bytes) override {
            if (unmap_sleep_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(unmap_sleep_ms));
            return FakeVmmBackend::unmap_granule(b, g, gran_bytes);
        }
    };
    SlowRollbackBackend be;
    be.init_from(vmm);

    MapDiag diag{};
    int drops = 0;
    const auto drop_ok = [&]() { ++drops; return true; };
    const auto unmap_ok = [&](const std::vector<int32_t>& s) { return vmm.unmap_slabs(s, be); };
    const auto far = std::chrono::steady_clock::time_point::max();

    // 1. Pre-map meminfo unreadable
    {
        auto mr = map_slabs_with_diag(vmm, be, {0}, 0u, 3584u, far,
                                      [](uint64_t&) { return false; }, drop_ok, [&] { return unmap_ok({0}); }, diag);
        REQ_CHECK(mr == MapResult::kRejectedClean);
        REQ_CHECK(diag.reason == MapRejectReason::kMeminfoUnreadable && !diag.has_before && !diag.has_after && diag.need_mib > 0u);
    }
    // 2. Pre-map below floor
    {
        auto mr = map_slabs_with_diag(vmm, be, {0}, 0u, 3584u, far,
                                      [](uint64_t& m) { m = 3586u; return true; }, drop_ok, [&] { return unmap_ok({0}); }, diag);
        REQ_CHECK(mr == MapResult::kRejectedClean);
        REQ_CHECK(diag.reason == MapRejectReason::kPreFloor && diag.has_before && diag.avail_before_mib == 3586u && !diag.has_after);
    }
    // 3. CUDA rejects BEFORE deadline, rollback finishes AFTER deadline -> MUST report kMapRejected (not kMapTimeout!)
    {
        be.fail_map_clean_after = be.map_calls + 1;
        be.unmap_sleep_ms = 25;
        const auto tight = std::chrono::steady_clock::now() + std::chrono::milliseconds(10);
        const int drops_before = drops;
        auto mr = map_slabs_with_diag(vmm, be, {0}, 0u, 3584u, tight,
                                      [](uint64_t& m) { m = 10000u; return true; }, drop_ok, [&] { return unmap_ok({0}); }, diag);
        be.fail_map_clean_after = -1;
        be.unmap_sleep_ms = 0;
        REQ_CHECK(mr == MapResult::kRejectedClean);
        REQ_CHECK(diag.reason == MapRejectReason::kMapRejected && drops == drops_before + 1);
    }
    // 4. Genuine deadline expiration -> reports kMapTimeout and keeps held pages (does not call drop_ok)
    {
        const auto expired = std::chrono::steady_clock::now() - std::chrono::milliseconds(1);
        const int drops_before = drops;
        auto mr = map_slabs_with_diag(vmm, be, {0}, 0u, 3584u, expired,
                                      [](uint64_t& m) { m = 10000u; return true; }, drop_ok, [&] { return unmap_ok({0}); }, diag);
        REQ_CHECK(mr == MapResult::kRejectedClean);
        REQ_CHECK(diag.reason == MapRejectReason::kMapTimeout && drops == drops_before);
    }
    // 5. Post-map MemAvailable drops below floor -> rolls back cleanly and preserves low mapped avail_after_mib
    {
        int reads = 0;
        auto mr = map_slabs_with_diag(vmm, be, {0}, 0u, 3584u, far,
                                      [&](uint64_t& m) { m = (reads++ == 0) ? 10000u : 3200u; return true; },
                                      drop_ok, [&] { return unmap_ok({0}); }, diag);
        REQ_CHECK(mr == MapResult::kRejectedClean && vmm.mapped_slabs() == 0);
        REQ_CHECK(diag.reason == MapRejectReason::kPostFloor && diag.has_before && diag.avail_before_mib == 10000u &&
                  diag.has_after && diag.avail_after_mib == 3200u);
    }
    // 6. Consecutive successful mapping clears stale failure reason & updates avail_after_mib cleanly
    {
        int reads = 0;
        auto mr = map_slabs_with_diag(vmm, be, {0}, 0u, 3584u, far,
                                      [&](uint64_t& m) { m = (reads++ == 0) ? 9000u : 8995u; return true; },
                                      drop_ok, [&] { return unmap_ok({0}); }, diag);
        REQ_CHECK(mr == MapResult::kOk && vmm.mapped_slabs() == 1);
        REQ_CHECK(diag.reason == MapRejectReason::kOk && diag.has_before && diag.avail_before_mib == 9000u &&
                  diag.has_after && diag.avail_after_mib == 8995u);
    }
    // 7. Subsequent pre-floor failure clears stale has_after / avail_after_mib from prior success!
    {
        auto mr = map_slabs_with_diag(vmm, be, {1}, 0u, 3584u, far,
                                      [](uint64_t& m) { m = 3000u; return true; }, drop_ok, [&] { return unmap_ok({1}); }, diag);
        REQ_CHECK(mr == MapResult::kRejectedClean);
        REQ_CHECK(diag.reason == MapRejectReason::kPreFloor && !diag.has_after && diag.avail_after_mib == 0u);
    }
}

static void test_lazy_decode_cushion_and_decode_time_vmm_growth() {
    // 1. Exact long-prompt + large max_tokens admission scenario:
    //    prompt_len=410,254, max_tokens=131,072 (541,326 combined) on 1M KV pool.
    //    Eager physical reservation demanded 21,149 pages (+10 slabs = 467 MiB from 1 mapped slab),
    //    which fails when a rank has 459 MiB above floor; lazy 4,096-token decode cushion demands
    //    16,188 pages (+7 slabs ~= 327 MiB <= 459 MiB) while logical budget STILL checks 541,326!
    struct MockPool {
        int total = 0;
        int used = 0;
        int slot_len[8]{};
        int total_pages() const noexcept { return total; }
        int used_pages() const noexcept { return used; }
        int slot_comp_len(int slot, int src) const noexcept {
            if (slot < 0 || slot >= 8) return 0;
            return slot_len[slot] / ds41::kKvCompressRatios[src];
        }
    };
    const auto lay = ds41::kv_layout::kv_pool_layout(16, 1048576, 40, 1048576, /*packed_only=*/true);
    MockPool pool{};
    pool.total = lay.pages;
    {
        ds41::KvAdmissionBudget b;
        b.reserve(&pool, -1, 410254ULL, 131072ULL, /*track_slot_progress=*/false);
        REQ_CHECK(b.tokens == 541326ULL);
        REQ_CHECK(b.pages == 21149);
        REQ_CHECK(b.vmm_pages == 16189);
        REQ_CHECK(b.fits(&pool, 1048576ULL, 0ULL));

        // Verify slab count & MiB against 1 mapped slab (2,048 free pages) and 459 MiB above floor.
        const size_t pbytes[2] = {18432u, 4352u};
        ElasticKvVmm vmm;
        FakeVmmBackend be;
        REQ_CHECK(vmm.init(lay.pages, kDefaultSlabPages, 2u << 20, 2, pbytes));
        be.init_from(vmm);
        REQ_CHECK(vmm.map_slabs({0}, be) == MapResult::kOk);
        std::vector<int32_t> eager_slabs, lazy_slabs;
        vmm.select_slabs_to_map(b.pages, 0, eager_slabs);
        vmm.select_slabs_to_map(b.vmm_pages, 0, lazy_slabs);
        REQ_CHECK(eager_slabs.size() == 10u);
        REQ_CHECK(lazy_slabs.size() == 7u);
        const uint64_t eager_mib = estimate_required_mem_mib(vmm.estimate_map_additional_bytes(eager_slabs));
        const uint64_t lazy_mib  = estimate_required_mem_mib(vmm.estimate_map_additional_bytes(lazy_slabs));
        REQ_CHECK(eager_mib > 459ULL);
        REQ_CHECK(lazy_mib < 459ULL);
    }

    // 2. Small max_tokens <= 4,096 is 100% identical (`vmm_pages == pages`).
    {
        ds41::KvAdmissionBudget b;
        b.reserve(&pool, -1, 410254ULL, 4096ULL, false);
        REQ_CHECK(b.vmm_pages == b.pages);
        ds41::KvAdmissionBudget b2;
        b2.reserve(&pool, -1, 1000ULL, 512ULL, false);
        REQ_CHECK(b2.vmm_pages == b2.pages);
    }

    // 3. Consuming adoption (`track_slot_progress=false`) when parked donor is longer than prompt
    //    must NOT overcharge pages above donor_len, while active decode (`track_slot_progress=true`)
    //    tracks live progress monotonically up to full_end.
    {
        pool.slot_len[0] = 500000;
        ds41::KvAdmissionBudget adopt_b;
        adopt_b.reserve(&pool, 0, 410254ULL, 131072ULL, /*track_slot_progress=*/false);
        REQ_CHECK(adopt_b.vmm_pages == 0);
        REQ_CHECK(adopt_b.pages > 0); // logical budget still checks 541,326 - 500,000

        ds41::KvAdmissionBudget active_b;
        active_b.reserve(&pool, 0, 410254ULL, 131072ULL, /*track_slot_progress=*/true);
        // Active slot at 500,000 -> vmm target is 500,000 + 4,096 = 504,096 (~160 pages).
        const int expect_504k = ds41::kv_growth_pages(pool, 0, 504096);
        REQ_CHECK(active_b.vmm_pages == expect_504k && active_b.vmm_pages > 0 && active_b.vmm_pages < 170);

        // Near max_tokens end: clamped to full_end (541,326).
        pool.slot_len[0] = 540000;
        ds41::KvAdmissionBudget tail_b;
        tail_b.reserve(&pool, 0, 410254ULL, 131072ULL, /*track_slot_progress=*/true);
        REQ_CHECK(tail_b.vmm_pages == tail_b.pages);
        pool.slot_len[0] = 0;
    }

    // 4. ensure_decode_vmm_pages state machine: fast path, flush-recovery, lockstep grow,
    //    prefill-protection, wide->ordinary->K=0->victim-finish escalation, and fatal propagation!
    struct SimDecodeOps {
        int free_pg = 0;
        int prefill_pg = 0;
        int cushion_pg = 0;
        int flush_freed_pg = 0;
        bool flush_ok = true;
        int grow_can_add_pg = 0;
        bool grow_fatal = false;
        int flush_calls = 0;
        int grow_calls = 0;
        int last_grow_hard = -1;
        int last_grow_extra = -1;
        bool victim_fatal = false;
        struct Slot {
            uint64_t id;
            int generated;
            int owned_pages;
            int need_wide;
            int need_ord;
            int need_k0;
        };
        std::vector<Slot> slots;
        std::vector<uint64_t> finished_ids;

        int free_mapped() const { return free_pg; }
        int prefill_reserved() const { return prefill_pg; }
        int decode_step_pages(int cap) const {
            int s = 0;
            for (const auto& r : slots) {
                if (cap <= 1) s += r.need_k0;
                else if (cap <= kDecodeVmmOrdinaryStepRows) s += r.need_ord;
                else s += r.need_wide;
            }
            return s;
        }
        int cushion_pages() const { return cushion_pg; }
        bool flush_before_sync() {
            ++flush_calls;
            if (!flush_ok) return false;
            free_pg += flush_freed_pg;
            flush_freed_pg = 0;
            return true;
        }
        Ensure grow(int hard, int extra) {
            ++grow_calls;
            last_grow_hard = hard;
            last_grow_extra = extra;
            if (grow_fatal) return Ensure::kFatal;
            if (free_pg >= hard) return Ensure::kOk;
            const int deficit = hard - free_pg;
            if (deficit > grow_can_add_pg) return Ensure::kShort;
            const int add = std::min(grow_can_add_pg, deficit + std::max(0, extra));
            free_pg += add;
            grow_can_add_pg -= add;
            return Ensure::kOk;
        }
        int finish_one_victim() {
            if (victim_fatal) return -1;
            size_t best = slots.size();
            for (size_t i = 0; i < slots.size(); ++i) {
                if (slots[i].need_k0 <= 0) continue;
                if (best == slots.size() || slots[i].generated > slots[best].generated ||
                    (slots[i].generated == slots[best].generated && slots[i].id > slots[best].id)) {
                    best = i;
                }
            }
            if (best == slots.size()) return 0;
            free_pg += slots[best].owned_pages;
            finished_ids.push_back(slots[best].id);
            slots.erase(slots.begin() + static_cast<std::ptrdiff_t>(best));
            return 1;
        }
    };

    // 4a. Fast path: zero flushes, zero grows.
    {
        SimDecodeOps ops;
        ops.free_pg = 500;
        ops.prefill_pg = 400;
        ops.slots = {{1, 100, 100, 84, 4, 4}};
        const auto p = ensure_decode_vmm_pages(ops, 2048, 32);
        REQ_CHECK(p.outcome == DecodeVmmOutcome::kOk && !p.grew_path && ops.flush_calls == 0 && ops.grow_calls == 0);
    }
    // 4b. Pending truncate flush alone frees enough pages -> zero VMM grow RPCs!
    {
        SimDecodeOps ops;
        ops.free_pg = 10;
        ops.prefill_pg = 10;
        ops.flush_freed_pg = 20;
        ops.slots = {{1, 100, 100, 8, 8, 4}};
        const auto p = ensure_decode_vmm_pages(ops, 32, 32);
        REQ_CHECK(p.outcome == DecodeVmmOutcome::kOk && p.grew_path && ops.flush_calls == 1 && ops.grow_calls == 0);
    }
    // 4c. Decode crosses slab boundary with active prefill prompt -> grows with cushion + fork reserve,
    //     never stealing prefill_reserved pages!
    {
        SimDecodeOps ops;
        ops.free_pg = 300;
        ops.prefill_pg = 300;
        ops.cushion_pg = 460;
        ops.grow_can_add_pg = 2048;
        ops.slots = {{1, 4096, 16200, 4, 4, 4}};
        const auto p = ensure_decode_vmm_pages(ops, 32, 32);
        REQ_CHECK(p.outcome == DecodeVmmOutcome::kOk && p.grew_path && ops.grow_calls == 1);
        REQ_CHECK(ops.last_grow_hard == 304 && ops.last_grow_extra == (460 - 304) + kForkReservePages);
        REQ_CHECK(ops.free_pg >= ops.prefill_pg + 4);
    }
    // 4d. Tight RAM Level 2: wide_verify needs 84 pages (fails), ordinary needs 4 pages (fits without growing!).
    {
        SimDecodeOps ops;
        ops.free_pg = 20;
        ops.prefill_pg = 10;
        ops.grow_can_add_pg = 0;
        ops.slots = {{1, 5000, 16000, 84, 4, 0}};
        const auto p = ensure_decode_vmm_pages(ops, 2048, 32);
        REQ_CHECK(p.outcome == DecodeVmmOutcome::kNoWide && p.no_wide() && !p.force_k0() && p.finished == 0);
    }
    // 4e. Tight RAM Level 3: ordinary needs 4 pages (fails), K=0 needs 0 pages (mid-page owned) -> finishes page cleanly!
    {
        SimDecodeOps ops;
        ops.free_pg = 10;
        ops.prefill_pg = 10;
        ops.grow_can_add_pg = 0;
        ops.slots = {{1, 5000, 16000, 84, 4, 0}};
        const auto p = ensure_decode_vmm_pages(ops, 2048, 32);
        REQ_CHECK(p.outcome == DecodeVmmOutcome::kForceK0 && p.no_wide() && p.force_k0() && p.finished == 0);
    }
    // 4f. Tight RAM Level 4: multi-stream floor hit -> finishes highest-generated needing victim, frees its
    //     pages in lockstep, and lets the other concurrent stream continue cleanly!
    {
        SimDecodeOps ops;
        ops.free_pg = 10;
        ops.prefill_pg = 10;
        ops.grow_can_add_pg = 0;
        ops.slots = {
            {10, 200,  500,  4, 4, 4},
            {20, 9000, 8000, 4, 4, 4}, // highest generated -> picked first!
            {30, 50,   200,  0, 0, 0}, // needs 0 pages -> untouched
        };
        const auto p = ensure_decode_vmm_pages(ops, 32, 32);
        REQ_CHECK(p.outcome == DecodeVmmOutcome::kForceK0 && p.finished == 1);
        REQ_CHECK(ops.finished_ids.size() == 1u && ops.finished_ids[0] == 20ULL);
        REQ_CHECK(ops.slots.size() == 2u && ops.free_pg == 8010);
        REQ_CHECK(ops.free_pg >= ops.prefill_pg + ops.decode_step_pages(1));
    }
    // 4g. Fatal error propagation: flush failure, grow fatal, and victim-finish fatal all return kFatal!
    {
        SimDecodeOps ops;
        ops.free_pg = 0;
        ops.flush_ok = false;
        ops.slots = {{1, 10, 10, 4, 4, 4}};
        REQ_CHECK(ensure_decode_vmm_pages(ops, 32, 32).outcome == DecodeVmmOutcome::kFatal);
    }
    {
        SimDecodeOps ops;
        ops.free_pg = 0;
        ops.grow_fatal = true;
        ops.slots = {{1, 10, 10, 4, 4, 4}};
        REQ_CHECK(ensure_decode_vmm_pages(ops, 32, 32).outcome == DecodeVmmOutcome::kFatal);
    }
    {
        SimDecodeOps ops;
        ops.free_pg = 0;
        ops.grow_can_add_pg = 0;
        ops.victim_fatal = true;
        ops.slots = {{1, 10, 10, 4, 4, 4}};
        REQ_CHECK(ensure_decode_vmm_pages(ops, 32, 32).outcome == DecodeVmmOutcome::kFatal);
    }

    // 5. End-to-end 4-rank lockstep decode growth across multiple slab boundaries + floor stop!
    {
        FourRankCluster cl;
        cl.init(/*total_pages=*/8192, /*slab_pages=*/2048); // 4 slabs total
        // Start with 1 mapped slab on all 4 ranks (2,048 free pages).
        for (int r = 0; r < 4; ++r) REQ_CHECK(cl.vmm[r].map_slabs({0}, cl.be[r]) == MapResult::kOk);
        // Simulate 1 active request occupying 2,046 pages -> only 2 free pages left; crossing into slab 1.
        for (int r = 0; r < 4; ++r) {
            for (int p = 0; p < 2046; ++p) REQ_CHECK(cl.vmm[r].alloc_page() >= 0);
        }
        std::vector<int32_t> to_map;
        cl.vmm[0].select_slabs_to_map(/*need_free=*/4, /*headroom=*/0, to_map);
        REQ_CHECK(to_map.size() == 1u && to_map[0] == 1);
        // Execute lockstep ring grow across all 4 ranks.
        RingVote ring(4);
        TxOutcome outs[4]{};
        std::thread th[4];
        for (int r = 0; r < 4; ++r) {
            th[r] = std::thread([&, r] {
                outs[r] = run_ring_grow(
                    []() noexcept { return false; },
                    [&]() noexcept { return cl.vmm[r].map_slabs(to_map, cl.be[r]); },
                    [&]() noexcept { return cl.vmm[r].unmap_slabs(to_map, cl.be[r]); },
                    RingVote::Rank{ring, r});
            });
        }
        for (auto& t : th) t.join();
        for (int r = 0; r < 4; ++r) {
            REQ_CHECK(outs[r] == TxOutcome::kCommitted);
            REQ_CHECK(cl.vmm[r].mapped_slabs() == 2 && cl.vmm[r].free_pages() == 2050);
        }
    }

    // 6. Source wiring contract: submit, nvme_kv restore, shrink, and step_tp4 all wire vmm_pages
    //    and ensure_decode_vmm_pages cleanly!
    auto slurp_compact = [](const char* path) {
        std::ifstream in(path);
        std::string s((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        s.erase(std::remove_if(s.begin(), s.end(), [](char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }), s.end());
        return s;
    };
    const std::string api = slurp_compact("src/engine/14_c_api.cuh");
    REQ_CHECK(api.find("ensure_kv_vmm_pages_lockstep_locked(engine,budget.vmm_pages,ds41::kv_vmm::kForkReservePages") != std::string::npos);
    REQ_CHECK(api.find("b.vmm_pages-=shared;") != std::string::npos);
    REQ_CHECK(api.find("ds41::kv_vmm::vmm_physical_target_end(prompt_len") != std::string::npos);
    const std::string common = slurp_compact("src/engine/10_step_common.cuh");
    REQ_CHECK(common.find("reserved_free_pages=active_b.vmm_pages+ds41::kv_vmm::kForkReservePages;") != std::string::npos);
    const std::string nvme = slurp_compact("src/engine/10b_nvme_kv.cuh");
    REQ_CHECK(nvme.find("ensure_kv_vmm_pages_lockstep_locked(engine,b.vmm_pages,ds41::kv_vmm::kForkReservePages") != std::string::npos);
    const std::string step = slurp_compact("src/engine/12_step_tp4.cuh");
    REQ_CHECK(step.find("ds41::kv_vmm::ensure_decode_vmm_pages(vmm_ops,init_rows_cap,ord_rows_cap)") != std::string::npos);
    REQ_CHECK(step.find("decode_vmm_prefill_reserved+growth+private_pages<=pool.free_mapped_pages()") != std::string::npos);
    REQ_CHECK(step.find("!vmm_tight_no_wide&&engine->wide_verify_cfg.enabled()") != std::string::npos);
    REQ_CHECK(step.find("!vmm_tight_force_k0") != std::string::npos);
}

void test_lazy_vision_kv_reserve_and_combined_make_room() {
    // 1. Lazy-vision reserve helpers: 0 when off or already loaded, 1280 MiB when lazy & unloaded.
    REQ_CHECK(lazy_vision_kv_reserve_mib(false, false) == 0ULL);
    REQ_CHECK(lazy_vision_kv_reserve_mib(false, true) == 0ULL);
    REQ_CHECK(lazy_vision_kv_reserve_mib(true, true) == 0ULL);
    REQ_CHECK(lazy_vision_kv_reserve_mib(true, false) == kLazyVisionKvReserveMiB);
    REQ_CHECK(kLazyVisionKvReserveMiB == 1280ULL);

    // 2. Pressure margin & threshold: raises empty-slab shrink threshold above unloaded lazy Vision
    //    need WITHOUT double-counting when cmd.floor_mib already includes the lazy Vision reserve.
    REQ_CHECK(effective_kv_pressure_margin_mib(1024ULL, 0ULL) == 1024ULL);
    REQ_CHECK(effective_kv_pressure_margin_mib(1024ULL, kLazyVisionKvReserveMiB) == 1280ULL);
    REQ_CHECK(effective_kv_pressure_margin_mib(2048ULL, kLazyVisionKvReserveMiB) == 2048ULL);
    REQ_CHECK(effective_kv_pressure_threshold_mib(3584ULL, 3584ULL, 1024ULL, 0ULL) == 4608ULL);
    REQ_CHECK(effective_kv_pressure_threshold_mib(4864ULL, 3584ULL, 1024ULL, 0ULL) == 4864ULL);
    REQ_CHECK(effective_kv_pressure_threshold_mib(4864ULL, 3584ULL, 1024ULL, kLazyVisionKvReserveMiB) == 4864ULL);
    REQ_CHECK(effective_kv_pressure_threshold_mib(0ULL, 3584ULL, 1024ULL, kLazyVisionKvReserveMiB) == 4864ULL);
    REQ_CHECK(effective_kv_pressure_threshold_mib(3584ULL, 4096ULL, 1024ULL, 0ULL) == 5120ULL);

    // 2b. W=2 run_ring_grow worker pressure vote with raised cmd.floor_mib = 4864 (3584 + 1280):
    //     avail=4900, 5500, 6100 must commit with worker_press=false (never double-count to 6144!);
    //     avail=4800 (< 4864) must report worker_press=true.
    for (uint64_t worker_avail : {4900ULL, 5500ULL, 6100ULL, 4800ULL}) {
        const uint64_t eff_floor = 4864ULL;
        const uint64_t local_floor = 3584ULL;
        const uint64_t thresh = effective_kv_pressure_threshold_mib(
            eff_floor, local_floor, kDefaultPressureMarginMiB, kLazyVisionKvReserveMiB);
        RingVote ring(2);
        TxOutcome outs[2]{};
        bool wpress[2]{};
        std::thread th[2];
        for (int r = 0; r < 2; ++r) {
            th[r] = std::thread([&, r] {
                outs[r] = run_ring_grow(
                    [&, r]() noexcept { return r != 0 && worker_avail < thresh; },
                    []() noexcept { return MapResult::kOk; },
                    []() noexcept { return true; },
                    RingVote::Rank{ring, r}, &wpress[r]);
            });
        }
        for (auto& t : th) t.join();
        REQ_CHECK(outs[0] == TxOutcome::kCommitted && outs[1] == TxOutcome::kCommitted);
        REQ_CHECK(wpress[0] == (worker_avail < 4864ULL));
    }

    // 3. Grow floor protects unloaded lazy Vision against soft/headroom and while parked prompts
    //    can be evicted, while still allowing hard active-request growth down to base_floor_mib.
    REQ_CHECK(effective_kv_grow_floor_mib(3584ULL, 0ULL, true) == 3584ULL);
    REQ_CHECK(effective_kv_grow_floor_mib(3584ULL, kLazyVisionKvReserveMiB, false) == 3584ULL);
    REQ_CHECK(effective_kv_grow_floor_mib(3584ULL, kLazyVisionKvReserveMiB, true) == 4864ULL);
    REQ_CHECK(effective_kv_grow_floor_mib(std::numeric_limits<uint64_t>::max() - 10ULL,
                                          kLazyVisionKvReserveMiB, true) ==
              std::numeric_limits<uint64_t>::max());

    // 3b. Two-rank L5-Rebal asymmetric lazy-Vision reserves (Rank 0 = 0 MiB, Rank 1 = 1,280 MiB):
    //     Wire flag propagates `protect_lazy_vision` so Rank 1 enforces its own 1,280 MiB reserve
    //     during soft/evictable KV growth, without double-counting when Rank 0 holds the reserve.
    {
        // W=1 / non-L5-Rebal Rank 0: cmd_floor already includes +1280 -> no double-counting.
        REQ_CHECK(effective_kv_rank_grow_floor_mib(4864ULL, 3584ULL, kLazyVisionKvReserveMiB, true) == 4864ULL);
        // L5-Rebal Rank 0 (reserve=0) vs Rank 1 (reserve=1280):
        REQ_CHECK(effective_kv_rank_grow_floor_mib(3584ULL, 3584ULL, 0ULL, true) == 3584ULL);
        REQ_CHECK(effective_kv_rank_grow_floor_mib(3584ULL, 3584ULL, kLazyVisionKvReserveMiB, true) == 4864ULL);
        REQ_CHECK(effective_kv_rank_grow_floor_mib(3584ULL, 3584ULL, kLazyVisionKvReserveMiB, false) == 3584ULL);

        // 2-rank ring grow simulation with reserves (0, 1280), base_floor=3584, slab_cost=45 MiB:
        // Rank 0 has plenty of RAM (8000 MiB), Rank 1 has 4700 MiB (above base 3584+45, below 4864+45).
        // - Soft/evictable grow (`protect=true`): Rank 1 rejects -> BOTH ranks roll back cleanly.
        // - Hard active-only grow (`protect=false`): BOTH ranks commit.
        const uint64_t reserves[2] = {0ULL, kLazyVisionKvReserveMiB};
        const uint64_t avails[2]   = {8000ULL, 4700ULL};
        for (const bool protect : {true, false}) {
            const uint64_t cmd_floor = effective_kv_grow_floor_mib(3584ULL, reserves[0], protect);
            REQ_CHECK(cmd_floor == 3584ULL);
            RingVote ring(2);
            TxOutcome outs[2]{};
            int unmapped[2] = {0, 0};
            std::thread th[2];
            for (int r = 0; r < 2; ++r) {
                th[r] = std::thread([&, r] {
                    const uint64_t rf = effective_kv_rank_grow_floor_mib(
                        cmd_floor, 3584ULL, reserves[r], protect);
                    outs[r] = run_ring_grow(
                        []() noexcept { return false; },
                        [&, rf]() noexcept {
                            return (avails[r] >= rf + 45ULL) ? MapResult::kOk : MapResult::kRejectedClean;
                        },
                        [&, r]() noexcept { ++unmapped[r]; return true; },
                        RingVote::Rank{ring, r});
                });
            }
            for (auto& t : th) t.join();
            if (protect) {
                REQ_CHECK(outs[0] == TxOutcome::kRejected && outs[1] == TxOutcome::kRejected);
                REQ_CHECK(unmapped[0] == 1 && unmapped[1] == 0);
            } else {
                REQ_CHECK(outs[0] == TxOutcome::kCommitted && outs[1] == TxOutcome::kCommitted);
                REQ_CHECK(unmapped[0] == 0 && unmapped[1] == 0);
            }
        }
    }

    // 4. Exact non-truncated reclaimable MiB across 16 slabs (~44.5 MiB/slab -> 667 MiB vs 660 MiB).
    const size_t bytes_16_slabs = size_t{16} * 46661632ULL;
    REQ_CHECK(kv_vmm_reclaimable_mib(bytes_16_slabs, 16, 1) == 667ULL);
    REQ_CHECK(kv_vmm_reclaimable_mib(bytes_16_slabs, 16, 16) == 0ULL);
    REQ_CHECK(kv_vmm_reclaimable_mib(bytes_16_slabs, 0, 1) == 0ULL);
    REQ_CHECK(kv_vmm_reclaimable_mib(0u, 16, 1) == 0ULL);

    // 5. End-to-end ensure_free_pages with unloaded lazy Vision (floor=3584, reserve=1280 -> 4864):
    //    (a) With a stale parked prompt (e.g. pre-compaction 169K slot) and MemAvailable=4700 MiB,
    //        KV VMM refuses to map new slabs into lazy Vision headroom and evicts the parked prompt
    //        to reuse its already-mapped pages -> MemAvailable stays 4700 MiB (0 new slabs mapped!).
    {
        struct LazyVisOps {
            int free_pg = 1000;
            int total_free_pg = 10000;
            int parked_slots = 1;
            int parked_pages = 6602;
            uint64_t avail_mib = 4700ULL;
            uint64_t base_floor = 3584ULL;
            uint64_t lazy_res = kLazyVisionKvReserveMiB;
            int hard_need = 2000;
            int slabs_mapped = 0;
            int evictions = 0;
            GrowPace::TimePoint now() const { return GrowPace::TimePoint{}; }
            int free_mapped() const { return free_pg; }
            int free_total() const { return total_free_pg; }
            GrowTry grow(int pages, int headroom) {
                const bool is_soft = (pages > hard_need) || (headroom > 0);
                const bool has_evictable = (parked_slots > 0);
                const uint64_t eff_floor = effective_kv_grow_floor_mib(
                    base_floor, lazy_res, is_soft || has_evictable);
                const int need_slabs = std::max(1, (pages - free_pg + 2047) / 2048) + headroom;
                const uint64_t need_mib = static_cast<uint64_t>(need_slabs) * 45ULL;
                if (avail_mib < eff_floor + need_mib) return GrowTry::kRefused;
                avail_mib -= need_mib;
                free_pg += need_slabs * 2048;
                slabs_mapped += need_slabs;
                return GrowTry::kCommitted;
            }
            void slow_refusal(GrowPace::TimePoint) const {}
            bool release() { return true; }
            int evict() {
                if (parked_slots <= 0) return 0;
                --parked_slots;
                ++evictions;
                free_pg += parked_pages;
                return 1;
            }
        } ops;
        GrowPace pace{};
        REQ_CHECK(ensure_free_pages(ops, pace, /*hard=*/2000, /*reserve=*/64, /*headroom=*/2) == Ensure::kOk);
        REQ_CHECK(ops.evictions == 1 && ops.slabs_mapped == 0 && ops.avail_mib == 4700ULL);
    }

    //    (b) With ZERO evictable parked slots and MemAvailable=4400 MiB (between 3584 and 4864),
    //        a large active text request still grows its required hard pages down to 3584 MiB,
    //        while soft reserve and warm headroom slabs never dip below 4864 MiB!
    {
        struct ActiveOnlyOps {
            int free_pg = 500;
            int total_free_pg = 10000;
            uint64_t avail_mib = 4400ULL;
            uint64_t base_floor = 3584ULL;
            uint64_t lazy_res = kLazyVisionKvReserveMiB;
            int hard_need = 4000;
            int slabs_mapped = 0;
            int soft_refusals = 0;
            GrowPace::TimePoint now() const { return GrowPace::TimePoint{}; }
            int free_mapped() const { return free_pg; }
            int free_total() const { return total_free_pg; }
            GrowTry grow(int pages, int headroom) {
                const bool is_soft = (pages > hard_need) || (headroom > 0);
                const uint64_t eff_floor = effective_kv_grow_floor_mib(base_floor, lazy_res, is_soft);
                const int need_slabs = std::max(1, (pages - free_pg + 2047) / 2048) + headroom;
                const uint64_t need_mib = static_cast<uint64_t>(need_slabs) * 45ULL;
                if (avail_mib < eff_floor + need_mib) {
                    if (is_soft) ++soft_refusals;
                    return GrowTry::kRefused;
                }
                avail_mib -= need_mib;
                free_pg += need_slabs * 2048;
                slabs_mapped += need_slabs;
                return GrowTry::kCommitted;
            }
            void slow_refusal(GrowPace::TimePoint) const {}
            bool release() { return true; }
            int evict() { return 0; }
        } ops;
        GrowPace pace{};
        REQ_CHECK(ensure_free_pages(ops, pace, /*hard=*/4000, /*reserve=*/64, /*headroom=*/2) == Ensure::kOk);
        REQ_CHECK(ops.slabs_mapped == 2 && ops.free_pg == 4596 && ops.soft_refusals >= 2);
        REQ_CHECK(ops.avail_mib == 4310ULL); // only hard 2 slabs (90 MiB), zero headroom slabs
    }

    // 6. Combined KV + Engram make_room_idle:
    //    (a) MemAvailable=3960, need=4787 (deficit=827), reclaimable KV=667 (< 827),
    //        Engram pressure trim=264 -> combined 667+264=931 >= 827!
    {
        uint64_t avail = 3960ULL;
        int evictions = 0;
        // Without extra_reclaimable_mib (Engram trim off): short-circuits, drops 0 parked prompts.
        REQ_CHECK(make_room_idle(
            /*need=*/4787ULL, /*spare=*/164ULL, /*reclaimable=*/667ULL,
            [&](uint64_t& m) { m = avail; return true; },
            [&] { return true; },
            [&] { ++evictions; avail += 667ULL; return 1; },
            /*extra_reclaimable_mib=*/0ULL) == MakeRoom::kShort);
        REQ_CHECK(evictions == 0 && avail == 3960ULL);

        // With extra_reclaimable_mib=264: stops evicting as soon as avail + 264 >= 4787 (i.e. >= 4523),
        // keeping the remaining parked prompt instead of draining all 667 MiB!
        int remaining_prompts = 3; // 3 x 222 MiB = 666 MiB (actually 667)
        const uint64_t chunk_mib[3] = {280ULL, 290ULL, 97ULL};
        const MakeRoom r_kv = make_room_idle(
            /*need=*/4787ULL, /*spare=*/164ULL, /*reclaimable=*/667ULL,
            [&](uint64_t& m) { m = avail; return true; },
            [&] { return true; },
            [&] {
                if (remaining_prompts <= 0) return 0;
                const int idx = 3 - remaining_prompts;
                --remaining_prompts;
                ++evictions;
                avail += chunk_mib[idx];
                return 1;
            },
            /*extra_reclaimable_mib=*/264ULL);
        // After 2 evictions: 3960 + 280 + 290 = 4530 >= 4523 (= 4787 - 264), stops with 1 prompt kept!
        REQ_CHECK(r_kv == MakeRoom::kShort && evictions == 2 && remaining_prompts == 1 && avail == 4530ULL);
        size_t trim_gap = 0u;
        const MakeRoom r_eng = try_engram_trim_fallback(
            /*need=*/4787ULL,
            [&](uint64_t& m) { m = avail; return true; },
            [&](size_t gap_bytes) {
                trim_gap = gap_bytes;
                if (gap_bytes > (size_t{264} << 20u)) return false;
                avail += 264ULL;
                return true;
            });
        REQ_CHECK(r_eng == MakeRoom::kEnough && trim_gap == (size_t{257} << 20u) && avail == 4794ULL);
    }

    //    (b) Engram alone covers deficit (deficit=260, KV=250 < 260, Engram=264 >= 260):
    //        make_room_idle MUST return kShort with ZERO evictions so all parked prompts stay intact!
    {
        uint64_t avail = 4527ULL;
        int evictions = 0;
        REQ_CHECK(make_room_idle(
            /*need=*/4787ULL, /*spare=*/164ULL, /*reclaimable=*/250ULL,
            [&](uint64_t& m) { m = avail; return true; },
            [&] { return true; },
            [&] { ++evictions; avail += 150ULL; return 1; },
            /*extra_reclaimable_mib=*/264ULL) == MakeRoom::kShort);
        REQ_CHECK(evictions == 0 && avail == 4527ULL);
    }

    //    (c) KV alone covers deficit (deficit=500, KV=667 >= 500, Engram=264):
    //        make_room_idle completes via KV alone (kEnough) without burning one-shot Engram trim!
    {
        uint64_t avail = 4287ULL;
        int evictions = 0;
        REQ_CHECK(make_room_idle(
            /*need=*/4787ULL, /*spare=*/100ULL, /*reclaimable=*/667ULL,
            [&](uint64_t& m) { m = avail; return true; },
            [&] { return true; },
            [&] {
                if (evictions >= 2) return 0;
                ++evictions;
                avail += 333ULL;
                return 1;
            },
            /*extra_reclaimable_mib=*/264ULL) == MakeRoom::kEnough);
        REQ_CHECK(evictions == 2 && avail == 4953ULL);
    }

    // 7. Source wiring contract in src/engine/10_step_common.cuh
    std::ifstream in("src/engine/10_step_common.cuh");
    std::string common((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    REQ_CHECK(common.find("kv_vmm_lazy_vision_reserve_mib") != std::string::npos);
    REQ_CHECK(common.find("effective_kv_pressure_margin_mib") != std::string::npos);
    REQ_CHECK(common.find("effective_kv_pressure_threshold_mib") != std::string::npos);
    REQ_CHECK(common.find("effective_kv_grow_floor_mib") != std::string::npos);
    REQ_CHECK(common.find("effective_kv_rank_grow_floor_mib") != std::string::npos);
    REQ_CHECK(common.find("kKvVmmFlagProtectLazyVision") != std::string::npos);
    REQ_CHECK(common.find("kv_vmm_trim_host_heap_best_effort") != std::string::npos);
    REQ_CHECK(common.find("kv_vmm_reclaimable_mib") != std::string::npos);
    REQ_CHECK(common.find("pressure_trim_max_reclaim_bytes") != std::string::npos);
    REQ_CHECK(common.find("run_kv_make_room(0ULL)") != std::string::npos);
}

} // namespace

int main() {
    test_lowest_free_bitmap();
    test_granule_refcounts_and_interior_unmap();
    test_resident_tokens_with_shared_vmm_pages();
    test_driver_fault_injection_and_quarantine();
    test_zero_heap_allocations_on_hot_tx_path();
    test_slow_pages_refuse_in_time_and_get_further();
    test_slow_growth_is_not_repeated();
    test_slow_growth_ends_and_keeps_nothing();
    test_vmm_env_defaults_and_rollback();
    test_meminfo_engram_floor_and_startup_digest();
    test_hot_cache_leaves_the_startup_buffers();
    test_ring_grow_and_shrink();
    test_ring_pressure_after_the_change();
    test_ring_fault_between_two_messages();
    test_ring_waits_for_a_slow_rank();
    test_control_channel_and_nvme_faults();
    test_make_room_idle();
    test_engram_trim_fallback();
    test_ring_probe_votes();
    test_shrink_policy_pressure_and_active_reserve();
    test_teardown_quarantine_and_transfer_buffer_preservation();
    test_map_diag_reasons();
    test_lazy_decode_cushion_and_decode_time_vmm_growth();
    test_lazy_vision_kv_reserve_and_combined_make_room();
    std::printf("PASS test_kv_vmm_host (%d checks)\n", g_checks);
    return 0;
}
