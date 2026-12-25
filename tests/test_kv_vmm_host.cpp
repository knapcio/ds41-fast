// tests/test_kv_vmm_host.cpp — Host unit & fault-injection tests for Elastic CUDA VMM KV Pool (`DS41_KV_VMM`)
// Uses unconditional REQ_CHECK (never assert) so release builds (-DNDEBUG -Werror) exercise every invariant.
#include "ds41_ctrl_fastpath.hpp"
#include "ds41_kv_grow.hpp"
#include "ds41_kv_make_room.hpp"
#include "ds41_kv_vmm.hpp"
#include "ds41_nvme_kv_tier.hpp"
#include "ds41_prefix_resume.hpp"
#include "ds41_spec.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <poll.h>
#include <sys/socket.h>
#include <mutex>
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

static void test_four_rank_protocol_real_threads_and_faults() {
    // 1. Happy path: 4 ranks grow commit + worker pressure propagation + shrink commit + shrink reject
    {
        FourRankCluster cl;
        cl.init();
        const std::vector<int32_t> grow_slabs = {0, 1};
        const uint32_t tx1 = 101u;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);

        GrowVoteOutcome w_out[3]{};
        std::thread workers[3];
        for (int w = 0; w < 3; ++w) {
            workers[w] = std::thread([&, w]() {
                const int r = w + 1;
                const uint8_t press = (r == 2) ? uint8_t{1} : uint8_t{0}; // Rank 2 reports pressure!
                w_out[w] = run_worker_grow_transaction(
                    tx1, /*already_faulted=*/false, press,
                    [&]() noexcept { return cl.vmm[r].map_slabs(grow_slabs, cl.be[r]); },
                    [&]() noexcept { return cl.vmm[r].unmap_slabs(grow_slabs, cl.be[r]); },
                    [&](const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.worker_fds[w], &m, sizeof(m), dl); },
                    [&](WireVmmMsg& m) noexcept { return cl.worker_rx[w].read_exact_deadline(cl.worker_fds[w], &m, sizeof(m), 3000); });
            });
        }
        bool any_press = false;
        const GrowVoteOutcome c_out = run_coord_grow_transaction(
            tx1, 3, 0u,
            [&]() noexcept { return cl.vmm[0].map_slabs(grow_slabs, cl.be[0]); },
            [&]() noexcept { return cl.vmm[0].unmap_slabs(grow_slabs, cl.be[0]); },
            [&](int w, const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.coord_fds[w], &m, sizeof(m), dl); },
            [&](int w, WireVmmMsg& m) noexcept { return sock_recv_deadline(cl.coord_fds[w], &m, sizeof(m), dl); },
            &any_press);
        for (int w = 0; w < 3; ++w) workers[w].join();

        REQ_CHECK(c_out == GrowVoteOutcome::kCommitted);
        REQ_CHECK(any_press); // Worker 2's pressure flag propagated to Rank 0!
        for (int w = 0; w < 3; ++w) REQ_CHECK(w_out[w] == GrowVoteOutcome::kCommitted);
        for (int r = 0; r < 4; ++r) {
            REQ_CHECK(cl.vmm[r].mapped_slabs() == 2);
            REQ_CHECK(cl.vmm[r].physical_mapped_bytes() == cl.be[r].count_mapped() * (2u << 20));
        }

        // Shrink pre-mutation REJECT when Rank 1 holds a live page in slab 1 (0 ranks unmap!)
        const int32_t live_pg = cl.vmm[1].alloc_page();
        REQ_CHECK(live_pg == 0);
        const std::vector<int32_t> shrink_slabs = {0};
        const uint32_t tx2 = 102u;
        ShrinkVoteOutcome sw_out[3]{};
        for (int w = 0; w < 3; ++w) {
            workers[w] = std::thread([&, w]() {
                const int r = w + 1;
                sw_out[w] = run_worker_shrink_transaction(
                    tx2, false, 0u,
                    [&]() noexcept {
                        return cl.vmm[r].validate_shrink_slabs(shrink_slabs)
                            ? ShrinkValResult::kValid : ShrinkValResult::kRejectClean;
                    },
                    [&]() noexcept { return cl.vmm[r].unmap_slabs(shrink_slabs, cl.be[r]); },
                    [&](const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.worker_fds[w], &m, sizeof(m), dl); },
                    [&](WireVmmMsg& m) noexcept { return cl.worker_rx[w].read_exact_deadline(cl.worker_fds[w], &m, sizeof(m), 3000); });
            });
        }
        const ShrinkVoteOutcome sc_out = run_coord_shrink_transaction(
            tx2, 3, 0u,
            [&]() noexcept {
                return cl.vmm[0].validate_shrink_slabs(shrink_slabs)
                    ? ShrinkValResult::kValid : ShrinkValResult::kRejectClean;
            },
            [&]() noexcept { return cl.vmm[0].unmap_slabs(shrink_slabs, cl.be[0]); },
            [&](int w, const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.coord_fds[w], &m, sizeof(m), dl); },
            [&](int w, WireVmmMsg& m) noexcept { return sock_recv_deadline(cl.coord_fds[w], &m, sizeof(m), dl); });
        for (int w = 0; w < 3; ++w) workers[w].join();
        REQ_CHECK(sc_out == ShrinkVoteOutcome::kRejected);
        for (int w = 0; w < 3; ++w) REQ_CHECK(sw_out[w] == ShrinkVoteOutcome::kRejected);
        for (int r = 0; r < 4; ++r) REQ_CHECK(cl.vmm[r].mapped_slabs() == 2); // zero ranks mutated!

        // Free page on Rank 1, now shrink COMMITS across all 4 ranks!
        REQ_CHECK(cl.vmm[1].free_page(live_pg));
        const uint32_t tx3 = 103u;
        for (int w = 0; w < 3; ++w) {
            workers[w] = std::thread([&, w]() {
                const int r = w + 1;
                sw_out[w] = run_worker_shrink_transaction(
                    tx3, false, 0u,
                    [&]() noexcept {
                        return cl.vmm[r].validate_shrink_slabs(shrink_slabs)
                            ? ShrinkValResult::kValid : ShrinkValResult::kRejectClean;
                    },
                    [&]() noexcept { return cl.vmm[r].unmap_slabs(shrink_slabs, cl.be[r]); },
                    [&](const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.worker_fds[w], &m, sizeof(m), dl); },
                    [&](WireVmmMsg& m) noexcept { return cl.worker_rx[w].read_exact_deadline(cl.worker_fds[w], &m, sizeof(m), 3000); });
            });
        }
        const ShrinkVoteOutcome sc2 = run_coord_shrink_transaction(
            tx3, 3, 0u,
            [&]() noexcept {
                return cl.vmm[0].validate_shrink_slabs(shrink_slabs)
                    ? ShrinkValResult::kValid : ShrinkValResult::kRejectClean;
            },
            [&]() noexcept { return cl.vmm[0].unmap_slabs(shrink_slabs, cl.be[0]); },
            [&](int w, const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.coord_fds[w], &m, sizeof(m), dl); },
            [&](int w, WireVmmMsg& m) noexcept { return sock_recv_deadline(cl.coord_fds[w], &m, sizeof(m), dl); });
        for (int w = 0; w < 3; ++w) workers[w].join();
        REQ_CHECK(sc2 == ShrinkVoteOutcome::kCommitted);
        for (int w = 0; w < 3; ++w) REQ_CHECK(sw_out[w] == ShrinkVoteOutcome::kCommitted);
        for (int r = 0; r < 4; ++r) REQ_CHECK(cl.vmm[r].mapped_slabs() == 1);

        // Async GPU fault discovered during shrink validation on Worker 2 -> ALL 4 ranks escalate to kFatal!
        const uint32_t tx4 = 104u;
        const std::vector<int32_t> shrink_slabs2 = {1};
        for (int w = 0; w < 3; ++w) {
            workers[w] = std::thread([&, w]() {
                const int r = w + 1;
                sw_out[w] = run_worker_shrink_transaction(
                    tx4, false, 0u,
                    [&]() noexcept {
                        if (r == 2) return ShrinkValResult::kFatal; // simulates newly published GPU fence loss!
                        return cl.vmm[r].validate_shrink_slabs(shrink_slabs2)
                            ? ShrinkValResult::kValid : ShrinkValResult::kRejectClean;
                    },
                    [&]() noexcept { return cl.vmm[r].unmap_slabs(shrink_slabs2, cl.be[r]); },
                    [&](const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.worker_fds[w], &m, sizeof(m), dl); },
                    [&](WireVmmMsg& m) noexcept { return cl.worker_rx[w].read_exact_deadline(cl.worker_fds[w], &m, sizeof(m), 3000); });
            });
        }
        const ShrinkVoteOutcome sc3 = run_coord_shrink_transaction(
            tx4, 3, 0u,
            [&]() noexcept {
                return cl.vmm[0].validate_shrink_slabs(shrink_slabs2)
                    ? ShrinkValResult::kValid : ShrinkValResult::kRejectClean;
            },
            [&]() noexcept { return cl.vmm[0].unmap_slabs(shrink_slabs2, cl.be[0]); },
            [&](int w, const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.coord_fds[w], &m, sizeof(m), dl); },
            [&](int w, WireVmmMsg& m) noexcept { return sock_recv_deadline(cl.coord_fds[w], &m, sizeof(m), dl); });
        for (int w = 0; w < 3; ++w) workers[w].join();
        REQ_CHECK(sc3 == ShrinkVoteOutcome::kFatal);
        for (int w = 0; w < 3; ++w) REQ_CHECK(sw_out[w] == ShrinkVoteOutcome::kFatal);
        for (int r = 0; r < 4; ++r) REQ_CHECK(cl.vmm[r].mapped_slabs() == 1); // zero ranks unmapped!
    }

    // 2. Rank 2 rejects cleanly -> ALL 4 ranks roll back cleanly (`kRejected`, 0 physical bytes)
    {
        FourRankCluster cl;
        cl.init();
        cl.be[2].fail_map_clean_after = 2; // Rank 2 rejects
        const std::vector<int32_t> slabs = {0, 1};
        const uint32_t tx = 201u;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);

        GrowVoteOutcome w_out[3]{};
        std::thread workers[3];
        for (int w = 0; w < 3; ++w) {
            workers[w] = std::thread([&, w]() {
                const int r = w + 1;
                w_out[w] = run_worker_grow_transaction(
                    tx, false, 0u,
                    [&]() noexcept { return cl.vmm[r].map_slabs(slabs, cl.be[r]); },
                    [&]() noexcept { return cl.vmm[r].unmap_slabs(slabs, cl.be[r]); },
                    [&](const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.worker_fds[w], &m, sizeof(m), dl); },
                    [&](WireVmmMsg& m) noexcept { return cl.worker_rx[w].read_exact_deadline(cl.worker_fds[w], &m, sizeof(m), 3000); });
            });
        }
        const GrowVoteOutcome c_out = run_coord_grow_transaction(
            tx, 3, 0u,
            [&]() noexcept { return cl.vmm[0].map_slabs(slabs, cl.be[0]); },
            [&]() noexcept { return cl.vmm[0].unmap_slabs(slabs, cl.be[0]); },
            [&](int w, const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.coord_fds[w], &m, sizeof(m), dl); },
            [&](int w, WireVmmMsg& m) noexcept { return sock_recv_deadline(cl.coord_fds[w], &m, sizeof(m), dl); });
        for (int w = 0; w < 3; ++w) workers[w].join();

        REQ_CHECK(c_out == GrowVoteOutcome::kRejected);
        for (int w = 0; w < 3; ++w) REQ_CHECK(w_out[w] == GrowVoteOutcome::kRejected);
        for (int r = 0; r < 4; ++r) {
            REQ_CHECK(cl.vmm[r].mapped_slabs() == 0);
            REQ_CHECK(cl.vmm[r].physical_mapped_bytes() == 0u);
            REQ_CHECK(cl.be[r].count_mapped() == 0u);
        }
    }

    // 3. Rank 2 rejects AND Rank 3 fails rollback -> Phase 4 escalates ALL 4 ranks to `kFatal`!
    {
        FourRankCluster cl;
        cl.init();
        cl.be[2].fail_map_clean_after = 2;
        cl.be[3].fail_unmap_after = 0; // Rank 3 cannot roll back!
        const std::vector<int32_t> slabs = {0};
        const uint32_t tx = 301u;
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(3000);

        GrowVoteOutcome w_out[3]{};
        std::thread workers[3];
        for (int w = 0; w < 3; ++w) {
            workers[w] = std::thread([&, w]() {
                const int r = w + 1;
                w_out[w] = run_worker_grow_transaction(
                    tx, false, 0u,
                    [&]() noexcept { return cl.vmm[r].map_slabs(slabs, cl.be[r]); },
                    [&]() noexcept { return cl.vmm[r].unmap_slabs(slabs, cl.be[r]); },
                    [&](const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.worker_fds[w], &m, sizeof(m), dl); },
                    [&](WireVmmMsg& m) noexcept { return cl.worker_rx[w].read_exact_deadline(cl.worker_fds[w], &m, sizeof(m), 3000); });
            });
        }
        const GrowVoteOutcome c_out = run_coord_grow_transaction(
            tx, 3, 0u,
            [&]() noexcept { return cl.vmm[0].map_slabs(slabs, cl.be[0]); },
            [&]() noexcept { return cl.vmm[0].unmap_slabs(slabs, cl.be[0]); },
            [&](int w, const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.coord_fds[w], &m, sizeof(m), dl); },
            [&](int w, WireVmmMsg& m) noexcept { return sock_recv_deadline(cl.coord_fds[w], &m, sizeof(m), dl); });
        for (int w = 0; w < 3; ++w) workers[w].join();

        REQ_CHECK(c_out == GrowVoteOutcome::kFatal);
        for (int w = 0; w < 3; ++w) REQ_CHECK(w_out[w] == GrowVoteOutcome::kFatal);
        REQ_CHECK(cl.vmm[3].quarantined());
    }

    // 4. Asymmetric missing Phase 3 ACK + bounded deadline -> NEVER hangs, Coordinator returns kFatal!
    {
        FourRankCluster cl;
        cl.init();
        const std::vector<int32_t> slabs = {0};
        const uint32_t tx = 401u;
        const auto t0 = std::chrono::steady_clock::now();
        const auto dl = t0 + std::chrono::milliseconds(80); // tight 80ms deadline

        std::thread workers[3];
        for (int w = 0; w < 3; ++w) {
            workers[w] = std::thread([&, w]() {
                const int r = w + 1;
                if (w == 2) {
                    // Simulate Rank 3 sending Phase 1 OK, receiving Phase 2 COMMIT, then stalling before Phase 3 ACK!
                    (void)cl.vmm[r].map_slabs(slabs, cl.be[r]);
                    const WireVmmMsg p1{kVmmMsgMagic, tx, 1u, 1u, 0u, 0u};
                    (void)sock_send_deadline(cl.worker_fds[w], &p1, sizeof(p1), dl);
                    WireVmmMsg dec{};
                    (void)cl.worker_rx[w].read_exact_deadline(cl.worker_fds[w], &dec, sizeof(dec), 200);
                    // Send only 3 partial bytes of Phase 3 ACK and stall!
                    const uint8_t partial[3] = {1, 2, 3};
                    (void)::send(cl.worker_fds[w], partial, sizeof(partial), 0);
                    return;
                }
                (void)run_worker_grow_transaction(
                    tx, false, 0u,
                    [&]() noexcept { return cl.vmm[r].map_slabs(slabs, cl.be[r]); },
                    [&]() noexcept { return cl.vmm[r].unmap_slabs(slabs, cl.be[r]); },
                    [&](const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.worker_fds[w], &m, sizeof(m), dl); },
                    [&](WireVmmMsg& m) noexcept { return cl.worker_rx[w].read_exact_deadline(cl.worker_fds[w], &m, sizeof(m), 200); });
            });
        }
        const GrowVoteOutcome c_out = run_coord_grow_transaction(
            tx, 3, 0u,
            [&]() noexcept { return cl.vmm[0].map_slabs(slabs, cl.be[0]); },
            [&]() noexcept { return cl.vmm[0].unmap_slabs(slabs, cl.be[0]); },
            [&](int w, const WireVmmMsg& m) noexcept { return sock_send_deadline(cl.coord_fds[w], &m, sizeof(m), dl); },
            [&](int w, WireVmmMsg& m) noexcept { return sock_recv_deadline(cl.coord_fds[w], &m, sizeof(m), dl); });
        for (int w = 0; w < 3; ++w) workers[w].join();
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();

        REQ_CHECK(c_out == GrowVoteOutcome::kFatal); // Coordinator refused to commit without all Phase 3 ACKs!
        REQ_CHECK(elapsed_ms < 500);                 // Bounded termination!
    }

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

    // 6. Eviction completion ACK barrier + worker pressure probe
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

// The probe while a request runs: four ranks, two votes each.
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
    // Nothing is dropped when it cannot help.
    { Box b{4000u, 90u, {300u}}; REQ_CHECK(run(b, 4682u, 0u) == MakeRoom::kShort && b.shrinks == 0 && b.evicts == 0); }
    { Box b{4597u, 0u, {45u, 45u}}; REQ_CHECK(run(b, 4682u, 0u, /*known=*/false) == MakeRoom::kShort && b.shrinks == 0); }
    { Box b{4597u, 0u, {45u, 45u}}; REQ_CHECK(run(b, 4682u, 0u, true, /*fatal_evict=*/1) == MakeRoom::kFatal); }
    { Box b{4597u, 0u, {45u, 45u}}; REQ_CHECK(run(b, 4682u, 0u, true, -2, /*fatal_shrink=*/true) == MakeRoom::kFatal); }
}

static void test_ring_probe_votes() {
    struct Vote {
        std::mutex m;
        std::condition_variable cv;
        int in = 0;
        uint64_t round = 0;
        bool acc = true;
        bool result = true;
        bool cast(bool yes, bool* all_yes) {
            std::unique_lock<std::mutex> lk(m);
            acc = acc && yes;
            const uint64_t mine = round;
            if (++in == 4) {
                result = acc;
                acc = true;
                in = 0;
                ++round;
                cv.notify_all();
            } else if (!cv.wait_for(lk, std::chrono::seconds(5), [&] { return round != mine; })) {
                return false; // the ranks disagree on the number of votes
            }
            *all_yes = result;
            return true;
        }
    };
    for (int faulted = -1; faulted < 4; ++faulted) {
        for (int pressed = 0; pressed < 16; ++pressed) {
            Vote v;
            bool ok[4]{}, press[4]{};
            int votes[4]{};
            std::thread ranks[4];
            for (int r = 0; r < 4; ++r) {
                ranks[r] = std::thread([&, r]() {
                    ok[r] = run_ring_probe(
                        r != faulted, ((pressed >> r) & 1) != 0,
                        [&](bool yes, bool* all) { ++votes[r]; return v.cast(yes, all); }, &press[r]);
                });
            }
            for (auto& t : ranks) t.join();
            for (int r = 0; r < 4; ++r) {
                REQ_CHECK(ok[r] == (faulted < 0));
                REQ_CHECK(votes[r] == (faulted < 0 ? 2 : 1));
                REQ_CHECK(press[r] == (faulted < 0 && pressed != 0));
            }
        }
    }
    // A transport that fails in either vote fails the probe.
    for (int bad = 1; bad <= 2; ++bad) {
        int n = 0;
        bool press = true;
        REQ_CHECK(!run_ring_probe(true, true, [&](bool, bool* all) { *all = true; return ++n != bad; }, &press));
        REQ_CHECK(n == bad && !press);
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

    // 6. Exhaustive table-driven malformed-status tests (ok=2, ok=99) across EVERY binary receive phase!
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
        // 6c. Coordinator grow phase 1
        {
            int rb = 0;
            const auto res = run_coord_grow_transaction(
                0x773u, 1, 0u,
                []() noexcept { return MapResult::kOk; },
                [&]() noexcept { ++rb; return true; },
                [](int, const WireVmmMsg&) noexcept { return true; },
                [bad_ok](int, WireVmmMsg& m) noexcept {
                    m = WireVmmMsg{kVmmMsgMagic, 0x773u, 1u, bad_ok, 0u, 0u};
                    return true;
                });
            REQ_CHECK(res == GrowVoteOutcome::kFatal);
            REQ_CHECK(rb == 1);
        }
        // 6d. Coordinator grow phase 3 commit ACK
        {
            int step = 0;
            const auto res = run_coord_grow_transaction(
                0x774u, 1, 0u,
                []() noexcept { return MapResult::kOk; },
                []() noexcept { return true; },
                [](int, const WireVmmMsg&) noexcept { return true; },
                [&step, bad_ok](int, WireVmmMsg& m) noexcept {
                    if (step++ == 0) m = WireVmmMsg{kVmmMsgMagic, 0x774u, 1u, 1u, 0u, 0u};
                    else             m = WireVmmMsg{kVmmMsgMagic, 0x774u, 3u, bad_ok, 0u, 0u};
                    return true;
                });
            REQ_CHECK(res == GrowVoteOutcome::kFatal);
        }
        // 6e. Coordinator grow phase 3 rollback ACK
        {
            int step = 0;
            const auto res = run_coord_grow_transaction(
                0x775u, 1, 0u,
                []() noexcept { return MapResult::kRejectedClean; },
                []() noexcept { return true; },
                [](int, const WireVmmMsg&) noexcept { return true; },
                [&step, bad_ok](int, WireVmmMsg& m) noexcept {
                    if (step++ == 0) m = WireVmmMsg{kVmmMsgMagic, 0x775u, 1u, 1u, 0u, 0u};
                    else             m = WireVmmMsg{kVmmMsgMagic, 0x775u, 3u, bad_ok, 0u, 0u};
                    return true;
                });
            REQ_CHECK(res == GrowVoteOutcome::kFatal);
        }
        // 6f. Worker grow phase 2 decision (invalid ok MUST NOT authorize commit; MUST roll back!)
        {
            int rb = 0;
            const auto res = run_worker_grow_transaction(
                0x776u, false, 0u,
                []() noexcept { return MapResult::kOk; },
                [&]() noexcept { ++rb; return true; },
                [](const WireVmmMsg&) noexcept { return true; },
                [bad_ok](WireVmmMsg& m) noexcept {
                    m = WireVmmMsg{kVmmMsgMagic, 0x776u, 2u, bad_ok, 0u, 0u};
                    return true;
                });
            REQ_CHECK(res == GrowVoteOutcome::kFatal);
            REQ_CHECK(rb == 1);
        }
        // 6g. Worker grow phase 4 rollback finality
        {
            int step = 0;
            const auto res = run_worker_grow_transaction(
                0x777u, false, 0u,
                []() noexcept { return MapResult::kOk; },
                []() noexcept { return true; },
                [](const WireVmmMsg&) noexcept { return true; },
                [&step, bad_ok](WireVmmMsg& m) noexcept {
                    if (step++ == 0) m = WireVmmMsg{kVmmMsgMagic, 0x777u, 2u, 0u, 0u, 0u};
                    else             m = WireVmmMsg{kVmmMsgMagic, 0x777u, 4u, bad_ok, 0u, 0u};
                    return true;
                });
            REQ_CHECK(res == GrowVoteOutcome::kFatal);
        }
        // 6h. Coordinator shrink phase 3 clean-reject ACK
        {
            int step = 0;
            const auto res = run_coord_shrink_transaction(
                0x778u, 1, 0u,
                []() noexcept { return ShrinkValResult::kRejectClean; },
                []() noexcept { return true; },
                [](int, const WireVmmMsg&) noexcept { return true; },
                [&step, bad_ok](int, WireVmmMsg& m) noexcept {
                    if (step++ == 0) m = WireVmmMsg{kVmmMsgMagic, 0x778u, 1u, 1u, 0u, 0u};
                    else             m = WireVmmMsg{kVmmMsgMagic, 0x778u, 3u, bad_ok, 0u, 0u};
                    return true;
                });
            REQ_CHECK(res == ShrinkVoteOutcome::kFatal);
        }
        // 6i. Coordinator shrink phase 3 unmap completion
        {
            int step = 0;
            const auto res = run_coord_shrink_transaction(
                0x779u, 1, 0u,
                []() noexcept { return ShrinkValResult::kValid; },
                []() noexcept { return true; },
                [](int, const WireVmmMsg&) noexcept { return true; },
                [&step, bad_ok](int, WireVmmMsg& m) noexcept {
                    if (step++ == 0) m = WireVmmMsg{kVmmMsgMagic, 0x779u, 1u, 1u, 0u, 0u};
                    else             m = WireVmmMsg{kVmmMsgMagic, 0x779u, 3u, bad_ok, 0u, 0u};
                    return true;
                });
            REQ_CHECK(res == ShrinkVoteOutcome::kFatal);
        }
        // 6j. Worker shrink phase 2 invalid decision (MUST NOT invoke unmap!)
        {
            int unmaps = 0;
            const auto res = run_worker_shrink_transaction(
                0x77Au, false, 0u,
                []() noexcept { return ShrinkValResult::kValid; },
                [&]() noexcept { ++unmaps; return true; },
                [](const WireVmmMsg&) noexcept { return true; },
                [bad_ok](WireVmmMsg& m) noexcept {
                    m = WireVmmMsg{kVmmMsgMagic, 0x77Au, 2u, static_cast<uint8_t>(bad_ok + 1u), 0u, 0u};
                    return true;
                });
            REQ_CHECK(res == ShrinkVoteOutcome::kFatal);
            REQ_CHECK(unmaps == 0);
        }
        // 6k. Worker shrink phase 4 finality
        {
            int step = 0;
            const auto res = run_worker_shrink_transaction(
                0x77Bu, false, 0u,
                []() noexcept { return ShrinkValResult::kValid; },
                []() noexcept { return true; },
                [](const WireVmmMsg&) noexcept { return true; },
                [&step, bad_ok](WireVmmMsg& m) noexcept {
                    if (step++ == 0) m = WireVmmMsg{kVmmMsgMagic, 0x77Bu, 2u, 1u, 0u, 0u};
                    else             m = WireVmmMsg{kVmmMsgMagic, 0x77Bu, 4u, bad_ok, 0u, 0u};
                    return true;
                });
            REQ_CHECK(res == ShrinkVoteOutcome::kFatal);
        }
    }
}

} // namespace

int main() {
    test_lowest_free_bitmap();
    test_granule_refcounts_and_interior_unmap();
    test_driver_fault_injection_and_quarantine();
    test_zero_heap_allocations_on_hot_tx_path();
    test_slow_pages_refuse_in_time_and_get_further();
    test_slow_growth_is_not_repeated();
    test_slow_growth_ends_and_keeps_nothing();
    test_vmm_env_defaults_and_rollback();
    test_meminfo_engram_floor_and_startup_digest();
    test_four_rank_protocol_real_threads_and_faults();
    test_make_room_idle();
    test_ring_probe_votes();
    test_shrink_policy_pressure_and_active_reserve();
    test_teardown_quarantine_and_transfer_buffer_preservation();
    std::printf("PASS test_kv_vmm_host (%d checks)\n", g_checks);
    return 0;
}
