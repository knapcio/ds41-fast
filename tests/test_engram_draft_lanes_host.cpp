// Overlapped layer 1 draft reads (DS41_ENGRAM_DRAFT_PF_INFLIGHT, DS41_ENGRAM_DRAFT_PF_DEPTH).
//
// Whatever the drive does (any completion order, failed reads, a draft that ends or is cancelled at any
// moment), a batch must get exactly the bytes of the shard. A stand-in reader plays every order; the real
// reader then runs against a file, with real overlapped reads where io_uring is available.
#include "ds41_engram_draft_lanes.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <condition_variable>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>

namespace eg = ds41::engram;
using namespace ds41::engram_dpf;

namespace {
#define CHECK(x) do { if (!(x)) throw std::runtime_error(std::string(#x) + ", line " + std::to_string(__LINE__)); } while (0)

constexpr uint64_t kDataOffset = eg::kPageBytes; // as in a balanced shard: the header has page 0
constexpr size_t   kPages = 6000;
constexpr uint64_t kGids = (kPages - 1) * 15;    // 15 rows of 264 bytes per page
constexpr uint16_t kLayer = 1;

std::vector<uint8_t> make_shard() {
    std::vector<uint8_t> f(kPages * eg::kPageBytes);
    std::mt19937_64 rng(77);
    for (size_t i = 0; i < f.size(); i += 8) { const uint64_t v = rng(); std::memcpy(&f[i], &v, 8); }
    return f;
}
const std::vector<uint8_t> g_shard = make_shard();
const uint8_t* truth(uint64_t gid) { return g_shard.data() + kDataOffset + gid / 15 * eg::kPageBytes + gid % 15 * kRawRowBytes; }
LaneRow row_of(uint64_t gid) {
    return {gid, kDataOffset + gid / 15 * eg::kPageBytes, static_cast<uint16_t>(gid % 15 * kRawRowBytes)};
}
std::vector<LaneRow> rows_of(const std::vector<uint64_t>& gids) {
    std::vector<LaneRow> r;
    for (uint64_t g : gids) r.push_back(row_of(g));
    return r;
}
std::vector<uint64_t> random_gids(std::mt19937_64& rng, size_t n) {
    std::set<uint64_t> s;
    while (s.size() < n) s.insert(rng() % kGids);
    std::vector<uint64_t> v(s.begin(), s.end());
    std::shuffle(v.begin(), v.end(), rng);
    return v;
}

// ---------------------------------------------------------------------------------------------- caps

void test_switches_and_caps() {
    for (const char* v : {static_cast<const char*>(nullptr), "", "0", "x", "-1", "9", "12", "2x", " 2", "2 ", "true"}) {
        CHECK(parse_draft_pf_inflight(v) == 0 && parse_draft_pf_depth(v) == 0);
    }
    for (int n = 1; n <= 9; ++n) {
        const std::string v = std::to_string(n);
        CHECK(parse_draft_pf_inflight(v.c_str()) == (n <= 4 ? n : 0));
        CHECK(parse_draft_pf_depth(v.c_str()) == (n <= 8 ? n : 0));
    }
    CHECK(draft_pf_rows_per_token(3) == 8 && draft_pf_rows_per_token(4) == 6 && draft_pf_rows_per_token(1) == 24);

    for (int world : {1, 2, 3, 4}) for (int B = 0; B <= 64; ++B) for (int K = 0; K <= kMaxDraftDepth; ++K) {
        const int shipped = select_draft_pf_k_cap(B, K);
        CHECK(select_draft_pf_k_cap(B, K, 0, world) == shipped); // off: exactly the shipped cap
        for (int want = 1; want <= kMaxDraftPfDepth; ++want) {
            const int cap = select_draft_pf_k_cap(B, K, want, world);
            CHECK(cap >= shipped && cap <= std::max(K, 0));
            CHECK(cap <= std::max(shipped, want));
            if (cap > shipped) CHECK(B <= kMaxDraftBatch && B * (1 + cap) * draft_pf_rows_per_token(world) <= kDraftPfMaxRows);
        }
    }
    // Every block width that ships at 1-16 streams is covered in full, on three and on four ranks.
    for (int world : {3, 4}) {
        for (int B = 1; B <= 16; ++B) for (int K = 1; K <= 8; ++K) CHECK(select_draft_pf_k_cap(B, K, 8, world) == K);
        for (int B = 33; B <= 64; ++B) CHECK(select_draft_pf_k_cap(B, 4, 8, world) == 2);
    }
    CHECK(select_draft_pf_k_cap(1, 8) == 8);
    CHECK(select_draft_pf_k_cap(32, 4, 8, 3) == 3 && select_draft_pf_k_cap(32, 7, 8, 4) == 5);
    CHECK(select_draft_pf_k_cap(8, 7, 5, 3) == 5 && select_draft_pf_k_cap(8, 7, 2, 3) == 3); // never lowers a cap

    CHECK(lane_depths(1, 3) == 32 && lane_depths(8, 3) == 4 && lane_depths(16, 3) == 2 && lane_depths(32, 3) == 1);
    for (int world : {1, 2, 3, 4}) for (int B = 1; B <= 32; ++B) {
        const int rows = lane_depths(B, world) * B * draft_pf_rows_per_token(world);
        CHECK(lane_depths(B, world) == 1 || rows <= static_cast<int>(kLanePages));
        CHECK(rows <= static_cast<int>(kLaneMaxRows));
    }
}

void test_step_cache_takes_the_largest_draft() {
    std::mt19937_64 rng(5);
    StepPrefetchCache deep, shipped;
    deep.set_max_probe(kStepCacheDeepProbe);
    for (int step = 0; step < 200; ++step) {
        deep.begin_step(); shipped.begin_step();
        const auto gids = random_gids(rng, kDraftPfMaxRows);
        for (uint64_t g : gids) { CHECK(deep.insert(kLayer, g, truth(g))); (void)shipped.insert(kLayer, g, truth(g)); }
        uint8_t got[kRawRowBytes];
        for (uint64_t g : gids) {
            CHECK(deep.contains(kLayer, g) && deep.lookup(kLayer, g, got) && !std::memcmp(got, truth(g), kRawRowBytes));
            if (shipped.lookup(kLayer, g, got)) CHECK(!std::memcmp(got, truth(g), kRawRowBytes)); // short probes lose rows, never mix them up
        }
    }
}

void test_gid_set() {
    GidSet s;
    std::mt19937_64 rng(9);
    for (int round = 0; round < 50; ++round) {
        s.clear();
        const auto g = random_gids(rng, kLaneMaxRows + 1);
        for (size_t i = 0; i < kLaneMaxRows; ++i) { CHECK(!s.contains(g[i]) && s.add(g[i]) && !s.add(g[i])); }
        CHECK(s.size() == kLaneMaxRows && !s.add(g[kLaneMaxRows]) && !s.contains(g[kLaneMaxRows]));
        for (size_t i = 0; i < kLaneMaxRows; ++i) CHECK(s.contains(g[i]));
    }
    s.clear();
    CHECK(!s.contains(0) && s.add(0) && s.contains(0)); // 0 is an ordinary row
}

// ------------------------------------------------------------------------------------- stand-in reader

// The test decides when each batch finishes, and how. Until then its staging memory holds garbage.
struct FakeDrive {
    enum class AsyncState { Idle, Pending, Done, Failed };
    struct Batch { AsyncState st = AsyncState::Idle; std::vector<eg::ReadRequest> reqs; };
    static constexpr size_t kBytes = kMaxDraftPfInflight * kLanePages * eg::kPageBytes;

    std::shared_ptr<void> slab{std::malloc(kBytes), std::free};
    std::array<Batch, 4> b{};
    std::vector<uint32_t>* waited = nullptr;
    bool* fail_waits = nullptr;
    bool refuse = false, poisoned = false;

    eg::SlabLease acquire_slab_lease() const { return {slab, kBytes}; }
    uint64_t file_size() const { return g_shard.size(); }
    uint32_t max_sqe_bytes() const { return 128u * 1024u; }
    bool is_ring_poisoned() const { return poisoned; }
    void close() {}
    bool submit_async(uint32_t slot, const eg::ReadRequest* r, uint32_t n) {
        CHECK(slot < 4 && b[slot].st == AsyncState::Idle && n > 0 && n <= kLanePages);
        if (refuse) return false;
        b[slot] = {AsyncState::Pending, {r, r + n}};
        for (const auto& q : b[slot].reqs) {
            // Lanes must stay inside their own part of the staging memory.
            const size_t at = static_cast<size_t>(static_cast<uint8_t*>(q.dst_buf) - static_cast<uint8_t*>(slab.get()));
            CHECK(at / (kLanePages * eg::kPageBytes) == slot && (at + q.byte_len - 1) / (kLanePages * eg::kPageBytes) == slot);
            std::memset(q.dst_buf, 0xEE, q.byte_len);
        }
        return true;
    }
    void finish(uint32_t slot, bool ok = true) {
        CHECK(b[slot].st == AsyncState::Pending);
        for (const auto& q : b[slot].reqs) if (ok) std::memcpy(q.dst_buf, g_shard.data() + q.file_offset, q.byte_len);
        b[slot].st = ok ? AsyncState::Done : AsyncState::Failed;
    }
    AsyncState poll_async(uint32_t slot) {
        const AsyncState st = b[slot].st;
        if (st != AsyncState::Pending) b[slot].st = AsyncState::Idle;
        return st;
    }
    AsyncState wait_async(uint32_t slot) {
        if (b[slot].st == AsyncState::Pending) { waited->push_back(slot); finish(slot, !*fail_waits); }
        return poll_async(slot);
    }
};

struct Rig {
    std::vector<uint32_t> waited;
    bool fail_waits = false;
    FakeDrive* drive;
    DraftLanes<FakeDrive> lanes;
    StepPrefetchCache cache;
    explicit Rig(int n) {
        auto d = std::make_unique<FakeDrive>();
        drive = d.get();
        drive->waited = &waited;
        drive->fail_waits = &fail_waits;
        CHECK(lanes.open(std::move(d), n));
        cache.begin_step();
    }
    auto sink() {
        return [this](const auto& r) {
            for (size_t i = 0; i < r.size(); ++i) {
                CHECK(!std::memcmp(r.row(i), truth(r.gids[i]), kRawRowBytes));
                CHECK(cache.insert(kLayer, r.gids[i], r.row(i)));
            }
        };
    }
    bool has(const std::vector<uint64_t>& gids) const {
        return std::all_of(gids.begin(), gids.end(), [&](uint64_t g) { return cache.contains(kLayer, g); });
    }
    bool has_none(const std::vector<uint64_t>& gids) const {
        return std::none_of(gids.begin(), gids.end(), [&](uint64_t g) { return cache.contains(kLayer, g); });
    }
};

void test_lanes() {
    std::mt19937_64 rng(11);
    CHECK(!DraftLanes<FakeDrive>{}.open(nullptr, 2) && !DraftLanes<FakeDrive>{}.open(std::make_unique<FakeDrive>(), 0) &&
          !DraftLanes<FakeDrive>{}.open(std::make_unique<FakeDrive>(), 5));
    const auto g = random_gids(rng, 80);
    const std::vector<uint64_t> A(g.begin(), g.begin() + 20), B(g.begin() + 20, g.begin() + 40), C(g.begin() + 40, g.begin() + 60),
        D(g.begin() + 60, g.end());
    {   // Out of order: a depth counts only when every read before it is there too.
        Rig r(3);
        r.lanes.begin_step();
        CHECK(r.lanes.finished_depths(0) == 0 && !r.lanes.waiting());
        CHECK(r.lanes.submit(rows_of(A), -1, 1) && r.lanes.submit(rows_of(B), 0, 1) && r.lanes.submit(rows_of(C), 1, 1));
        CHECK(!r.lanes.has_free() && !r.lanes.submit(rows_of(D), 2, 1));
        CHECK(r.lanes.finished_depths(2) == -1);
        r.lanes.begin_claims();
        CHECK(!r.lanes.claim(A[3]) && !r.lanes.claim(C[0]) && r.lanes.claim(D[0]) && !r.lanes.claim(D[0]));
        r.drive->finish(2); r.lanes.poll(r.sink());
        CHECK(r.has(C) && r.has_none(A) && r.lanes.finished_depths(2) == -1 && r.lanes.has_free() && !r.lanes.in_flight(C[0]));
        r.drive->finish(0); r.lanes.poll(r.sink());
        CHECK(r.has(A) && r.has_none(B) && r.lanes.finished_depths(2) == 0);
        r.drive->finish(1); r.lanes.poll(r.sink());
        CHECK(r.has(B) && r.lanes.finished_depths(2) == 2 && !r.lanes.busy() && r.waited.empty());
    }
    {   // A failed read gives no rows and frees its lane. The depth counts: the batch will read the rows.
        Rig r(2);
        CHECK(r.lanes.submit(rows_of(A), -1, 1));
        r.drive->finish(0, false); r.lanes.poll(r.sink());
        CHECK(r.has_none(A) && !r.lanes.busy() && r.lanes.finished_depths(0) == 0);
        r.drive->refuse = true;
        CHECK(!r.lanes.submit(rows_of(A), 0, 1) && !r.lanes.busy() && !r.lanes.in_flight(A[0]));
        r.drive->refuse = false; r.drive->poisoned = true;
        CHECK(!r.lanes.usable() && !r.lanes.submit(rows_of(A), 0, 1));
    }
    {   // The batch waits for the lanes that hold a row it needs, and for no other.
        Rig r(4);
        CHECK(r.lanes.submit(rows_of(A), -1, 1) && r.lanes.submit(rows_of(B), 0, 1) && r.lanes.submit(rows_of(C), 1, 1) &&
              r.lanes.submit(rows_of(D), 2, 1));
        r.drive->finish(3);
        const std::vector<uint64_t> need{B[7], D[1], 1u << 30};
        r.lanes.settle(need.data(), need.size(), r.sink());
        CHECK(r.waited == std::vector<uint32_t>{1} && r.has(B) && r.has(D) && r.has_none(A) && r.has_none(C) && r.lanes.busy());
        // The next draft: what is left over keeps its lane until it ends, and then its rows are dropped.
        r.lanes.begin_step(); r.cache.begin_step();
        CHECK(!r.lanes.waiting() && r.lanes.busy() && !r.lanes.in_flight(A[0]) && r.lanes.finished_depths(3) == 3);
        r.lanes.settle(A.data(), A.size(), r.sink());
        CHECK(r.waited.size() == 1);
        CHECK(r.lanes.submit(rows_of(A), -1, 1)); // the same rows again, now for this draft
        CHECK(r.lanes.in_flight(A[0]) && r.lanes.finished_depths(0) == -1);
        r.drive->finish(0); r.drive->finish(2); r.lanes.poll(r.sink());
        CHECK(r.has_none(A) && r.has_none(C));
        r.fail_waits = true;
        r.lanes.settle(A.data(), A.size(), r.sink());
        CHECK(r.waited.size() == 2 && r.has_none(A) && !r.lanes.busy());
    }
    {   // Bad requests start nothing.
        Rig r(2);
        CHECK(!r.lanes.submit({}, 0, 1));
        CHECK(!r.lanes.submit({row_of(3), row_of(3)}, 0, 1));
        CHECK(!r.lanes.submit({{5, g_shard.size(), 0}}, 0, 1));
        CHECK(!r.lanes.submit({{5, eg::kPageBytes, static_cast<uint16_t>(eg::kPageBytes - kRawRowBytes + 1)}}, 0, 1));
        CHECK(!r.lanes.submit(rows_of(random_gids(rng, 600)), 0, 1)); // more pages than a lane has
        CHECK(!r.lanes.busy());
        // 200 single pages with one unused page between them: too much with gap reads, fine without.
        std::vector<LaneRow> sparse;
        for (uint64_t p = 0; p < 200; ++p) sparse.push_back(row_of(p * 2 * 15 + 4));
        CHECK(r.lanes.submit(sparse, 0, 1));
        r.drive->finish(0); r.lanes.poll(r.sink());
        for (const auto& x : sparse) CHECK(r.cache.contains(kLayer, x.gid));
        // Fifteen rows of one page are one read.
        std::vector<uint64_t> page; for (uint64_t i = 0; i < 15; ++i) page.push_back(90 + i);
        r.cache.begin_step();
        CHECK(r.lanes.submit(rows_of(page), 0, 1) && r.drive->b[0].reqs.size() == 1);
        r.drive->finish(0); r.lanes.poll(r.sink());
        CHECK(r.has(page));
    }
}

// ----------------------------------------------------------------------------------------- the loop

// Runs the loop against a drive and a GPU that act at random, and checks its promises at every step.
struct LoopHooks {
    std::mt19937_64& rng;
    int depths, lanes, per_lane;
    int stop_after; // steps, or -1
    bool forks;
    int drafted = 0, steps = 0, handed_out = -1, reported = -1, most_open = 0;
    bool fork_read = false;
    std::vector<std::pair<int, int>> open{}; // [from, to) of the reads in flight
    std::set<int> landed{};                  // depths with their rows, root = -1

    bool stopped() { return ++steps, stop_after >= 0 && steps > stop_after; }
    int published() { if (drafted < depths && rng() % 3 == 0) drafted += 1 + int(rng() % 2); drafted = std::min(drafted, depths); return drafted; }
    void poll() {
        for (size_t i = open.size(); i-- > 0;) if (rng() % 4 == 0) {
            for (int d = open[i].first; d < std::max(open[i].second, open[i].first + 1); ++d) landed.insert(d);
            open.erase(open.begin() + static_cast<std::ptrdiff_t>(i));
        }
    }
    bool has_free() const { return static_cast<int>(open.size()) < lanes; }
    bool waiting() const { return !open.empty(); }
    int finished(int submitted) const { for (const auto& o : open) submitted = std::min(submitted, o.first); return submitted; }
    bool deferred() const { return forks && !fork_read; }
    void read(int from, int to) {
        CHECK(has_free());
        if (from == depths && to == depths && handed_out == depths) { CHECK(deferred()); fork_read = true; }
        else {
            CHECK(from == handed_out && to <= drafted && (from < 0 ? to == 0 : to > from && to - from <= per_lane));
            handed_out = to;
        }
        open.push_back({from, to});
        most_open = std::max(most_open, static_cast<int>(open.size()));
    }
    void done(int d) {
        CHECK(d > reported && d <= handed_out);
        for (int i = -1; i < d; ++i) CHECK(landed.count(i)); // layer 14 may rely on every one of them
        reported = d;
    }
    void idle() {}
};

void test_loop() {
    std::mt19937_64 rng(21);
    int overlapped = 0, stopped_early = 0;
    for (int i = 0; i < 20000; ++i) {
        const int depths = static_cast<int>(rng() % 9), lanes = 1 + static_cast<int>(rng() % 4), per = 1 + static_cast<int>(rng() % 3);
        LoopHooks h{rng, depths, lanes, per, i % 3 ? -1 : static_cast<int>(rng() % 40), rng() % 2 == 0};
        run_draft_lanes(depths, per, h);
        overlapped += h.most_open > 1;
        if (h.stop_after < 0) {
            CHECK(h.handed_out == depths && h.reported == depths && h.open.empty() && h.fork_read == h.forks);
        } else {
            stopped_early += h.handed_out < depths || !h.open.empty();
        }
        CHECK(h.most_open <= lanes);
    }
    CHECK(overlapped > 1000 && stopped_early > 1000);
}

// ------------------------------------------------------------------------------------ the real reader

using Reader = eg::RawUringEngramReader;
using St = Reader::AsyncState;

eg::ReaderOptions lane_options(int lanes, bool pad) {
    eg::ReaderOptions o{};
    o.allow_o_direct_fallback = true;
    o.ring_depth = static_cast<uint32_t>(lanes * kLanePages);
    o.slab_bytes = static_cast<size_t>(lanes) * kLanePages * eg::kPageBytes;
    o.pad_mod8_mode = pad ? eg::UringPadMode::On : eg::UringPadMode::Off;
    return o;
}

St await(Reader& r, uint32_t slot, bool poll) {
    if (!poll) return r.wait_async(slot);
    for (;;) {
        const St st = r.poll_async(slot);
        if (st != St::Pending) return st;
    }
}

void test_reader(const char* path, bool pad, bool direct) {
    auto o = lane_options(4, pad);
    o.use_o_direct = direct;
    Reader r;
    CHECK(r.poll_async(0) == St::Idle && !r.supports_async());
    CHECK(r.open(path, o));
    auto lease = r.acquire_slab_lease();
    std::mt19937_64 rng(pad ? 31 : 32);
    const auto fill = [&](uint32_t slot, uint32_t n) {
        std::vector<eg::ReadRequest> q;
        for (uint32_t i = 0; i < n; ++i) {
            q.push_back({rng() % kPages * eg::kPageBytes,
                         lease.slice((slot * kLanePages + i) * eg::kPageBytes, eg::kPageBytes), uint32_t(eg::kPageBytes)});
        }
        return q;
    };
    const auto same = [&](const std::vector<eg::ReadRequest>& q) {
        for (const auto& x : q) if (std::memcmp(x.dst_buf, g_shard.data() + x.file_offset, x.byte_len)) return false;
        return true;
    };
    for (int round = 0; round < 300; ++round) {
        std::array<std::vector<eg::ReadRequest>, 4> q;
        const uint32_t n_slots = 1 + static_cast<uint32_t>(rng() % 4);
        for (uint32_t s = 0; s < n_slots; ++s) {
            q[s] = fill(s, 1 + static_cast<uint32_t>(rng() % (round % 10 ? 40 : kLanePages)));
            CHECK(r.submit_async(s, q[s].data(), static_cast<uint32_t>(q[s].size())));
            CHECK(!r.submit_async(s, q[s].data(), 1)); // taken
        }
        alignas(4096) static uint8_t page[eg::kPageBytes];
        CHECK(!r.read_one(0, page, eg::kPageBytes)); // not while batches are open
        std::array<uint32_t, 4> order{0, 1, 2, 3};
        std::shuffle(order.begin(), order.begin() + n_slots, rng);
        for (uint32_t i = 0; i < n_slots; ++i) {
            CHECK(await(r, order[i], rng() % 2) == St::Done && same(q[order[i]]));
            CHECK(r.poll_async(order[i]) == St::Idle);
        }
        CHECK(r.read_one(0, page, eg::kPageBytes) && !std::memcmp(page, g_shard.data(), eg::kPageBytes));
    }
    // One bad read fails its own batch only.
    auto good = fill(0, 9), bad = fill(1, 9);
    bad[4].file_offset = (kPages + 3) * eg::kPageBytes;
    CHECK(r.submit_async(0, good.data(), 9) && r.submit_async(1, bad.data(), 9));
    CHECK(await(r, 1, true) == St::Failed && await(r, 0, false) == St::Done && same(good) && !r.is_ring_poisoned());
    // Refused up front.
    CHECK(!r.submit_async(4, good.data(), 9) && !r.submit_async(0, good.data(), 0) && !r.submit_async(0, nullptr, 1));
    auto odd = good; odd[0].dst_buf = lease.slice(lease.bytes() - eg::kPageBytes, eg::kPageBytes); odd[0].byte_len = 2 * eg::kPageBytes;
    CHECK(!r.submit_async(0, odd.data(), 1));
    if (r.supports_async()) { // more reads than the ring has entries
        const uint32_t half = r.sq_entries() / 2 + 8;
        std::vector<eg::ReadRequest> many;
        for (uint32_t i = 0; i < half; ++i) many.push_back({i % kPages * eg::kPageBytes, lease.slice(size_t(i) * eg::kPageBytes, eg::kPageBytes), uint32_t(eg::kPageBytes)});
        const auto before = r.stats();
        CHECK(r.submit_async(0, many.data(), half));
        // The second one fits only when completions of the first were already booked, which submitting does not do.
        auto more = many;
        for (uint32_t i = 0; i < half; ++i) more[i].dst_buf = lease.slice((lease.bytes() / eg::kPageBytes - half + i) * eg::kPageBytes, eg::kPageBytes);
        CHECK(!r.submit_async(1, more.data(), half));
        CHECK(await(r, 0, false) == St::Done && same(many));
        CHECK(r.stats().sqes_submitted - before.sqes_submitted == half + (pad ? eg::pad_count_mod8(half, r.sq_entries()) : 0u));
    }
    // Closing with reads in flight waits for them. Afterwards the reader works again.
    for (int i = 0; i < 20; ++i) {
        for (uint32_t s = 0; s < 4; ++s) { auto q = fill(s, 64); CHECK(r.submit_async(s, q.data(), 64)); }
        r.close();
        CHECK(r.poll_async(0) == St::Idle && r.wait_async(1) == St::Idle);
        CHECK(r.open(path, o));
        lease = r.acquire_slab_lease();
        auto q = fill(0, 8);
        CHECK(r.submit_async(0, q.data(), 8) && await(r, 0, true) == St::Done && same(q));
    }
}

// The engine's threads: the GPU publishes tokens, the layer 1 worker reads ahead, and the engine thread
// ends the draft at any moment and hands the same worker the batch. As in 07_engram_store.cuh, the step
// cache and the lanes belong to the worker, or to the engine thread while the worker is idle.
struct Pipeline {
    int B, K, world;
    Reader main_reader;
    DraftLanes<Reader> lanes;
    StepPrefetchCache cache;
    DsparkStreamMailbox mb{};
    std::array<int32_t, kMaxDraftBatch> roots{};
    std::array<std::array<int64_t, 3>, kMaxDraftBatch> hist{};
    std::atomic<bool> stop{false}, cancel{false};
    std::atomic<int> done_phase{-1};
    size_t blocking = 0, from_cache = 0, from_disk = 0;

    // Rows of one token on this rank: any fixed function of the four-token window.
    void owned(const int64_t* t4, std::vector<uint64_t>& out) const {
        uint64_t h = 1469598103934665603ull;
        for (int i = 0; i < 4; ++i) h = mix_gid_key(static_cast<uint16_t>(i + 1), h ^ static_cast<uint64_t>(t4[i]));
        for (int r = 0; r < draft_pf_rows_per_token(world); ++r) out.push_back(mix_gid_key(static_cast<uint16_t>(r + 9), h) % kGids);
    }
    void take(const DraftLanes<Reader>::Rows& r) {
        for (size_t i = 0; i < r.size(); ++i) (void)cache.insert(kLayer, r.gids[i], r.row(i));
    }
    bool read_now(const std::vector<LaneRow>& rows, std::vector<uint8_t>& out) {
        eg::EngramCoalescingPlan plan;
        for (size_t i = 0; i < rows.size(); ++i) plan.mutable_tasks().push_back({rows[i].page_offset, uint32_t(i), rows[i].in_page, 0});
        out.resize(rows.size() * kRawRowBytes);
        auto lease = main_reader.acquire_slab_lease();
        return plan.build_from_scratch(main_reader.max_sqe_bytes(), 1) &&
               plan.execute_and_scatter(main_reader, lease, out.data(), kRawRowBytes, kRawRowBytes);
    }

    struct Hooks {
        Pipeline& p;
        std::vector<int64_t> toks{};
        bool stopped() const { return p.stop.load(std::memory_order_acquire) || p.cancel.load(std::memory_order_acquire); }
        int published() const { return static_cast<int>(p.mb.load_published_acquire()); }
        void poll() { p.lanes.poll([this](const auto& r) { p.take(r); }); }
        bool has_free() const { return p.lanes.has_free(); }
        bool waiting() const { return p.lanes.waiting(); }
        int finished(int n) const { return p.lanes.finished_depths(n); }
        bool deferred() const { return false; }
        void done(int d) { p.done_phase.store(d, std::memory_order_release); }
        void idle() { std::this_thread::yield(); }
        void read(int from, int to) {
            std::vector<uint64_t> gids;
            for (int d = from; d < std::max(to, from + 1); ++d) for (int b = 0; b < p.B; ++b) {
                int64_t t4[4];
                build_incremental_toks4(p.hist[size_t(b)].data(), p.roots[size_t(b)], p.mb.tokens, p.B, b, d, t4);
                p.owned(t4, gids);
            }
            std::vector<LaneRow> rows;
            p.lanes.begin_claims();
            for (uint64_t g : gids) if (!p.cache.contains(kLayer, g) && p.lanes.claim(g)) rows.push_back(row_of(g));
            if (rows.empty() || p.lanes.submit(rows, from, 1)) return;
            ++p.blocking;
            std::vector<uint8_t> raw;
            CHECK(p.read_now(rows, raw));
            for (size_t i = 0; i < rows.size(); ++i) (void)p.cache.insert(kLayer, rows[i].gid, raw.data() + i * kRawRowBytes);
        }
    };
    void draft() {
        lanes.begin_step();
        Hooks h{*this};
        run_draft_lanes(select_draft_pf_k_cap(B, K, 8, world), lane_depths(B, world), h);
        done_phase.store(K + 1, std::memory_order_release);
    }
    // The verified rows: root plus `keep` drafted tokens per stream, some of them replaced by a sibling.
    void batch(int keep, std::mt19937_64& rng) {
        std::vector<uint64_t> gids;
        for (int d = -1; d < keep; ++d) for (int b = 0; b < B; ++b) {
            int64_t t4[4];
            build_incremental_toks4(hist[size_t(b)].data(), roots[size_t(b)], mb.tokens, B, b, d, t4);
            if (d == keep - 1 && rng() % 8 == 0) t4[0] ^= 1;
            owned(t4, gids);
        }
        if (lanes.busy() && gids.size() <= kSettleMaxRows) lanes.settle(gids.data(), gids.size(), [this](const auto& r) { take(r); });
        std::vector<uint8_t> got(gids.size() * kRawRowBytes), raw;
        std::vector<LaneRow> miss;
        std::vector<size_t> at;
        for (size_t i = 0; i < gids.size(); ++i) {
            if (cache.lookup(kLayer, gids[i], got.data() + i * kRawRowBytes)) { ++from_cache; continue; }
            miss.push_back(row_of(gids[i])); at.push_back(i); ++from_disk;
        }
        if (!miss.empty()) CHECK(read_now(miss, raw));
        for (size_t i = 0; i < at.size(); ++i) std::memcpy(got.data() + at[i] * kRawRowBytes, raw.data() + i * kRawRowBytes, kRawRowBytes);
        for (size_t i = 0; i < gids.size(); ++i) CHECK(!std::memcmp(got.data() + i * kRawRowBytes, truth(gids[i]), kRawRowBytes));
    }
};

void test_threads(const char* path, int n_lanes, int B, int world, int steps, bool& overlapped) {
    Pipeline p;
    p.B = B; p.world = world; p.K = 1;
    p.cache.set_max_probe(kStepCacheDeepProbe);
    CHECK(p.main_reader.open(path));
    auto r = std::make_unique<Reader>();
    CHECK(r->open(path, lane_options(n_lanes, B % 2 == 0)));
    overlapped = r->supports_async();
    CHECK(p.lanes.open(std::move(r), n_lanes));

    enum Job { None, Draft, Batch, Quit };
    std::mutex mu; std::condition_variable cv;
    Job job = None; bool busy = false; int keep = 0;
    std::string error;
    std::mt19937_64 worker_rng(static_cast<uint64_t>(B * 100 + n_lanes));
    std::thread worker([&] {
        for (;;) {
            Job j; int k;
            { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return job != None; }); j = job; job = None; k = keep; busy = true; }
            if (j == Quit) return;
            try { if (j == Draft) p.draft(); else p.batch(k, worker_rng); }
            catch (const std::exception& e) { std::lock_guard<std::mutex> lk(mu); error = e.what(); }
            { std::lock_guard<std::mutex> lk(mu); busy = false; }
            cv.notify_all();
        }
    });
    const auto post = [&](Job j, int k = 0) { { std::lock_guard<std::mutex> lk(mu); job = j; keep = k; } cv.notify_all(); };
    const auto idle = [&] { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return job == None && !busy; }); if (!error.empty()) { const std::string e = error; job = Quit; lk.unlock(); cv.notify_all(); worker.join(); throw std::runtime_error(e); } };

    std::mt19937_64 rng(static_cast<uint64_t>(n_lanes * 1000 + B + world));
    for (int step = 0; step < steps; ++step) {
        idle();
        p.K = 1 + static_cast<int>(rng() % 8);
        for (int b = 0; b < B; ++b) {
            p.roots[size_t(b)] = static_cast<int32_t>(rng() % 100000);
            for (auto& t : p.hist[size_t(b)]) t = static_cast<int64_t>(rng() % 100000);
        }
        p.mb.arm_host(static_cast<uint64_t>(step) + 1, B, p.K);
        p.cache.begin_step();
        p.stop.store(false); p.cancel.store(false); p.done_phase.store(-1);
        post(Draft);
        // The GPU: always drafts all K tokens before the engine moves on, as DSpark does.
        const int pace = static_cast<int>(rng() % 4);
        for (int d = 0; d < p.K; ++d) {
            std::vector<int32_t> t(static_cast<size_t>(B));
            for (auto& x : t) x = static_cast<int32_t>(rng() % 100000);
            if (pace) std::this_thread::sleep_for(std::chrono::microseconds(pace * 20));
            p.mb.publish_step_host(d, t.data(), B);
        }
        if (rng() % 3 == 0) std::this_thread::sleep_for(std::chrono::microseconds(rng() % 300));
        p.stop.store(true, std::memory_order_release);
        if (rng() % 7 == 0) { p.cancel.store(true, std::memory_order_release); continue; } // aborted: the next draft follows
        { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return job == None; }); } // zero-wait handoff: the draft may still run
        post(Batch, static_cast<int>(rng() % static_cast<uint64_t>(p.K + 1)));
        if (rng() % 5 == 0) { // rewind: the same batch again on the engine thread, worker idle, cache cleared
            idle();
            p.cache.clear();
            p.batch(static_cast<int>(rng() % static_cast<uint64_t>(p.K + 1)), rng);
        }
    }
    idle();
    post(Quit);
    worker.join();
    CHECK(p.from_cache > 0);
    p.lanes.close();
}
} // namespace

int main() try {
    test_switches_and_caps();
    test_step_cache_takes_the_largest_draft();
    test_gid_set();
    test_lanes();
    test_loop();

    char path[] = "/tmp/ds41_draft_lanes_XXXXXX";
    const int fd = ::mkstemp(path);
    CHECK(fd >= 0);
    struct Unlink { const char* p; ~Unlink() { ::unlink(p); } } cleanup{path};
    CHECK(::write(fd, g_shard.data(), g_shard.size()) == static_cast<ssize_t>(g_shard.size()));
    ::fsync(fd);
    ::close(fd);

    for (bool pad : {false, true}) for (bool direct : {false, true}) test_reader(path, pad, direct);
    bool overlapped = false;
    for (int lanes = 1; lanes <= 4; ++lanes) {
        for (int B : {1, 8, 16, 32}) test_threads(path, lanes, B, B == 8 ? 4 : 3, B == 1 ? 150 : 60, overlapped);
    }
    std::printf("PASS: test_engram_draft_lanes_host (%s)\n", overlapped ? "io_uring, reads overlap" : "no io_uring here, reads one by one");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
