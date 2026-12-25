// tests/test_nvme_kv_host.cpp — NVMe prefix-cache tier (DS41_NVME_KV) without CUDA: file format,
// crash recovery, checksums, identity, eviction bound, cancellation, privacy, and the proof by fuzz
// that a donor restricted to its stored length gives the same plans as the donor in memory.
#include "ds41_nvme_kv_tier.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>

using namespace ds41::nvme_kv;
namespace pr = ds41::prefix_resume;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static std::string g_dir;
static std::mt19937_64 g_rng(20261218);
static int32_t rnd(int32_t a, int32_t b) { return a + static_cast<int32_t>(g_rng() % static_cast<uint64_t>(b - a + 1)); }
static Digest id_of(uint8_t v) { Digest d{}; d.fill(v); return d; }

static int64_t wall() { return static_cast<int64_t>(std::time(nullptr)); }
static constexpr int64_t kHour = 3600, kTtl = 168 * kHour;

static std::string fresh_dir() {
    static int n = 0;
    const std::string d = g_dir + "/t" + std::to_string(n++);
    CHECK(::mkdir(d.c_str(), 0700) == 0);
    return d;
}
static StoreConfig cfg_for(const std::string& dir, uint32_t blocks) {
    StoreConfig c;
    c.dir = dir;
    c.file_bytes = kDataOffset + static_cast<uint64_t>(blocks) * kBlockBytes;
    c.min_free_bytes = 0;
    return c;
}
static TierConfig fast_cfg() { TierConfig c; c.write_mbps = c.busy_write_mbps = 1e6; return c; }

struct Aligned {
    uint8_t* p = nullptr;
    explicit Aligned(size_t n) { void* q = nullptr; CHECK(::posix_memalign(&q, 4096, n) == 0); p = static_cast<uint8_t*>(q); }
    ~Aligned() { std::free(p); }
    Aligned(const Aligned&) = delete;
    Aligned& operator=(const Aligned&) = delete;
};

// A parked conversation: tokens, hash chain, a "snapshot" and KV pages scattered over a pool.
struct Conv {
    static constexpr size_t kPage = 18432u;
    std::vector<int32_t> tokens;
    std::vector<uint64_t> chain;
    std::vector<uint8_t> snap, pool;
    std::vector<int> pages;
    RecordMeta m{};
    Conv() = default;
    Conv(uint64_t uid, int32_t len, int n_pages, int32_t ckpt = 0) {
        tokens.resize(static_cast<size_t>(len));
        for (auto& t : tokens) t = rnd(0, 129000);
        chain = token_chain(tokens.data(), tokens.size());
        snap.resize(ckpt ? 70001u : 0u);
        for (auto& b : snap) b = static_cast<uint8_t>(g_rng());
        place(n_pages);
        for (size_t i = 0; i + 8 <= pool.size(); i += 8) { const uint64_t v = g_rng(); std::memcpy(&pool[i], &v, 8); }
        m.uid = uid;
        m.len = len;
        m.ckpt_len = ckpt;
        m.relaxed_end = len;
        m.token_digest = prefix_hash(chain, tokens.data(), len);
        m.ckpt_hash = ckpt ? prefix_hash(chain, tokens.data(), ckpt) : 0;
        m.created_unix = static_cast<int64_t>(std::time(nullptr));
        m.payload_bytes = segs().bytes();
    }
    void place(int n_pages) {
        pages.resize(static_cast<size_t>(n_pages));
        for (int i = 0; i < n_pages; ++i) pages[static_cast<size_t>(i)] = i;
        for (int i = n_pages - 1; i > 0; --i) if (rnd(0, 3) == 0) std::swap(pages[static_cast<size_t>(i)], pages[static_cast<size_t>(rnd(0, i))]);
        pool.assign(static_cast<size_t>(n_pages) * kPage, 0xEE);
    }
    // Empty slot of the same shape with other physical pages (restore target).
    Conv blank() const {
        Conv c;
        c.tokens.assign(tokens.size(), -1);
        c.chain.assign(chain.size(), 0);
        c.snap.assign(snap.size(), 0);
        c.place(static_cast<int>(pages.size()));
        return c;
    }
    SegmentList segs() {
        SegmentList s;
        s.add(chain.data(), chain.size() * 8u, false);
        s.add(tokens.data(), tokens.size() * 4u, false);
        s.add(snap.data(), snap.size(), false);
        for (int p : pages) s.add(&pool[static_cast<size_t>(p) * kPage], kPage, true);
        return s;
    }
    bool same(const Conv& o) const {
        if (tokens != o.tokens || chain != o.chain || snap != o.snap || pages.size() != o.pages.size()) return false;
        for (size_t i = 0; i < pages.size(); ++i) {
            if (std::memcmp(&pool[static_cast<size_t>(pages[i]) * kPage], &o.pool[static_cast<size_t>(o.pages[i]) * kPage], kPage) != 0) return false;
        }
        return true;
    }
};

static bool copy_stream(const SegmentList& s, uint64_t off, size_t n, uint8_t* dst) {
    return s.for_range(off, n, [&](uint8_t* p, size_t at, size_t b, bool) { std::memcpy(dst + at, p, b); return true; });
}

struct Tier {
    std::shared_ptr<Store> store = std::make_shared<Store>();
    Aligned wbuf{kBlockBytes}, rbuf{Reader::kStagingBytes};
    Writer w;
    Reader r;
    std::string err, fresh;
    bool up(const StoreConfig& c, const Digest& id, const TierConfig& tc = fast_cfg(), Writer::CrashHook crash = {}) {
        if (!store->open(c, id, &err, &fresh)) return false;
        w.start(store, tc, wbuf.p, {}, std::move(crash));
        r.start(store, rbuf.p, 4);
        return true;
    }
    bool spill(Conv& c, std::vector<uint64_t> supersede = {}, bool wait = true) {
        SpillJob j;
        if (!store->reserve(c.m, &j.rec)) return false;
        j.slot = static_cast<int32_t>(c.m.uid);
        j.supersede = std::move(supersede);
        j.read = [s = c.segs()](uint64_t off, size_t n, uint8_t* dst) { return copy_stream(s, off, n, dst); };
        w.submit(std::move(j));
        if (wait) CHECK(w.drain(20000, false));
        return !wait || store->find(c.m.uid, nullptr);
    }
    bool restore(uint64_t uid, Conv* out, int64_t deadline_ms = 10000) {
        Record rec;
        if (!store->find(uid, &rec)) { err = "absent"; return false; }
        const SegmentList s = out->segs();
        CHECK(s.bytes() == rec.m.payload_bytes);
        err.clear();
        return r.read(rec, Clock::now() + std::chrono::milliseconds(deadline_ms),
            [&](int, uint64_t off, size_t n, const uint8_t* p) {
                return s.for_range(off, n, [&](uint8_t* d, size_t at, size_t b, bool) { std::memcpy(d, p + at, b); return true; });
            }, [](int) { return true; }, &err);
    }
    void down() { (void)w.stop(); (void)r.stop(); store->close(); }
};

static void patch(const std::string& path, uint64_t off, const void* p, size_t n) {
    const int fd = ::open(path.c_str(), O_RDWR);
    CHECK(fd >= 0 && ::pwrite(fd, p, n, static_cast<off_t>(off)) == static_cast<ssize_t>(n));
    ::close(fd);
}
static void flip(const std::string& path, uint64_t off) {
    const int fd = ::open(path.c_str(), O_RDWR);
    uint8_t b = 0;
    CHECK(fd >= 0 && ::pread(fd, &b, 1, static_cast<off_t>(off)) == 1);
    b ^= 0x10;
    CHECK(::pwrite(fd, &b, 1, static_cast<off_t>(off)) == 1);
    ::close(fd);
}

static void test_crc() {
    Aligned b(kBlockBytes);
    for (size_t i = 0; i < kBlockBytes; ++i) b.p[i] = static_cast<uint8_t>(g_rng());
    const BlockCrc c = block_crc(b.p);
    for (size_t q = 0; q < 4; ++q) CHECK(c[q] == ds41::kv_l2::crc32c(b.p + q * kQuarterBytes, kQuarterBytes));
    CHECK(ds41::kv_l2::crc32c("123456789", 9) == 0xE3069283u);
    b.p[kQuarterBytes] ^= 1;
    const BlockCrc d = block_crc(b.p);
    CHECK(d[0] == c[0] && d[1] != c[1] && d[2] == c[2] && d[3] == c[3]);
}

static void test_round_trip_and_restart() {
    const auto sc = cfg_for(fresh_dir(), 120);
    Conv a(11, 20001, 900, 19999), b(12, 128, 1), c(13, 300001, 2900, 299000); // 17, 1 and 54 blocks
    {
        Tier t;
        CHECK(t.up(sc, id_of(1)));
        CHECK(t.fresh == "new file");
        struct stat st{};
        CHECK(::stat(t.store->path().c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
        CHECK(::stat(sc.dir.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);
        CHECK(t.spill(a) && t.spill(b) && t.spill(c));
        for (Conv* v : {&a, &b, &c}) { Conv o = v->blank(); CHECK(t.restore(v->m.uid, &o)); CHECK(o.same(*v)); }
        Store second;
        std::string err;
        CHECK(!second.open(sc, id_of(1), &err) && err.find("in use") != std::string::npos);
        t.down();
    }
    { // restart with the same identity
        Tier t;
        CHECK(t.up(sc, id_of(1)));
        CHECK(t.fresh.empty() && t.store->count() == 3);
        for (Conv* v : {&a, &b, &c}) {
            Record r;
            CHECK(t.store->find(v->m.uid, &r) && r.m.len == v->m.len && r.m.relaxed_end == v->m.relaxed_end &&
                  r.m.ckpt_hash == v->m.ckpt_hash);
            CHECK(Reader::read_head(*t.store, r, t.rbuf.p));
            CHECK(std::memcmp(t.rbuf.p, v->chain.data(), v->chain.size() * 8u) == 0);
            Conv o = v->blank();
            CHECK(t.restore(v->m.uid, &o));
            CHECK(o.same(*v));
        }
        t.down();
    }
    { // any other identity empties the file, and going back does not resurrect it
        Tier t;
        CHECK(t.up(sc, id_of(2)));
        CHECK(t.fresh == "engine, weights or settings changed" && t.store->count() == 0);
        t.down();
        Tier u;
        CHECK(u.up(sc, id_of(1)));
        CHECK(u.store->count() == 0);
        CHECK(u.spill(b));
        u.down();
        auto bigger = sc;
        bigger.file_bytes += kBlockBytes;
        Tier v;
        CHECK(v.up(bigger, id_of(1)) && v.fresh == "file size changed" && v.store->count() == 0);
        v.down();
    }
}

static void test_checksum_failure() {
    const auto sc = cfg_for(fresh_dir(), 60);
    Tier t;
    CHECK(t.up(sc, id_of(1)));
    Conv a(21, 50000, 1900, 49999); // 34 blocks, three windows
    CHECK(t.spill(a));
    Record r;
    CHECK(t.store->find(21, &r) && r.m.n_blocks > 2 * Reader::kWindow);
    for (uint32_t b : {0u, 15u, 16u, r.m.n_blocks - 1u}) {
        const uint64_t at = t.store->data_offset(r.blocks[b]) + static_cast<uint64_t>(rnd(0, static_cast<int32_t>(kBlockBytes) - 1));
        flip(t.store->path(), at);
        Conv o = a.blank();
        CHECK(!t.restore(21, &o) && t.err == "checksum mismatch");
        flip(t.store->path(), at); // repaired: the reader works again
        CHECK(t.restore(21, &o) && o.same(a));
    }
    // Two blocks swapped on disk (valid data, wrong place).
    Record s = r;
    std::swap(s.blocks[3], s.blocks[4]);
    std::string err;
    CHECK(!t.r.read(s, Clock::now() + std::chrono::seconds(5), [](int, uint64_t, size_t, const uint8_t*) { return true; },
                    [](int) { return true; }, &err) && err == "checksum mismatch");
    t.down();
    flip(Store::file_path(sc.dir, 0), Store::entry_offset(r.entry) + 5000); // directory entry
    Tier u;
    CHECK(u.up(sc, id_of(1)) && u.store->count() == 0 && u.store->free_blocks() == 60);
    u.down();
    flip(Store::file_path(sc.dir, 0), 40); // superblock identity
    Tier v;
    CHECK(v.up(sc, id_of(1)) && v.fresh == "bad superblock");
    v.down();
}

static void test_crash_recovery() {
    const char* stages[] = {"cleared", "data", "entry", "supersede"};
    for (const char* stage : stages) {
        for (uint32_t at : {0u, 5u}) {
            if (at != 0u && std::strcmp(stage, "data") != 0) continue;
            const auto sc = cfg_for(fresh_dir(), 40);
            Conv keep(31, 9000, 400), old(32, 10000, 500), big(33, 30000, 1500); // 8 + 9 + 27 > 40: evicts
            keep.m.created_unix = old.m.created_unix + 1; // after a restart the LRU order is the last use
            {
                Tier t;
                CHECK(t.up(sc, id_of(1)));
                CHECK(t.spill(old) && t.spill(keep));
                t.down();
            }
            {
                Tier t;
                CHECK(t.up(sc, id_of(1), fast_cfg(), [&](const char* s, uint32_t b) { return std::strcmp(s, stage) != 0 || b != at; }));
                CHECK(t.store->count() == 2);
                (void)t.spill(big, {31}, false);
                const auto end = Clock::now() + std::chrono::seconds(20);
                while (t.w.pending() && Clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(1));
                CHECK(t.w.pending() == 0);
                t.down(); // nothing is written after the crash point
            }
            Tier t;
            CHECK(t.up(sc, id_of(1)) && t.fresh.empty());
            const bool committed = std::strcmp(stage, "supersede") == 0;
            CHECK(t.store->find(33, nullptr) == committed);
            CHECK(!t.store->find(32, nullptr)); // evicted: cleared before its blocks were reused
            Conv o = keep.blank();
            CHECK(t.restore(31, &o) && o.same(keep));
            if (committed) { Conv p = big.blank(); CHECK(t.restore(33, &p) && p.same(big)); }
            CHECK(t.spill(old)); // the store keeps working
            t.down();
        }
    }
    // Torn directory entry (first sectors reached the disk) and a torn data block.
    const auto sc = cfg_for(fresh_dir(), 40);
    Conv a(41, 9000, 400), b(42, 9000, 400);
    Record ra, rb;
    { Tier t; CHECK(t.up(sc, id_of(1)) && t.spill(a) && t.spill(b)); CHECK(t.store->find(41, &ra) && t.store->find(42, &rb)); t.down(); }
    const std::vector<uint8_t> zero(kEntryBytes / 2, 0);
    patch(Store::file_path(sc.dir, 0), Store::entry_offset(ra.entry) + kEntryBytes / 2, zero.data(), zero.size());
    patch(Store::file_path(sc.dir, 0), kDataOffset + static_cast<uint64_t>(rb.blocks[2]) * kBlockBytes + 8192, zero.data(), 4096);
    Tier t;
    CHECK(t.up(sc, id_of(1)) && t.store->count() == 1 && !t.store->find(41, nullptr));
    Conv o = b.blank();
    CHECK(!t.restore(42, &o) && t.err == "checksum mismatch");
    CHECK(t.store->drop(42) && t.store->free_blocks() == 40);
    t.down();
    // A truncated file is another size: emptied.
    CHECK(::truncate(Store::file_path(sc.dir, 0).c_str(), static_cast<off_t>(kDataOffset + kBlockBytes)) == 0);
    Tier u;
    CHECK(u.up(sc, id_of(1)) && u.fresh == "file size changed");
    u.down();
}

// Two entries claiming the same block (an eviction whose clear was lost): the newer one wins.
static void test_overlapping_entries() {
    const auto sc = cfg_for(fresh_dir(), 20);
    Conv a(51, 9000, 400), b(52, 9000, 400);
    Record ra, rb;
    { Tier t; CHECK(t.up(sc, id_of(1)) && t.spill(a) && t.spill(b)); CHECK(t.store->find(51, &ra) && t.store->find(52, &rb)); t.down(); }
    ra.blocks[0] = rb.blocks[0];
    Aligned e(kEntryBytes);
    Store::encode_entry(ra, e.p);
    patch(Store::file_path(sc.dir, 0), Store::entry_offset(ra.entry), e.p, kEntryBytes);
    Tier t;
    CHECK(t.up(sc, id_of(1)) && t.store->count() == 1 && t.store->find(52, nullptr));
    CHECK(t.store->free_blocks() == 20 - rb.m.n_blocks);
    t.down();
}

static void test_eviction_bound() {
    const auto sc = cfg_for(fresh_dir(), 30);
    Tier t;
    CHECK(t.up(sc, id_of(1)));
    std::map<uint64_t, Conv> all;
    struct stat st0{}, st{};
    CHECK(::stat(t.store->path().c_str(), &st0) == 0);
    for (uint64_t uid = 100; uid < 140; ++uid) {
        Conv c(uid, rnd(300, 20000), rnd(1, 600));
        if (t.store->find(uid - 1, nullptr) && uid % 3 == 0) t.store->touch(uid - 1, 1);
        CHECK(t.spill(c));
        all.emplace(uid, std::move(c));
        uint32_t used = 0;
        for (uint64_t u : t.store->uids()) { Record r; CHECK(t.store->find(u, &r)); used += r.m.n_blocks; }
        CHECK(used + t.store->free_blocks() == 30 && used <= 30);
        CHECK(t.store->find(uid, nullptr));
        CHECK(::stat(t.store->path().c_str(), &st) == 0 && st.st_size == st0.st_size);
    }
    CHECK(t.store->count() < 40);
    for (uint64_t u : t.store->uids()) { Conv o = all.at(u).blank(); CHECK(t.restore(u, &o) && o.same(all.at(u))); }
    Conv huge(999, 1000, 1800); // 32 blocks can never fit
    const size_t before = t.store->count();
    CHECK(!t.spill(huge, {}, false) && t.store->count() == before);
    // LRU order
    const auto s2 = cfg_for(fresh_dir(), 10);
    Tier l;
    CHECK(l.up(s2, id_of(1)));
    Conv x(1, 1000, 150), y(2, 1000, 150), z(3, 1000, 150), q(4, 1000, 150); // 3 blocks each
    CHECK(l.spill(x) && l.spill(y) && l.spill(z));
    l.store->touch(1, 1);
    CHECK(l.spill(q) && l.store->find(1, nullptr) && !l.store->find(2, nullptr) && l.store->find(3, nullptr));
    CHECK(l.spill(y, {1, 3}) && l.store->count() == 2); // supersede drops 1 (3 was evicted as LRU)
    l.down();
    t.down();

    // Space held by records that are still being written: a record that cannot fit evicts nothing.
    Tier h;
    CHECK(h.up(cfg_for(fresh_dir(), 60), id_of(1)));
    Conv done(1, 20000, 900), writing(2, 20000, 900);
    const uint32_t blocks = static_cast<uint32_t>((done.m.payload_bytes + kBlockBytes - 1u) / kBlockBytes);
    CHECK(2u * blocks < 60u && 3u * blocks > 60u - blocks);
    CHECK(h.spill(done));
    Record held[3], none;
    size_t n_held = 0;
    for (uint64_t uid = 2; h.store->free_blocks() >= blocks; ++uid) {
        writing.m.uid = uid;
        CHECK(n_held < 3u && h.store->reserve(writing.m, &held[n_held++]));
    }
    writing.m.uid = 99;
    writing.m.payload_bytes = static_cast<uint64_t>(h.store->free_blocks() + blocks + 1u) * kBlockBytes;
    CHECK(!h.store->reserve(writing.m, &none) && h.store->find(1, nullptr));
    writing.m.payload_bytes -= kBlockBytes; // with the stored one gone it fits
    CHECK(h.store->reserve(writing.m, &none) && !h.store->find(1, nullptr));
    h.store->release(none);
    while (n_held > 0) h.store->release(held[--n_held]);
    CHECK(h.store->free_blocks() == 60u);
    h.down();
}

// After cancel_slot(slot) returns, the copy callback never touches the slot again.
static void test_cancel() {
    const auto sc = cfg_for(fresh_dir(), 60);
    Tier t;
    auto tc = fast_cfg();
    tc.write_mbps = 2000;
    CHECK(t.up(sc, id_of(1), tc));
    std::atomic<bool> forbidden{false}, violated{false};
    std::atomic<int> copies{0};
    for (int round = 0; round < 60; ++round) {
        Conv c(static_cast<uint64_t>(1000 + round), 20000, 900);
        forbidden = false;
        SpillJob j;
        CHECK(t.store->reserve(c.m, &j.rec));
        j.slot = 7;
        const SegmentList s = c.segs();
        j.read = [&](uint64_t off, size_t n, uint8_t* dst) {
            if (forbidden) violated = true;
            const bool ok = copy_stream(s, off, n, dst);
            if (forbidden) violated = true;
            ++copies;
            return ok;
        };
        t.w.submit(std::move(j));
        std::this_thread::sleep_for(std::chrono::microseconds(rnd(0, 4000)));
        t.w.cancel_slot(round % 2 ? 7 : -1);
        forbidden = true;
        CHECK(t.w.drain(5000, false));
        if (!t.store->find(c.m.uid, nullptr)) continue;
        Conv o = c.blank();
        CHECK(t.restore(c.m.uid, &o) && o.same(c)); // finished just before the cancel
        CHECK(t.store->drop(c.m.uid));
    }
    CHECK(!violated && copies > 0);
    CHECK(t.store->count() == 0 && t.store->free_blocks() == 60); // no leaked blocks
    Conv other(5000, 3000, 100);
    CHECK(t.spill(other));
    t.down();
}

// While a decode step needs the drive, the copy callback reports kBusy. The job waits and is stored later, and neither
// an eviction nor a shutdown waits for the engine.
static void test_busy_copy() {
    const auto sc = cfg_for(fresh_dir(), 60);
    Tier t;
    CHECK(t.up(sc, id_of(1)));
    std::atomic<bool> busy{true}, touched{false};
    std::atomic<int> asked{0};
    auto submit = [&](Conv& c, int32_t slot) {
        SpillJob j;
        CHECK(t.store->reserve(c.m, &j.rec));
        j.slot = slot;
        j.read = [&, s = c.segs()](uint64_t off, size_t n, uint8_t* dst) -> CopyResult {
            ++asked;
            if (busy) return CopyResult::kBusy;
            touched = true;
            return copy_stream(s, off, n, dst);
        };
        t.w.submit(std::move(j));
    };
    auto wait_asked = [&](int more) {
        const int want = asked + more;
        const auto end = Clock::now() + std::chrono::seconds(20);
        while (asked < want && Clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(asked >= want);
    };
    // Busy for much longer than one decode step: not a failure, and nothing is published meanwhile.
    Conv a(71, 20000, 900);
    submit(a, 3);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    wait_asked(2);
    CHECK(!touched && t.w.pending() == 1u && !t.store->find(71, nullptr));
    // Writes held back: the callback is not even asked (one call may be under way).
    t.w.pause(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    const int held = asked;
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    CHECK(asked == held);
    t.w.pause(false);
    busy = false;
    CHECK(t.w.drain(20000, false) && t.w.stats().spilled == 1u && t.w.stats().failed == 0u);
    Conv o = a.blank();
    CHECK(t.restore(71, &o) && o.same(a));
    // An eviction of the slot ends the wait and gives the blocks back.
    busy = true;
    touched = false;
    const uint32_t free_before = t.store->free_blocks();
    Conv b(72, 20000, 900);
    submit(b, 4);
    wait_asked(2);
    t.w.cancel_slot(4);
    busy = false;
    CHECK(t.w.drain(5000, false) && !touched && !t.store->find(72, nullptr));
    CHECK(t.store->free_blocks() == free_before && t.w.stats().cancelled == 1u && t.w.stats().failed == 0u);
    // Shutdown while the engine stays busy: the thread ends by itself and is not left behind.
    busy = true;
    Conv d(73, 20000, 900);
    submit(d, 5);
    wait_asked(2);
    CHECK(t.w.stop(2000) && !touched);
    t.down();
}

static void test_rate_limit() {
    const auto sc = cfg_for(fresh_dir(), 60);
    Tier t;
    TierConfig tc;
    tc.write_mbps = 1e6;
    tc.busy_write_mbps = 40;
    CHECK(t.up(sc, id_of(1), tc));
    std::atomic<bool> stop{false};
    std::thread busy([&] { while (!stop) { t.w.note_activity(); std::this_thread::sleep_for(std::chrono::milliseconds(5)); } });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    Conv c(61, 1000, 560); // 10 blocks
    const auto t0 = Clock::now();
    CHECK(t.spill(c));
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    CHECK(sec > 0.20); // 10.5 MB at 40 MB/s is 0.26 s
    stop = true;
    busy.join();
    t.down();
}

static void test_deadline() {
    const auto sc = cfg_for(fresh_dir(), 40);
    Tier t;
    CHECK(t.up(sc, id_of(1)));
    Conv a(71, 30000, 1500);
    CHECK(t.spill(a));
    Conv o = a.blank();
    CHECK(!t.restore(71, &o, -1) && t.err.find("deadline") != std::string::npos);
    if (t.r.dead()) CHECK(!t.restore(71, &o) && t.err == "reader is off");
    t.down();
}

static void test_open_refusals() {
    std::string err;
    { // too little free space: off, and no large file left behind
        auto sc = cfg_for(fresh_dir(), 20);
        sc.min_free_bytes = 1ULL << 60;
        Store s;
        CHECK(!s.open(sc, id_of(1), &err) && err.find("low disk space") != std::string::npos);
        struct stat st{};
        CHECK(::stat(Store::file_path(sc.dir, 0).c_str(), &st) != 0 || st.st_size == 0);
    }
    { // directory readable by others
        auto sc = cfg_for(fresh_dir(), 20);
        CHECK(::chmod(sc.dir.c_str(), 0755) == 0);
        Store s;
        CHECK(!s.open(sc, id_of(1), &err));
    }
    { // symlink instead of the file
        auto sc = cfg_for(fresh_dir(), 20);
        CHECK(::symlink("/dev/null", Store::file_path(sc.dir, 0).c_str()) == 0);
        Store s;
        CHECK(!s.open(sc, id_of(1), &err));
    }
    { // a file with loose permissions is tightened
        auto sc = cfg_for(fresh_dir(), 20);
        const std::string p = Store::file_path(sc.dir, 0);
        const int fd = ::open(p.c_str(), O_CREAT | O_RDWR, 0644);
        CHECK(fd >= 0);
        (void)::fchmod(fd, 0644);
        ::close(fd);
        Store s;
        struct stat st{};
        CHECK(s.open(sc, id_of(1), &err) && ::stat(p.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    }
    { auto sc = cfg_for("relative/dir", 20); Store s; CHECK(!s.open(sc, id_of(1), &err)); }
}

static bool file_contains(const std::string& path, const void* needle, size_t n) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    CHECK(f);
    std::vector<uint8_t> buf(1u << 20);
    bool hit = false;
    size_t got;
    while (!hit && (got = std::fread(buf.data(), 1, buf.size(), f)) > 0) {
        for (size_t i = 0; i + n <= got && !hit; i += 4) hit = std::memcmp(&buf[i], needle, n) == 0;
    }
    std::fclose(f);
    return hit;
}

// Any trace of a conversation: tokens from each block-sized stretch, and KV pages.
static bool traces(const std::string& path, Conv& c) {
    for (size_t i = 100; i + 16 <= c.tokens.size(); i += 4000) if (file_contains(path, &c.tokens[i], 64)) return true;
    for (size_t i = 0; i < c.pages.size(); i += 40) if (file_contains(path, &c.pool[i * Conv::kPage], 64)) return true;
    return false;
}
static void sweep_now(Tier& t) {
    t.w.kick();
    const auto end = Clock::now() + std::chrono::seconds(20);
    while (!t.w.swept() && Clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    CHECK(t.w.swept());
}

static void test_wipe() {
    const auto sc = cfg_for(fresh_dir(), 30);
    Tier t;
    CHECK(t.up(sc, id_of(1)));
    Conv a(81, 9000, 100), b(82, 9000, 100);
    CHECK(t.spill(a) && t.spill(b) && traces(t.store->path(), a));
    CHECK(t.store->drop(82));
    CHECK(t.w.halt_sweep(1000) && t.store->wipe() && t.store->count() == 0 && t.store->free_blocks() == 30);
    CHECK(!traces(t.store->path(), a) && !traces(t.store->path(), b) && t.store->erase_pending() == 0);
    CHECK(t.spill(a)); // still usable, same identity
    t.down();
    Tier u;
    CHECK(u.up(sc, id_of(1)) && u.fresh.empty() && u.store->count() == 1);
    u.down();
}

static void test_ttl_expiry_erases_data() {
    const auto sc = cfg_for(fresh_dir(), 40);
    Tier t;
    CHECK(t.up(sc, id_of(1)));
    const int64_t now = wall();
    Conv a(201, 20000, 300, 19000), b(202, 20000, 300);
    a.m.created_unix = now - kTtl + 60;
    b.m.created_unix = now;
    CHECK(t.spill(a) && t.spill(b));
    CHECK(t.store->expire(now).empty() && t.store->expire(now + 59).empty());
    Conv o = a.blank();
    CHECK(t.restore(201, &o) && o.same(a) && traces(t.store->path(), a));
    const auto gone = t.store->expire(now + 60); // exactly 7 days after its last use
    CHECK(gone.size() == 1 && gone[0] == 201);
    CHECK(!t.store->find(201, nullptr) && !t.restore(201, &o)); // at once, before any sweep
    CHECK(t.store->erase_pending() > 0);
    sweep_now(t);
    CHECK(t.store->erase_pending() == 0 && t.w.stats().erased_blocks > 0);
    CHECK(!traces(t.store->path(), a));
    o = b.blank();
    CHECK(t.restore(202, &o) && o.same(b) && traces(t.store->path(), b));
    t.down();
    Tier u; // nothing comes back
    CHECK(u.up(sc, id_of(1)) && u.store->count() == 1 && !u.store->find(201, nullptr) && u.store->erase_pending() == 0);
    u.down();
    auto none = cfg_for(fresh_dir(), 40); // TTL 0: never
    none.ttl_s = 0;
    Tier v;
    CHECK(v.up(none, id_of(1)) && v.spill(a) && v.store->expire(now + 1000 * kTtl).empty() && v.store->count() == 1);
    v.down();
}

static void test_ttl_refresh_on_hit() {
    const auto sc = cfg_for(fresh_dir(), 40);
    const int64_t now = wall();
    Conv a(211, 9000, 100), b(212, 9000, 100);
    a.m.created_unix = b.m.created_unix = now - 6 * 24 * kHour;
    {
        Tier t;
        CHECK(t.up(sc, id_of(1)) && t.spill(a) && t.spill(b));
        t.store->touch(211, now);
        sweep_now(t); // writes the time
        t.down();
    }
    Tier t; // the refresh survives a restart
    CHECK(t.up(sc, id_of(1)) && t.store->count() == 2);
    Record r;
    CHECK(t.store->find(211, &r) && r.last_used == now);
    const auto gone = t.store->expire(now + 2 * 24 * kHour); // a: 2 days since the hit; b: 8 days
    CHECK(gone.size() == 1 && gone[0] == 212 && t.store->find(211, nullptr));
    CHECK(t.store->expire(now + kTtl).size() == 1 && t.store->count() == 0);
    t.down();
    // A damaged usage slot falls back to the creation time (earlier, so never a longer life).
    const auto s2 = cfg_for(fresh_dir(), 40);
    { Tier u; CHECK(u.up(s2, id_of(1)) && u.spill(a)); u.store->touch(211, now); sweep_now(u); CHECK(u.store->find(211, &r)); u.down(); }
    flip(Store::file_path(s2.dir, 0), kUsageOffset + r.entry * sizeof(UsageSlot) + 9);
    Tier u;
    CHECK(u.up(s2, id_of(1)) && u.store->find(211, &r) && r.last_used == a.m.created_unix);
    u.down();
}

static void test_ttl_startup_sweep() {
    const auto sc = cfg_for(fresh_dir(), 40);
    Conv a(221, 20000, 300), b(222, 20000, 300);
    a.m.created_unix = wall() - kTtl - 1;
    { Tier t; CHECK(t.up(sc, id_of(1)) && t.spill(a) && t.spill(b)); t.down(); }
    CHECK(traces(Store::file_path(sc.dir, 0), a));
    Tier t; // rank 0 start: expire, then build the index, then serve
    CHECK(t.up(sc, id_of(1)));
    CHECK(t.store->expire(wall()).size() == 1);
    const auto uids = t.store->uids();
    CHECK(uids.size() == 1 && uids[0] == 222);
    sweep_now(t);
    CHECK(!traces(t.store->path(), a) && traces(t.store->path(), b));
    t.down();
    // Data without a record: a crash while storing, and a crash between erasing and the bitmap.
    for (const char* stage : {"data", "entry", "erased"}) {
        const auto s2 = cfg_for(fresh_dir(), 40);
        Conv c(223, 20000, 300);
        {
            Tier u;
            CHECK(u.up(s2, id_of(1), fast_cfg(), [&](const char* s, uint32_t n) { return std::strcmp(s, stage) != 0 || (n != 5u && std::strcmp(s, "data") == 0); }));
            (void)u.spill(c, {}, false);
            const auto end = Clock::now() + std::chrono::seconds(20);
            while (u.w.pending() && Clock::now() < end) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (std::strcmp(stage, "erased") == 0) { CHECK(u.store->drop(223)); sweep_now(u); CHECK(u.store->erase_pending() > 0); }
            u.down();
        }
        if (std::strcmp(stage, "erased") != 0) CHECK(traces(Store::file_path(s2.dir, 0), c));
        Tier u;
        CHECK(u.up(s2, id_of(1)) && u.store->count() == 0 && u.store->erase_pending() > 0);
        sweep_now(u);
        CHECK(!traces(u.store->path(), c) && u.store->erase_pending() == 0);
        u.down();
    }
}

// Evicted, superseded, dropped and cancelled records leave no readable data either.
static void test_unreferenced_data_is_erased() {
    const auto sc = cfg_for(fresh_dir(), 60);
    Tier t;
    CHECK(t.up(sc, id_of(1)));
    Conv a(231, 20000, 300), b(232, 20000, 400), c(233, 20000, 300);
    CHECK(t.spill(a) && t.spill(b, {231}) && !t.store->find(231, nullptr) && traces(t.store->path(), a));
    CHECK(t.spill(c) && t.store->drop(233) && traces(t.store->path(), c)); // c went into a's blocks
    sweep_now(t);
    CHECK(!traces(t.store->path(), a) && !traces(t.store->path(), c));
    Conv o = b.blank();
    CHECK(t.restore(232, &o) && o.same(b));
    // Reuse prefers such blocks; spills go first and the sweep finishes afterwards.
    for (uint64_t uid = 240; uid < 250; ++uid) {
        Conv x(uid, 9000, 300);
        CHECK(t.spill(x));
        t.w.kick();
        CHECK(t.store->drop(uid));
    }
    Conv last(251, 9000, 300);
    CHECK(t.spill(last));
    sweep_now(t);
    CHECK(t.store->erase_pending() == 0);
    o = last.blank();
    CHECK(t.restore(251, &o) && o.same(last));
    t.down();
}

static void test_ttl_clock_jumps() {
    const auto sc = cfg_for(fresh_dir(), 40);
    const int64_t now = wall();
    Tier t;
    CHECK(t.up(sc, id_of(1)));
    Conv a(261, 9000, 100);
    a.m.created_unix = now + 10 * 365 * 24 * kHour; // stored while the clock was ten years ahead
    CHECK(t.spill(a));
    CHECK(t.store->expire(now).empty()); // fresh from now
    Record r;
    CHECK(t.store->find(261, &r) && r.last_used == now);
    sweep_now(t);
    t.down();
    CHECK(t.up(sc, id_of(1)) && t.store->find(261, &r) && r.last_used == now); // and it is written down
    CHECK(t.store->expire(now + kTtl - 1).empty());
    CHECK(t.store->expire(now - 3 * 24 * kHour).empty()); // clock set back three days: restarts there
    CHECK(t.store->find(261, &r) && r.last_used == now - 3 * 24 * kHour);
    CHECK(t.store->expire(now + 4 * 24 * kHour).size() == 1); // seven days later: not immortal
    t.down();
    // Extreme values must not overflow into "fresh".
    CHECK(ttl_expired(0, std::numeric_limits<int64_t>::max() / 2, kTtl) && !ttl_expired(std::numeric_limits<int64_t>::max(), 0, kTtl));
}

// Ranks 1-3 follow rank 0's list: same records, same times, orphans removed and erased.
static void test_retain_lockstep() {
    const int64_t now = wall();
    Tier r0, r1;
    CHECK(r0.up(cfg_for(fresh_dir(), 40), id_of(1)) && r1.up(cfg_for(fresh_dir(), 40), id_of(1)));
    Conv a(271, 9000, 100), b(272, 9000, 100), orphan(273, 9000, 100), late(274, 9000, 100);
    a.m.created_unix = now - kTtl;
    for (Tier* t : {&r0, &r1}) CHECK(t->spill(a) && t->spill(b));
    CHECK(r1.spill(orphan)); // stored on this rank only
    CHECK(r1.spill(late));   // rank 0 is still writing it
    Record pending;
    CHECK(r0.store->reserve(late.m, &pending));
    r0.store->touch(272, now - 100);
    CHECK(r0.store->expire(now).size() == 1);
    const auto live = r0.store->live(now);
    CHECK(live.size() == 2);
    CHECK(r1.store->retain(live.data(), live.size()) == 2);
    CHECK((r1.store->uids() == std::vector<uint64_t>{272, 274}));
    Record r;
    CHECK(r1.store->find(272, &r) && r.last_used == now - 100);
    sweep_now(r1);
    CHECK(!traces(r1.store->path(), a) && !traces(r1.store->path(), orphan) && traces(r1.store->path(), b));
    CHECK(r1.store->retain(nullptr, 0) == 2 && r1.store->count() == 0);
    r0.store->release(pending);
    r0.down();
    r1.down();
}

static bool same_plan(const pr::Plan& a, const pr::Plan& b) {
    return a.found == b.found && (!a.found || (a.level == b.level && a.replay_start == b.replay_start &&
                                               a.keep_len == b.keep_len && a.first_chunk == b.first_chunk));
}

// The restored donor is the parked donor cut at U. For every prompt, the checkpoint gate and the
// resume planner must decide exactly the same, so a restored hit runs the same computation.
static void test_restricted_donor_is_equivalent() {
    int hits = 0, resumes = 0, cut = 0;
    for (int it = 0; it < 300000; ++it) {
        const int32_t C = (it & 1) ? 16384 : 8192;
        const pr::DispatchThresholds th{pr::kSpMinRows, 3584};
        const int32_t P0 = rnd(300, 120000);              // donor prompt
        pr::Provenance prov;
        int32_t pos = 0;
        if (rnd(0, 3) == 0) {                             // donor that itself started from a checkpoint
            pos = rnd(1, P0);
            prov.relaxed_end = rnd(0, 1) ? pos : rnd(0, pos);
            prov.strict_chunk = C;
            prov.strict_end = rnd(0, pos / C) * C;
            prov.adopt_checkpoint(pos);
        }
        while (pos < P0) { const int32_t m = std::min(C, P0 - pos); prov.observe_prefill_chunk(pos, m, P0, C, th); pos += m; }
        const int32_t L = P0 + rnd(0, 3000);              // with decoded rows
        const bool has_ckpt = rnd(0, 4) != 0;
        const int32_t U = stored_len(prov, has_ckpt ? P0 : 0, L);
        CHECK(U <= L && prov.relaxed_end <= U && prov.strict_end <= U);
        if (U <= 0) continue;
        const int32_t lcp = rnd(0, 2) ? rnd(1, L) : std::min(L, P0 + rnd(-2, 2) > 0 ? P0 + rnd(-2, 0) : P0);
        if (lcp <= 0) continue;
        const int32_t P = lcp + (rnd(0, 5) == 0 ? 0 : rnd(0, 40000));
        for (int32_t level : {0, 1, 2}) {
            pr::Inputs in{};
            in.prompt_len = P;
            in.chunk = C;
            in.prov = prov;
            in.disp = th;
            in.lcp = lcp;
            in.donor_len = L;
            const auto full = pr::plan_best(level, in);
            in.lcp = std::min(lcp, U);
            in.donor_len = U;
            const auto restricted = pr::plan_best(level, in);
            CHECK(same_plan(full, restricted));
            resumes += full.found;
            cut += full.found && lcp > U;
        }
        // ckpt 0 is kept whole; ckpt 1 (decode rows) must never be admitted above U.
        if (L > P0 && L <= P && lcp == L) CHECK(!pr::checkpoint_gate(1, L, P, C, prov, th).allowed());
        if (has_ckpt && P0 <= lcp) hits += pr::checkpoint_gate(0, P0, P, C, prov, th).allowed();
    }
    CHECK(hits > 1000 && resumes > 10000 && cut > 100);
    std::printf("  restricted donor: %d resume plans, %d checkpoint hits, %d plans with lcp beyond U, all equal\n", resumes, hits, cut);
}

static void test_index() {
    const pr::DispatchThresholds th{pr::kSpMinRows, 3584};
    Conv a(91, 60000, 1, 60000), b(92, 90000, 1, 90000);
    std::copy(a.tokens.begin(), a.tokens.end(), b.tokens.begin()); // b continues a
    b.chain = token_chain(b.tokens.data(), b.tokens.size());
    b.m.ckpt_hash = prefix_hash(b.chain, b.tokens.data(), 90000);
    Index ix;
    ix.put(a.m, a.chain);
    auto best = [&](const std::vector<int32_t>& p, uint64_t ns = 0) {
        return ix.best(p.data(), static_cast<int32_t>(p.size()), token_chain(p.data(), p.size()), ns, 2, 16384, th);
    };
    auto r = best(a.tokens);
    CHECK(r.uid == 91 && r.rows == 0); // exact prompt
    CHECK(best(a.tokens, 5).uid == 0); // other namespace (GLP)
    r = best(b.tokens);
    CHECK(r.uid == 91 && r.rows >= 30000 && r.rows < 36000);
    ix.put(b.m, b.chain);
    CHECK(best(b.tokens).uid == 92 && best(b.tokens).rows == 0);
    r = best(a.tokens);
    CHECK(r.uid == 91 && r.rows == 0); // b resumes, a is exact
    auto edited = b.tokens;
    edited[70000] ^= 1;
    r = best(edited);
    CHECK(r.uid == 92 && r.rows > 20000 && r.rows < 26000);
    auto last = a.tokens;
    last.back() ^= 1; // one token off: the checkpoint must not be claimed
    CHECK(best(last).rows > 0);
    edited[3] ^= 1;
    CHECK(best(edited).uid == 0);
    CHECK(ix.covers(a.chain, 60000, 60000, 60000, 0) && !ix.covers(a.chain, 60000, 60000, 60000, 1));
    const auto sup = ix.covered_by(b.chain, 90000, 90000, 0, 4);
    CHECK(sup.size() == 2); // itself and the shorter turn
    CHECK(ix.same_line(a.chain, 60000, 0).size() == 2 && ix.same_line(b.chain, 90000, 0).size() == 2);
    CHECK(ix.same_line(token_chain(edited.data(), edited.size()), 90000, 0).empty() && ix.same_line(a.chain, 60000, 7).empty());
    ix.retain({92});
    CHECK(ix.size() == 1 && !ix.covers(b.chain, 90001, 90000, 0, 0));
}

static void test_env() {
    ::unsetenv("DS41_NVME_KV");
    CHECK(!TierConfig::from_env().enabled);
    ::setenv("DS41_NVME_KV", "0", 1);
    CHECK(!TierConfig::from_env().enabled);
    ::setenv("DS41_NVME_KV", "1", 1);
    ::setenv("DS41_NVME_KV_DIR", "/x/y/", 1);
    ::setenv("DS41_NVME_KV_GIB", "junk", 1);
    ::setenv("DS41_NVME_KV_DEADLINE_MS", "99999", 1);
    CHECK(TierConfig::from_env().ttl_s == kTtl);
    ::setenv("DS41_NVME_KV_TTL_HOURS", "0.5", 1);
    CHECK(TierConfig::from_env().ttl_s == 1800);
    ::setenv("DS41_NVME_KV_TTL_HOURS", "0", 1);
    CHECK(TierConfig::from_env().ttl_s == 0);
    ::unsetenv("DS41_NVME_KV_TTL_HOURS");
    const auto c = TierConfig::from_env();
    CHECK(c.enabled && c.dir == "/x/y" && c.file_bytes == 32ULL << 30 && c.deadline_ms == 4000); // below the 5 s mesh timeout
    for (const char* n : {"DS41_NVME_KV", "DS41_NVME_KV_DIR", "DS41_NVME_KV_GIB", "DS41_NVME_KV_DEADLINE_MS"}) ::unsetenv(n);
}

// Helper for tests/test_nvme_kv_ctl.sh: a file with two records.
static int emit(const std::string& dir) {
    Tier t;
    Conv a(1, 9000, 100), b(2, 20000, 200, 19000);
    const bool ok = t.up(cfg_for(dir, 20), id_of(9)) && t.spill(a) && t.spill(b);
    t.store->touch(1, static_cast<int64_t>(std::time(nullptr)) - 5 * 3600); // written to the usage table only
    CHECK(t.store->flush_usage());
    t.down();
    return ok ? 0 : 1;
}

// Regression tests for #15 (sweep concurrent drop), #17 (failed sync retains pending clears),
// #18 (failed wipe preserves in-memory state), #19 (short continuation recall in Index::best / rows_left).
static void test_rattle_crash_safety_and_micro_cont() {
    // #17: flush_clears() must keep entries tracked until sync() succeeds, and to_erase(..., &clears_pending)
    // must refuse to return erase blocks while any dropped entry is unsynced.
    {
        const auto sc = cfg_for(fresh_dir(), 30);
        Tier t;
        CHECK(t.up(sc, id_of(11)));
        Conv a(701, 9000, 100);
        CHECK(t.spill(a));
        CHECK(t.w.halt_sweep(1000));
        CHECK(t.store->drop(701));
        CHECK(t.store->has_pending_clears());
        size_t cleared1 = 0;
        CHECK(t.store->flush_clears(&cleared1) && cleared1 == 1);
        // Simulate failed/missing sync(): pending clears must NOT be forgotten yet!
        CHECK(t.store->has_pending_clears());
        bool pending_flag = false;
        const auto blocked = t.store->to_erase(64, &pending_flag);
        CHECK(pending_flag && blocked.empty());
        size_t cleared2 = 0;
        CHECK(t.store->flush_clears(&cleared2) && cleared2 == 1);
        CHECK(t.store->sync());
        CHECK(!t.store->has_pending_clears());
        const auto ready = t.store->to_erase(64, &pending_flag);
        CHECK(!pending_flag && !ready.empty());
        t.down();
    }

    // #18: A failed wipe (e.g., unreadable/bad superblock) must NOT clear in-memory records or dirty blocks.
    {
        const auto sc = cfg_for(fresh_dir(), 30);
        Tier t;
        CHECK(t.up(sc, id_of(12)));
        Conv a(702, 9000, 100), b(703, 9000, 100);
        CHECK(t.spill(a) && t.spill(b));
        CHECK(t.w.halt_sweep(1000));
        CHECK(t.store->drop(703));
        const size_t count_before = t.store->count();
        const uint32_t free_before = t.store->free_blocks();
        const size_t erase_before = t.store->erase_pending();
        CHECK(count_before == 1 && erase_before > 0);
        // Corrupt the superblock magic on disk so read_super() inside wipe() fails.
        const uint8_t bad_magic[8] = {'B', 'A', 'D', 'M', 'A', 'G', 'I', 'C'};
        patch(t.store->path(), 0, bad_magic, sizeof(bad_magic));
        CHECK(!t.store->wipe());
        CHECK(t.store->count() == count_before);
        CHECK(t.store->find(702, nullptr));
        CHECK(t.store->free_blocks() == free_before);
        CHECK(t.store->erase_pending() == erase_before);
        t.down();
    }

    // #15: Dropping a second record while sweep() is erasing >64 blocks must clear & sync the second
    // record's directory entry BEFORE erasing its blocks, so a crash after any erase batch never leaves
    // a valid on-disk entry pointing to zeroed blocks.
    {
        const auto sc = cfg_for(fresh_dir(), 90);
        Conv big(704, 16000, 3800); // ~70 blocks (> 64-block sweep batch!)
        Conv victim(705, 9000, 300); // ~6 blocks
        {
            Tier t;
            CHECK(t.up(sc, id_of(13)));
            CHECK(t.spill(big) && t.spill(victim));
            t.down();
        }
        std::atomic<int> erase_batches{0};
        Tier t;
        CHECK(t.up(sc, id_of(13), fast_cfg(), [&](const char* stage, uint32_t) {
            if (std::strcmp(stage, "erased") == 0) {
                const int n = ++erase_batches;
                if (n == 1) {
                    // Drop victim mid-sweep right between batch 1 (64 blocks) and batch 2!
                    (void)t.store->drop(705);
                    return true;
                }
                return false; // Simulate crash right after batch 2 erases victim's blocks!
            }
            return true;
        }));
        CHECK(t.store->drop(704));
        sweep_now(t);
        CHECK(erase_batches.load() >= 2);
        t.down();

        // Reopen after crash: victim's entry MUST already be cleared (never a valid entry with zeroed data!).
        Tier u;
        CHECK(u.up(sc, id_of(13)) && u.fresh.empty());
        CHECK(!u.store->find(704, nullptr));
        CHECK(!u.store->find(705, nullptr));
        u.down();
    }

    // #19: rows_left / Index::best must honor micro_cont_enabled for short continuations (<= 1024 rows).
    {
        const pr::DispatchThresholds th{};
        Conv a(706, 16384, 100, 16384);
        std::vector<int32_t> short_cont = a.tokens;
        for (int i = 0; i < 128; ++i) short_cont.push_back(100 + i);
        const auto sc_chain = token_chain(short_cont.data(), short_cont.size());

        Index ix;
        ix.put(a.m, a.chain);
        const auto off = ix.best(short_cont.data(), static_cast<int32_t>(short_cont.size()),
                                 sc_chain, 0, 2, 16384, th, /*micro_cont_enabled=*/false);
        const auto on  = ix.best(short_cont.data(), static_cast<int32_t>(short_cont.size()),
                                 sc_chain, 0, 2, 16384, th, /*micro_cont_enabled=*/true);
        CHECK(off.rows > 128);
        CHECK(on.uid == 706 && on.rows == 128);
    }
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--emit") == 0) return emit(argv[2]);
    const char* tmp = std::getenv("TMPDIR");
    std::string tpl = std::string(tmp && *tmp ? tmp : "/tmp") + "/ds41nvk.XXXXXX";
    CHECK(::mkdtemp(&tpl[0]) != nullptr);
    char real[4096];
    CHECK(::realpath(tpl.c_str(), real) != nullptr);
    g_dir = real;
    test_crc();
    test_env();
    test_round_trip_and_restart();
    test_checksum_failure();
    test_crash_recovery();
    test_overlapping_entries();
    test_eviction_bound();
    test_cancel();
    test_busy_copy();
    test_rate_limit();
    test_deadline();
    test_open_refusals();
    test_wipe();
    test_ttl_expiry_erases_data();
    test_ttl_refresh_on_hit();
    test_ttl_startup_sweep();
    test_unreferenced_data_is_erased();
    test_ttl_clock_jumps();
    test_retain_lockstep();
    test_index();
    test_restricted_donor_is_equivalent();
    test_rattle_crash_safety_and_micro_cont();
    (void)std::system(("rm -rf '" + g_dir + "'").c_str());
    std::printf("PASS: test_nvme_kv_host\n");
    return 0;
}
