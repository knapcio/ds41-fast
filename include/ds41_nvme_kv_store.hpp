#pragma once
// ============================================================================
// include/ds41_nvme_kv_store.hpp — per-rank file of the NVMe prefix-cache tier (DS41_NVME_KV).
//
// One preallocated private file (0600 in a 0700 directory, flock held while open):
//   [superblock 4 KiB][usage table: last use per entry, TTL][bitmap: blocks that may hold data]
//   [at 1 MiB: directory, kMaxRecords entries x 32 KiB][data: 1 MiB blocks]
// A record is one parked conversation: RecordMeta + a block list + a CRC32C per 256 KiB.
// Write order: clear reused directory entries, data, fdatasync, entry, fdatasync. After a crash an
// entry is absent, fails its SHA-256, or describes complete data; data is checked again on read.
// Erasure: a block's bitmap bit is durable before data is written to it and is cleared only after
// the block was overwritten with zeros. A block with its bit set and no record (expired, evicted,
// superseded, cancelled, or left by a crash) is erased by the tier thread's sweep.
// The file is reused only if the superblock identity matches exactly, else it is emptied.
//
// Pure C++17/POSIX, no CUDA (tests/test_nvme_kv_host.cpp). The index is guarded by one mutex;
// reservations, drops and lookups come from the engine thread, publish() from the tier thread.
//
// The shape of this tier (one preallocated private file per rank, O_DIRECT, staged writes by a
// thread, block checksums, sessions kept across a planned stop) follows the session store of
// MiaAI-Lab's DeepSeek-V4.1-Flash engine and its Andy Shu / Pico lineage; independent code.
// ============================================================================

#include "ds41_kv_nvme_l2.hpp" // CRC32C (software), SHA-256, private directory and exact I/O helpers

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace ds41::nvme_kv {

using Digest = std::array<uint8_t, 32>;

inline constexpr size_t   kBlockBytes   = 1u << 20;
inline constexpr size_t   kQuarterBytes = kBlockBytes / 4u; // one CRC32C each
inline constexpr size_t   kEntryBytes   = 32768u;
inline constexpr size_t   kSectorBytes  = 4096u;
inline constexpr uint32_t kMaxRecords   = 512u;
inline constexpr uint32_t kMaxBlocks    = 1024u; // per record: 1M tokens need about 920
inline constexpr uint64_t kDirOffset    = kBlockBytes;
inline constexpr uint64_t kDataOffset   = kDirOffset + static_cast<uint64_t>(kMaxRecords) * kEntryBytes;
inline constexpr uint32_t kFormatVersion = 2u;
inline constexpr uint64_t kUsageOffset  = kSectorBytes;                 // kMaxRecords x UsageSlot
inline constexpr uint64_t kTtlOffset    = kUsageOffset + 4u * kSectorBytes; // one UsageSlot: {1, TTL seconds}
inline constexpr uint64_t kBitmapOffset = 65536u;
inline constexpr uint64_t kMaxFileBlocks = (kDirOffset - kBitmapOffset) * 8u; // about 7.8 TiB
inline constexpr char     kSuperMagic[8] = {'D', 'S', '4', '1', 'N', 'K', 'V', 'S'};
inline constexpr char     kEntryMagic[8] = {'D', 'S', '4', '1', 'N', 'K', 'V', 'E'};

using BlockCrc = std::array<uint32_t, 4>;

// CRC32C of the four quarters of a block. On ARMv8 the four chains run interleaved.
inline BlockCrc block_crc(const uint8_t* p) noexcept {
#if defined(__aarch64__)
    uint32_t c[4] = {~0u, ~0u, ~0u, ~0u};
    for (size_t i = 0; i < kQuarterBytes; i += 8u) {
        uint64_t v[4];
        for (int q = 0; q < 4; ++q) std::memcpy(&v[q], p + static_cast<size_t>(q) * kQuarterBytes + i, 8u);
        __asm__(".arch_extension crc\n\t"
                "crc32cx %w0, %w0, %x4\n\tcrc32cx %w1, %w1, %x5\n\t"
                "crc32cx %w2, %w2, %x6\n\tcrc32cx %w3, %w3, %x7"
                : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                : "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]));
    }
    return {~c[0], ~c[1], ~c[2], ~c[3]};
#else
    BlockCrc out{};
    for (size_t q = 0; q < 4u; ++q) out[q] = kv_l2::crc32c(p + q * kQuarterBytes, kQuarterBytes);
    return out;
#endif
}

// Scalars of a checkpoint snapshot (ds41::runtime::SlotStateCheckpoint); the arrays are payload.
struct SnapMeta {
    int32_t num_layers = 0, num_taps = 0;
    int32_t comp_len[4] = {0, 0, 0, 0};
    int32_t carry_pos[3] = {-1, -1, -1};
    int32_t dspark_num_layers = 0, dspark_win_last_pos = -1, dspark_win_valid_count = 0;
};

struct RecordMeta {
    uint64_t uid = 0;           // chosen by rank 0, same on every rank
    uint64_t token_digest = 0;  // token_hash of the stored tokens [0, len)
    uint64_t namespace_id = 0;
    uint64_t seq = 0;           // store-local write order
    int64_t  created_unix = 0;
    uint64_t payload_bytes = 0;
    uint64_t ckpt_hash = 0;     // token_hash of [0, ckpt_len)
    int32_t  len = 0;           // stored positions U
    int32_t  ckpt_len = 0;      // prompt-end checkpoint (0 = none)
    int32_t  strict_end = 0, strict_chunk = 0, strict_frozen = 0, relaxed_end = 0;
    uint32_t n_blocks = 0;
    uint32_t reserved = 0;
    SnapMeta snap{};
};
static_assert(std::is_trivially_copyable<RecordMeta>::value, "RecordMeta is written as bytes");
static_assert(sizeof(RecordMeta) == 136u, "scripts/nvme_kv_ctl.py reads this layout");

struct DiskEntry {
    char       magic[8];
    uint32_t   version;
    uint32_t   entry_bytes;
    RecordMeta m;
    uint32_t   blocks[kMaxBlocks];
    BlockCrc   crc[kMaxBlocks];
    uint8_t    pad[kEntryBytes - 16u - sizeof(RecordMeta) - kMaxBlocks * 20u - 32u];
    uint8_t    sha[32]; // SHA-256 of everything above
};
static_assert(sizeof(DiskEntry) == kEntryBytes, "directory entry size");

struct Superblock {
    char     magic[8];
    uint32_t version;
    uint32_t entry_bytes;
    uint64_t file_bytes;
    uint32_t max_records;
    uint32_t block_bytes;
    uint8_t  identity[32];
    uint8_t  pad[kSectorBytes - 32u - 32u - 32u];
    uint8_t  sha[32];
};
static_assert(sizeof(Superblock) == kSectorBytes, "superblock size");

// Rewritten at every refresh, apart from the checksummed entry. An unreadable slot falls back to
// the record's creation time.
struct UsageSlot {
    uint64_t uid;
    int64_t  last_used_unix;
    uint64_t check;
    uint64_t reserved;
    static uint64_t check_of(uint64_t uid, int64_t t) noexcept { return uid ^ static_cast<uint64_t>(t) ^ 0x5544533431545453ULL; }
};
static_assert(sizeof(UsageSlot) == 32u && kMaxRecords * sizeof(UsageSlot) == 4u * kSectorBytes, "usage table size");

struct Record {
    RecordMeta m{};
    std::vector<uint32_t> blocks;
    std::vector<BlockCrc> crc;
    uint32_t entry = 0;   // directory index
    uint64_t lru = 0;
    int64_t  last_used = 0;  // unix time of the last store, restore or hit
};

// Wall-clock age rule. A last use in the future (the clock was set back) counts as used now.
inline int64_t clamp_last_used(int64_t last_used, int64_t now) noexcept { return last_used > now ? now : last_used; }
inline bool ttl_expired(int64_t last_used, int64_t now, int64_t ttl_s) noexcept {
    return ttl_s > 0 && now - clamp_last_used(last_used, now) >= ttl_s;
}

struct StoreConfig {
    std::string dir;
    uint32_t rank = 0;
    uint64_t file_bytes = 32ULL << 30;
    uint64_t min_free_bytes = 64ULL << 30; // must stay free on the filesystem with the file allocated
    int64_t  ttl_s = 168 * 3600;           // since last use; 0 = none. Applied by expire() (rank 0)
};

class Store {
public:
    Store() = default;
    ~Store() { close(); }
    Store(const Store&) = delete;
    Store& operator=(const Store&) = delete;

    static std::string file_path(const std::string& dir, uint32_t rank) {
        return dir + "/rank" + std::to_string(rank) + ".kv";
    }

    // Opens (or creates) the file. Any problem returns false with a reason: the tier stays off.
    // `fresh` (optional) says why earlier contents were discarded ("" = reused).
    bool open(const StoreConfig& cfg, const Digest& identity, std::string* err, std::string* fresh = nullptr) {
        close();
        std::string why;
        if (err) err->clear();
        if (fresh) fresh->clear();
        auto fail = [&](const std::string& m) { if (err) *err = m; close(); return false; };
        cfg_ = cfg;
        if (cfg.file_bytes < kDataOffset + 8u * kBlockBytes) return fail("file size too small");
        if (cfg.file_bytes / kBlockBytes > kMaxFileBlocks) return fail("file size too large");
        size_ = cfg.file_bytes / kBlockBytes * kBlockBytes;
        if (!make_dirs(cfg.dir, &why) || !kv_l2::detail::ensure_private_dir(cfg.dir, true, &why)) return fail(why);
        path_ = file_path(cfg.dir, cfg.rank);
        uint64_t fallbacks = 0;
        fd_ = kv_l2::detail::open_maybe_direct(path_, O_RDWR | O_CREAT, 0600, true, direct_, fallbacks);
        if (fd_ < 0) return fail("open " + path_ + ": " + std::strerror(errno));
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() || st.st_nlink != 1) {
            return fail(path_ + ": not a private regular file of this user");
        }
        if ((st.st_mode & 0777) != 0600 && ::fchmod(fd_, 0600) != 0) return fail("fchmod 0600 failed");
        if (::flock(fd_, LOCK_EX | LOCK_NB) != 0) return fail(path_ + " is in use by another process");
        struct statvfs vfs{};
        if (::fstatvfs(fd_, &vfs) != 0) return fail("statvfs failed");
        const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * vfs.f_frsize +
                               static_cast<uint64_t>(st.st_blocks) * 512u;
        if (avail < size_ + cfg.min_free_bytes) {
            return fail("low disk space: " + std::to_string(avail >> 30) + " GiB available, need " +
                        std::to_string((size_ + cfg.min_free_bytes) >> 30) + " GiB (file + reserve)");
        }
        n_blocks_ = static_cast<uint32_t>((size_ - kDataOffset) / kBlockBytes);
        if (!buf_.ensure(kEntryBytes)) return fail("out of memory");
        std::string reason = "new file";
        bool reuse = false;
        if (st.st_size > 0) reuse = check_super(static_cast<uint64_t>(st.st_size), identity, &reason);
        if (!reuse) {
            if (!format(identity)) return fail("cannot preallocate " + path_ + ": " + std::strerror(errno));
            if (fresh) *fresh = reason;
        }
        load_directory();
        // If bitmap loading failed or recovered records repaired dirty bits, persist and sync
        // the repaired bitmap immediately BEFORE any directory entry can be cleared or expired!
        if (bitmap_sync_pending() && (!persist_dirty_bitmap_and_sync())) {
            return fail("cannot persist recovered dirty bitmap");
        }
        // Clear any unreadable, corrupt-magic, or overlapping directory sectors BEFORE reusing
        // their slots or blocks on disk.
        size_t open_cleared = 0u;
        if (has_pending_clears() && (!flush_clears(&open_cleared) || (open_cleared > 0u && !sync()))) {
            return fail("cannot clear unreadable or invalid directory entries");
        }
        if (!write_ttl()) return fail("write error");
        return true;
    }

    void close() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ >= 0 && !leak_fd_) ::close(fd_); // also drops the flock
        fd_ = -1;
        recs_.clear();
        block_used_.clear();
        block_dirty_.clear();
        entry_used_.clear();
        reserved_.clear();
        clear_pending_.fill(0u);
        clear_entry_gen_.fill(0ULL);
        clear_written_seq_.fill(0ULL);
        clear_gen_ = 0ULL;
        clear_write_seq_ = 0ULL;
        free_blocks_ = 0;
        usage_dirty_ = false;
        usage_gen_ = 0ULL;
        bitmap_gen_ = 0ULL;
        bitmap_written_gen_.store(0ULL, std::memory_order_relaxed);
        bitmap_synced_gen_.store(0ULL, std::memory_order_relaxed);
    }
    // A read is stuck in the kernel: never close (and so never reuse) the descriptor.
    void leak_fd() noexcept { leak_fd_ = true; }

    bool is_open() const noexcept { return fd_ >= 0; }
    bool direct() const noexcept { return direct_; }
    const std::string& path() const noexcept { return path_; }
    uint32_t total_blocks() const noexcept { return n_blocks_; }
    uint32_t free_blocks() const { std::lock_guard<std::mutex> lk(mu_); return free_blocks_; }
    size_t count() const { std::lock_guard<std::mutex> lk(mu_); return recs_.size(); }
    std::vector<uint64_t> uids() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<uint64_t> out;
        for (const auto& kv : recs_) out.push_back(kv.first);
        return out;
    }
    bool find(uint64_t uid, Record* out) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = recs_.find(uid);
        if (it == recs_.end()) return false;
        if (out) *out = it->second;
        return true;
    }
    // A restore or hit at wall-clock time `now`: restarts the TTL. Written by flush_usage().
    void touch(uint64_t uid, int64_t now_unix) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = recs_.find(uid);
        if (it == recs_.end()) return;
        it->second.lru = ++clock_;
        it->second.last_used = now_unix;
        usage_dirty_ = true;
        ++usage_gen_;
    }
    // Records past the TTL are forgotten at once (never restorable again); the sweep erases their
    // data. Times in the future become `now`, so a clock set back cannot make a record immortal.
    // Rank 0 only: the other ranks follow through retain().
    std::vector<uint64_t> expire(int64_t now_unix) {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<uint64_t> out;
        for (auto it = recs_.begin(); it != recs_.end();) {
            auto cur = it++;
            Record& r = cur->second;
            if (r.last_used > now_unix) { r.last_used = now_unix; usage_dirty_ = true; ++usage_gen_; }
            if (ttl_expired(r.last_used, now_unix, cfg_.ttl_s)) { out.push_back(cur->first); erase_locked(cur); }
        }
        return out;
    }
    struct Live { uint64_t uid; int64_t last_used; };
    // Every record this rank still wants, stored or being stored.
    std::vector<Live> live(int64_t now_unix) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<Live> out;
        for (const auto& kv : recs_) out.push_back({kv.first, kv.second.last_used});
        for (uint64_t uid : reserved_) out.push_back({uid, now_unix});
        return out;
    }
    // Follow rank 0: drop every stored record it does not list, take its last-use times.
    size_t retain(const Live* l, size_t n) {
        std::map<uint64_t, int64_t> keep;
        for (size_t i = 0; i < n; ++i) keep[l[i].uid] = l[i].last_used;
        std::lock_guard<std::mutex> lk(mu_);
        size_t dropped = 0;
        for (auto it = recs_.begin(); it != recs_.end();) {
            auto cur = it++;
            auto k = keep.find(cur->first);
            if (k == keep.end()) { erase_locked(cur); ++dropped; continue; }
            if (cur->second.last_used != k->second) { cur->second.last_used = k->second; usage_dirty_ = true; ++usage_gen_; }
        }
        return dropped;
    }

    // Reserve a directory entry and blocks for a new record, evicting least recently used records
    // until it fits. Nothing is written here. False if it can never fit or the space is held by
    // unpublished reservations.
    bool reserve(RecordMeta m, Record* out) {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t need64 = (m.payload_bytes + kBlockBytes - 1u) / kBlockBytes;
        if (fd_ < 0 || !out || m.uid == 0 || recs_.count(m.uid) || need64 == 0 || need64 > kMaxBlocks ||
            need64 > n_blocks_) {
            return false;
        }
        const uint32_t need = static_cast<uint32_t>(need64);
        uint32_t entry = kMaxRecords;
        // Unpublished reservations can hold the space. Then evicting every record would not help.
        uint64_t can_free = free_blocks_;
        for (const auto& kv : recs_) can_free += kv.second.blocks.size();
        if (can_free < need) return false;
        for (;;) {
            entry = kMaxRecords;
            for (uint32_t i = 0; i < kMaxRecords && entry == kMaxRecords; ++i) if (!entry_used_[i]) entry = i;
            if (entry < kMaxRecords && free_blocks_ >= need) break;
            auto victim = recs_.end();
            for (auto it = recs_.begin(); it != recs_.end(); ++it) {
                if (victim == recs_.end() || it->second.lru < victim->second.lru) victim = it;
            }
            if (victim == recs_.end()) return false;
            erase_locked(victim);
        }
        Record r;
        m.n_blocks = need;
        m.seq = ++seq_;
        r.m = m;
        r.entry = entry;
        // Complete all throwing vector allocations BEFORE mutating block/entry occupancy!
        r.blocks.reserve(need);
        r.crc.resize(need);
        // Blocks still waiting for erasure first: the new data overwrites them.
        for (int dirty = 1; dirty >= 0; --dirty) {
            for (uint32_t b = 0; b < n_blocks_ && r.blocks.size() < need; ++b) {
                const uint32_t c = (next_block_ + b) % n_blocks_;
                if (!block_used_[c] && block_dirty_[c] == dirty) { block_used_[c] = 1u; r.blocks.push_back(c); }
            }
        }
        next_block_ = (r.blocks.back() + 1u) % n_blocks_;
        free_blocks_ -= need;
        entry_used_[entry] = 1u;
        r.last_used = m.created_unix;
        try {
            reserved_.insert(m.uid);
        } catch (...) {
            free_locked(r);
            throw;
        }
        *out = std::move(r);
        return true;
    }
    // Give back a reservation that was not published.
    void release(const Record& r) {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ < 0) return;
        reserved_.erase(r.m.uid);
        free_locked(r);
    }
    void publish(const Record& r) {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ < 0) return;
        Record c = r;
        c.lru = ++clock_;
        // Insert into recs_ BEFORE erasing reserved_ so std::bad_alloc preserves the reservation.
        recs_.insert_or_assign(r.m.uid, std::move(c));
        reserved_.erase(r.m.uid);
        usage_dirty_ = true;
        ++usage_gen_;
    }
    // Two-phase allocation-free publication for Writer::write_job:
    //   1. prepare_publish(r, &stage) BEFORE write_entry(r) allocates the map node, copies `r`,
    //      and reserves 1 slot in `to_clear_` (if anything throws, zero disk entry was written!).
    //   2. After write_entry(r) + sync(), publish_prepared(stage) splices the node via C++17
    //      std::map::merge with ZERO heap allocations (noexcept!).
    //   3. If write_entry(r) or sync() fails / aborts after touching disk, release_written_entry(r)
    //      enqueues `r.entry` onto the pre-reserved `to_clear_` list and releases the reservation!
    struct PublishStage {
        std::map<uint64_t, Record> node;
        uint64_t uid = 0u;
        bool valid() const noexcept { return !node.empty(); }
    };
    void prepare_publish(const Record& r, PublishStage* out) {
        PublishStage st;
        st.uid = r.m.uid;
        st.node.emplace(r.m.uid, r);
        *out = std::move(st);
    }
    void publish_prepared(PublishStage& stage) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ < 0 || !stage.valid()) return;
        stage.node.begin()->second.lru = ++clock_;
        recs_.erase(stage.uid);
        recs_.merge(stage.node); // C++17 noexcept node splice — zero allocations!
        reserved_.erase(stage.uid);
        usage_dirty_ = true;
        ++usage_gen_;
    }
    // Guaranteed O(1) allocation-free entry-clear scheduling using fixed clear_pending_[kMaxRecords],
    // immune to concurrent drop()/eviction producers!
    void release_written_entry(const Record& r) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ < 0) return;
        mark_clear_pending_locked(r.entry);
        reserved_.erase(r.m.uid);
        free_locked(r);
    }
    // Forget a record. Its entry is cleared on disk by the next flush_clears().
    bool drop(uint64_t uid) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = recs_.find(uid);
        if (it == recs_.end()) return false;
        erase_locked(it);
        return true;
    }
    // ---- I/O (any thread; buffers 4 KiB aligned, sizes and offsets multiples of 4 KiB) ----
    bool write_piece(uint32_t block, size_t off, const uint8_t* p, size_t n) const noexcept {
        return kv_l2::detail::pwrite_exact(fd_, p, n, data_offset(block) + off);
    }
    bool read_piece(uint32_t block, size_t off, uint8_t* p, size_t n) const noexcept {
        return kv_l2::detail::pread_exact(fd_, p, n, data_offset(block) + off);
    }
    bool sync() const noexcept {
        const uint64_t wg = bitmap_written_gen_.load(std::memory_order_acquire);
        uint64_t cws = 0ULL;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cws = clear_write_seq_;
        }
#if defined(__linux__)
        int rc;
        do { rc = ::fdatasync(fd_); } while (rc != 0 && errno == EINTR);
        if (rc != 0) return false;
#else
        if (!kv_l2::detail::fsync_fd(fd_)) return false;
#endif
        uint64_t cur = bitmap_synced_gen_.load(std::memory_order_relaxed);
        while (cur < wg && !bitmap_synced_gen_.compare_exchange_weak(
                               cur, wg, std::memory_order_release, std::memory_order_relaxed)) {}
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (uint32_t e = 0; e < kMaxRecords; ++e) {
                if (clear_pending_[e] == 2u && clear_written_seq_[e] <= cws) {
                    clear_pending_[e] = 0u;
                }
            }
        }
        return true;
    }
    bool has_pending_clears() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        for (uint32_t e = 0; e < kMaxRecords; ++e) {
            if (clear_pending_[e] != 0u) return true;
        }
        return false;
    }
    bool bitmap_sync_pending() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return bitmap_gen_ != bitmap_synced_gen_.load(std::memory_order_acquire);
    }
    bool persist_dirty_bitmap_and_sync() {
        uint64_t cur_gen = 0ULL;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_gen = bitmap_gen_;
            if (cur_gen == bitmap_synced_gen_.load(std::memory_order_acquire)) return true;
        }
        if (!write_bitmap()) return false;
        uint64_t prev = bitmap_written_gen_.load(std::memory_order_relaxed);
        while (prev < cur_gen && !bitmap_written_gen_.compare_exchange_weak(
                                     prev, cur_gen, std::memory_order_release, std::memory_order_relaxed)) {}
        return sync();
    }
    // Clear the directory entries of records dropped since the last call (before their blocks are
    // overwritten). Entries stay tracked until sync() succeeds so a failed sync never loses them.
    bool flush_clears(size_t* cleared = nullptr) {
        // Persist and sync any repaired/unsynced dirty bitmap BEFORE clearing any directory entry
        // so a crash right after clearing an expired record can NEVER orphan unerased payload!
        if (bitmap_sync_pending() && !persist_dirty_bitmap_and_sync()) {
            if (cleared) *cleared = 0u;
            return false;
        }
        std::array<uint8_t, kMaxRecords> todo{};
        std::array<uint64_t, kMaxRecords> snap_gen{};
        size_t count = 0u;
        {
            std::lock_guard<std::mutex> lk(mu_);
            todo = clear_pending_;
            snap_gen = clear_entry_gen_;
        }
        for (uint32_t e = 0; e < kMaxRecords; ++e) if (todo[e] != 0u) ++count;
        if (cleared) *cleared = count;
        if (count == 0u) return true;
        kv_l2::detail::AlignedBuffer z;
        if (!z.ensure(kSectorBytes)) return false;
        std::memset(z.data(), 0, kSectorBytes);
        for (uint32_t e = 0; e < kMaxRecords; ++e) {
            if (todo[e] == 0u) continue;
            if (!kv_l2::detail::pwrite_exact(fd_, z.data(), kSectorBytes, entry_offset(e))) {
                return false;
            }
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            const uint64_t wseq = ++clear_write_seq_;
            for (uint32_t e = 0; e < kMaxRecords; ++e) {
                if (todo[e] != 0u && clear_entry_gen_[e] == snap_gen[e]) {
                    clear_pending_[e] = 2u;
                    clear_written_seq_[e] = wseq;
                }
            }
        }
        return true;
    }
    bool write_entry(const Record& r) const {
        kv_l2::detail::AlignedBuffer b;
        if (!b.ensure(kEntryBytes)) return false;
        encode_entry(r, b.data());
        return kv_l2::detail::pwrite_exact(fd_, b.data(), kEntryBytes, entry_offset(r.entry));
    }

    // Tier thread, before writing a record: its blocks may hold data from now on (caller syncs).
    // Tracks monotonic bitmap_gen_ vs bitmap_synced_gen_ so a failed write_bitmap() or failed
    // sync() forces a subsequent job reusing that dirty block to persist the bitmap BEFORE writing!
    bool mark_dirty(const std::vector<uint32_t>& blocks) {
        uint64_t cur_gen = 0ULL;
        bool need_write = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            bool flipped = false;
            for (uint32_t b : blocks) {
                if (!block_dirty_[b]) {
                    block_dirty_[b] = 1u;
                    flipped = true;
                }
            }
            if (flipped) ++bitmap_gen_;
            cur_gen = bitmap_gen_;
            need_write = (cur_gen != bitmap_synced_gen_.load(std::memory_order_acquire));
        }
        if (!need_write) return true;
        if (!write_bitmap()) return false;
        uint64_t prev = bitmap_written_gen_.load(std::memory_order_relaxed);
        while (prev < cur_gen && !bitmap_written_gen_.compare_exchange_weak(
                                     prev, cur_gen, std::memory_order_release, std::memory_order_relaxed)) {}
        return true;
    }
    // Tier thread: up to `max` unreferenced blocks that may still hold conversation data.
    // When `clears_pending` is provided, refuses to hand out erase candidates if any dropped
    // directory entry has not yet been cleared and synced on disk.
    std::vector<uint32_t> to_erase(size_t max, bool* clears_pending = nullptr) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (clears_pending) {
            *clears_pending = false;
            for (uint32_t e = 0; e < kMaxRecords; ++e) {
                if (clear_pending_[e] != 0u) {
                    *clears_pending = true;
                    return {};
                }
            }
        }
        std::vector<uint32_t> out;
        for (uint32_t b = 0; b < n_blocks_ && out.size() < max; ++b) if (block_dirty_[b] && !block_used_[b]) out.push_back(b);
        return out;
    }
    size_t erase_pending() const { return to_erase(n_blocks_).size(); }
    // Tier thread: these blocks were overwritten with zeros and synced. A block reserved meanwhile
    // is fine: its job runs later on this same thread and marks it again before writing.
    bool mark_erased(const std::vector<uint32_t>& blocks) {
        uint64_t cur_gen = 0ULL;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (uint32_t b : blocks) block_dirty_[b] = 0u;
            ++bitmap_gen_;
            cur_gen = bitmap_gen_;
        }
        if (!write_bitmap()) return false;
        uint64_t prev = bitmap_written_gen_.load(std::memory_order_relaxed);
        while (prev < cur_gen && !bitmap_written_gen_.compare_exchange_weak(
                                     prev, cur_gen, std::memory_order_release, std::memory_order_relaxed)) {}
        return true;
    }
    // Tier thread: write changed last-use times (only clears dirty flag after write succeeds).
    bool flush_usage() {
        kv_l2::detail::AlignedBuffer b;
        constexpr size_t n = kMaxRecords * sizeof(UsageSlot);
        if (!b.ensure(n)) return false;
        std::memset(b.data(), 0, n);
        uint64_t snap_gen = 0ULL;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!usage_dirty_) return true;
            snap_gen = usage_gen_;
            for (const auto& kv : recs_) {
                const UsageSlot u{kv.first, kv.second.last_used, UsageSlot::check_of(kv.first, kv.second.last_used), 0};
                std::memcpy(b.data() + kv.second.entry * sizeof(UsageSlot), &u, sizeof(u));
            }
        }
        if (!kv_l2::detail::pwrite_exact(fd_, b.data(), n, kUsageOffset)) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (usage_gen_ == snap_gen) usage_dirty_ = false;
        }
        return true;
    }

    // Erase every conversation from the file; the file stays allocated and usable.
    // Leaves in-memory tracking and dirty blocks intact until format() succeeds on disk.
    bool wipe() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (fd_ < 0) return false;
        }
        Superblock sb;
        if (!read_super(&sb)) return false;
        Digest id{};
        std::memcpy(id.data(), sb.identity, 32u);
        if (!format(id)) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            recs_.clear();
            clear_pending_.fill(0u);
            clear_entry_gen_.fill(0ULL);
            clear_written_seq_.fill(0ULL);
            clear_gen_ = 0ULL;
            clear_write_seq_ = 0ULL;
            reserved_.clear();
            block_used_.assign(n_blocks_, 0u);
            block_dirty_.assign(n_blocks_, 0u);
            entry_used_.assign(kMaxRecords, 0u);
            free_blocks_ = n_blocks_;
            usage_dirty_ = false;
            usage_gen_ = 0ULL;
            bitmap_gen_ = 0ULL;
            bitmap_written_gen_.store(0ULL, std::memory_order_relaxed);
            bitmap_synced_gen_.store(0ULL, std::memory_order_relaxed);
        }
        return write_ttl();
    }

    uint64_t data_offset(uint32_t block) const noexcept {
        return kDataOffset + static_cast<uint64_t>(block) * kBlockBytes;
    }
    static uint64_t entry_offset(uint32_t e) noexcept { return kDirOffset + static_cast<uint64_t>(e) * kEntryBytes; }

    static void encode_entry(const Record& r, uint8_t* out) {
        auto* e = reinterpret_cast<DiskEntry*>(out);
        std::memset(out, 0, kEntryBytes);
        std::memcpy(e->magic, kEntryMagic, 8u);
        e->version = kFormatVersion;
        e->entry_bytes = static_cast<uint32_t>(kEntryBytes);
        std::memcpy(static_cast<void*>(&e->m), &r.m, sizeof(RecordMeta));
        for (size_t i = 0; i < r.blocks.size() && i < kMaxBlocks; ++i) {
            e->blocks[i] = r.blocks[i];
            e->crc[i] = r.crc[i];
        }
        const Digest d = kv_l2::sha256_bytes(out, offsetof(DiskEntry, sha));
        std::memcpy(e->sha, d.data(), 32u);
    }
    static bool decode_entry(const uint8_t* in, uint32_t entry, uint32_t n_blocks, Record* out) {
        const auto* e = reinterpret_cast<const DiskEntry*>(in);
        if (std::memcmp(e->magic, kEntryMagic, 8u) != 0 || e->version != kFormatVersion ||
            e->entry_bytes != kEntryBytes) return false;
        const Digest d = kv_l2::sha256_bytes(in, offsetof(DiskEntry, sha));
        if (std::memcmp(d.data(), e->sha, 32u) != 0) return false;
        Record r;
        std::memcpy(static_cast<void*>(&r.m), &e->m, sizeof(RecordMeta));
        if (r.m.uid == 0 || r.m.n_blocks == 0 || r.m.n_blocks > kMaxBlocks || r.m.len <= 0 ||
            r.m.payload_bytes > static_cast<uint64_t>(r.m.n_blocks) * kBlockBytes) return false;
        for (uint32_t i = 0; i < r.m.n_blocks; ++i) {
            if (e->blocks[i] >= n_blocks) return false;
            r.blocks.push_back(e->blocks[i]);
            r.crc.push_back(e->crc[i]);
        }
        r.entry = entry;
        *out = std::move(r);
        return true;
    }

private:
    using Map = std::map<uint64_t, Record>;

    static bool make_dirs(const std::string& dir, std::string* err) {
        if (dir.empty() || dir[0] != '/' || kv_l2::detail::has_path_traversal(dir)) {
            *err = "the directory must be an absolute path without '..'";
            return false;
        }
        for (size_t i = 1; i < dir.size(); ++i) { // parents only; the last level is checked strictly
            if (dir[i] == '/' && ::mkdir(dir.substr(0, i).c_str(), 0700) != 0 && errno != EEXIST && errno != EROFS) {
                *err = "mkdir " + dir.substr(0, i) + ": " + std::strerror(errno);
                return false;
            }
        }
        return true;
    }
    // Serialized by the callers: open/wipe while the tier thread is stopped or idle, else that thread.
    bool write_bitmap() {
        const size_t n = (n_blocks_ / 8u + kSectorBytes) / kSectorBytes * kSectorBytes;
        kv_l2::detail::AlignedBuffer b;
        if (!b.ensure(n)) return false;
        std::memset(b.data(), 0, n);
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (uint32_t i = 0; i < n_blocks_; ++i) if (block_dirty_[i]) b.data()[i / 8u] |= static_cast<uint8_t>(1u << (i % 8u));
        }
        return kv_l2::detail::pwrite_exact(fd_, b.data(), n, kBitmapOffset);
    }
    bool write_ttl() { // for nvme_kv_ctl.py status
        const UsageSlot u{1u, cfg_.ttl_s, UsageSlot::check_of(1u, cfg_.ttl_s), 0};
        std::memset(buf_.data(), 0, kSectorBytes);
        std::memcpy(buf_.data(), &u, sizeof(u));
        return kv_l2::detail::pwrite_exact(fd_, buf_.data(), kSectorBytes, kTtlOffset);
    }
    void free_locked(const Record& r) {
        for (uint32_t b : r.blocks) if (b < n_blocks_ && block_used_[b]) { block_used_[b] = 0u; ++free_blocks_; }
        if (r.entry < kMaxRecords) entry_used_[r.entry] = 0u;
    }
    void mark_clear_pending_locked(uint32_t entry) noexcept {
        if (entry < kMaxRecords) {
            clear_pending_[entry] = 1u;
            clear_entry_gen_[entry] = ++clear_gen_;
        }
    }
    void erase_locked(Map::iterator it) noexcept {
        // Fixed-size clear_pending_[kMaxRecords]: 100% noexcept, zero heap allocations!
        mark_clear_pending_locked(it->second.entry);
        free_locked(it->second);
        recs_.erase(it);
    }
    bool read_super(Superblock* sb) {
        if (!kv_l2::detail::pread_exact(fd_, buf_.data(), kSectorBytes, 0)) return false;
        std::memcpy(static_cast<void*>(sb), buf_.data(), kSectorBytes);
        const Digest d = kv_l2::sha256_bytes(sb, offsetof(Superblock, sha));
        return std::memcmp(sb->magic, kSuperMagic, 8u) == 0 && std::memcmp(d.data(), sb->sha, 32u) == 0;
    }
    bool check_super(uint64_t file_size, const Digest& identity, std::string* why) {
        Superblock sb;
        if (file_size != size_) { *why = "file size changed"; return false; }
        if (!read_super(&sb)) { *why = "bad superblock"; return false; }
        if (sb.version != kFormatVersion || sb.entry_bytes != kEntryBytes || sb.file_bytes != size_ ||
            sb.max_records != kMaxRecords || sb.block_bytes != kBlockBytes) { *why = "other format"; return false; }
        if (std::memcmp(sb.identity, identity.data(), 32u) != 0) {
            *why = "engine, weights or settings changed";
            return false;
        }
        return true;
    }
    // Empty the file (its old extents are freed), preallocate it and write the superblock last.
    bool format(const Digest& identity) {
        if (::ftruncate(fd_, 0) != 0) return false;
#if defined(__linux__)
        if (const int e = ::posix_fallocate(fd_, 0, static_cast<off_t>(size_)); e != 0) {
            if (::ftruncate(fd_, 0) != 0) { /* keep the first error */ }
            errno = e;
            return false;
        }
#else
        if (::ftruncate(fd_, static_cast<off_t>(size_)) != 0) return false;
#endif
        Superblock sb;
        std::memset(static_cast<void*>(&sb), 0, sizeof(sb));
        std::memcpy(sb.magic, kSuperMagic, 8u);
        sb.version = kFormatVersion;
        sb.entry_bytes = static_cast<uint32_t>(kEntryBytes);
        sb.file_bytes = size_;
        sb.max_records = kMaxRecords;
        sb.block_bytes = static_cast<uint32_t>(kBlockBytes);
        std::memcpy(sb.identity, identity.data(), 32u);
        const Digest d = kv_l2::sha256_bytes(&sb, offsetof(Superblock, sha));
        std::memcpy(sb.sha, d.data(), 32u);
        std::memcpy(buf_.data(), &sb, kSectorBytes);
        return sync() && kv_l2::detail::pwrite_exact(fd_, buf_.data(), kSectorBytes, 0) && sync();
    }
    void load_directory() {
        std::lock_guard<std::mutex> lk(mu_);
        recs_.clear();
        clear_pending_.fill(0u);
        clear_entry_gen_.fill(0ULL);
        clear_written_seq_.fill(0ULL);
        clear_gen_ = 0ULL;
        clear_write_seq_ = 0ULL;
        reserved_.clear();
        block_used_.assign(n_blocks_, 0u);
        block_dirty_.assign(n_blocks_, 1u); // unreadable bitmap: assume data everywhere
        entry_used_.assign(kMaxRecords, 0u);
        free_blocks_ = n_blocks_;
        seq_ = clock_ = 0;
        next_block_ = 0;
        usage_dirty_ = false;
        usage_gen_ = 0ULL;
        bool bitmap_needs_persist = false;
        std::vector<Record> found;
        std::vector<UsageSlot> usage(kMaxRecords, UsageSlot{});
        if (kv_l2::detail::pread_exact(fd_, buf_.data(), kMaxRecords * sizeof(UsageSlot), kUsageOffset)) {
            std::memcpy(usage.data(), buf_.data(), kMaxRecords * sizeof(UsageSlot));
        }
        {
            const size_t n = (n_blocks_ / 8u + kSectorBytes) / kSectorBytes * kSectorBytes;
            kv_l2::detail::AlignedBuffer b;
            if (b.ensure(n) && kv_l2::detail::pread_exact(fd_, b.data(), n, kBitmapOffset)) {
                for (uint32_t i = 0; i < n_blocks_; ++i) block_dirty_[i] = (b.data()[i / 8u] >> (i % 8u)) & 1u;
            } else {
                // Reconstructed conservative all-dirty bitmap is NOT proven durable on disk!
                bitmap_needs_persist = true;
            }
        }
        for (uint32_t i = 0; i < kMaxRecords; ++i) {
            if (!kv_l2::detail::pread_exact(fd_, buf_.data(), kEntryBytes, entry_offset(i))) {
                // Unreadable directory sector may still contain a valid entry on disk; zero it before reuse.
                mark_clear_pending_locked(i);
                continue;
            }
            Record r;
            if (decode_entry(buf_.data(), i, n_blocks_, &r)) found.push_back(std::move(r));
            else if (std::memcmp(buf_.data(), kEntryMagic, 8u) == 0) mark_clear_pending_locked(i);
        }
        // Newest first: if two entries claim one block, the newer write owns it.
        std::sort(found.begin(), found.end(), [](const Record& a, const Record& b) { return a.m.seq > b.m.seq; });
        for (Record& r : found) {
            seq_ = std::max(seq_, r.m.seq);
            bool ok = recs_.count(r.m.uid) == 0;
            std::vector<uint32_t> mine;
            for (uint32_t b : r.blocks) {
                if (!ok) break;
                if (block_used_[b]) { ok = false; break; }
                block_used_[b] = 1u;
                mine.push_back(b);
            }
            if (!ok) {
                for (uint32_t b : mine) block_used_[b] = 0u;
                mark_clear_pending_locked(r.entry);
                continue;
            }
            entry_used_[r.entry] = 1u;
            free_blocks_ -= static_cast<uint32_t>(r.blocks.size());
            for (uint32_t b : r.blocks) {
                if (!block_dirty_[b]) {
                    block_dirty_[b] = 1u;
                    bitmap_needs_persist = true;
                }
            }
            const UsageSlot& u = usage[r.entry];
            r.last_used = (u.uid == r.m.uid && u.check == UsageSlot::check_of(u.uid, u.last_used_unix))
                              ? u.last_used_unix : r.m.created_unix;
            recs_[r.m.uid] = std::move(r);
        }
        // Force bitmap persistence before any payload write whenever bitmap loading failed or was repaired!
        bitmap_gen_ = bitmap_needs_persist ? 1ULL : 0ULL;
        bitmap_written_gen_.store(0ULL, std::memory_order_relaxed);
        bitmap_synced_gen_.store(0ULL, std::memory_order_relaxed);
        std::vector<Record*> order; // least recently used first, across restarts
        for (auto& kv : recs_) order.push_back(&kv.second);
        std::sort(order.begin(), order.end(), [](const Record* a, const Record* b) {
            return a->last_used != b->last_used ? a->last_used < b->last_used : a->m.seq < b->m.seq;
        });
        for (Record* r : order) r->lru = ++clock_;
    }

    StoreConfig cfg_{};
    std::string path_;
    int fd_ = -1;
    bool direct_ = false;
    bool leak_fd_ = false;
    uint64_t size_ = 0;
    uint32_t n_blocks_ = 0;
    kv_l2::detail::AlignedBuffer buf_; // open/format/wipe only

    mutable std::mutex mu_;
    Map recs_;
    std::vector<uint8_t> block_used_, entry_used_;
    std::vector<uint8_t> block_dirty_; // mirrors the bitmap: may hold conversation data
    std::set<uint64_t> reserved_;      // being stored
    bool usage_dirty_ = false;
    uint64_t usage_gen_ = 0ULL;
    uint64_t bitmap_gen_ = 0ULL;
    std::atomic<uint64_t> bitmap_written_gen_{0ULL};
    mutable std::atomic<uint64_t> bitmap_synced_gen_{0ULL};
    mutable std::array<uint8_t, kMaxRecords> clear_pending_{};
    std::array<uint64_t, kMaxRecords> clear_entry_gen_{};
    std::array<uint64_t, kMaxRecords> clear_written_seq_{};
    uint64_t clear_gen_ = 0ULL;
    uint64_t clear_write_seq_ = 0ULL;
    uint32_t free_blocks_ = 0, next_block_ = 0;
    uint64_t seq_ = 0, clock_ = 0;
};

} // namespace ds41::nvme_kv
