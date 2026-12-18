#pragma once
// ============================================================================
// include/ds41_nvme_kv_store.hpp — per-rank file of the NVMe prefix-cache tier (DS41_NVME_KV).
//
// One preallocated private file (0600 in a 0700 directory, flock held while open):
//   [superblock 4 KiB][pad to 1 MiB][directory: kMaxRecords entries x 32 KiB][data: 1 MiB blocks]
// A record is one parked conversation: RecordMeta + a block list + a CRC32C per 256 KiB.
// Write order: clear reused directory entries, data, fdatasync, entry, fdatasync. After a crash an
// entry is absent, fails its SHA-256, or describes complete data; data is checked again on read.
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
#include <ctime>
#include <fcntl.h>
#include <map>
#include <mutex>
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
inline constexpr uint32_t kFormatVersion = 1u;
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

struct Record {
    RecordMeta m{};
    std::vector<uint32_t> blocks;
    std::vector<BlockCrc> crc;
    uint32_t entry = 0;   // directory index
    uint64_t lru = 0;
};

struct StoreConfig {
    std::string dir;
    uint32_t rank = 0;
    uint64_t file_bytes = 32ULL << 30;
    uint64_t min_free_bytes = 64ULL << 30; // must stay free on the filesystem with the file allocated
    int64_t  max_age_s = 168 * 3600;       // 0 = no limit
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
        return true;
    }

    void close() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ >= 0 && !leak_fd_) ::close(fd_); // also drops the flock
        fd_ = -1;
        recs_.clear();
        block_used_.clear();
        entry_used_.clear();
        free_blocks_ = 0;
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
    void touch(uint64_t uid) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = recs_.find(uid);
        if (it != recs_.end()) it->second.lru = ++clock_;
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
        r.blocks.reserve(need);
        for (uint32_t b = 0; b < n_blocks_ && r.blocks.size() < need; ++b) {
            const uint32_t c = (next_block_ + b) % n_blocks_;
            if (!block_used_[c]) { block_used_[c] = 1u; r.blocks.push_back(c); }
        }
        next_block_ = (r.blocks.back() + 1u) % n_blocks_;
        free_blocks_ -= need;
        entry_used_[entry] = 1u;
        r.crc.resize(need);
        *out = std::move(r);
        return true;
    }
    // Give back a reservation that was not published.
    void release(const Record& r) {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ < 0) return;
        free_locked(r);
    }
    void publish(const Record& r) {
        std::lock_guard<std::mutex> lk(mu_);
        if (fd_ < 0) return;
        Record c = r;
        c.lru = ++clock_;
        recs_[r.m.uid] = std::move(c);
    }
    // Forget a record. Its entry is cleared on disk by the next flush_clears().
    bool drop(uint64_t uid) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = recs_.find(uid);
        if (it == recs_.end()) return false;
        erase_locked(it);
        return true;
    }
    size_t drop_expired(int64_t now_unix) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (auto it = recs_.begin(); it != recs_.end();) {
            auto cur = it++;
            if (expired(cur->second.m, now_unix)) { erase_locked(cur); ++n; }
        }
        return n;
    }

    // ---- I/O (any thread; buffers 4 KiB aligned, sizes and offsets multiples of 4 KiB) ----
    bool write_piece(uint32_t block, size_t off, const uint8_t* p, size_t n) const noexcept {
        return kv_l2::detail::pwrite_exact(fd_, p, n, data_offset(block) + off);
    }
    bool read_piece(uint32_t block, size_t off, uint8_t* p, size_t n) const noexcept {
        return kv_l2::detail::pread_exact(fd_, p, n, data_offset(block) + off);
    }
    bool sync() const noexcept {
#if defined(__linux__)
        int rc;
        do { rc = ::fdatasync(fd_); } while (rc != 0 && errno == EINTR);
        return rc == 0;
#else
        return kv_l2::detail::fsync_fd(fd_);
#endif
    }
    // Clear the directory entries of records dropped since the last call (before their blocks are
    // overwritten). The caller syncs. Tier thread or wipe only.
    bool flush_clears(size_t* cleared = nullptr) {
        std::vector<uint32_t> todo;
        {
            std::lock_guard<std::mutex> lk(mu_);
            todo.swap(to_clear_);
        }
        if (cleared) *cleared = todo.size();
        if (todo.empty()) return true;
        kv_l2::detail::AlignedBuffer z;
        if (!z.ensure(kSectorBytes)) return false;
        std::memset(z.data(), 0, kSectorBytes);
        for (uint32_t e : todo) {
            if (!kv_l2::detail::pwrite_exact(fd_, z.data(), kSectorBytes, entry_offset(e))) return false;
        }
        return true;
    }
    bool write_entry(const Record& r) const {
        kv_l2::detail::AlignedBuffer b;
        if (!b.ensure(kEntryBytes)) return false;
        encode_entry(r, b.data());
        return kv_l2::detail::pwrite_exact(fd_, b.data(), kEntryBytes, entry_offset(r.entry));
    }

    // Erase every conversation from the file; the file stays allocated and usable.
    bool wipe() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (fd_ < 0) return false;
            recs_.clear();
            to_clear_.clear();
            block_used_.assign(n_blocks_, 0u);
            entry_used_.assign(kMaxRecords, 0u);
            free_blocks_ = n_blocks_;
        }
        Superblock sb;
        if (!read_super(&sb)) return false;
        Digest id{};
        std::memcpy(id.data(), sb.identity, 32u);
        return format(id);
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
    bool expired(const RecordMeta& m, int64_t now) const noexcept {
        return cfg_.max_age_s > 0 && (now - m.created_unix > cfg_.max_age_s || m.created_unix > now + 86400);
    }
    void free_locked(const Record& r) {
        for (uint32_t b : r.blocks) if (b < n_blocks_ && block_used_[b]) { block_used_[b] = 0u; ++free_blocks_; }
        if (r.entry < kMaxRecords) entry_used_[r.entry] = 0u;
    }
    void erase_locked(Map::iterator it) {
        free_locked(it->second);
        to_clear_.push_back(it->second.entry);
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
        to_clear_.clear();
        block_used_.assign(n_blocks_, 0u);
        entry_used_.assign(kMaxRecords, 0u);
        free_blocks_ = n_blocks_;
        seq_ = clock_ = 0;
        next_block_ = 0;
        std::vector<Record> found;
        for (uint32_t i = 0; i < kMaxRecords; ++i) {
            if (!kv_l2::detail::pread_exact(fd_, buf_.data(), kEntryBytes, entry_offset(i))) continue;
            Record r;
            if (decode_entry(buf_.data(), i, n_blocks_, &r)) found.push_back(std::move(r));
            else if (std::memcmp(buf_.data(), kEntryMagic, 8u) == 0) to_clear_.push_back(i);
        }
        // Newest first: if two entries claim one block, the newer write owns it.
        std::sort(found.begin(), found.end(), [](const Record& a, const Record& b) { return a.m.seq > b.m.seq; });
        const int64_t now = static_cast<int64_t>(std::time(nullptr));
        for (Record& r : found) {
            seq_ = std::max(seq_, r.m.seq);
            bool ok = !expired(r.m, now) && recs_.count(r.m.uid) == 0;
            std::vector<uint32_t> mine;
            for (uint32_t b : r.blocks) {
                if (!ok) break;
                if (block_used_[b]) { ok = false; break; }
                block_used_[b] = 1u;
                mine.push_back(b);
            }
            if (!ok) {
                for (uint32_t b : mine) block_used_[b] = 0u;
                to_clear_.push_back(r.entry);
                continue;
            }
            entry_used_[r.entry] = 1u;
            free_blocks_ -= static_cast<uint32_t>(r.blocks.size());
            r.lru = r.m.seq;
            recs_[r.m.uid] = std::move(r);
        }
        clock_ = seq_;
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
    std::vector<uint32_t> to_clear_;
    uint32_t free_blocks_ = 0, next_block_ = 0;
    uint64_t seq_ = 0, clock_ = 0;
};

} // namespace ds41::nvme_kv
