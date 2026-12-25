// ============================================================================
// src/vision_nvme_offload.cpp — On-Demand NVMe Vision Offload (`DS41VIS1` +
//                               Pack Slice Reader + Idle Unload + malloc_trim)
//
// Attribution / Credit:
//   - Christopher Owen (`spark-ds41f` `vision_offload.py`, Apache-2.0)
//   - MiaAI-Lab (`@JesstLe`, `@NguyenPhan2810`)
// ============================================================================

#include "ds41_vision_nvme_offload.hpp"

#include <atomic>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace ds41::vision_offload {

namespace {

// Self-contained FIPS 180-4 SHA-256 helper (zero link dependency on other TUs).
struct VisSha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bitlen = 0ULL;
    uint8_t  buf[64]{};
    size_t   buflen = 0u;

    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24u) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16u) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8u) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0u) return;
        size_t i = 0u;
        if (buflen > 0u) {
            while (i < len && buflen < 64u) buf[buflen++] = data[i++];
            if (buflen == 64u) {
                transform(buf);
                bitlen += 512ULL;
                buflen = 0u;
            }
        }
        while (i + 64u <= len) {
            transform(data + i);
            bitlen += 512ULL;
            i += 64u;
        }
        while (i < len) buf[buflen++] = data[i++];
    }

    void finish(uint8_t out[32]) noexcept {
        bitlen += static_cast<uint64_t>(buflen) * 8ULL;
        buf[buflen++] = 0x80u;
        if (buflen > 56u) {
            while (buflen < 64u) buf[buflen++] = 0u;
            transform(buf);
            buflen = 0u;
        }
        while (buflen < 56u) buf[buflen++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFFu);
        }
        transform(buf);
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((state[i] >> 24u) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16u) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8u) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

void sha256_buf(const uint8_t* data, size_t len, uint8_t out[32]) noexcept {
    VisSha256 s;
    s.update(data, len);
    s.finish(out);
}

constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v > UINT64_MAX - (a - 1ULL)) ? 0ULL : (((v + a - 1ULL) / a) * a);
}

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) noexcept : fd(f) {}
    ~ScopedFd() { reset(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) noexcept {
        if (fd >= 0) ::close(fd);
        fd = f;
    }
};

struct ScopedAlignedBuf {
    uint8_t* ptr = nullptr;
    ScopedAlignedBuf() = default;
    ~ScopedAlignedBuf() { reset(); }
    ScopedAlignedBuf(const ScopedAlignedBuf&) = delete;
    ScopedAlignedBuf& operator=(const ScopedAlignedBuf&) = delete;
    bool alloc(size_t align, size_t bytes) noexcept {
        reset();
        if (bytes == 0u) return true;
        void* p = nullptr;
        if (::posix_memalign(&p, align, bytes) != 0 || !p) return false;
        ptr = static_cast<uint8_t*>(p);
        return true;
    }
    uint8_t* release() noexcept {
        uint8_t* q = ptr;
        ptr = nullptr;
        return q;
    }
    void reset() noexcept {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
        }
    }
};

// The path may be a symlink, as for the pack loader (open_pack_fd); the target has to be a regular file.
bool open_regular_ro(const std::string& path, bool use_o_direct, ScopedFd& out_fd) noexcept {
    int base_flags = O_RDONLY;
#if defined(O_CLOEXEC)
    base_flags |= O_CLOEXEC;
#endif
    int flags = base_flags;
#if defined(__linux__) && defined(O_DIRECT)
    if (use_o_direct) flags |= O_DIRECT;
#else
    (void)use_o_direct;
#endif
    out_fd.reset(::open(path.c_str(), flags));
    if (out_fd.fd < 0 && flags != base_flags) {
        out_fd.reset(::open(path.c_str(), base_flags));
    }
    if (out_fd.fd < 0) return false;
    struct stat st{};
    if (::fstat(out_fd.fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        out_fd.reset();
        return false;
    }
    return true;
}

bool pread_all(int fd, uint8_t* dst, size_t nbytes, uint64_t file_off) noexcept {
    size_t got = 0u;
    while (got < nbytes) {
        const ssize_t r = ::pread(fd, dst + got, nbytes - got, static_cast<off_t>(file_off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

bool pread_at_least(int fd, uint8_t* dst, size_t req_bytes, size_t min_bytes, uint64_t file_off) noexcept {
    size_t got = 0u;
    while (got < req_bytes) {
        const ssize_t r = ::pread(fd, dst + got, req_bytes - got, static_cast<off_t>(file_off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) {
            return got >= min_bytes;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

bool write_all_fd(int fd, const uint8_t* src, size_t nbytes) noexcept {
    size_t sent = 0u;
    while (sent < nbytes) {
        const ssize_t w = ::write(fd, src + sent, nbytes - sent);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        sent += static_cast<size_t>(w);
    }
    return true;
}

// Registry mapping opaque engine/weights owner pointers to active VisionNvmeOffloadManager.
std::mutex& owner_registry_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const void*, VisionNvmeOffloadManager*>& owner_registry() {
    static std::unordered_map<const void*, VisionNvmeOffloadManager*> reg;
    return reg;
}

// Number of entries in owner_registry(), written under its mutex. The idle check runs after every step.
std::atomic<size_t>& owner_count() noexcept {
    static std::atomic<size_t> n{0u};
    return n;
}

std::unordered_map<const void*, std::unique_ptr<VisionNvmeOffloadManager>>& owned_manager_registry() {
    static std::unordered_map<const void*, std::unique_ptr<VisionNvmeOffloadManager>> reg;
    return reg;
}

bool hook_ensure_loaded_for_owner(const void* owner, std::string* err_out) noexcept {
    if (!owner) return true;
    VisionNvmeOffloadManager* mgr = nullptr;
    {
        std::lock_guard<std::mutex> lk(owner_registry_mutex());
        auto it = owner_registry().find(owner);
        if (it == owner_registry().end()) return true;
        mgr = it->second;
    }
    if (!mgr) return true;
    try {
        return mgr->ensure_loaded(VisionNvmeOffloadManager::Clock::now(), err_out);
    } catch (...) {
        if (err_out) *err_out = "vision offload reload threw exception";
        return false;
    }
}

bool hook_service_idle_for_owner(const void* owner) noexcept {
    if (!owner || owner_count().load(std::memory_order_acquire) == 0u) return false;
    VisionNvmeOffloadManager* mgr = nullptr;
    {
        std::lock_guard<std::mutex> lk(owner_registry_mutex());
        auto it = owner_registry().find(owner);
        if (it == owner_registry().end()) return false;
        mgr = it->second;
    }
    if (!mgr) return false;
    return mgr->maybe_unload_if_idle(VisionNvmeOffloadManager::Clock::now());
}

void hook_detach_owner(const void* owner) noexcept {
    detach_manager_from_owner(owner);
}

bool hook_attach_pack_slices_for_owner(
    const void* owner,
    const char* pack_path,
    const uint8_t* expected_checkpoint_sha256,
    uint32_t idle_unload_sec,
    std::string* err_out
) noexcept {
    if (!owner || !pack_path || pack_path[0] == '\0') {
        if (err_out) *err_out = "invalid owner or pack_path for vision offload";
        return false;
    }
    try {
        auto mgr = std::make_unique<VisionNvmeOffloadManager>();
        if (!mgr->init_from_pack_slices(
                std::string(pack_path), expected_checkpoint_sha256,
                idle_unload_sec, /*use_o_direct=*/true, err_out)) {
            return false;
        }
        std::unique_ptr<VisionNvmeOffloadManager> old_owned;
        {
            std::lock_guard<std::mutex> lk(owner_registry_mutex());
            auto it = owned_manager_registry().find(owner);
            if (it != owned_manager_registry().end()) {
                old_owned = std::move(it->second);
            }
            VisionNvmeOffloadManager* raw = mgr.get();
            owned_manager_registry()[owner] = std::move(mgr);
            owner_registry()[owner]         = raw;
            owner_count().store(owner_registry().size(), std::memory_order_release);
        }
        old_owned.reset();
        return true;
    } catch (...) {
        if (err_out) *err_out = "exception attaching VisionNvmeOffloadManager";
        return false;
    }
}

VisionNvmeOffloadManager* hook_get_manager_for_owner(const void* owner) noexcept {
    if (!owner) return nullptr;
    try {
        std::lock_guard<std::mutex> lk(owner_registry_mutex());
        auto it = owner_registry().find(owner);
        return (it == owner_registry().end()) ? nullptr : it->second;
    } catch (...) {
        return nullptr;
    }
}

const VisionOffloadEngineHooks kDefaultEngineHooks = {
    &hook_ensure_loaded_for_owner,
    &hook_service_idle_for_owner,
    &hook_detach_owner,
    &hook_attach_pack_slices_for_owner,
    &hook_get_manager_for_owner,
};

struct VisionHooksRegistrar {
    VisionHooksRegistrar() noexcept {
        register_engine_hooks(&kDefaultEngineHooks);
    }
};

static VisionHooksRegistrar g_vision_hooks_registrar{};

} // namespace

void trim_host_heap_after_unload() noexcept {
#if defined(__GLIBC__)
    (void)::malloc_trim(0);
#endif
}

void attach_manager_to_owner(const void* owner, VisionNvmeOffloadManager* mgr) noexcept {
    if (!owner) return;
    try {
        std::lock_guard<std::mutex> lk(owner_registry_mutex());
        if (mgr) owner_registry()[owner] = mgr;
        else owner_registry().erase(owner);
        owner_count().store(owner_registry().size(), std::memory_order_release);
    } catch (...) {
    }
}

void detach_manager_from_owner(const void* owner) noexcept {
    if (!owner) return;
    std::unique_ptr<VisionNvmeOffloadManager> owned;
    try {
        std::lock_guard<std::mutex> lk(owner_registry_mutex());
        owner_registry().erase(owner);
        owner_count().store(owner_registry().size(), std::memory_order_release);
        auto it = owned_manager_registry().find(owner);
        if (it != owned_manager_registry().end()) {
            owned = std::move(it->second);
            owned_manager_registry().erase(it);
        }
    } catch (...) {
    }
    owned.reset();
}

bool write_vis1_spill_file(
    const std::string& dst_path,
    uint32_t rank,
    uint32_t world_size,
    uint32_t flags,
    const uint8_t checkpoint_sha256[32],
    const std::vector<VisionSourceTensor>& tensors,
    std::string* err_out
) {
    if (dst_path.empty() || tensors.empty() || world_size == 0u || rank >= world_size) {
        if (err_out) *err_out = "invalid DS41VIS1 spill arguments";
        return false;
    }

    const uint64_t table_offset = sizeof(Ds41Vis1Header);
    const uint64_t table_bytes  = static_cast<uint64_t>(tensors.size()) * sizeof(Ds41Vis1TensorDesc);
    if (table_bytes > kMaxVis1TableBytes) {
        if (err_out) *err_out = "DS41VIS1 tensor table exceeds limit";
        return false;
    }
    const uint64_t data_offset = align_up_u64(table_offset + table_bytes, kVis1Align);
    if (data_offset == 0ULL) {
        if (err_out) *err_out = "DS41VIS1 data_offset overflow";
        return false;
    }

    std::vector<Ds41Vis1TensorDesc> descs(tensors.size());
    uint64_t cur_rel = 0ULL;
    for (size_t i = 0u; i < tensors.size(); ++i) {
        const auto& src = tensors[i];
        if (src.name.empty() || src.name.size() >= sizeof(descs[i].name) || src.ndim > 4u) {
            if (err_out) *err_out = "invalid tensor metadata for DS41VIS1";
            return false;
        }
        if (src.nbytes > 0ULL && !src.data) {
            if (err_out) *err_out = "null tensor payload for DS41VIS1";
            return false;
        }
        const uint64_t rel_aligned = align_up_u64(cur_rel, 64ULL);
        if (rel_aligned < cur_rel || src.nbytes > UINT64_MAX - rel_aligned) {
            if (err_out) *err_out = "DS41VIS1 payload offset overflow";
            return false;
        }

        Ds41Vis1TensorDesc& d = descs[i];
        std::memset(&d, 0, sizeof(d));
        std::memcpy(d.name, src.name.data(), src.name.size());
        d.dtype      = src.dtype;
        d.ndim       = src.ndim;
        for (uint32_t k = 0u; k < 4u; ++k) d.shape[k] = src.shape[k];
        d.rel_offset = rel_aligned;
        d.nbytes     = src.nbytes;
        sha256_buf(src.data, static_cast<size_t>(src.nbytes), d.sha256);

        cur_rel = rel_aligned + src.nbytes;
    }

    const uint64_t payload_bytes = align_up_u64(std::max<uint64_t>(cur_rel, kVis1Align), kVis1Align);
    if (payload_bytes == 0ULL || payload_bytes > UINT64_MAX - data_offset) {
        if (err_out) *err_out = "DS41VIS1 payload_bytes overflow";
        return false;
    }
    const uint64_t total_file_bytes = data_offset + payload_bytes;

    // Build contiguous 4 KiB-aligned payload buffer to compute exact payload_sha256.
    ScopedAlignedBuf payload_buf;
    if (!payload_buf.alloc(static_cast<size_t>(kVis1Align), static_cast<size_t>(payload_bytes))) {
        if (err_out) *err_out = "OOM allocating DS41VIS1 write buffer";
        return false;
    }
    std::memset(payload_buf.ptr, 0, static_cast<size_t>(payload_bytes));
    for (size_t i = 0u; i < tensors.size(); ++i) {
        if (tensors[i].nbytes > 0ULL) {
            std::memcpy(payload_buf.ptr + descs[i].rel_offset,
                        tensors[i].data,
                        static_cast<size_t>(tensors[i].nbytes));
        }
    }

    Ds41Vis1Header hdr{};
    std::memcpy(hdr.magic, kVis1Magic, sizeof(kVis1Magic));
    hdr.version          = kVis1Version;
    hdr.rank             = rank;
    hdr.world_size       = world_size;
    hdr.num_tensors      = static_cast<uint32_t>(tensors.size());
    hdr.flags            = flags;
    hdr.table_offset     = table_offset;
    hdr.data_offset      = data_offset;
    hdr.payload_bytes    = payload_bytes;
    hdr.total_file_bytes = total_file_bytes;
    sha256_buf(payload_buf.ptr, static_cast<size_t>(payload_bytes), hdr.payload_sha256);
    if (checkpoint_sha256) {
        std::memcpy(hdr.checkpoint_sha256, checkpoint_sha256, 32u);
    }

    // Atomic mkstemp + fsync + rename in the destination directory.
    std::string tmpl_str = dst_path + ".tmp.XXXXXX";
    std::vector<char> tmpl(tmpl_str.begin(), tmpl_str.end());
    tmpl.push_back('\0');
    ScopedFd fd(::mkstemp(tmpl.data()));
    if (fd.fd < 0) {
        if (err_out) *err_out = "mkstemp failed for DS41VIS1 spill file";
        return false;
    }
    const std::string tmp_path(tmpl.data());

    std::vector<uint8_t> head_block(static_cast<size_t>(data_offset), 0u);
    std::memcpy(head_block.data(), &hdr, sizeof(hdr));
    std::memcpy(head_block.data() + table_offset, descs.data(), static_cast<size_t>(table_bytes));

    const bool ok = write_all_fd(fd.fd, head_block.data(), head_block.size()) &&
                    write_all_fd(fd.fd, payload_buf.ptr, static_cast<size_t>(payload_bytes)) &&
                    (::fsync(fd.fd) == 0);
    fd.reset();
    if (!ok) {
        (void)::unlink(tmp_path.c_str());
        if (err_out) *err_out = "write/fsync failed for DS41VIS1 spill file";
        return false;
    }
    if (::rename(tmp_path.c_str(), dst_path.c_str()) != 0) {
        (void)::unlink(tmp_path.c_str());
        if (err_out) *err_out = "atomic rename failed for DS41VIS1 spill file";
        return false;
    }
    return true;
}

// ============================================================================
// VisionNvmeOffloadManager Implementation
// ============================================================================

VisionNvmeOffloadManager::~VisionNvmeOffloadManager() {
    reset();
}

void VisionNvmeOffloadManager::free_slab_locked() noexcept {
    if (slab_) {
        std::free(slab_);
        slab_           = nullptr;
        resident_bytes_ = 0ULL;
        ++unload_count_;
        trim_host_heap_after_unload();
        ++trim_calls_;
    }
}

void VisionNvmeOffloadManager::reset() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    free_slab_locked();
    initialized_      = false;
    from_pack_slices_ = false;
    source_path_.clear();
    vis1_hdr_ = Ds41Vis1Header{};
    descs_.clear();
    pack_file_offsets_.clear();
    name_map_.clear();
    spill_bytes_   = 0ULL;
    has_last_used_ = false;
}

bool VisionNvmeOffloadManager::init_from_vis1(
    const std::string& vis1_path,
    const uint8_t* expected_checkpoint_sha256,
    uint32_t idle_unload_sec,
    bool use_o_direct,
    std::string* err_out
) {
    ScopedFd fd;
    if (!open_regular_ro(vis1_path, false, fd)) {
        if (err_out) *err_out = "unable to open DS41VIS1 file: " + vis1_path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || st.st_size < static_cast<off_t>(kVis1Align)) {
        if (err_out) *err_out = "DS41VIS1 file too small";
        return false;
    }
    const uint64_t fsize = static_cast<uint64_t>(st.st_size);

    Ds41Vis1Header hdr{};
    if (!pread_all(fd.fd, reinterpret_cast<uint8_t*>(&hdr), sizeof(hdr), 0ULL)) {
        if (err_out) *err_out = "short read on DS41VIS1 header";
        return false;
    }
    if (std::memcmp(hdr.magic, kVis1Magic, sizeof(kVis1Magic)) != 0 || hdr.version != kVis1Version) {
        if (err_out) *err_out = "invalid DS41VIS1 magic/version";
        return false;
    }
    if (hdr.world_size == 0u || hdr.rank >= hdr.world_size || hdr.num_tensors == 0u) {
        if (err_out) *err_out = "invalid DS41VIS1 rank/world/num_tensors";
        return false;
    }
    if ((hdr.data_offset % kVis1Align) != 0ULL ||
        (hdr.payload_bytes % kVis1Align) != 0ULL ||
        (hdr.total_file_bytes % kVis1Align) != 0ULL ||
        hdr.payload_bytes == 0ULL ||
        hdr.table_offset < sizeof(Ds41Vis1Header) ||
        hdr.table_offset > hdr.data_offset ||
        hdr.data_offset > fsize ||
        hdr.total_file_bytes > fsize ||
        hdr.data_offset + hdr.payload_bytes != hdr.total_file_bytes) {
        if (err_out) *err_out = "invalid DS41VIS1 alignment or bounds";
        return false;
    }
    const uint64_t tbl_bytes = static_cast<uint64_t>(hdr.num_tensors) * sizeof(Ds41Vis1TensorDesc);
    if (tbl_bytes > kMaxVis1TableBytes || tbl_bytes > (hdr.data_offset - hdr.table_offset)) {
        if (err_out) *err_out = "DS41VIS1 descriptor table exceeds header region";
        return false;
    }
    if (expected_checkpoint_sha256 &&
        std::memcmp(hdr.checkpoint_sha256, expected_checkpoint_sha256, 32u) != 0) {
        if (err_out) *err_out = "DS41VIS1 checkpoint_sha256 mismatch";
        return false;
    }

    std::vector<Ds41Vis1TensorDesc> tmp_descs(hdr.num_tensors);
    if (!pread_all(fd.fd, reinterpret_cast<uint8_t*>(tmp_descs.data()),
                   static_cast<size_t>(tbl_bytes), hdr.table_offset)) {
        if (err_out) *err_out = "short read on DS41VIS1 tensor table";
        return false;
    }

    std::unordered_map<std::string, size_t> tmp_map;
    tmp_map.reserve(tmp_descs.size());
    for (size_t i = 0u; i < tmp_descs.size(); ++i) {
        const auto& d = tmp_descs[i];
        if (d.ndim > 4u || d.rel_offset > hdr.payload_bytes || d.nbytes > hdr.payload_bytes - d.rel_offset) {
            if (err_out) *err_out = "DS41VIS1 tensor bounds invalid";
            return false;
        }
        std::string nm(d.name, ::strnlen(d.name, sizeof(d.name)));
        if (nm.empty() || !tmp_map.emplace(std::move(nm), i).second) {
            if (err_out) *err_out = "DS41VIS1 empty or duplicate tensor name";
            return false;
        }
    }

    std::lock_guard<std::mutex> lk(mu_);
    free_slab_locked();
    vis1_hdr_         = hdr;
    descs_            = std::move(tmp_descs);
    pack_file_offsets_.clear();
    name_map_         = std::move(tmp_map);
    source_path_      = vis1_path;
    spill_bytes_      = hdr.payload_bytes;
    resident_bytes_   = 0ULL; // Strictly 0 MiB resident until first image request!
    idle_unload_sec_  = idle_unload_sec;
    use_o_direct_     = use_o_direct;
    from_pack_slices_ = false;
    has_last_used_    = false;
    initialized_      = true;
    return true;
}

bool VisionNvmeOffloadManager::init_from_pack_slices(
    const std::string& pack_path,
    const uint8_t* expected_checkpoint_sha256,
    uint32_t idle_unload_sec,
    bool use_o_direct,
    std::string* err_out
) {
    ScopedFd fd;
    if (!open_regular_ro(pack_path, false, fd)) {
        if (err_out) *err_out = "unable to open pack for vision slices: " + pack_path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(ds41::pack::PackHeader))) {
        if (err_out) *err_out = "pack file too small";
        return false;
    }
    const uint64_t fsize = static_cast<uint64_t>(st.st_size);

    ds41::pack::PackHeader ph{};
    if (!pread_all(fd.fd, reinterpret_cast<uint8_t*>(&ph), sizeof(ph), 0ULL)) {
        if (err_out) *err_out = "short read on DS41PACK header";
        return false;
    }
    if (std::memcmp(ph.magic, ds41::pack::kPackMagic, 8u) != 0 || ph.version != ds41::pack::kPackVersion) {
        if (err_out) *err_out = "invalid DS41PACK header";
        return false;
    }
    if (ph.data_offset > fsize || ph.total_file_bytes > fsize ||
        ph.table_offset < sizeof(ph) || ph.table_offset > ph.data_offset ||
        ph.num_tensors > (ph.data_offset - ph.table_offset) / sizeof(ds41::pack::TensorEntry)) {
        if (err_out) *err_out = "invalid DS41PACK table bounds";
        return false;
    }
    if (expected_checkpoint_sha256 &&
        std::memcmp(ph.checkpoint_sha256, expected_checkpoint_sha256, 32u) != 0) {
        if (err_out) *err_out = "DS41PACK checkpoint_sha256 mismatch";
        return false;
    }

    std::vector<ds41::pack::TensorEntry> entries(static_cast<size_t>(ph.num_tensors));
    if (ph.num_tensors > 0u) {
        if (!pread_all(fd.fd, reinterpret_cast<uint8_t*>(entries.data()),
                       entries.size() * sizeof(ds41::pack::TensorEntry), ph.table_offset)) {
            if (err_out) *err_out = "short read on DS41PACK tensor table";
            return false;
        }
    }

    std::vector<Ds41Vis1TensorDesc> tmp_descs;
    std::vector<uint64_t> tmp_file_offsets;
    std::unordered_map<std::string, size_t> tmp_map;
    uint64_t cur_rel = 0ULL;

    for (const auto& e : entries) {
        if (e.section != static_cast<uint32_t>(ds41::pack::SEC_VISION_VIT)) continue;
        if (e.data_offset < ph.data_offset || e.data_offset > ph.total_file_bytes ||
            e.data_nbytes > ph.total_file_bytes - e.data_offset) {
            if (err_out) *err_out = "corrupt SEC_VISION_VIT bounds in pack";
            return false;
        }
        const uint64_t rel_aligned = align_up_u64(cur_rel, 64ULL);
        if (rel_aligned < cur_rel || e.data_nbytes > UINT64_MAX - rel_aligned) {
            if (err_out) *err_out = "vision slice offset overflow";
            return false;
        }
        Ds41Vis1TensorDesc d{};
        std::memcpy(d.name, e.name, sizeof(d.name));
        d.dtype      = e.dtype;
        d.ndim       = e.ndim;
        for (int k = 0; k < 4; ++k) d.shape[k] = e.shape[k];
        d.rel_offset = rel_aligned;
        d.nbytes     = e.data_nbytes;
        std::memcpy(d.sha256, e.sha256, 32u);

        std::string nm(d.name, ::strnlen(d.name, sizeof(d.name)));
        if (nm.empty() || !tmp_map.emplace(std::move(nm), tmp_descs.size()).second) {
            if (err_out) *err_out = "duplicate or empty vision tensor in pack";
            return false;
        }
        tmp_descs.push_back(d);
        tmp_file_offsets.push_back(e.data_offset);
        cur_rel = rel_aligned + e.data_nbytes;
    }

    if (tmp_descs.empty()) {
        if (err_out) *err_out = "pack contains zero SEC_VISION_VIT tensors";
        return false;
    }

    const uint64_t padded_bytes = align_up_u64(std::max<uint64_t>(cur_rel, kVis1Align), kVis1Align);
    if (padded_bytes == 0ULL) {
        if (err_out) *err_out = "vision slice size overflow";
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    free_slab_locked();
    vis1_hdr_               = Ds41Vis1Header{};
    vis1_hdr_.rank          = ph.rank;
    vis1_hdr_.world_size    = ph.world_size;
    vis1_hdr_.num_tensors   = static_cast<uint32_t>(tmp_descs.size());
    vis1_hdr_.payload_bytes = padded_bytes;
    std::memcpy(vis1_hdr_.checkpoint_sha256, ph.checkpoint_sha256, 32u);
    descs_            = std::move(tmp_descs);
    pack_file_offsets_ = std::move(tmp_file_offsets);
    name_map_         = std::move(tmp_map);
    source_path_      = pack_path;
    spill_bytes_      = padded_bytes;
    resident_bytes_   = 0ULL;
    idle_unload_sec_  = idle_unload_sec;
    use_o_direct_     = use_o_direct;
    from_pack_slices_ = true;
    has_last_used_    = false;
    initialized_      = true;
    return true;
}

bool VisionNvmeOffloadManager::reload_vis1_locked(std::string* err_out) {
    ScopedFd fd;
    if (!open_regular_ro(source_path_, use_o_direct_, fd)) {
        if (err_out) *err_out = "failed to open DS41VIS1 for reload";
        return false;
    }

    ScopedAlignedBuf buf;
    if (!buf.alloc(static_cast<size_t>(kVis1Align), static_cast<size_t>(vis1_hdr_.payload_bytes))) {
        if (err_out) *err_out = "OOM allocating vision reload slab";
        return false;
    }

    // Stream in 16 MiB O_DIRECT-aligned bursts.
    constexpr size_t kChunk = 16ULL * 1024ULL * 1024ULL;
    size_t off = 0u;
    const size_t total = static_cast<size_t>(vis1_hdr_.payload_bytes);
    while (off < total) {
        const size_t to_read = std::min(kChunk, total - off);
        if (!pread_all(fd.fd, buf.ptr + off, to_read, vis1_hdr_.data_offset + off)) {
            if (err_out) *err_out = "short O_DIRECT read reloading DS41VIS1";
            return false;
        }
        off += to_read;
    }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    (void)::posix_fadvise(fd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    fd.reset();

    // Fail-closed full payload SHA-256 verification before exposing pointers!
    uint8_t digest[32];
    sha256_buf(buf.ptr, total, digest);
    if (std::memcmp(digest, vis1_hdr_.payload_sha256, 32u) != 0) {
        if (err_out) *err_out = "DS41VIS1 payload SHA-256 mismatch on reload (fail-closed)";
        return false;
    }

    slab_           = buf.release();
    resident_bytes_ = vis1_hdr_.payload_bytes;
    return true;
}

bool VisionNvmeOffloadManager::reload_pack_slices_locked(std::string* err_out) {
    ScopedFd fd;
    if (!open_regular_ro(source_path_, use_o_direct_, fd)) {
        if (err_out) *err_out = "failed to open pack for vision slice reload";
        return false;
    }

    ScopedAlignedBuf buf;
    if (!buf.alloc(static_cast<size_t>(kVis1Align), static_cast<size_t>(spill_bytes_))) {
        if (err_out) *err_out = "OOM allocating vision slice slab";
        return false;
    }
    std::memset(buf.ptr, 0, static_cast<size_t>(spill_bytes_));

    // Read each vision tensor via 4 KiB-aligned O_DIRECT bounce window and verify per-tensor SHA-256.
    ScopedAlignedBuf bounce;
    size_t bounce_cap = 0u;
    for (size_t i = 0u; i < descs_.size(); ++i) {
        const auto& d = descs_[i];
        const uint64_t foff = pack_file_offsets_[i];
        if (d.nbytes > 0ULL) {
            const uint64_t aligned_off = (foff / kVis1Align) * kVis1Align;
            const uint64_t lead        = foff - aligned_off;
            const uint64_t read_len    = align_up_u64(lead + d.nbytes, kVis1Align);
            if (read_len == 0ULL || read_len > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                if (err_out) *err_out = "vision slice aligned read overflow";
                return false;
            }
            if (static_cast<size_t>(read_len) > bounce_cap) {
                if (!bounce.alloc(static_cast<size_t>(kVis1Align), static_cast<size_t>(read_len))) {
                    if (err_out) *err_out = "OOM allocating O_DIRECT vision bounce buffer";
                    return false;
                }
                bounce_cap = static_cast<size_t>(read_len);
            }
            if (!pread_at_least(
                    fd.fd, bounce.ptr, static_cast<size_t>(read_len),
                    static_cast<size_t>(lead + d.nbytes), aligned_off)) {
                if (err_out) *err_out = "short O_DIRECT read reloading vision pack slice";
                return false;
            }
            std::memcpy(buf.ptr + d.rel_offset, bounce.ptr + lead, static_cast<size_t>(d.nbytes));
        }

        uint8_t digest[32];
        sha256_buf(d.nbytes > 0ULL ? (buf.ptr + d.rel_offset) : nullptr,
                   static_cast<size_t>(d.nbytes), digest);
        if (std::memcmp(digest, d.sha256, 32u) != 0) {
            if (err_out) *err_out = "vision pack slice SHA-256 mismatch on reload (fail-closed)";
            return false;
        }
    }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    (void)::posix_fadvise(fd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    fd.reset();

    slab_           = buf.release();
    resident_bytes_ = spill_bytes_;
    return true;
}

bool VisionNvmeOffloadManager::ensure_loaded(TimePoint now, std::string* err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) {
        if (err_out) *err_out = "VisionNvmeOffloadManager not initialized";
        return false;
    }
    if (slab_ != nullptr) {
        last_used_     = now;
        has_last_used_ = true;
        return true;
    }

    const auto t0 = Clock::now();
    const bool ok = from_pack_slices_ ? reload_pack_slices_locked(err_out)
                                      : reload_vis1_locked(err_out);
    if (!ok) return false;

    const auto t1 = Clock::now();
    last_reload_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++reload_count_;
    last_used_     = now;
    has_last_used_ = true;
    return true;
}

bool VisionNvmeOffloadManager::unload_now() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (active_pins_.load(std::memory_order_acquire) > 0u) {
        return false;
    }
    free_slab_locked();
    return true;
}

bool VisionNvmeOffloadManager::maybe_unload_if_idle(TimePoint now) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!slab_ || idle_unload_sec_ == 0u || !has_last_used_) return false;
    if (active_pins_.load(std::memory_order_acquire) > 0u) return false;
    if (now < last_used_) return false;

    const auto elapsed_sec =
        std::chrono::duration_cast<std::chrono::seconds>(now - last_used_).count();
    if (elapsed_sec < static_cast<long long>(idle_unload_sec_)) {
        return false;
    }
    free_slab_locked();
    return true;
}

bool VisionNvmeOffloadManager::stream_verified_slices(
    uint64_t* out_total_bytes,
    TensorChunkSinkFn sink,
    void* ctx,
    TimePoint now,
    std::string* err_out
) {
    if (out_total_bytes) *out_total_bytes = 0ULL;
    if (!sink) {
        if (err_out) *err_out = "null sink for stream_verified_slices";
        return false;
    }

    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) {
        if (err_out) *err_out = "VisionNvmeOffloadManager not initialized";
        return false;
    }

    const auto t0 = Clock::now();
    ScopedFd fd;
    if (!open_regular_ro(source_path_, use_o_direct_, fd)) {
        if (err_out) *err_out = "failed to open vision source for streaming reload";
        return false;
    }

    constexpr size_t kBounceBytes = 16ULL * 1024ULL * 1024ULL;
    ScopedAlignedBuf bounce;
    if (!bounce.alloc(static_cast<size_t>(kVis1Align), kBounceBytes)) {
        if (err_out) *err_out = "OOM allocating 16 MiB O_DIRECT vision bounce buffer";
        return false;
    }

    // In DS41VIS1 mode, verify whole-payload SHA-256 over 16 MiB bursts BEFORE invoking sink!
    if (!from_pack_slices_) {
        VisSha256 payload_sha;
        uint64_t off = 0ULL;
        while (off < vis1_hdr_.payload_bytes) {
            const size_t to_read = static_cast<size_t>(
                std::min<uint64_t>(kBounceBytes, vis1_hdr_.payload_bytes - off));
            const size_t req_aligned = static_cast<size_t>(align_up_u64(to_read, kVis1Align));
            if (req_aligned > kBounceBytes ||
                !pread_at_least(fd.fd, bounce.ptr, req_aligned, to_read, vis1_hdr_.data_offset + off)) {
                if (err_out) *err_out = "short O_DIRECT read verifying DS41VIS1 payload";
                return false;
            }
            payload_sha.update(bounce.ptr, to_read);
            off += to_read;
        }
        uint8_t digest[32];
        payload_sha.finish(digest);
        if (std::memcmp(digest, vis1_hdr_.payload_sha256, 32u) != 0) {
            if (err_out) *err_out = "DS41VIS1 payload SHA-256 mismatch on streaming reload (fail-closed)";
            return false;
        }
    }

    uint64_t total_streamed = 0ULL;
    for (size_t i = 0u; i < descs_.size(); ++i) {
        const auto& d = descs_[i];
        const uint64_t foff = from_pack_slices_
            ? pack_file_offsets_[i]
            : (vis1_hdr_.data_offset + d.rel_offset);
        VisSha256 tsha;
        uint64_t rem = d.nbytes;
        uint64_t cur_off = foff;
        uint64_t tensor_byte_off = 0ULL;
        while (rem > 0ULL) {
            const uint64_t aligned_off = (cur_off / kVis1Align) * kVis1Align;
            const uint64_t lead        = cur_off - aligned_off;
            if (lead >= kBounceBytes) {
                if (err_out) *err_out = "vision stream alignment lead overflow";
                return false;
            }
            const uint64_t max_payload = static_cast<uint64_t>(kBounceBytes) - lead;
            const uint64_t take        = std::min<uint64_t>(rem, max_payload);
            const uint64_t read_len    = align_up_u64(lead + take, kVis1Align);
            if (read_len == 0ULL || read_len > kBounceBytes) {
                if (err_out) *err_out = "vision stream read_len overflow";
                return false;
            }
            if (!pread_at_least(
                    fd.fd, bounce.ptr, static_cast<size_t>(read_len),
                    static_cast<size_t>(lead + take), aligned_off)) {
                if (err_out) *err_out = "short O_DIRECT read streaming vision slice";
                return false;
            }
            const uint8_t* chunk_ptr = bounce.ptr + lead;
            tsha.update(chunk_ptr, static_cast<size_t>(take));
            if (!sink(ctx, d, tensor_byte_off, chunk_ptr, static_cast<size_t>(take), err_out)) {
                return false;
            }
            cur_off         += take;
            tensor_byte_off += take;
            rem             -= take;
            total_streamed  += take;
        }
        uint8_t digest[32];
        tsha.finish(digest);
        if (std::memcmp(digest, d.sha256, 32u) != 0) {
            if (err_out) {
                *err_out = std::string("vision slice SHA-256 mismatch on streaming reload (fail-closed): ") +
                           std::string(d.name, ::strnlen(d.name, sizeof(d.name)));
            }
            return false;
        }
    }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    (void)::posix_fadvise(fd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    fd.reset();
    bounce.reset();
    trim_host_heap_after_unload();
    ++trim_calls_;

    const auto t1 = Clock::now();
    last_reload_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ++reload_count_;
    last_used_     = now;
    has_last_used_ = true;
    if (out_total_bytes) *out_total_bytes = total_streamed;
    return true;
}

void VisionNvmeOffloadManager::mark_external_unloaded() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    ++unload_count_;
    has_last_used_ = false;
    trim_host_heap_after_unload();
    ++trim_calls_;
}

bool VisionNvmeOffloadManager::is_expired(TimePoint now) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (idle_unload_sec_ == 0u || !has_last_used_) return false;
    if (active_pins_.load(std::memory_order_acquire) > 0u) return false;
    if (now < last_used_) return false;
    const auto elapsed_sec =
        std::chrono::duration_cast<std::chrono::seconds>(now - last_used_).count();
    return elapsed_sec >= static_cast<long long>(idle_unload_sec_);
}

void VisionNvmeOffloadManager::touch(TimePoint now) noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    last_used_     = now;
    has_last_used_ = true;
}

VisionTensorView VisionNvmeOffloadManager::find_tensor(const std::string& name) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!slab_) return VisionTensorView{};
    auto it = name_map_.find(name);
    if (it == name_map_.end()) return VisionTensorView{};
    const auto& d = descs_[it->second];
    VisionTensorView v{};
    v.data   = slab_ + d.rel_offset;
    v.dtype  = d.dtype;
    v.ndim   = d.ndim;
    for (int k = 0; k < 4; ++k) v.shape[k] = d.shape[k];
    v.nbytes = d.nbytes;
    return v;
}

VisionOffloadStats VisionNvmeOffloadManager::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    VisionOffloadStats s{};
    s.spill_bytes      = spill_bytes_;
    s.resident_bytes   = resident_bytes_;
    s.reload_count     = reload_count_;
    s.unload_count     = unload_count_;
    s.trim_calls       = trim_calls_;
    s.last_reload_ms   = last_reload_ms_;
    s.loaded           = (slab_ != nullptr);
    s.from_pack_slices = from_pack_slices_;
    return s;
}

} // namespace ds41::vision_offload
