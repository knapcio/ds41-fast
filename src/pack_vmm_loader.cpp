#include "ds41_vmm_loader.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <new>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#if defined(DS41_CUDA_MALLOC_SLAB)
#include <cuda_runtime_api.h>
#endif

namespace ds41::pack {

namespace {

// Self-contained FIPS 180-4 SHA-256 helper (zero link dependency on external crypto/glp TUs)
struct InlineSha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bitlen = 0;
    uint8_t buf[64]{};
    size_t buflen = 0;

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
            w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0) return;
        size_t i = 0;
        if (buflen > 0) {
            while (i < len && buflen < 64) {
                buf[buflen++] = data[i++];
            }
            if (buflen == 64) {
                transform(buf);
                bitlen += 512;
                buflen = 0;
            }
        }
        while (i + 64 <= len) {
            transform(data + i);
            bitlen += 512;
            i += 64;
        }
        while (i < len) {
            buf[buflen++] = data[i++];
        }
    }

    void finish(uint8_t out[32]) noexcept {
        bitlen += static_cast<uint64_t>(buflen) * 8ULL;
        buf[buflen++] = 0x80u;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; --i) {
            buf[buflen++] = static_cast<uint8_t>((bitlen >> (i * 8)) & 0xFFu);
        }
        transform(buf);
        for (int i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[4 * i + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[4 * i + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[4 * i + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
    }
};

inline void sha256_bytes_inline(const uint8_t* data, size_t len, uint8_t out[32]) noexcept {
    InlineSha256 h;
    h.update(data, len);
    h.finish(out);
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

struct ScopedAlignedMem {
    void* ptr = nullptr;
    ScopedAlignedMem() = default;
    ~ScopedAlignedMem() { reset(); }
    ScopedAlignedMem(const ScopedAlignedMem&) = delete;
    ScopedAlignedMem& operator=(const ScopedAlignedMem&) = delete;
    bool alloc(size_t align, size_t bytes) noexcept {
        reset();
        if (bytes == 0u) return true;
        void* p = nullptr;
        if (::posix_memalign(&p, align, bytes) != 0 || !p) return false;
        ptr = p;
        return true;
    }
    void* release() noexcept {
        void* p = ptr;
        ptr = nullptr;
        return p;
    }
    void reset() noexcept {
        if (ptr) {
            std::free(ptr);
            ptr = nullptr;
        }
    }
};

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) return false;
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline uint64_t dtype_elem_bytes(uint32_t dtype) noexcept {
    switch (dtype) {
        case DTYPE_F32:       return 4u;
        case DTYPE_BF16:      return 2u;
        case DTYPE_F8_E4M3:   return 1u;
        case DTYPE_F8_E8M0:   return 1u;
        case DTYPE_MXFP4_I8:  return 1u;
        case DTYPE_SCALE_HYB: return 1u;
        default:              return 0u;
    }
}

// Strict bounds-checked decoder + SHA-256 verifier for DTYPE_SCALE_HYB matching pack/ds41_pack.py:152-160.
inline bool verify_scale_hybrid_sha256(
    const uint8_t* encoded,
    size_t encoded_nbytes,
    uint64_t rows,
    uint64_t cols,
    const uint8_t expected_sha256[32]
) {
    if (rows == 0u || cols == 0u) {
        if (encoded_nbytes != 0u) return false;
        uint8_t digest[32];
        sha256_bytes_inline(nullptr, 0u, digest);
        return std::memcmp(digest, expected_sha256, 32) == 0;
    }
    if (!encoded) return false;
    if (cols > static_cast<uint64_t>(std::numeric_limits<size_t>::max() - 7u)) return false;
    const size_t cols_sz = static_cast<size_t>(cols);
    const size_t bit1_bytes = (cols_sz + 7u) / 8u;
    const size_t bit2_bytes = (cols_sz + 3u) / 4u;

    std::vector<uint8_t> row_buf(cols_sz);
    InlineSha256 sha;
    size_t off = 0u;
    for (uint64_t r = 0u; r < rows; ++r) {
        if (off >= encoded_nbytes) return false;
        const uint8_t mode = encoded[off++];
        if (mode == kScaleRow1Bit) {
            if (encoded_nbytes - off < 1u + bit1_bytes) return false;
            const uint8_t base = encoded[off++];
            const uint8_t* bits = encoded + off;
            off += bit1_bytes;
            for (size_t c = 0u; c < cols_sz; ++c) {
                const uint8_t bit = static_cast<uint8_t>((bits[c >> 3] >> (c & 7u)) & 1u);
                if (bit > static_cast<uint8_t>(255u - base)) return false;
                row_buf[c] = static_cast<uint8_t>(base + bit);
            }
        } else if (mode == kScaleRow2Bit) {
            if (encoded_nbytes - off < 1u + bit2_bytes) return false;
            const uint8_t base = encoded[off++];
            const uint8_t* bits = encoded + off;
            off += bit2_bytes;
            for (size_t c = 0u; c < cols_sz; ++c) {
                const uint8_t delta = static_cast<uint8_t>((bits[c >> 2] >> ((c & 3u) * 2u)) & 3u);
                if (delta > static_cast<uint8_t>(255u - base)) return false;
                row_buf[c] = static_cast<uint8_t>(base + delta);
            }
        } else if (mode == kScaleRowRaw) {
            if (encoded_nbytes - off < cols_sz) return false;
            std::memcpy(row_buf.data(), encoded + off, cols_sz);
            off += cols_sz;
        } else {
            return false;
        }
        sha.update(row_buf.data(), cols_sz);
    }
    if (off != encoded_nbytes) return false;

    uint8_t digest[32];
    sha.finish(digest);
    return std::memcmp(digest, expected_sha256, 32) == 0;
}

inline bool is_section_skipped(uint32_t section, uint32_t skip_mask) noexcept {
    return (section < 32u) && ((skip_mask & (1u << section)) != 0u);
}

inline bool open_pack_fd(const std::string& path, bool use_o_direct, ScopedFd& out_fd) noexcept {
    int flags = O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    if (use_o_direct) flags |= O_DIRECT;
#else
    (void)use_o_direct;
#endif
    out_fd.reset(::open(path.c_str(), flags));
    if (out_fd.fd < 0) {
        // Graceful fallback if filesystem does not support O_DIRECT (e.g., tmpfs/macOS)
        out_fd.reset(::open(path.c_str(), O_RDONLY));
    }
    return out_fd.fd >= 0;
}

} // namespace

PackVmmLoader::~PackVmmLoader() {
    if (slab_) {
#if defined(DS41_CUDA_MALLOC_SLAB)
        if (slab_is_device_) {
            (void)cudaFree(slab_);
        } else {
            std::free(slab_);
        }
#else
        std::free(slab_);
#endif
        slab_ = nullptr;
        slab_is_device_ = false;
    }
}

bool PackVmmLoader::load_file(const std::string& path, bool use_o_direct) {
    PackLoadOptions opts{};
    opts.use_o_direct = use_o_direct;
    opts.skip_section_mask = 0u;
    opts.verify_skipped_sha256 = true;
    return load_file(path, opts);
}

bool PackVmmLoader::load_file(const std::string& path, const PackLoadOptions& opts) {
    try {
        // Validate & stream into temporary locals first; only replace existing state on 100% success!
        ScopedFd fd;
        if (!open_pack_fd(path, opts.use_o_direct, fd)) return false;

        auto t0 = std::chrono::steady_clock::now();

        // Read 64 KiB aligned header block
        ScopedAlignedMem hdr_buf;
        if (!hdr_buf.alloc(kPackAlign, kPackAlign)) return false;
        ssize_t n = ::pread(fd.fd, hdr_buf.ptr, kPackAlign, 0);
        if (n < static_cast<ssize_t>(sizeof(PackHeader))) return false;

        PackHeader tmp_hdr{};
        std::memcpy(&tmp_hdr, hdr_buf.ptr, sizeof(PackHeader));
        hdr_buf.reset();

        // Atomic validation BEFORE mutating loader state (audit P0-12 / P1-13)
        if (std::memcmp(tmp_hdr.magic, kPackMagic, 8) != 0 || tmp_hdr.version != kPackVersion) {
            return false;
        }
        if (tmp_hdr.world_size == 0u || tmp_hdr.rank >= tmp_hdr.world_size) {
            return false;
        }
        if (tmp_hdr.data_offset == 0 ||
            (tmp_hdr.data_offset % kPackAlign) != 0 ||
            (tmp_hdr.total_file_bytes % kPackAlign) != 0 ||
            tmp_hdr.total_file_bytes < tmp_hdr.data_offset ||
            tmp_hdr.table_offset < sizeof(PackHeader) ||
            tmp_hdr.table_offset > tmp_hdr.data_offset ||
            tmp_hdr.num_tensors > (tmp_hdr.data_offset - tmp_hdr.table_offset) / sizeof(TensorEntry)) {
            return false;
        }
        struct stat st_file{};
        if (::fstat(fd.fd, &st_file) != 0 ||
            st_file.st_size < 0 ||
            static_cast<uint64_t>(st_file.st_size) < tmp_hdr.total_file_bytes) {
            return false;
        }

        // Read full table region [0 .. data_offset) using 64 KiB aligned buffer (O_DIRECT safe!)
        if (tmp_hdr.data_offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return false;
        }
        ScopedAlignedMem tbl_buf;
        if (!tbl_buf.alloc(kPackAlign, static_cast<size_t>(tmp_hdr.data_offset))) {
            return false;
        }
        size_t got = 0;
        while (got < static_cast<size_t>(tmp_hdr.data_offset)) {
            ssize_t r = ::pread(fd.fd, static_cast<uint8_t*>(tbl_buf.ptr) + got,
                                static_cast<size_t>(tmp_hdr.data_offset) - got, static_cast<off_t>(got));
            if (r <= 0) return false;
            got += static_cast<size_t>(r);
        }
        std::vector<TensorEntry> tmp_entries(static_cast<size_t>(tmp_hdr.num_tensors));
        if (tmp_hdr.num_tensors > 0) {
            std::memcpy(tmp_entries.data(), static_cast<uint8_t*>(tbl_buf.ptr) + tmp_hdr.table_offset,
                        static_cast<size_t>(tmp_hdr.num_tensors) * sizeof(TensorEntry));
        }
        tbl_buf.reset();

        std::unordered_map<std::string, size_t> tmp_map;
        tmp_map.reserve(tmp_entries.size());
        for (size_t i = 0; i < tmp_entries.size(); ++i) {
            const auto& e = tmp_entries[i];
            if (e.data_offset < tmp_hdr.data_offset ||
                e.data_offset > tmp_hdr.total_file_bytes ||
                e.data_nbytes > (tmp_hdr.total_file_bytes - e.data_offset)) {
                return false;
            }
            const uint64_t elem_b = dtype_elem_bytes(e.dtype);
            if (elem_b == 0u || e.ndim > 4u) {
                return false;
            }
            if (e.dtype == DTYPE_SCALE_HYB) {
                if (e.ndim != 2u) return false;
                uint64_t logical_expected = 0u;
                if (!checked_mul_u64(e.shape[0], e.shape[1], logical_expected) ||
                    logical_expected != e.logical_nbytes) {
                    return false;
                }
            } else {
                // Raw tensors MUST match stored length == logical length and dtype/shape byte count!
                if (e.data_nbytes != e.logical_nbytes) {
                    return false;
                }
                if (e.ndim > 0u) {
                    uint64_t elems = 1u;
                    for (uint32_t d = 0u; d < e.ndim; ++d) {
                        if (!checked_mul_u64(elems, e.shape[d], elems)) return false;
                    }
                    uint64_t expected_bytes = 0u;
                    if (!checked_mul_u64(elems, elem_b, expected_bytes) ||
                        expected_bytes != e.logical_nbytes) {
                        return false;
                    }
                }
            }
            std::string nm(e.name, strnlen(e.name, sizeof(e.name)));
            if (!tmp_map.emplace(std::move(nm), i).second) {
                return false; // duplicate tensor name rejected
            }
        }

        // Stream 64 KiB aligned payload slab [data_offset .. total_file_bytes) via O_DIRECT bursts!
        const uint64_t payload_u64 = tmp_hdr.total_file_bytes - tmp_hdr.data_offset;
        if (payload_u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
        const size_t tmp_payload = static_cast<size_t>(payload_u64);
        const char* skip_sha_env = std::getenv("DS41_SKIP_BOOT_SHA256");
        const bool skip_sha = (skip_sha_env && std::strcmp(skip_sha_env, "1") == 0);

        uint8_t* committed_slab = nullptr;
        bool committed_is_device = false;
        size_t committed_payload_bytes = tmp_payload;
        std::vector<size_t> tmp_slab_offsets;
        uint64_t tmp_skipped_bytes = 0u;
        uint64_t tmp_skipped_verified = 0u;

        // ====================================================================
        // Path A (opts.skip_section_mask == 0): 100% untouched TP=4 / TP=3 path
        // ====================================================================
        if (opts.skip_section_mask == 0u) {
#if defined(DS41_CUDA_MALLOC_SLAB)
            // On Blackwell GB10, cudaMalloc achieves 250 GB/s cold DRAM & 1536 GB/s L2-hot vs
            // posix_memalign HMM's 158 GB/s cold & 295 GB/s L2-hot (5.2x L2 penalty!).
            // Stream via a 64 MiB O_DIRECT-aligned bounce buffer into cudaMalloc while verifying
            // per-tensor SHA-256 in parallel across 16 CPU cores!
            const char* force_host_env = std::getenv("DS41_FORCE_HOST_SLAB");
            const bool use_cuda_slab = !(force_host_env && std::strcmp(force_host_env, "1") == 0) && (tmp_payload > 0);
            if (use_cuda_slab) {
                void* dev_ptr = nullptr;
                if (cudaMalloc(&dev_ptr, tmp_payload) != cudaSuccess || !dev_ptr) {
                    return false;
                }
                struct ScopedCudaMem {
                    void* p = nullptr;
                    ~ScopedCudaMem() { if (p) (void)cudaFree(p); }
                    void* release() noexcept { void* q = p; p = nullptr; return q; }
                } dev_guard{dev_ptr};

                const size_t kBounce = 64ULL * 1024 * 1024; // 64 MiB multiple of 64 KiB
                ScopedAlignedMem bounce;
                if (!bounce.alloc(kPackAlign, std::min(kBounce, tmp_payload))) return false;
                auto* bptr = static_cast<uint8_t*>(bounce.ptr);

                // Build offset-sorted index for streaming SHA-256 across 64 MiB bounce windows
                std::vector<size_t> order;
                if (!skip_sha && !tmp_entries.empty()) {
                    order.resize(tmp_entries.size());
                    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
                    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        return tmp_entries[a].data_offset < tmp_entries[b].data_offset;
                    });
                }
                struct PartialTensor {
                    size_t idx = 0;
                    uint64_t end_rel = 0;
                    bool is_hyb = false;
                    InlineSha256 sha;
                    std::vector<uint8_t> hyb_buf;
                };
                std::vector<PartialTensor> partials;
                size_t ord_cursor = 0;
                unsigned hw = std::thread::hardware_concurrency();
                unsigned n_threads = (hw > 1u) ? std::min<unsigned>(hw, 16u) : 1u;

                size_t off = 0;
                while (off < tmp_payload) {
                    size_t to_read = std::min(kBounce, tmp_payload - off);
                    size_t chunk_got = 0;
                    while (chunk_got < to_read) {
                        ssize_t r = ::pread(fd.fd, bptr + chunk_got, to_read - chunk_got,
                                            static_cast<off_t>(tmp_hdr.data_offset + off + chunk_got));
                        if (r <= 0) return false;
                        chunk_got += static_cast<size_t>(r);
                    }
                    if (cudaMemcpy(static_cast<uint8_t*>(dev_ptr) + off, bptr, to_read, cudaMemcpyHostToDevice) != cudaSuccess) {
                        return false;
                    }
                    if (!skip_sha) {
                        const uint64_t win_lo = static_cast<uint64_t>(off);
                        const uint64_t win_hi = win_lo + static_cast<uint64_t>(to_read);

                        // 1) Continue any spanning tensors from previous window
                        std::vector<PartialTensor> next_partials;
                        for (auto& pt : partials) {
                            const auto& e = tmp_entries[pt.idx];
                            const uint64_t t_end = pt.end_rel;
                            const uint64_t take_hi = std::min(t_end, win_hi);
                            const size_t nbytes = static_cast<size_t>(take_hi - win_lo);
                            if (pt.is_hyb) {
                                pt.hyb_buf.insert(pt.hyb_buf.end(), bptr, bptr + nbytes);
                            } else {
                                pt.sha.update(bptr, nbytes);
                            }
                            if (t_end <= win_hi) {
                                if (pt.is_hyb) {
                                    if (!verify_scale_hybrid_sha256(pt.hyb_buf.data(), pt.hyb_buf.size(),
                                                                    e.shape[0], e.shape[1], e.sha256)) {
                                        return false;
                                    }
                                } else {
                                    uint8_t digest[32];
                                    pt.sha.finish(digest);
                                    if (std::memcmp(digest, e.sha256, 32) != 0) return false;
                                }
                            } else {
                                next_partials.push_back(std::move(pt));
                            }
                        }
                        partials = std::move(next_partials);

                        // 2) Collect tensors starting inside [win_lo, win_hi)
                        std::vector<size_t> complete_in_win;
                        while (ord_cursor < order.size()) {
                            const size_t idx = order[ord_cursor];
                            const auto& e = tmp_entries[idx];
                            const uint64_t rel_off = e.data_offset - tmp_hdr.data_offset;
                            if (rel_off >= win_hi) break;
                            const uint64_t rel_end = rel_off + e.data_nbytes;
                            if (rel_end <= win_hi) {
                                complete_in_win.push_back(idx);
                            } else {
                                PartialTensor pt;
                                pt.idx = idx;
                                pt.end_rel = rel_end;
                                pt.is_hyb = (e.dtype == DTYPE_SCALE_HYB);
                                const size_t first_n = static_cast<size_t>(win_hi - rel_off);
                                const uint8_t* src = bptr + static_cast<size_t>(rel_off - win_lo);
                                if (pt.is_hyb) {
                                    pt.hyb_buf.reserve(static_cast<size_t>(e.data_nbytes));
                                    pt.hyb_buf.insert(pt.hyb_buf.end(), src, src + first_n);
                                } else {
                                    pt.sha.update(src, first_n);
                                }
                                partials.push_back(std::move(pt));
                            }
                            ++ord_cursor;
                        }

                        // 3) Verify all complete tensors in this 64 MiB window in parallel across 16 cores!
                        if (!complete_in_win.empty()) {
                            std::atomic<size_t> next_k{0};
                            std::atomic<bool> failed{false};
                            auto worker = [&]() {
                                while (!failed.load(std::memory_order_relaxed)) {
                                    size_t k = next_k.fetch_add(1, std::memory_order_relaxed);
                                    if (k >= complete_in_win.size()) break;
                                    const auto& e = tmp_entries[complete_in_win[k]];
                                    const uint64_t rel_off = e.data_offset - tmp_hdr.data_offset;
                                    const uint8_t* data_ptr = (e.data_nbytes > 0)
                                        ? (bptr + static_cast<size_t>(rel_off - win_lo))
                                        : nullptr;
                                    if (e.dtype == DTYPE_SCALE_HYB) {
                                        if (!verify_scale_hybrid_sha256(data_ptr, static_cast<size_t>(e.data_nbytes),
                                                                        e.shape[0], e.shape[1], e.sha256)) {
                                            failed.store(true, std::memory_order_relaxed);
                                            break;
                                        }
                                    } else {
                                        uint8_t digest[32];
                                        sha256_bytes_inline(data_ptr, static_cast<size_t>(e.data_nbytes), digest);
                                        if (std::memcmp(digest, e.sha256, 32) != 0) {
                                            failed.store(true, std::memory_order_relaxed);
                                            break;
                                        }
                                    }
                                }
                            };
                            unsigned nt = (complete_in_win.size() < 16u) ? 1u : n_threads;
                            if (nt <= 1u) {
                                worker();
                            } else {
                                std::vector<std::thread> threads;
                                threads.reserve(nt);
                                for (unsigned t = 0; t < nt; ++t) threads.emplace_back(worker);
                                for (auto& th : threads) th.join();
                            }
                            if (failed.load(std::memory_order_relaxed)) return false;
                        }
                    }
                    off += to_read;
                }
                // Handle any zero-byte trailing tensors at EOF
                if (!skip_sha) {
                    if (!partials.empty()) return false;
                    while (ord_cursor < order.size()) {
                        const auto& e = tmp_entries[order[ord_cursor++]];
                        if (e.data_nbytes != 0u) return false;
                        uint8_t digest[32];
                        sha256_bytes_inline(nullptr, 0u, digest);
                        if (std::memcmp(digest, e.sha256, 32) != 0) return false;
                    }
                }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
                (void)::posix_fadvise(fd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                fd.reset();
                committed_slab = static_cast<uint8_t*>(dev_guard.release());
                committed_is_device = true;
            } else
#endif
            {
                ScopedAlignedMem tmp_slab;
                if (tmp_payload > 0) {
                    if (!tmp_slab.alloc(kPackAlign, tmp_payload)) return false;
                    auto* slab_bytes = static_cast<uint8_t*>(tmp_slab.ptr);

                    const size_t kChunk = 16ULL * 1024 * 1024; // 16 MiB multiple of 64 KiB
                    size_t off = 0;
                    while (off < tmp_payload) {
                        size_t to_read = std::min(kChunk, tmp_payload - off);
                        ssize_t r = ::pread(fd.fd, slab_bytes + off, to_read, static_cast<off_t>(tmp_hdr.data_offset + off));
                        if (r <= 0) return false;
                        off += static_cast<size_t>(r);
                    }
                }
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
                (void)::posix_fadvise(fd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
                fd.reset();

                // Verify stored per-tensor SHA-256 for EVERY tensor (both raw AND DTYPE_SCALE_HYB) before committing!
                const auto* slab_base = static_cast<const uint8_t*>(tmp_slab.ptr);
                if (!skip_sha && !tmp_entries.empty()) {
                    unsigned hw = std::thread::hardware_concurrency();
                    unsigned n_threads = (hw > 1u) ? std::min<unsigned>(hw, 16u) : 1u;
                    if (tmp_entries.size() < 64u) n_threads = 1u;
                    std::atomic<size_t> next_idx{0};
                    std::atomic<bool> failed{false};
                    auto worker = [&]() {
                        while (!failed.load(std::memory_order_relaxed)) {
                            size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                            if (i >= tmp_entries.size()) break;
                            const auto& e = tmp_entries[i];
                            const uint8_t* data_ptr = (e.data_nbytes > 0)
                                ? (slab_base + static_cast<size_t>(e.data_offset - tmp_hdr.data_offset))
                                : nullptr;
                            if (e.dtype == DTYPE_SCALE_HYB) {
                                if (!verify_scale_hybrid_sha256(
                                        data_ptr, static_cast<size_t>(e.data_nbytes),
                                        e.shape[0], e.shape[1], e.sha256)) {
                                    failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            } else {
                                uint8_t digest[32];
                                sha256_bytes_inline(data_ptr, static_cast<size_t>(e.data_nbytes), digest);
                                if (std::memcmp(digest, e.sha256, 32) != 0) {
                                    failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            }
                        }
                    };
                    if (n_threads <= 1u) {
                        worker();
                    } else {
                        std::vector<std::thread> threads;
                        threads.reserve(n_threads);
                        for (unsigned t = 0; t < n_threads; ++t) threads.emplace_back(worker);
                        for (auto& th : threads) th.join();
                    }
                    if (failed.load(std::memory_order_relaxed)) {
                        return false;
                    }
                }
                committed_slab = static_cast<uint8_t*>(tmp_slab.release());
                committed_is_device = false;
            }
        } else {
            // ================================================================
            // Path B (opts.skip_section_mask != 0): TP=2 Split-Section Streaming
            //   - Loads ONLY non-skipped sections into compact 64 KiB-aligned slab_
            //   - Streams skipped sections (e.g. SEC_MOE_EXPERTS) through bounded
            //     O_DIRECT bounce buffer to verify SHA-256 at boot (fail-closed!)
            // ================================================================
            tmp_slab_offsets.assign(tmp_entries.size(), std::numeric_limits<size_t>::max());
            std::vector<size_t> order(tmp_entries.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (tmp_entries[a].data_offset != tmp_entries[b].data_offset) {
                    return tmp_entries[a].data_offset < tmp_entries[b].data_offset;
                }
                return a < b;
            });

            size_t cur_slab_off = 0u;
            for (size_t idx : order) {
                const auto& e = tmp_entries[idx];
                if (is_section_skipped(e.section, opts.skip_section_mask)) {
                    tmp_skipped_bytes += e.data_nbytes;
                    continue;
                }
                if (e.data_nbytes == 0u) {
                    tmp_slab_offsets[idx] = cur_slab_off;
                    continue;
                }
                const uint64_t rem = e.data_nbytes % kPackAlign;
                const uint64_t padded = e.data_nbytes + (rem ? (kPackAlign - rem) : 0ULL);
                if (padded > static_cast<uint64_t>(std::numeric_limits<size_t>::max() - cur_slab_off)) {
                    return false;
                }
                tmp_slab_offsets[idx] = cur_slab_off;
                cur_slab_off += static_cast<size_t>(padded);
            }
            committed_payload_bytes = cur_slab_off;

            bool use_cuda_slab = false;
            ScopedAlignedMem host_slab;
#if defined(DS41_CUDA_MALLOC_SLAB)
            void* dev_ptr = nullptr;
            struct ScopedCudaMem {
                void* p = nullptr;
                ~ScopedCudaMem() { if (p) (void)cudaFree(p); }
                void* release() noexcept { void* q = p; p = nullptr; return q; }
            } dev_guard;
#endif

            if (cur_slab_off > 0u) {
#if defined(DS41_CUDA_MALLOC_SLAB)
                const char* force_host_env = std::getenv("DS41_FORCE_HOST_SLAB");
                use_cuda_slab = !(force_host_env && std::strcmp(force_host_env, "1") == 0);
                if (use_cuda_slab) {
                    if (cudaMalloc(&dev_ptr, cur_slab_off) != cudaSuccess || !dev_ptr) {
                        return false;
                    }
                    dev_guard.p = dev_ptr;
                } else
#endif
                {
                    if (!host_slab.alloc(kPackAlign, cur_slab_off)) return false;
                }
            }

            uint8_t* slab_dst_base =
#if defined(DS41_CUDA_MALLOC_SLAB)
                use_cuda_slab ? static_cast<uint8_t*>(dev_ptr) :
#endif
                static_cast<uint8_t*>(host_slab.ptr);

            auto copy_to_slab = [&](size_t dst_off, const uint8_t* src, size_t nbytes) -> bool {
                if (nbytes == 0u) return true;
#if defined(DS41_CUDA_MALLOC_SLAB)
                if (use_cuda_slab) {
                    return cudaMemcpy(slab_dst_base + dst_off, src, nbytes, cudaMemcpyHostToDevice) == cudaSuccess;
                }
#endif
                std::memcpy(slab_dst_base + dst_off, src, nbytes);
                return true;
            };

            const size_t kBounce = 16ULL * 1024 * 1024; // 16 MiB multiple of 64 KiB
            ScopedAlignedMem bounce;
            if (tmp_payload > 0u) {
                if (!bounce.alloc(kPackAlign, std::min(kBounce, tmp_payload))) return false;
            }
            auto* bptr = static_cast<uint8_t*>(bounce.ptr);

            struct PartialTensor {
                size_t idx = 0;
                uint64_t rel_off = 0;
                uint64_t end_rel = 0;
                size_t slab_off = 0;
                bool skipped = false;
                bool verify = false;
                bool is_hyb = false;
                InlineSha256 sha;
                std::vector<uint8_t> hyb_buf;
            };
            std::vector<PartialTensor> partials;
            size_t ord_cursor = 0u;
            unsigned hw = std::thread::hardware_concurrency();
            unsigned n_threads = (hw > 1u) ? std::min<unsigned>(hw, 16u) : 1u;

            size_t off = 0u;
            while (off < tmp_payload) {
                const size_t to_read = std::min(kBounce, tmp_payload - off);
                const uint64_t win_lo = static_cast<uint64_t>(off);
                const uint64_t win_hi = win_lo + static_cast<uint64_t>(to_read);

                // Check whether any tensor touching [win_lo, win_hi) needs to be copied or verified.
                bool need_read_window = false;
                for (const auto& pt : partials) {
                    if (!pt.skipped || pt.verify) {
                        need_read_window = true;
                        break;
                    }
                }
                if (!need_read_window) {
                    for (size_t probe = ord_cursor; probe < order.size(); ++probe) {
                        const auto& e = tmp_entries[order[probe]];
                        const uint64_t rel_off = e.data_offset - tmp_hdr.data_offset;
                        if (rel_off >= win_hi) break;
                        const bool sk = is_section_skipped(e.section, opts.skip_section_mask);
                        const bool vf = !skip_sha && (!sk || opts.verify_skipped_sha256);
                        if (!sk || vf) {
                            need_read_window = true;
                            break;
                        }
                    }
                }

                if (need_read_window) {
                    size_t chunk_got = 0u;
                    while (chunk_got < to_read) {
                        ssize_t r = ::pread(fd.fd, bptr + chunk_got, to_read - chunk_got,
                                            static_cast<off_t>(tmp_hdr.data_offset + off + chunk_got));
                        if (r <= 0) return false;
                        chunk_got += static_cast<size_t>(r);
                    }
                }

                // 1) Continue spanning tensors from previous windows
                std::vector<PartialTensor> next_partials;
                for (auto& pt : partials) {
                    const auto& e = tmp_entries[pt.idx];
                    const uint64_t take_hi = std::min(pt.end_rel, win_hi);
                    const size_t nbytes = static_cast<size_t>(take_hi - win_lo);
                    if (!pt.skipped) {
                        const size_t dst_off = pt.slab_off + static_cast<size_t>(win_lo - pt.rel_off);
                        if (!copy_to_slab(dst_off, bptr, nbytes)) return false;
                    }
                    if (pt.verify) {
                        if (pt.is_hyb) {
                            pt.hyb_buf.insert(pt.hyb_buf.end(), bptr, bptr + nbytes);
                        } else {
                            pt.sha.update(bptr, nbytes);
                        }
                    }
                    if (pt.end_rel <= win_hi) {
                        if (pt.verify) {
                            if (pt.is_hyb) {
                                if (!verify_scale_hybrid_sha256(pt.hyb_buf.data(), pt.hyb_buf.size(),
                                                                e.shape[0], e.shape[1], e.sha256)) {
                                    return false;
                                }
                            } else {
                                uint8_t digest[32];
                                pt.sha.finish(digest);
                                if (std::memcmp(digest, e.sha256, 32) != 0) return false;
                            }
                            if (pt.skipped) ++tmp_skipped_verified;
                        }
                    } else {
                        next_partials.push_back(std::move(pt));
                    }
                }
                partials = std::move(next_partials);

                // 2) Process tensors starting inside [win_lo, win_hi)
                std::vector<size_t> complete_to_verify;
                while (ord_cursor < order.size()) {
                    const size_t idx = order[ord_cursor];
                    const auto& e = tmp_entries[idx];
                    const uint64_t rel_off = e.data_offset - tmp_hdr.data_offset;
                    if (rel_off >= win_hi) break;
                    const uint64_t rel_end = rel_off + e.data_nbytes;
                    const bool sk = is_section_skipped(e.section, opts.skip_section_mask);
                    const bool vf = !skip_sha && (!sk || opts.verify_skipped_sha256);

                    if (rel_end <= win_hi) {
                        if (!sk && e.data_nbytes > 0u) {
                            const uint8_t* src = bptr + static_cast<size_t>(rel_off - win_lo);
                            if (!copy_to_slab(tmp_slab_offsets[idx], src, static_cast<size_t>(e.data_nbytes))) {
                                return false;
                            }
                        }
                        if (vf) {
                            complete_to_verify.push_back(idx);
                            if (sk) ++tmp_skipped_verified;
                        }
                    } else {
                        const size_t first_n = static_cast<size_t>(win_hi - rel_off);
                        const uint8_t* src = bptr + static_cast<size_t>(rel_off - win_lo);
                        if (!sk) {
                            if (!copy_to_slab(tmp_slab_offsets[idx], src, first_n)) return false;
                        }
                        PartialTensor pt;
                        pt.idx = idx;
                        pt.rel_off = rel_off;
                        pt.end_rel = rel_end;
                        pt.slab_off = tmp_slab_offsets[idx];
                        pt.skipped = sk;
                        pt.verify = vf;
                        pt.is_hyb = (e.dtype == DTYPE_SCALE_HYB);
                        if (vf) {
                            if (pt.is_hyb) {
                                pt.hyb_buf.reserve(static_cast<size_t>(e.data_nbytes));
                                pt.hyb_buf.insert(pt.hyb_buf.end(), src, src + first_n);
                            } else {
                                pt.sha.update(src, first_n);
                            }
                        }
                        partials.push_back(std::move(pt));
                    }
                    ++ord_cursor;
                }

                // 3) Verify complete tensors (both loaded and skipped) in parallel across CPU cores!
                if (!complete_to_verify.empty()) {
                    std::atomic<size_t> next_k{0};
                    std::atomic<bool> failed{false};
                    auto worker = [&]() {
                        while (!failed.load(std::memory_order_relaxed)) {
                            size_t k = next_k.fetch_add(1, std::memory_order_relaxed);
                            if (k >= complete_to_verify.size()) break;
                            const auto& e = tmp_entries[complete_to_verify[k]];
                            const uint64_t rel_off = e.data_offset - tmp_hdr.data_offset;
                            const uint8_t* data_ptr = (e.data_nbytes > 0u)
                                ? (bptr + static_cast<size_t>(rel_off - win_lo))
                                : nullptr;
                            if (e.dtype == DTYPE_SCALE_HYB) {
                                if (!verify_scale_hybrid_sha256(data_ptr, static_cast<size_t>(e.data_nbytes),
                                                                e.shape[0], e.shape[1], e.sha256)) {
                                    failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            } else {
                                uint8_t digest[32];
                                sha256_bytes_inline(data_ptr, static_cast<size_t>(e.data_nbytes), digest);
                                if (std::memcmp(digest, e.sha256, 32) != 0) {
                                    failed.store(true, std::memory_order_relaxed);
                                    break;
                                }
                            }
                        }
                    };
                    unsigned nt = (complete_to_verify.size() < 16u) ? 1u : n_threads;
                    if (nt <= 1u) {
                        worker();
                    } else {
                        std::vector<std::thread> threads;
                        threads.reserve(nt);
                        for (unsigned t = 0; t < nt; ++t) threads.emplace_back(worker);
                        for (auto& th : threads) th.join();
                    }
                    if (failed.load(std::memory_order_relaxed)) return false;
                }

                off += to_read;
            }

            if (!partials.empty()) return false;
            while (ord_cursor < order.size()) {
                const auto& e = tmp_entries[order[ord_cursor++]];
                if (e.data_nbytes != 0u) return false;
                const bool sk = is_section_skipped(e.section, opts.skip_section_mask);
                const bool vf = !skip_sha && (!sk || opts.verify_skipped_sha256);
                if (vf) {
                    uint8_t digest[32];
                    sha256_bytes_inline(nullptr, 0u, digest);
                    if (std::memcmp(digest, e.sha256, 32) != 0) return false;
                    if (sk) ++tmp_skipped_verified;
                }
            }

#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
            (void)::posix_fadvise(fd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            fd.reset();
#if defined(DS41_CUDA_MALLOC_SLAB)
            committed_slab = use_cuda_slab
                ? static_cast<uint8_t*>(dev_guard.release())
                : static_cast<uint8_t*>(host_slab.release());
            committed_is_device = use_cuda_slab;
#else
            (void)use_cuda_slab;
            committed_slab = static_cast<uint8_t*>(host_slab.release());
            committed_is_device = false;
#endif
        }

        // Commit validated state atomically!
        if (slab_) {
#if defined(DS41_CUDA_MALLOC_SLAB)
            if (slab_is_device_) (void)cudaFree(slab_); else std::free(slab_);
#else
            std::free(slab_);
#endif
        }
        hdr_ = tmp_hdr;
        entries_ = std::move(tmp_entries);
        slab_offsets_ = std::move(tmp_slab_offsets);
        name_map_ = std::move(tmp_map);
        slab_ = committed_slab;
        slab_is_device_ = committed_is_device;
        payload_bytes_ = committed_payload_bytes;
        skip_section_mask_ = opts.skip_section_mask;
        skipped_payload_bytes_ = tmp_skipped_bytes;
        skipped_verified_tensors_ = tmp_skipped_verified;

        auto t1 = std::chrono::steady_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        last_gb_s_ = (sec > 0.0) ? (double(hdr_.total_file_bytes) / (sec * 1e9)) : 0.0;
        return true;
    } catch (...) {
        return false;
    }
}

const TensorEntry* PackVmmLoader::find(const std::string& name) const {
    auto it = name_map_.find(name);
    if (it == name_map_.end()) return nullptr;
    return &entries_[it->second];
}

bool PackVmmLoader::is_tensor_skipped(const TensorEntry* e) const {
    if (!e || skip_section_mask_ == 0u) return false;
    return is_section_skipped(e->section, skip_section_mask_);
}

const uint8_t* PackVmmLoader::tensor_data(const TensorEntry* e) const {
    if (!e || !slab_ || e->data_offset < hdr_.data_offset) return nullptr;
    if (skip_section_mask_ == 0u) {
        return slab_ + (e->data_offset - hdr_.data_offset);
    }
    if (entries_.empty() || e < entries_.data() || e >= entries_.data() + entries_.size()) {
        return nullptr;
    }
    const size_t idx = static_cast<size_t>(e - entries_.data());
    if (idx >= slab_offsets_.size()) return nullptr;
    const size_t off = slab_offsets_[idx];
    if (off == std::numeric_limits<size_t>::max()) return nullptr;
    return slab_ + off;
}

bool PackVmmLoader::copy_tensor_to_host(const TensorEntry* e, std::vector<uint8_t>& out) const {
    if (!e) return false;
    if (is_tensor_skipped(e)) return false;
    if (e->data_nbytes == 0u) {
        out.clear();
        return true;
    }
    const uint8_t* ptr = tensor_data(e);
    if (!ptr) return false;
    out.resize(static_cast<size_t>(e->data_nbytes));
#if defined(DS41_CUDA_MALLOC_SLAB)
    if (slab_is_device_) {
        return cudaMemcpy(out.data(), ptr, out.size(), cudaMemcpyDeviceToHost) == cudaSuccess;
    }
#endif
    std::memcpy(out.data(), ptr, out.size());
    return true;
}

SectionSummary PackVmmLoader::section_summary(SectionKind sec) const {
    SectionSummary s{};
    for (const auto& e : entries_) {
        if (e.section != static_cast<uint32_t>(sec)) continue;
        ++s.total_tensors;
        s.total_bytes += e.data_nbytes;
        if (is_section_skipped(e.section, skip_section_mask_)) {
            ++s.skipped_tensors;
            s.skipped_bytes += e.data_nbytes;
        } else {
            ++s.loaded_tensors;
            s.loaded_bytes += e.data_nbytes;
        }
    }
    return s;
}

bool PackVmmLoader::validate_experts_bin(
    const std::string& experts_bin_path,
    ExpertsBinMeta& out,
    bool require_9mib_align
) const {
    const uint8_t* expected_sha = (hdr_.version != 0u) ? hdr_.checkpoint_sha256 : nullptr;
    return load_and_validate_experts_bin_meta(
        experts_bin_path, expected_sha, out, require_9mib_align, true);
}

bool PackVmmLoader::load_and_validate_experts_bin_meta(
    const std::string& experts_bin_path,
    const uint8_t* expected_checkpoint_sha256,
    ExpertsBinMeta& out,
    bool require_9mib_align,
    bool use_o_direct
) {
    try {
        ScopedFd fd;
        if (!open_pack_fd(experts_bin_path, use_o_direct, fd)) return false;

        ScopedAlignedMem hdr_buf;
        if (!hdr_buf.alloc(kPackAlign, kPackAlign)) return false;
        const ssize_t n = ::pread(fd.fd, hdr_buf.ptr, kPackAlign, 0);
        if (n < static_cast<ssize_t>(sizeof(ExpertsOrdHeader))) return false;

        ExpertsOrdHeader hdr{};
        std::memcpy(&hdr, hdr_buf.ptr, sizeof(ExpertsOrdHeader));
        hdr_buf.reset();

        if (std::memcmp(hdr.magic, kExpertsOrdMagic, 8) != 0) return false;
        if (hdr.version != kExpertsOrdVersion) return false;
        if (hdr.reserved0 != 0u) return false;
        if (hdr.world_size == 0u || hdr.rank >= hdr.world_size) return false;
        if (hdr.num_moe_layers == 0u || hdr.num_experts == 0u || hdr.num_experts > 65536u) return false;
        if (hdr.expert_stride_bytes == 0ULL || (hdr.expert_stride_bytes % kPackAlign) != 0ULL) return false;
        if (require_9mib_align && (hdr.expert_stride_bytes % kTp2ExpertSlotBytes) != 0ULL) return false;

        if (expected_checkpoint_sha256 != nullptr) {
            if (std::memcmp(hdr.checkpoint_sha256, expected_checkpoint_sha256, 32) != 0) return false;
        }

        uint64_t hot_bytes = 0ULL;
        uint64_t map_elems = 0ULL;
        uint64_t map_bytes = 0ULL;
        uint64_t two_map_bytes = 0ULL;
        uint64_t table_bytes = 0ULL;
        uint64_t payload_bytes = 0ULL;
        if (!checked_mul_u64(hdr.num_moe_layers, sizeof(uint32_t), hot_bytes)) return false;
        if (!checked_mul_u64(hdr.num_moe_layers, hdr.num_experts, map_elems)) return false;
        if (!checked_mul_u64(map_elems, sizeof(uint16_t), map_bytes)) return false;
        if (!checked_mul_u64(map_bytes, 2ULL, two_map_bytes)) return false;
        if (!checked_add_u64(hot_bytes, two_map_bytes, table_bytes)) return false;
        if (!checked_mul_u64(map_elems, hdr.expert_stride_bytes, payload_bytes)) return false;

        if (hdr.table_offset < sizeof(ExpertsOrdHeader)) return false;
        uint64_t table_end = 0ULL;
        if (!checked_add_u64(hdr.table_offset, table_bytes, table_end)) return false;
        if (hdr.data_offset == 0ULL || (hdr.data_offset % kPackAlign) != 0ULL) return false;
        if (hdr.data_offset < table_end) return false;

        uint64_t expected_min_total = 0ULL;
        if (!checked_add_u64(hdr.data_offset, payload_bytes, expected_min_total)) return false;
        if ((hdr.total_file_bytes % kPackAlign) != 0ULL) return false;
        if (hdr.total_file_bytes < expected_min_total) return false;

        struct stat st_file{};
        if (::fstat(fd.fd, &st_file) != 0 ||
            st_file.st_size < 0 ||
            static_cast<uint64_t>(st_file.st_size) < hdr.total_file_bytes) {
            return false;
        }

        if (hdr.data_offset > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
        ScopedAlignedMem tbl_buf;
        if (!tbl_buf.alloc(kPackAlign, static_cast<size_t>(hdr.data_offset))) return false;

        size_t got = 0u;
        while (got < static_cast<size_t>(hdr.data_offset)) {
            const ssize_t r = ::pread(
                fd.fd,
                static_cast<uint8_t*>(tbl_buf.ptr) + got,
                static_cast<size_t>(hdr.data_offset) - got,
                static_cast<off_t>(got));
            if (r <= 0) return false;
            got += static_cast<size_t>(r);
        }

        const uint8_t* table_ptr = static_cast<const uint8_t*>(tbl_buf.ptr) + hdr.table_offset;
        uint8_t actual_table_sha[32];
        sha256_bytes_inline(table_ptr, static_cast<size_t>(table_bytes), actual_table_sha);
        if (std::memcmp(actual_table_sha, hdr.table_sha256, 32) != 0) {
            return false;
        }

        ExpertsBinMeta tmp{};
        tmp.hdr = hdr;
        tmp.hot_count.resize(hdr.num_moe_layers);
        tmp.disk_slot_of.resize(static_cast<size_t>(map_elems));
        tmp.eid_of_disk_slot.resize(static_cast<size_t>(map_elems));

        if (hot_bytes > 0ULL) {
            std::memcpy(tmp.hot_count.data(), table_ptr, static_cast<size_t>(hot_bytes));
        }
        if (map_bytes > 0ULL) {
            std::memcpy(tmp.disk_slot_of.data(), table_ptr + hot_bytes, static_cast<size_t>(map_bytes));
            std::memcpy(tmp.eid_of_disk_slot.data(), table_ptr + hot_bytes + map_bytes, static_cast<size_t>(map_bytes));
        }
        tbl_buf.reset();

        std::vector<uint8_t> seen(hdr.num_experts, 0u);
        for (uint32_t l = 0u; l < hdr.num_moe_layers; ++l) {
            if (tmp.hot_count[l] > hdr.num_experts) return false;
            std::fill(seen.begin(), seen.end(), 0u);
            const size_t base = static_cast<size_t>(l) * hdr.num_experts;
            for (uint32_t slot = 0u; slot < hdr.num_experts; ++slot) {
                const uint16_t eid = tmp.eid_of_disk_slot[base + slot];
                if (eid >= hdr.num_experts) return false;
                if (seen[eid]) return false;
                seen[eid] = 1u;
                if (tmp.disk_slot_of[base + eid] != slot) return false;
            }
        }

        out = std::move(tmp);
        return true;
    } catch (...) {
        return false;
    }
}

} // namespace ds41::pack
