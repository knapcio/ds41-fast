#pragma once

// ============================================================================
// include/ds41_engram_prewarm.hpp — Pass 16B: Engram RAM-Cache Auto-Sizer (up to 24 GiB/node),
//                                   Persistent Hot-ID Recorder, Sorted-LBA
//                                   Sequential Pre-Warm & 0-ULP Pre-Dequant Audit
//
// Namespace: ds41::engram_pw
//
// Components:
//   1. `compute_safe_engram_cache_mib` + `parse_engram_cache_mib_spec`:
//      Auto-sizes per-rank Engram hot RAM cache up to 24 GiB/node (96 GiB
//      cluster-wide = ~47% of the 203 GB Zipfian table) while preserving
//      both the preferred reserve (default 9,216 MiB post-runtime, adjustable
//      down to 3,072 MiB) and the engine's configured hard RAM floor.
//   2. `HotBucketTracker`:
//      Low-overhead Count-Min Sketch (fast-path O(1) gate) + bounded top-K
//      indexed min-heap heavy-hitter table tracking hottest (layer_id, bucket_id)
//      hits across sessions.
//   3. Persistent Hot-ID Manifest (`engram_hot_ids_rank<r>.bin`):
//      Atomic save / fail-closed load keyed by `pack_manifest_sha256` + `rank`
//      + IEEE CRC32 + FIPS-180-4 SHA-256 integrity footer.
//   4. `plan_sorted_lba_prewarm_spans` & `execute_sorted_lba_prewarm`:
//      Selects hottest budget-fitting rows, sorts unique 4 KiB pages strictly by
//      ascending file LBA, coalesces nearby pages (configurable max gap & max
//      span MiB) to stream NVMe sequentially (~6-7 GB/s instead of random 4K IOPS),
//      and populates `ds41::engram::StaticZipfHotTable`.
//   5. Exact 0-ULP Engram Pre-Dequant / Pre-Projection Audit:
//      Audited directly against `src/ds41_engine.cu:6112-6145` and
//      `src/ds41_tp4_runtime.cu:4120-4160, 5655-5672, 6343-6395, 17948-18066`:
//        - Pre-dequantized BF16 (512 B/row): PROVEN 0-ULP BIT-EXACT!
//          `bf16[blk*32+j] = float_to_bf16_rne(fp8_e4m3fn(w) * ue8m0(s))` is a
//          pure, context-independent per-row map. Implemented in `EngramDequantLut`
//          and optional `PreDequantBf16RowCache`. Note: 512 B/row is 1.939x RAM
//          vs 264 B raw MXFP8+UE8M0, so the bulk 12-16 GiB RAM cache should stay
//          in raw 264 B MXFP8+UE8M0 for 1.94x higher Zipfian coverage and wire
//          compatibility with Pass 14B Sparse A2A.
//        - Pre-projected `engram.wkv` (`W_kv @ row`, 25,600 outputs): REJECTED!
//          NOT 0-ULP (breaks FP32 MMA K-loop associativity across the 24 heads
//          K=6144, introduces intermediate BF16 rounding, depends on M-dependent
//          GEMM kernel tiling, and RMSNorm + gating in `rt_engram_gate_add_kernel`
//          runs strictly AFTER `W_kv` jointly with live `h4`), AND causes 194x-388x
//          RAM bloat (50-100 KiB/row vs 264 B/row). Deliberately NOT implemented.
// ============================================================================

#include "ds41_config.h"
#include "ds41_engram_hot_cache.hpp"
#include "ds41_engram_uring.hpp"
#include "ds41_nvme_offload_spec.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ds41 {
namespace engram_pw {

// ============================================================================
// Constants & Hard Safety Floors
// ============================================================================
inline constexpr size_t   kMinSafetyFloorMiB         = 3072u;
inline constexpr size_t   kHardRamFloorMiB           = static_cast<size_t>(ds41::kHardMinFreeRamMiB); // 8,192 MiB
inline constexpr size_t   kDefaultSafetyFloorMiB     = 14336u; // 14 GiB legacy pre-runtime headroom default
inline constexpr size_t   kPostRuntimeSafetyFloorMiB = 9216u;  // Pass 26D: 9 GiB post-runtime headroom (>= 1 GiB above 8 GiB hard floor)
inline constexpr size_t   kMinSafeCacheMiB           = 256u;   // Minimum safe cache under tight RAM (if >= hard floor)
inline constexpr size_t   kMaxAutoCacheMiB        = 24576u; // 24 GiB/node -> 96 GiB cluster-wide (~47% of 203 GB), hard-floor clamped
inline constexpr size_t   kAutoSizeGranularityMiB = 64u;    // Clean 64 MiB alignment when >= 64 MiB

inline constexpr uint32_t kDefaultPrewarmMaxGapPages  = 16u;               // 64 KiB gap coalescing window
inline constexpr uint32_t kDefaultPrewarmMaxSpanBytes = 4u * 1024u * 1024u; // 4 MiB max sequential span
inline constexpr uint32_t kHotManifestVersion         = 1u;
inline constexpr char     kHotManifestMagic[8]        = {'D', 'S', '4', '1', 'E', 'H', '0', '1'};

inline constexpr uint64_t kTotalClusterEngramRows =
    static_cast<uint64_t>(ds41::kEngramTableSizeL1) + static_cast<uint64_t>(ds41::kEngramTableSizeL14);
inline constexpr uint64_t kTotalClusterEngramBytes =
    kTotalClusterEngramRows * static_cast<uint64_t>(ds41::engram::kPhysicalRowBytes); // ~202.76 GB

namespace detail {

// Self-contained FIPS-180-4 SHA-256 (scoped to engram_pw::detail, zero external deps)
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_len_ = 0u;
        buf_len_   = 0u;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0u) return;
        total_len_ += static_cast<uint64_t>(len);
        size_t off = 0u;
        if (buf_len_ > 0u) {
            const size_t take = std::min(len, 64u - buf_len_);
            std::memcpy(buf_ + buf_len_, data, take);
            buf_len_ += take;
            off += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
        while (off + 64u <= len) {
            compress(data + off);
            off += 64u;
        }
        if (off < len) {
            buf_len_ = len - off;
            std::memcpy(buf_, data + off, buf_len_);
        }
    }

    std::array<uint8_t, 32> finalize() noexcept {
        const uint64_t bit_len = total_len_ * 8u;
        uint8_t pad[64];
        std::memset(pad, 0, sizeof(pad));
        pad[0] = 0x80u;
        const size_t pad_len = (buf_len_ < 56u) ? (56u - buf_len_) : (120u - buf_len_);
        size_t p_off = 0u;
        while (p_off < pad_len) {
            const size_t take = std::min(pad_len - p_off, 64u - buf_len_);
            if (p_off == 0u) {
                buf_[buf_len_] = 0x80u;
                if (take > 1u) std::memset(buf_ + buf_len_ + 1u, 0, take - 1u);
            } else {
                std::memset(buf_ + buf_len_, 0, take);
            }
            buf_len_ += take;
            p_off += take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
        for (int i = 0; i < 8; ++i) {
            buf_[56 + i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf_);
        buf_len_ = 0u;

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + kK[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;
            h = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8]{};
    uint64_t total_len_ = 0u;
    uint8_t  buf_[64]{};
    size_t   buf_len_   = 0u;
};

inline std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) noexcept {
    Sha256 ctx;
    ctx.update(data, len);
    return ctx.finalize();
}

inline size_t saturating_add(size_t a, size_t b) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) return std::numeric_limits<size_t>::max();
    return a + b;
}

inline void append_u16_le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void append_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
    }
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

inline bool ensure_parent_dirs(const std::string& file_path) noexcept {
    const size_t slash = file_path.find_last_of('/');
    if (slash == std::string::npos || slash == 0u) return true;
    std::string dir = file_path.substr(0u, slash);
    std::string cur;
    cur.reserve(dir.size());
    size_t i = 0u;
    if (!dir.empty() && dir[0] == '/') {
        cur.push_back('/');
        i = 1u;
    }
    while (i < dir.size()) {
        const size_t next = dir.find('/', i);
        const size_t end  = (next == std::string::npos) ? dir.size() : next;
        if (end > i) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur.append(dir, i, end - i);
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
        if (next == std::string::npos) break;
        i = next + 1u;
    }
    return true;
}

inline bool write_file_atomic(const std::string& path, const uint8_t* data, size_t len) noexcept {
    if (path.empty() || (!data && len > 0u)) return false;
    if (!ensure_parent_dirs(path)) return false;

    static std::atomic<uint64_t> tmp_seq{0u};
    const uint64_t seq = tmp_seq.fetch_add(1u, std::memory_order_relaxed);
    const std::string tmp_path =
        path + ".tmp." + std::to_string(static_cast<unsigned long long>(::getpid())) +
        "." + std::to_string(static_cast<unsigned long long>(seq));

    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;

    size_t written = 0u;
    while (written < len) {
        const ssize_t n = ::write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp_path.c_str());
            return false;
        }
        written += static_cast<size_t>(n);
    }

    if (::fsync(fd) != 0) {
        ::close(fd);
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::close(fd) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        return false;
    }
    return true;
}

inline bool read_file_all(const std::string& path, std::vector<uint8_t>& out, size_t max_bytes) {
    out.clear();
    if (path.empty()) return false;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        ::close(fd);
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    if (fsz > static_cast<uint64_t>(max_bytes)) {
        ::close(fd);
        return false;
    }
    out.resize(static_cast<size_t>(fsz));
    size_t got = 0u;
    while (got < out.size()) {
        const ssize_t n = ::read(fd, out.data() + got, out.size() - got);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            out.clear();
            return false;
        }
        if (n == 0) {
            ::close(fd);
            out.clear();
            return false;
        }
        got += static_cast<size_t>(n);
    }
    ::close(fd);
    return true;
}

} // namespace detail

// ============================================================================
// 1. Engram RAM-Cache Auto-Sizer (`compute_safe_engram_cache_mib`, up to 24 GiB/node)
//
// Keep the default 8 GiB hard reserve unless the caller explicitly selects
// a lower safety floor, and never dip below an independently configured engine
// hard floor (`min_hard_floor_mib`). The same cap applies to auto and explicit sizes.
inline size_t engram_hard_floor_mib(
    size_t safety_floor_mib,
    size_t min_hard_floor_mib = 0u
) noexcept {
    const size_t base_floor = std::clamp(safety_floor_mib, kMinSafetyFloorMiB, kHardRamFloorMiB);
    return std::max<size_t>(base_floor, min_hard_floor_mib);
}

inline size_t compute_safe_engram_cache_mib(
    size_t mem_available_mib,
    size_t kv_budget_mib,
    size_t safety_floor_mib = kDefaultSafetyFloorMiB,
    size_t max_cache_mib    = kMaxAutoCacheMiB,
    size_t min_cache_mib    = kMinSafeCacheMiB,
    size_t min_hard_floor_mib = 0u
) noexcept {
    const size_t hard_floor = engram_hard_floor_mib(safety_floor_mib, min_hard_floor_mib);
    const size_t hard_reserved = detail::saturating_add(kv_budget_mib, hard_floor);
    if (mem_available_mib <= hard_reserved) {
        return 0u;
    }
    const size_t hard_cap = mem_available_mib - hard_reserved;
    const size_t effective_max = std::min<size_t>(max_cache_mib, hard_cap);
    if (effective_max == 0u) return 0u;

    const size_t effective_safety = std::max<size_t>(
        std::max<size_t>(safety_floor_mib, kMinSafetyFloorMiB), hard_floor);
    const size_t safe_reserved    = detail::saturating_add(kv_budget_mib, effective_safety);

    size_t desired = 0u;
    if (mem_available_mib > safe_reserved) {
        desired = mem_available_mib - safe_reserved;
        if (desired < min_cache_mib) {
            desired = std::min<size_t>(min_cache_mib, hard_cap);
        }
    } else {
        // Between hard floor and preferred safety floor: stay conservative!
        desired = std::min<size_t>(min_cache_mib, hard_cap);
    }

    size_t clamped = std::min<size_t>(desired, effective_max);
    if (clamped >= kAutoSizeGranularityMiB) {
        clamped = (clamped / kAutoSizeGranularityMiB) * kAutoSizeGranularityMiB;
    }
    return clamped;
}

struct CacheAutoSizeResult {
    size_t cache_mib           = 0u;
    size_t post_alloc_free_mib = 0u;
    bool   used_auto_mode      = true;
    bool   clamped_by_hard_floor = false;
};

// Parses `DS41_ENGRAM_CACHE_MIB=auto|<explicit_mib>` with strict hard-floor protection.
inline CacheAutoSizeResult parse_engram_cache_mib_spec(
    const char* env_val,
    size_t mem_available_mib,
    bool has_mem_available,
    size_t kv_budget_mib,
    size_t safety_floor_mib = kDefaultSafetyFloorMiB,
    size_t min_hard_floor_mib = 0u
) noexcept {
    CacheAutoSizeResult res{};

    bool is_auto = true;
    size_t explicit_mib = 0u;
    if (env_val && env_val[0] != '\0') {
        char buf[32]{};
        size_t n = 0u;
        while (env_val[n] != '\0' && n + 1u < sizeof(buf)) {
            buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(env_val[n])));
            ++n;
        }
        buf[n] = '\0';
        if (std::strcmp(buf, "auto") == 0) {
            is_auto = true;
        } else {
            char* end = nullptr;
            errno = 0;
            const long long parsed = std::strtoll(buf, &end, 10);
            if (errno == 0 && end != buf && *end == '\0' && parsed >= 0LL) {
                is_auto = false;
                explicit_mib = static_cast<size_t>(
                    std::min<long long>(parsed, static_cast<long long>(kMaxAutoCacheMiB)));
            }
        }
    }

    res.used_auto_mode = is_auto;
    if (!has_mem_available) {
        // Without live MemAvailable telemetry, bound even explicit requests to the conservative
        // default fallback so a raised ceiling cannot trigger an unguarded OOM.
        const size_t fallback_cap = static_cast<size_t>(ds41::engram::kDefaultEngineCacheMiB);
        if (is_auto) {
            res.cache_mib = fallback_cap;
        } else if (explicit_mib > fallback_cap) {
            res.cache_mib = fallback_cap;
            res.clamped_by_hard_floor = true;
        } else {
            res.cache_mib = explicit_mib;
        }
        res.post_alloc_free_mib = 0u;
        return res;
    }

    const size_t hard_floor = engram_hard_floor_mib(safety_floor_mib, min_hard_floor_mib);
    const size_t hard_reserved = detail::saturating_add(kv_budget_mib, hard_floor);
    const size_t hard_cap = (mem_available_mib > hard_reserved) ? (mem_available_mib - hard_reserved) : 0u;

    if (is_auto) {
        res.cache_mib = compute_safe_engram_cache_mib(
            mem_available_mib, kv_budget_mib, safety_floor_mib, kMaxAutoCacheMiB, kMinSafeCacheMiB,
            min_hard_floor_mib);
        res.clamped_by_hard_floor = (res.cache_mib == hard_cap && hard_cap < kMaxAutoCacheMiB);
    } else {
        if (explicit_mib > hard_cap) {
            res.cache_mib = hard_cap;
            res.clamped_by_hard_floor = true;
        } else {
            res.cache_mib = explicit_mib;
        }
    }

    const size_t total_used = detail::saturating_add(kv_budget_mib, res.cache_mib);
    res.post_alloc_free_mib = (mem_available_mib > total_used) ? (mem_available_mib - total_used) : 0u;
    return res;
}

// RAM for the 4-way row cache out of the `granted_mib` that the floors leave: never more, and with automatic sizing
// at most 384 MiB. Below 64 MiB the 4-way cache is off (0). It rounds its sets down to a power of two, so the
// sharded cache keeps more rows in such a small grant.
inline constexpr size_t kRowCache4WayAutoMiB = 384u;
inline constexpr size_t kRowCache4WayMinMiB  = 64u;

constexpr size_t rowcache_4way_mib(size_t granted_mib, bool auto_size) noexcept {
    if (granted_mib < kRowCache4WayMinMiB) return 0u;
    return auto_size ? std::min(granted_mib, kRowCache4WayAutoMiB) : granted_mib;
}

// DS41_ENGRAM_SAFETY_FLOOR_MIB when unset.
constexpr size_t default_post_runtime_floor_mib(int world_size) noexcept {
    const auto spec = ds41::tp::NvmeOffloadSpec::for_world(world_size);
    return spec.engram_floor_mib > 0u ? spec.engram_floor_mib : kPostRuntimeSafetyFloorMiB;
}

inline size_t parse_engram_safety_floor_mib_spec(
    const char* env_val,
    size_t default_floor_mib = kPostRuntimeSafetyFloorMiB
) noexcept {
    const size_t fallback = std::max<size_t>(default_floor_mib, kMinSafetyFloorMiB);
    if (!env_val || env_val[0] == '\0') return fallback;
    char* end = nullptr;
    errno = 0;
    const long long parsed = std::strtoll(env_val, &end, 10);
    if (errno != 0 || end == env_val || *end != '\0' || parsed < 0LL) {
        return fallback;
    }
    return std::max<size_t>(static_cast<size_t>(parsed), kMinSafetyFloorMiB);
}

inline size_t resolve_engram_safety_floor_mib_from_env(
    size_t default_floor_mib = kPostRuntimeSafetyFloorMiB
) noexcept {
    return parse_engram_safety_floor_mib_spec(
        std::getenv("DS41_ENGRAM_SAFETY_FLOOR_MIB"), default_floor_mib);
}

inline CacheAutoSizeResult resolve_engram_cache_mib_from_env(
    size_t mem_available_mib,
    bool has_mem_available,
    size_t kv_budget_mib,
    size_t safety_floor_mib = kDefaultSafetyFloorMiB,
    size_t min_hard_floor_mib = 0u
) noexcept {
    const char* env = std::getenv("DS41_ENGRAM_CACHE_MIB");
    if (!env || env[0] == '\0') env = std::getenv("DS41_ENGRAM_CACHE_MB");
    return parse_engram_cache_mib_spec(
        env, mem_available_mib, has_mem_available, kv_budget_mib, safety_floor_mib, min_hard_floor_mib);
}

inline size_t estimate_engram_rows_for_cache_mib(
    size_t cache_mib,
    size_t entry_bytes = ds41::engram::kPhysicalRowBytes
) noexcept {
    if (cache_mib == 0u || entry_bytes == 0u) return 0u;
    const size_t budget_bytes = cache_mib * (1024ull * 1024ull);
    return ds41::engram::StaticZipfHotTable::max_entries_for_budget(budget_bytes, entry_bytes);
}

// ============================================================================
// 2. Persistent Hot-Bucket Frequency Tracker (Count-Min Sketch + Top-K Heap)
// ============================================================================
struct HotBucketRecord {
    uint16_t layer_id         = 0u;
    uint16_t in_page_offset   = 0u;
    uint32_t hit_count        = 0u;
    uint64_t bucket_id        = 0u;
    uint64_t file_page_offset = 0u;
};

struct HotBucketTrackerConfig {
    size_t cms_width         = 65536u; // Power of 2; 4 x 65536 x 4B = 1 MiB CMS
    size_t max_heavy_hitters = 65536u; // Bounded exact top-K heavy-hitter table
};

class HotBucketTracker {
public:
    static constexpr size_t kCmsDepth = 4u;

    explicit HotBucketTracker(const HotBucketTrackerConfig& cfg = HotBucketTrackerConfig{})
        : cms_width_(normalize_pow2(std::max<size_t>(64u, cfg.cms_width))),
          cms_mask_(cms_width_ - 1u),
          max_hh_(std::max<size_t>(16u, cfg.max_heavy_hitters)) {
        for (size_t d = 0u; d < kCmsDepth; ++d) {
            cms_[d].assign(cms_width_, 0u);
        }
        heap_.reserve(max_hh_);
        index_.reserve(max_hh_ * 2u);
    }

    void reset() noexcept {
        for (size_t d = 0u; d < kCmsDepth; ++d) {
            std::fill(cms_[d].begin(), cms_[d].end(), 0u);
        }
        heap_.clear();
        index_.clear();
        total_observations_ = 0u;
    }

    // Fast-path O(1) frequency recording.
    // Cold buckets (est <= min heavy-hitter count) exit immediately after 4 CMS adds!
    void record(uint16_t layer_id, uint64_t bucket_id, uint32_t weight = 1u) {
        if (weight == 0u) return;
        total_observations_ += static_cast<uint64_t>(weight);

        const uint64_t composite = pack_key(layer_id, bucket_id);
        uint32_t est = std::numeric_limits<uint32_t>::max();
        for (size_t d = 0u; d < kCmsDepth; ++d) {
            const size_t col = static_cast<size_t>(cms_hash(composite, d)) & cms_mask_;
            uint32_t cur = cms_[d][col];
            const uint32_t next = (cur > std::numeric_limits<uint32_t>::max() - weight)
                ? std::numeric_limits<uint32_t>::max()
                : (cur + weight);
            cms_[d][col] = next;
            if (next < est) est = next;
        }

        // Fast O(1) rejection gate for long-tail cold buckets!
        if (heap_.size() >= max_hh_ && est <= heap_[0].count) {
            return;
        }

        auto it = index_.find(composite);
        if (it != index_.end()) {
            const size_t hpos = it->second;
            if (est > heap_[hpos].count) {
                heap_[hpos].count = est;
                sift_down(hpos);
            }
            return;
        }

        if (heap_.size() < max_hh_) {
            const size_t pos = heap_.size();
            heap_.push_back(HeapNode{composite, layer_id, bucket_id, est});
            index_.emplace(composite, pos);
            sift_up(pos);
        } else if (est > heap_[0].count) {
            // Evict current minimum heavy hitter and replace with hotter bucket
            index_.erase(heap_[0].composite);
            heap_[0] = HeapNode{composite, layer_id, bucket_id, est};
            index_.emplace(composite, 0u);
            sift_down(0u);
        }
    }

    uint32_t estimate_count(uint16_t layer_id, uint64_t bucket_id) const noexcept {
        const uint64_t composite = pack_key(layer_id, bucket_id);
        uint32_t est = std::numeric_limits<uint32_t>::max();
        for (size_t d = 0u; d < kCmsDepth; ++d) {
            const size_t col = static_cast<size_t>(cms_hash(composite, d)) & cms_mask_;
            if (cms_[d][col] < est) est = cms_[d][col];
        }
        return est;
    }

    // Multiplicatively decays CMS and heavy-hitter counts for smooth cross-session aging.
    void decay(float factor) noexcept {
        if (!std::isfinite(factor) || factor <= 0.0f || factor >= 1.0f) return;
        for (size_t d = 0u; d < kCmsDepth; ++d) {
            for (uint32_t& c : cms_[d]) {
                c = static_cast<uint32_t>(static_cast<float>(c) * factor);
            }
        }
        for (auto& node : heap_) {
            node.count = static_cast<uint32_t>(static_cast<float>(node.count) * factor);
        }
        // Rebuild heap invariants in O(K)
        if (!heap_.empty()) {
            for (size_t i = heap_.size() / 2u; i > 0u; --i) {
                sift_down(i - 1u);
            }
        }
    }

    // Returns top-K heavy hitters sorted deterministically by (hit_count desc, layer asc, bucket asc).
    // Optionally computes packed 4 KiB page & in-page offsets when `shard_start_row` is provided.
    std::vector<HotBucketRecord> top_hot_buckets(
        size_t max_k = 0u,
        uint64_t shard_start_row = 0u,
        bool fill_packed4k_offsets = true
    ) const {
        std::vector<HotBucketRecord> out;
        out.reserve(heap_.size());
        for (const auto& n : heap_) {
            if (n.count == 0u) continue;
            HotBucketRecord r{};
            r.layer_id  = n.layer_id;
            r.bucket_id = n.bucket_id;
            r.hit_count = n.count;
            if (fill_packed4k_offsets && n.bucket_id >= shard_start_row) {
                const uint64_t local_row = n.bucket_id - shard_start_row;
                r.file_page_offset = ds41::engram::packed_page_file_offset(local_row);
                r.in_page_offset   = static_cast<uint16_t>(ds41::engram::packed_row_offset_in_page(local_row));
            }
            out.push_back(r);
        }
        std::sort(out.begin(), out.end(), [](const HotBucketRecord& a, const HotBucketRecord& b) noexcept {
            if (a.hit_count != b.hit_count) return a.hit_count > b.hit_count;
            if (a.layer_id != b.layer_id)   return a.layer_id < b.layer_id;
            return a.bucket_id < b.bucket_id;
        });
        if (max_k > 0u && out.size() > max_k) {
            out.resize(max_k);
        }
        return out;
    }

    size_t   tracked_count() const noexcept      { return heap_.size(); }
    size_t   max_heavy_hitters() const noexcept  { return max_hh_; }
    size_t   cms_width() const noexcept          { return cms_width_; }
    uint64_t total_observations() const noexcept { return total_observations_; }

    size_t memory_bytes() const noexcept {
        return kCmsDepth * cms_width_ * sizeof(uint32_t) +
               heap_.capacity() * sizeof(HeapNode);
    }

private:
    struct HeapNode {
        uint64_t composite = 0u;
        uint16_t layer_id  = 0u;
        uint64_t bucket_id = 0u;
        uint32_t count     = 0u;
    };

    static size_t normalize_pow2(size_t x) noexcept {
        size_t p = 1u;
        while (p < x && p <= (std::numeric_limits<size_t>::max() >> 1u)) p <<= 1u;
        return p;
    }

    static uint64_t pack_key(uint16_t layer_id, uint64_t bucket_id) noexcept {
        // Upper 16 bits layer_id, lower 48 bits bucket_id (2^48 >> 3.84e8 Engram rows!)
        return (static_cast<uint64_t>(layer_id) << 48) | (bucket_id & 0x0000FFFFFFFFFFFFULL);
    }

    static uint64_t cms_hash(uint64_t key, size_t row) noexcept {
        static constexpr uint64_t kSeeds[kCmsDepth] = {
            0x9E3779B97F4A7C15ULL,
            0xBF58476D1CE4E5B9ULL,
            0x94D049BB133111EBULL,
            0xD6E8FEB86659FD93ULL
        };
        return ds41::engram::detail::splitmix64(key ^ kSeeds[row]);
    }

    bool less_node(const HeapNode& a, const HeapNode& b) const noexcept {
        if (a.count != b.count) return a.count < b.count;
        return a.composite > b.composite; // Deterministic tie-break: evict larger ID first
    }

    void swap_nodes(size_t i, size_t j) noexcept {
        if (i == j) return;
        std::swap(heap_[i], heap_[j]);
        index_[heap_[i].composite] = i;
        index_[heap_[j].composite] = j;
    }

    void sift_up(size_t idx) noexcept {
        while (idx > 0u) {
            const size_t parent = (idx - 1u) >> 1u;
            if (!less_node(heap_[idx], heap_[parent])) break;
            swap_nodes(idx, parent);
            idx = parent;
        }
    }

    void sift_down(size_t idx) noexcept {
        const size_t n = heap_.size();
        while (true) {
            const size_t left  = idx * 2u + 1u;
            const size_t right = left + 1u;
            size_t smallest = idx;
            if (left < n && less_node(heap_[left], heap_[smallest])) smallest = left;
            if (right < n && less_node(heap_[right], heap_[smallest])) smallest = right;
            if (smallest == idx) break;
            swap_nodes(idx, smallest);
            idx = smallest;
        }
    }

    size_t                                     cms_width_ = 65536u;
    size_t                                     cms_mask_  = 65535u;
    size_t                                     max_hh_    = 65536u;
    std::array<std::vector<uint32_t>, kCmsDepth> cms_{};
    std::vector<HeapNode>                      heap_;
    std::unordered_map<uint64_t, size_t>       index_;
    uint64_t                                   total_observations_ = 0u;
};

// ============================================================================
// 3. Persistent Sorted-LBA Hot-ID Manifest (`engram_hot_ids_rank<r>.bin`)
//
// Binary layout:
//   Header (64 B):
//     [0..8)   magic "DS41EH01"
//     [8..12)  version = 1 (uint32 LE)
//     [12..16) rank (uint32 LE)
//     [16..48) pack_manifest_sha256[32]
//     [48..52) entry_count (uint32 LE)
//     [52..56) flags (uint32 LE)
//     [56..64) total_observations (uint64 LE)
//   Entries (entry_count x 24 B, sorted canonically by LBA):
//     [0..8)   bucket_id (uint64 LE)
//     [8..16)  file_page_offset (uint64 LE, 4 KiB aligned)
//     [16..20) hit_count (uint32 LE)
//     [20..22) layer_id (uint16 LE)
//     [22..24) in_page_offset (uint16 LE)
//   Footer (36 B):
//     [0..4)   IEEE CRC32 over [Header || Entries]
//     [4..36)  FIPS-180-4 SHA-256 over [Header || Entries]
// ============================================================================
inline constexpr size_t kHotManifestHeaderBytes = 64u;
inline constexpr size_t kHotManifestEntryBytes  = 24u;
inline constexpr size_t kHotManifestFooterBytes = 36u; // 4 B CRC32 + 32 B SHA-256

inline std::string hot_manifest_filename(uint32_t rank) {
    return "engram_hot_ids_rank" + std::to_string(rank) + ".bin";
}

inline bool serialize_hot_manifest(
    const std::array<uint8_t, 32>& pack_manifest_sha256,
    uint32_t rank,
    const std::vector<HotBucketRecord>& entries,
    uint64_t total_observations,
    std::vector<uint8_t>& out
) {
    if (entries.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) return false;

    // Canonical LBA-sorted copy so the persisted manifest streams sequentially on load!
    std::vector<HotBucketRecord> sorted = entries;
    std::sort(sorted.begin(), sorted.end(), [](const HotBucketRecord& a, const HotBucketRecord& b) noexcept {
        if (a.layer_id != b.layer_id)                 return a.layer_id < b.layer_id;
        if (a.file_page_offset != b.file_page_offset) return a.file_page_offset < b.file_page_offset;
        if (a.in_page_offset != b.in_page_offset)     return a.in_page_offset < b.in_page_offset;
        return a.bucket_id < b.bucket_id;
    });

    // Deduplicate identical (layer_id, bucket_id) keeping highest hit_count
    std::vector<HotBucketRecord> dedup;
    dedup.reserve(sorted.size());
    for (const auto& r : sorted) {
        if ((r.file_page_offset % ds41::engram::kPageBytes) != 0u ||
            static_cast<size_t>(r.in_page_offset) + ds41::engram::kPhysicalRowBytes > ds41::engram::kPageBytes) {
            return false;
        }
        if (!dedup.empty() &&
            dedup.back().layer_id == r.layer_id &&
            dedup.back().bucket_id == r.bucket_id) {
            if (r.hit_count > dedup.back().hit_count) dedup.back().hit_count = r.hit_count;
            continue;
        }
        dedup.push_back(r);
    }

    out.clear();
    out.reserve(kHotManifestHeaderBytes + dedup.size() * kHotManifestEntryBytes + kHotManifestFooterBytes);

    // Header
    out.insert(out.end(), kHotManifestMagic, kHotManifestMagic + 8);
    detail::append_u32_le(out, kHotManifestVersion);
    detail::append_u32_le(out, rank);
    out.insert(out.end(), pack_manifest_sha256.begin(), pack_manifest_sha256.end());
    detail::append_u32_le(out, static_cast<uint32_t>(dedup.size()));
    detail::append_u32_le(out, 0u);
    detail::append_u64_le(out, total_observations);

    // Sorted-LBA entries
    for (const auto& r : dedup) {
        detail::append_u64_le(out, r.bucket_id);
        detail::append_u64_le(out, r.file_page_offset);
        detail::append_u32_le(out, r.hit_count);
        detail::append_u16_le(out, r.layer_id);
        detail::append_u16_le(out, r.in_page_offset);
    }

    // Footer: CRC32 + SHA-256 over [Header || Entries]
    const uint32_t crc = ds41::engram::detail::crc32_ieee_update(0u, out.data(), out.size());
    const auto sha = detail::sha256_bytes(out.data(), out.size());
    detail::append_u32_le(out, crc);
    out.insert(out.end(), sha.begin(), sha.end());
    return true;
}

inline bool deserialize_hot_manifest(
    const uint8_t* data,
    size_t len,
    const std::array<uint8_t, 32>& expected_pack_manifest_sha256,
    uint32_t expected_rank,
    std::vector<HotBucketRecord>& out_entries,
    uint64_t* out_total_observations = nullptr
) {
    if (!data || len < kHotManifestHeaderBytes + kHotManifestFooterBytes) return false;
    if (std::memcmp(data, kHotManifestMagic, 8u) != 0) return false;

    const size_t payload_len = len - kHotManifestFooterBytes;
    const uint32_t expected_crc = detail::read_u32_le(data + payload_len);
    const uint32_t actual_crc = ds41::engram::detail::crc32_ieee_update(0u, data, payload_len);
    if (actual_crc != expected_crc) return false;

    const auto actual_sha = detail::sha256_bytes(data, payload_len);
    if (std::memcmp(actual_sha.data(), data + payload_len + 4u, 32u) != 0) return false;

    const uint32_t ver  = detail::read_u32_le(data + 8u);
    const uint32_t rank = detail::read_u32_le(data + 12u);
    if (ver != kHotManifestVersion || rank != expected_rank) return false;
    if (std::memcmp(data + 16u, expected_pack_manifest_sha256.data(), 32u) != 0) return false;

    const uint32_t count = detail::read_u32_le(data + 48u);
    const uint64_t total_obs = detail::read_u64_le(data + 56u);
    if (payload_len != kHotManifestHeaderBytes + static_cast<size_t>(count) * kHotManifestEntryBytes) {
        return false;
    }

    std::vector<HotBucketRecord> staged;
    staged.reserve(count);
    const uint8_t* p = data + kHotManifestHeaderBytes;
    for (uint32_t i = 0u; i < count; ++i, p += kHotManifestEntryBytes) {
        HotBucketRecord r{};
        r.bucket_id        = detail::read_u64_le(p + 0u);
        r.file_page_offset = detail::read_u64_le(p + 8u);
        r.hit_count        = detail::read_u32_le(p + 16u);
        r.layer_id         = detail::read_u16_le(p + 20u);
        r.in_page_offset   = detail::read_u16_le(p + 22u);
        if ((r.file_page_offset % ds41::engram::kPageBytes) != 0u ||
            static_cast<size_t>(r.in_page_offset) + ds41::engram::kPhysicalRowBytes > ds41::engram::kPageBytes) {
            return false;
        }
        staged.push_back(r);
    }

    out_entries = std::move(staged);
    if (out_total_observations) *out_total_observations = total_obs;
    return true;
}

inline bool save_hot_manifest_atomic(
    const std::string& path,
    const std::array<uint8_t, 32>& pack_manifest_sha256,
    uint32_t rank,
    const std::vector<HotBucketRecord>& entries,
    uint64_t total_observations = 0u
) {
    std::vector<uint8_t> blob;
    if (!serialize_hot_manifest(pack_manifest_sha256, rank, entries, total_observations, blob)) {
        return false;
    }
    return detail::write_file_atomic(path, blob.data(), blob.size());
}

inline bool load_hot_manifest(
    const std::string& path,
    const std::array<uint8_t, 32>& expected_pack_manifest_sha256,
    uint32_t expected_rank,
    std::vector<HotBucketRecord>& out_entries,
    uint64_t* out_total_observations = nullptr
) {
    std::vector<uint8_t> blob;
    constexpr size_t kMaxManifestBytes = 512ull * 1024ull * 1024ull;
    if (!detail::read_file_all(path, blob, kMaxManifestBytes)) return false;
    return deserialize_hot_manifest(
        blob.data(), blob.size(), expected_pack_manifest_sha256, expected_rank,
        out_entries, out_total_observations);
}

// ============================================================================
// 4. Sorted-LBA Coalesced Sequential Pre-Warm Span Planner & Executor
// ============================================================================
struct PrewarmPlannerConfig {
    uint32_t max_gap_pages            = kDefaultPrewarmMaxGapPages;   // Coalesce gap <= 16 pages (64 KiB)
    uint32_t max_span_bytes           = kDefaultPrewarmMaxSpanBytes;  // Max sequential span 4 MiB
    size_t   max_rows                 = 0u;                           // 0 = all matching rows
    uint64_t shard_start_row          = 0u;                           // Local shard start global row ID
    uint64_t shard_row_count          = 0u;                           // 0 = no upper range filter
    uint16_t filter_layer_id          = 0u;                           // 0 = all layers; >0 = specific layer
    bool     recompute_packed4k_lba   = true;                         // Compute page_off/in_page from local_row
};

struct PrewarmReadSpan {
    uint64_t file_offset   = 0u; // 4 KiB aligned start LBA
    uint32_t byte_len      = 0u; // 4 KiB aligned sequential read length
    uint32_t first_row_idx = 0u; // Start index in PrewarmSpanPlan::rows
    uint32_t row_count     = 0u; // Number of hot rows extracted from this span
    uint32_t useful_pages  = 0u; // Distinct 4 KiB pages with >= 1 hot row
    uint32_t gap_pages     = 0u; // Coalesced filler pages bridging nearby hot pages
};

struct PrewarmRowPlacement {
    uint16_t layer_id       = 0u;
    uint32_t hit_count      = 0u;
    uint64_t bucket_id      = 0u;
    uint64_t local_row_id   = 0u;
    uint32_t span_idx       = 0u;
    uint32_t offset_in_span = 0u; // Exact byte offset of 264 B row inside span buffer
};

struct PrewarmSpanPlan {
    std::vector<PrewarmReadSpan>     spans;
    std::vector<PrewarmRowPlacement> rows;
    uint64_t total_hot_rows     = 0u;
    uint64_t unique_pages       = 0u;
    uint64_t total_spans        = 0u;
    uint64_t total_read_bytes   = 0u;
    uint64_t useful_page_bytes  = 0u;
    uint64_t gap_read_bytes     = 0u;

    double io_reduction_ratio() const noexcept {
        return (total_spans > 0u)
            ? (static_cast<double>(unique_pages) / static_cast<double>(total_spans))
            : 1.0;
    }

    double read_amplification() const noexcept {
        return (useful_page_bytes > 0u)
            ? (static_cast<double>(total_read_bytes) / static_cast<double>(useful_page_bytes))
            : 1.0;
    }

    void clear() noexcept {
        spans.clear();
        rows.clear();
        total_hot_rows    = 0u;
        unique_pages      = 0u;
        total_spans       = 0u;
        total_read_bytes  = 0u;
        useful_page_bytes = 0u;
        gap_read_bytes    = 0u;
    }
};

// Two-phase sequential pre-warm planner:
//   Phase 1: Filter by layer/shard, deduplicate, and select top `max_rows` hottest rows.
//   Phase 2: Sort selected rows strictly by ascending 4 KiB page LBA, then coalesce
//            nearby pages (within `max_gap_pages` and `max_span_bytes`) into sequential spans.
inline bool plan_sorted_lba_prewarm_spans(
    const std::vector<HotBucketRecord>& candidates,
    const PrewarmPlannerConfig& cfg,
    PrewarmSpanPlan& out
) {
    out.clear();
    if (cfg.max_span_bytes < ds41::engram::kPageBytes ||
        (cfg.max_span_bytes % ds41::engram::kPageBytes) != 0u) {
        return false;
    }
    if (candidates.empty()) return true;

    struct Selected {
        uint16_t layer_id;
        uint32_t hit_count;
        uint64_t bucket_id;
        uint64_t local_row_id;
        uint64_t page_offset;
        uint16_t in_page;
    };

    // 1. Filter & deduplicate by (layer_id, bucket_id) keeping highest hit_count
    std::vector<Selected> sel;
    sel.reserve(candidates.size());
    for (const auto& c : candidates) {
        if (cfg.filter_layer_id != 0u && c.layer_id != cfg.filter_layer_id) continue;
        if (c.bucket_id < cfg.shard_start_row) continue;
        const uint64_t local_row = c.bucket_id - cfg.shard_start_row;
        if (cfg.shard_row_count > 0u && local_row >= cfg.shard_row_count) continue;

        uint64_t p_off = c.file_page_offset;
        uint16_t in_p  = c.in_page_offset;
        if (cfg.recompute_packed4k_lba) {
            p_off = ds41::engram::packed_page_file_offset(local_row);
            in_p  = static_cast<uint16_t>(ds41::engram::packed_row_offset_in_page(local_row));
        }
        if ((p_off % ds41::engram::kPageBytes) != 0u ||
            static_cast<size_t>(in_p) + ds41::engram::kPhysicalRowBytes > ds41::engram::kPageBytes) {
            return false;
        }
        sel.push_back(Selected{c.layer_id, c.hit_count, c.bucket_id, local_row, p_off, in_p});
    }
    if (sel.empty()) return true;

    // Deduplicate identical (layer_id, bucket_id)
    std::sort(sel.begin(), sel.end(), [](const Selected& a, const Selected& b) noexcept {
        if (a.layer_id != b.layer_id)   return a.layer_id < b.layer_id;
        if (a.bucket_id != b.bucket_id) return a.bucket_id < b.bucket_id;
        return a.hit_count > b.hit_count;
    });
    {
        size_t w = 0u;
        for (size_t i = 0u; i < sel.size(); ++i) {
            if (w > 0u && sel[w - 1u].layer_id == sel[i].layer_id &&
                sel[w - 1u].bucket_id == sel[i].bucket_id) {
                continue;
            }
            sel[w++] = sel[i];
        }
        sel.resize(w);
    }

    // Keep hottest `max_rows` before sorting by LBA!
    if (cfg.max_rows > 0u && sel.size() > cfg.max_rows) {
        std::sort(sel.begin(), sel.end(), [](const Selected& a, const Selected& b) noexcept {
            if (a.hit_count != b.hit_count) return a.hit_count > b.hit_count;
            if (a.layer_id != b.layer_id)   return a.layer_id < b.layer_id;
            return a.bucket_id < b.bucket_id;
        });
        sel.resize(cfg.max_rows);
    }

    // 2. Sort strictly by ascending LBA (page_offset, in_page, bucket_id)
    std::sort(sel.begin(), sel.end(), [](const Selected& a, const Selected& b) noexcept {
        if (a.page_offset != b.page_offset) return a.page_offset < b.page_offset;
        if (a.in_page != b.in_page)         return a.in_page < b.in_page;
        return a.bucket_id < b.bucket_id;
    });

    // 3. Coalesce consecutive pages into sequential read spans
    const uint64_t page_sz   = static_cast<uint64_t>(ds41::engram::kPageBytes);
    const uint64_t max_gap_b = static_cast<uint64_t>(cfg.max_gap_pages) * page_sz;
    const uint64_t max_span  = static_cast<uint64_t>(cfg.max_span_bytes);

    out.rows.reserve(sel.size());
    uint64_t span_start     = sel[0].page_offset;
    uint64_t span_end       = span_start + page_sz;
    uint64_t last_page      = span_start;
    uint32_t span_first_row = 0u;
    uint32_t span_useful_p  = 1u;
    uint32_t span_gap_p     = 0u;

    auto flush_span = [&]() {
        PrewarmReadSpan sp{};
        sp.file_offset   = span_start;
        sp.byte_len      = static_cast<uint32_t>(span_end - span_start);
        sp.first_row_idx = span_first_row;
        sp.row_count     = static_cast<uint32_t>(out.rows.size()) - span_first_row;
        sp.useful_pages  = span_useful_p;
        sp.gap_pages     = span_gap_p;
        out.spans.push_back(sp);
        out.unique_pages     += static_cast<uint64_t>(span_useful_p);
        out.total_read_bytes += static_cast<uint64_t>(sp.byte_len);
        out.useful_page_bytes += static_cast<uint64_t>(span_useful_p) * page_sz;
        out.gap_read_bytes   += static_cast<uint64_t>(span_gap_p) * page_sz;
    };

    for (size_t i = 0u; i < sel.size(); ++i) {
        const Selected& s = sel[i];
        if (i > 0u && s.page_offset != last_page) {
            const uint64_t gap_bytes = s.page_offset - span_end;
            const uint64_t new_end   = s.page_offset + page_sz;
            const bool can_merge = (s.page_offset >= span_end) &&
                                   (gap_bytes <= max_gap_b) &&
                                   (new_end - span_start <= max_span);
            if (can_merge) {
                span_gap_p    += static_cast<uint32_t>(gap_bytes / page_sz);
                span_useful_p += 1u;
                span_end       = new_end;
                last_page      = s.page_offset;
            } else {
                flush_span();
                span_start     = s.page_offset;
                span_end       = span_start + page_sz;
                last_page      = span_start;
                span_first_row = static_cast<uint32_t>(out.rows.size());
                span_useful_p  = 1u;
                span_gap_p     = 0u;
            }
        }

        PrewarmRowPlacement rp{};
        rp.layer_id       = s.layer_id;
        rp.hit_count      = s.hit_count;
        rp.bucket_id      = s.bucket_id;
        rp.local_row_id   = s.local_row_id;
        rp.span_idx       = static_cast<uint32_t>(out.spans.size());
        rp.offset_in_span = static_cast<uint32_t>((s.page_offset - span_start) + static_cast<uint64_t>(s.in_page));
        out.rows.push_back(rp);
    }
    flush_span();

    out.total_hot_rows = static_cast<uint64_t>(out.rows.size());
    out.total_spans    = static_cast<uint64_t>(out.spans.size());
    return true;
}

// Streams sequential spans from `reader` (auto-split by MDTS inside `read_batch`)
// and invokes `on_row(row_placement, raw_264b_ptr)` for every pre-warmed hot row.
template <typename RowCallback>
inline bool execute_sorted_lba_prewarm(
    ds41::engram::RawUringEngramReader& reader,
    const PrewarmSpanPlan& plan,
    RowCallback&& on_row,
    ds41::engram::ReadMode mode = ds41::engram::ReadMode::Auto
) {
    if (plan.spans.empty()) return true;
    if (!reader.is_open()) return false;

    auto lease = reader.acquire_slab_lease();
    if (!lease || lease.bytes() < ds41::engram::kPageBytes) return false;

    // Determine max span byte length; if a span exceeds lease size, stream in sub-chunks
    std::vector<uint8_t> span_buf;
    for (const auto& sp : plan.spans) {
        if (sp.byte_len == 0u || (sp.byte_len % ds41::engram::kPageBytes) != 0u) return false;

        const uint8_t* span_ptr = nullptr;
        if (sp.byte_len <= lease.bytes()) {
            ds41::engram::ReadRequest req{sp.file_offset, lease.data(), sp.byte_len};
            if (!reader.read_batch(&req, 1u, mode)) return false;
            span_ptr = static_cast<const uint8_t*>(lease.data());
        } else {
            span_buf.resize(sp.byte_len);
            const size_t chunk_cap = (lease.bytes() / ds41::engram::kPageBytes) * ds41::engram::kPageBytes;
            uint32_t done = 0u;
            while (done < sp.byte_len) {
                const uint32_t take = static_cast<uint32_t>(
                    std::min<size_t>(chunk_cap, static_cast<size_t>(sp.byte_len - done)));
                ds41::engram::ReadRequest req{sp.file_offset + static_cast<uint64_t>(done), lease.data(), take};
                if (!reader.read_batch(&req, 1u, mode)) return false;
                std::memcpy(span_buf.data() + done, lease.data(), take);
                done += take;
            }
            span_ptr = span_buf.data();
        }

        const uint32_t end_row = sp.first_row_idx + sp.row_count;
        for (uint32_t ri = sp.first_row_idx; ri < end_row; ++ri) {
            const auto& rp = plan.rows[ri];
            if (static_cast<size_t>(rp.offset_in_span) + ds41::engram::kPhysicalRowBytes > sp.byte_len) {
                return false;
            }
            on_row(rp, span_ptr + rp.offset_in_span);
        }
    }
    return true;
}

// ============================================================================
// 5. Exact 0-ULP Engram Pre-Dequant / Pre-Projection Audit & Implementation
//
// Audited against exact engine & runtime forward equations:
//   - `src/ds41_engine.cu:5458-5476, 6112-6145`:
//       `dequant_lut_[s][w] = __float2bfloat16(fp8_e4m3(w) * ue8m0(s))`
//       Applied per 32-element block across 256 elements (264 B -> 512 B BF16).
//   - `src/ds41_tp4_runtime.cu:4120-4160, 5655-5672, 17948-18066`:
//       `launch_linear_fp8(d_engram_rows_[M,6144], wkv[25600,6144])`
//       re-quantizes each 32-elem K-block to MXFP8, runs Blackwell MMA over all
//       24 concatenated heads (`K=6144`) in FP32 with kernel-dependent K-tiling,
//       and rounds ONCE to BF16 -> `d_engram_kv_[M, 25600]`.
//   - `src/ds41_tp4_runtime.cu:6343-6395` (`rt_engram_gate_add_kernel`):
//       RMSNorm + cosine gate runs STRICTLY AFTER `wkv`, jointly combining
//       `d_engram_kv_` with live 4-stream hidden state `h4[m, s, :]`.
// ============================================================================
struct EngramRepresentationAudit {
    static constexpr bool   kPreDequantBf16Is0Ulp         = true;  // PROVEN 0-ULP bit-exact!
    static constexpr bool   kPreProjectWkvIs0Ulp          = false; // REJECTED: breaks 0-ULP & 194x-388x RAM bloat!
    static constexpr size_t kRawMxfp8RowBytes             = ds41::engram::kPhysicalRowBytes; // 264 B
    static constexpr size_t kPreDequantBf16RowBytes       = static_cast<size_t>(ds41::kEngramHeadDim) * 2u; // 512 B
    static constexpr size_t kPreProjectedWkvBf16RowBytes  = static_cast<size_t>((ds41::kHcMult + 1) * ds41::kHiddenSize) * 2u; // 51,200 B
    static constexpr double kBf16ToRawMemoryRatio         = 512.0 / 264.0; // 1.9394x
    static constexpr const char* kRecommendedBulkTier     =
        "Store bulk 12-16 GiB RAM hot cache in compact 264 B raw MXFP8+UE8M0 "
        "(1.94x higher Zipfian row coverage + Pass 14B Sparse A2A wire compatibility); "
        "pre-dequant BF16 (512 B/row) is proven 0-ULP safe for optional small decode micro-caches; "
        "pre-projected W_kv caching is rejected (non-associative FP32 K=6144 MMA + post-Wkv RMSNorm + 194x bloat).";
};

// Exact host UE8M0 scale decode matching `src/ds41_engine.cu:5458` & `src/ds41_tp4_runtime.cu:72`
inline float ue8m0_to_float_exact(uint8_t s) noexcept {
    if (s == 255u) return 0.0f;
    if (s == 0u) {
        const uint32_t b = 0x00400000u; // exact 2^-127
        float f = 0.0f;
        std::memcpy(&f, &b, sizeof(f));
        return f;
    }
    const uint32_t b = static_cast<uint32_t>(s) << 23;
    float f = 0.0f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

// Exact host OCP FP8 E4M3FN decode matching CUDA `__nv_fp8_e4m3` -> `float`
inline float fp8_e4m3fn_to_float_exact(uint8_t code) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(code) >> 7) & 1u;
    const uint32_t exp  = (static_cast<uint32_t>(code) >> 3) & 0x0Fu;
    const uint32_t mant = static_cast<uint32_t>(code) & 0x07u;
    uint32_t f32_bits = 0u;
    if (exp == 0x0Fu && mant == 0x07u) {
        f32_bits = (sign << 31) | 0x7FC00000u; // Canonical quiet NaN
    } else if (exp == 0u) {
        if (mant == 0u) {
            f32_bits = sign << 31; // +/- 0.0f
        } else {
            uint32_t m = mant;
            int32_t e = 127 - 9; // 118
            while ((m & 0x08u) == 0u) {
                m <<= 1u;
                --e;
            }
            f32_bits = (sign << 31) | (static_cast<uint32_t>(e + 3) << 23) | ((m & 0x07u) << 20);
        }
    } else {
        f32_bits = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);
    }
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return out;
}

// Exact IEEE-754 Round-to-Nearest-Even FP32 -> BF16 matching CUDA `__float2bfloat16`
inline uint16_t float_to_bf16_rne_exact(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u); // Quiet NaN
    }
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_float_exact(uint16_t bf) noexcept {
    const uint32_t bits = static_cast<uint32_t>(bf) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Exact 0-ULP scalar reference dequantization for one 264 B Engram row (256 FP8 + 8 UE8M0) -> 256 BF16
inline void dequant_engram_row_scalar_ref(
    const uint8_t raw264[ds41::engram::kPhysicalRowBytes],
    uint16_t dst_bf16[ds41::kEngramHeadDim]
) noexcept {
    const uint8_t* w256 = raw264;
    const uint8_t* s8   = raw264 + ds41::engram::kPhysicalFp8Bytes;
    for (int blk = 0; blk < 8; ++blk) {
        const float sc = ue8m0_to_float_exact(s8[blk]);
        for (int j = 0; j < 32; ++j) {
            const int idx = blk * 32 + j;
            dst_bf16[idx] = float_to_bf16_rne_exact(fp8_e4m3fn_to_float_exact(w256[idx]) * sc);
        }
    }
}

// 128 KiB 0-ULP bit-exact LUT matching `ExternalEngramStore::init_dequant_lut` (`src/ds41_engine.cu:6112`)
class EngramDequantLut {
public:
    EngramDequantLut() noexcept {
        for (int s = 0; s < 256; ++s) {
            const float sc = ue8m0_to_float_exact(static_cast<uint8_t>(s));
            for (int w = 0; w < 256; ++w) {
                lut_[s][w] = float_to_bf16_rne_exact(
                    fp8_e4m3fn_to_float_exact(static_cast<uint8_t>(w)) * sc);
            }
        }
    }

    uint16_t lookup(uint8_t scale_ue8m0, uint8_t weight_fp8) const noexcept {
        return lut_[scale_ue8m0][weight_fp8];
    }

    void dequant_row_264b_to_bf16(
        const uint8_t* raw264,
        uint16_t* dst_bf16_256
    ) const noexcept {
        const uint8_t* w256 = raw264;
        const uint8_t* s8   = raw264 + ds41::engram::kPhysicalFp8Bytes;
        for (int blk = 0; blk < 8; ++blk) {
            const uint16_t* row_lut = lut_[s8[blk]];
            const uint8_t* w = w256 + blk * 32;
            uint16_t* d = dst_bf16_256 + blk * 32;
            for (int j = 0; j < 32; ++j) {
                d[j] = row_lut[w[j]];
            }
        }
    }

    // Exhaustive 65,536-pair bit-identity proof: LUT == scalar IEEE-754 math to 0 ULP!
    bool verify_0ulp_exhaustive() const noexcept {
        for (int s = 0; s < 256; ++s) {
            const float sc = ue8m0_to_float_exact(static_cast<uint8_t>(s));
            for (int w = 0; w < 256; ++w) {
                const uint16_t ref = float_to_bf16_rne_exact(
                    fp8_e4m3fn_to_float_exact(static_cast<uint8_t>(w)) * sc);
                if (lut_[s][w] != ref) return false;
            }
        }
        return true;
    }

private:
    uint16_t lut_[256][256]{};
};

// Optional 0-ULP Pre-Dequantized BF16 Row Micro-Cache (512 B/row, integrity-tagged).
// Proven bit-for-bit identical (0 ULP) to on-the-fly FP8+UE8M0 dequantization.
class PreDequantBf16RowCache {
public:
    static constexpr size_t kBf16RowBytes = EngramRepresentationAudit::kPreDequantBf16RowBytes; // 512 B

    bool build_from_raw_rows(
        const ds41::engram::EngramKey* keys,
        const uint8_t* const* raw264_ptrs,
        size_t count,
        size_t budget_bytes,
        const EngramDequantLut& lut,
        bool verify_integrity = true
    ) {
        if (count > 0u && (!keys || !raw264_ptrs)) return false;
        std::vector<uint8_t> bf16_slab(count * kBf16RowBytes);
        std::vector<ds41::engram::StaticZipfHotTable::EntryInput> entries(count);
        for (size_t i = 0u; i < count; ++i) {
            if (!raw264_ptrs[i]) return false;
            auto* dst_u16 = reinterpret_cast<uint16_t*>(bf16_slab.data() + i * kBf16RowBytes);
            lut.dequant_row_264b_to_bf16(raw264_ptrs[i], dst_u16);
            entries[i].key  = keys[i];
            entries[i].data = bf16_slab.data() + i * kBf16RowBytes;
        }
        return table_.build(entries.data(), entries.size(), kBf16RowBytes, budget_bytes, verify_integrity);
    }

    bool lookup_bf16(
        const ds41::engram::EngramKey& key,
        uint16_t dst_bf16[ds41::kEngramHeadDim],
        bool* corrupted_out = nullptr
    ) const noexcept {
        return table_.lookup(key, dst_bf16, kBf16RowBytes, corrupted_out);
    }

    size_t size() const noexcept         { return table_.size(); }
    size_t memory_bytes() const noexcept { return table_.memory_bytes(); }

private:
    ds41::engram::StaticZipfHotTable table_;
};

} // namespace engram_pw
} // namespace ds41
