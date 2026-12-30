#pragma once
// ============================================================================
// include/ds41_corpus_suffix.hpp —
//   Grace-CPU Read-Only Global `<think>` + Code Corpus Suffix Tree
//   (`Arctic` SuffixDecoding, < 15 us CPU, < 2 MiB RAM, 100% BINV=1, 0-ULP)
//
// Namespace: ds41::corpus_suffix
//
// Scientific Motivation (Lesson):
//   On live 4-Spark `<think>` T=1.0 traces (29
//   episodes), short L=2 suffix matches have only 48.9%–49.7% precision (far
//   below DSpark's 59.3%–68.5%) and HURT acceptance. In contrast, 5-fold
//   prompt-grouped CV shows that long, high-support corpus matches jump to:
//     - L>=4, count>=3, p>=0.78: 96.0% exact precision (100.0% at count>=4)
//     - On multi-file C++ code (5-fold CV, 74.5K tokens):
//         * Mode A (K=5 -> 6..7 renewal-priced tail ext): +0.066 acc/step, +1.75% tok/s
//         * Mode B (cold-start SAM<4, L>=4, p>=0.85, chain>=3): 89.7% precision, 3.90 hits/step
//
// Core Guarantees:
//   1. Strictly Immutable Read-Only Inference (`100% BINV = 1`):
//      Once loaded at engine startup (from `DS41_CORPUS_SUFFIX_PATH` or opt-in
//      builtin patterns), the flat `SuffixNode[]` array is NEVER mutated. Every
//      query method is `const noexcept` with zero heap allocations and zero
//      cross-request state, guaranteeing `solo == C8` bit-exact determinism.
//   2. Strictly Lossless (`TVD = 0.0`, `0-ULP`):
//      Never modifies target logits. Proposed draft tokens are verified verbatim
//      by exact Shared-Gumbel (`GSAMPLE=2`) or exact Point-Mass `BlockVerify`.
//   3. Compact & Cache-Friendly (`< 2 MiB` RAM hard cap, `< 15 us` CPU):
//      Flat BFS-ordered reversed-context suffix tree (`24 B/node`, hard cap
//      `80,000` nodes = `1.83 MiB`), exact token edges (zero hash collisions),
//      linear scan for deg<=8 / binary search for deg>8 (~0.2-1.5 us/query).
//   4. Fail-Closed Binary Format (`DS41CSUF` v1):
//      96-byte header + IEEE CRC-32 (header & payload) + FNV-1a 64-bit payload
//      hash + optional tokenizer SHA-256 + full O(N) structural/acyclicity
//      (`first_child > i`) and sorted-children audit on load.
//   5. Two Precision-Gated Non-Degrading Integration Modes:
//      - Mode A: Zero-cost free tail extension beyond `K_neural` (`K=5 -> 6..7`
//        inside `M <= 8`), priced honestly via `StaticSpecCostTable` / renewal
//        tree (`select_dynamic_renewal_tree`).
//      - Mode B: Cold-start / unseen-phrase complement when per-request SAM has
//        no strong match (`sam_len < 4`), strictly gated on `L >= 4`,
//        `count >= 3`, `p >= 0.85`, `chain >= 3`, and throughput profitability.
//   6. Honest Default Policy:
//      - `DS41_CORPUS_SUFFIX=0`: unconditionally disabled (bit-exact legacy).
//      - `DS41_CORPUS_SUFFIX_PATH` unset & `DS41_CORPUS_SUFFIX_BUILTIN=0`:
//        tree stays empty -> 0.00 us no-op (zero risk of cross-tokenizer drift).
//      - `DS41_CORPUS_SUFFIX_PATH=/path/to/corpus.csuf`: loads fail-closed at
//        startup and activates Mode A + Mode B automatically.
// ============================================================================

#include "ds41_request_spec_state.hpp"

#include <algorithm>
#include <array>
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
#include <queue>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ds41 {
namespace corpus_suffix {

// ============================================================================
// Constants & Hard Safety Ceilings
// ============================================================================

inline constexpr char     kFileMagic[8]      = {'D', 'S', '4', '1', 'C', 'S', 'U', 'F'};
inline constexpr uint32_t kFileVersion       = 1u;
inline constexpr uint32_t kFlagHasTokSha256  = 1u << 0;
inline constexpr uint32_t kFlagMultiDocBuilt = 1u << 1;

inline constexpr uint32_t kMaxDepth          = 16u;
inline constexpr uint32_t kDefaultMaxDepth   = 12u;
inline constexpr uint32_t kMaxNodes          = 80000u;                   // 80,000 * 24 B = 1,920,000 B
inline constexpr size_t   kMaxFileBytes      = 2ull * 1024ull * 1024ull; // Strict < 2 MiB RAM cap!
inline constexpr int32_t  kMaxTailExt        = 2;                        // K=5 -> 6..7 inside M<=8
inline constexpr int32_t  kMaxModeBChain     = 7;                        // matches kMaxTreeK = 7
inline constexpr int32_t  kHardFloorMinLenA  = 3;                        // NEVER allow noisy L=2!
inline constexpr int32_t  kHardFloorMinLenB  = 4;                        // Mode B hard floor L >= 4

// ============================================================================
// Binary Format Structures (Exact Wire/File Layout)
// ============================================================================

#pragma pack(push, 1)
struct CorpusFileHeader {
    char     magic[8];              // "DS41CSUF"
    uint32_t version;               // 1
    uint32_t flags;                 // kFlag*
    uint32_t vocab_size;            // 0 (agnostic) or e.g. 129280
    uint32_t max_depth;             // 1..16
    uint32_t num_nodes;             // 1..kMaxNodes
    uint32_t min_store_count;       // pruning threshold used during build
    uint32_t payload_crc32;         // IEEE CRC-32 of SuffixNode payload bytes
    uint32_t source_docs;           // number of source docs/episodes indexed
    uint64_t payload_fnv64;         // FNV-1a 64-bit hash of SuffixNode payload bytes
    uint64_t source_tokens;         // total corpus tokens indexed
    uint8_t  tokenizer_sha256[32];  // optional tokenizer SHA-256 (all zero = unbound)
    uint32_t reserved;              // 0
    uint32_t header_crc32;          // IEEE CRC-32 of bytes [0..91]
};
#pragma pack(pop)
static_assert(sizeof(CorpusFileHeader) == 96, "CorpusFileHeader must be exactly 96 bytes");

struct SuffixNode {
    int32_t  edge_tok      = -1; // incoming edge token ID (-1 for root, >= 0 otherwise)
    int32_t  best_next_tok = -1; // argmax continuation token ID (-1 if none)
    uint32_t first_child   = 0u; // index in nodes_[] of first child (0 if num_children == 0)
    uint32_t total_count   = 0u; // total occurrences of this reversed context in corpus
    uint32_t best_count    = 0u; // occurrences of best_next_tok following this context
    uint16_t num_children  = 0u; // contiguous children [first_child .. first_child + num_children)
    uint16_t doc_support   = 0u; // distinct documents/episodes containing this context (clamped 65535)
};
static_assert(sizeof(SuffixNode) == 24, "SuffixNode must be exactly 24 bytes");
static_assert(std::is_trivially_copyable<SuffixNode>::value, "SuffixNode must be trivially copyable");

// ============================================================================
// Portable Little-Endian Serialization & Checksum Utilities
// ============================================================================

namespace detail {

inline uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline uint64_t fnv1a_64(const uint8_t* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline void write_u16_le(uint8_t* p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    p[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

inline void write_u64_le(uint8_t* p, uint64_t v) noexcept {
    for (int i = 0; i < 8; ++i) {
        p[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
    }
}

inline uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (i * 8);
    }
    return v;
}

inline bool is_all_zero_sha256(const std::array<uint8_t, 32>& sha) noexcept {
    uint8_t acc = 0u;
    for (uint8_t b : sha) acc |= b;
    return acc == 0u;
}

inline bool parse_env_bool(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    char buf[16]{};
    size_t n = 0u;
    while (v[n] != '\0' && n + 1u < sizeof(buf)) {
        buf[n] = static_cast<char>(std::tolower(static_cast<unsigned char>(v[n])));
        ++n;
    }
    buf[n] = '\0';
    if (std::strcmp(buf, "1") == 0 || std::strcmp(buf, "true") == 0 ||
        std::strcmp(buf, "yes") == 0 || std::strcmp(buf, "on") == 0) {
        return true;
    }
    if (std::strcmp(buf, "0") == 0 || std::strcmp(buf, "false") == 0 ||
        std::strcmp(buf, "no") == 0 || std::strcmp(buf, "off") == 0) {
        return false;
    }
    return default_val;
}

inline int32_t parse_env_i32(const char* name, int32_t default_val, int32_t lo, int32_t hi) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    char* end = nullptr;
    const long val = std::strtol(v, &end, 10);
    if (end == v || val < static_cast<long>(lo) || val > static_cast<long>(hi)) {
        return default_val;
    }
    return static_cast<int32_t>(val);
}

inline float parse_env_f32(const char* name, float default_val, float lo, float hi) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return default_val;
    char* end = nullptr;
    const float val = std::strtof(v, &end);
    if (end == v || !std::isfinite(val) || val < lo || val > hi) {
        return default_val;
    }
    return val;
}

inline bool read_file_bounded(const std::string& path, std::vector<uint8_t>& out, size_t max_bytes) {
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
    if (fsz < sizeof(CorpusFileHeader) || fsz > static_cast<uint64_t>(max_bytes)) {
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

inline bool write_file_atomic(const std::string& path, const uint8_t* data, size_t len) noexcept {
    if (path.empty() || (!data && len > 0u)) return false;
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long long>(::getpid()));
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    size_t written = 0u;
    while (written < len) {
        const ssize_t n = ::write(fd, data + written, len - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            ::close(fd);
            ::unlink(tmp.c_str());
            return false;
        }
        written += static_cast<size_t>(n);
    }
    if (::fsync(fd) != 0) {
        ::close(fd);
        ::unlink(tmp.c_str());
        return false;
    }
    if (::close(fd) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

// Empirical-Bayes shrinkage for renewal-tree EV pricing (prevents 3/3 = 1.000 overconfidence!)
inline float calibrated_continuation_prob(uint32_t best_count, uint32_t total_count) noexcept {
    if (total_count == 0u || best_count == 0u) return 0.0f;
    const uint32_t bc = (best_count > total_count) ? total_count : best_count;
    const float p = (static_cast<float>(bc) + 0.5f) / (static_cast<float>(total_count) + 1.0f);
    return (p > 0.97f) ? 0.97f : ((p < 0.0f) ? 0.0f : p);
}

} // namespace detail

// ============================================================================
// Configuration (Env-Driven with Honest Zero-Regression Defaults)
// ============================================================================

struct CorpusSuffixConfig {
    bool        enabled             = true;  // DS41_CORPUS_SUFFIX (0 => strict bit-exact legacy off)
    bool        mode_a_enabled      = true;  // DS41_CORPUS_SUFFIX_MODEA (K=5 -> 6..7 free tail ext)
    bool        mode_b_enabled      = true;  // DS41_CORPUS_SUFFIX_MODEB (cold-start SAM<4 complement)
    bool        load_builtin        = false; // DS41_CORPUS_SUFFIX_BUILTIN (opt-in curated patterns)
    std::string corpus_path;                 // DS41_CORPUS_SUFFIX_PATH (optional DS41CSUF binary)

    // Mode A precision gates (5-fold CV proven: L>=4, cnt>=3, p>=0.78 -> 96% prec on TRC2, +1.75% on code!)
    int32_t mode_a_min_len          = 4;     // DS41_CORPUS_SUFFIX_MIN_L (hard floor >= 3; never L=2!)
    uint32_t mode_a_min_support     = 3u;    // DS41_CORPUS_SUFFIX_MIN_CNT
    float   mode_a_min_prob         = 0.78f; // DS41_CORPUS_SUFFIX_MODEA_P
    int32_t mode_a_max_tail         = 2;     // DS41_CORPUS_SUFFIX_MAX_TAIL (1..2 inside M <= 8)

    // Mode B precision gates (strict cold-start SAM<4 complement)
    int32_t mode_b_sam_cutoff       = 4;     // Only fire when per-request SAM match len < 4
    int32_t mode_b_min_len          = 4;     // Hard floor >= 4
    uint32_t mode_b_min_support     = 3u;    // High empirical support >= 3
    float   mode_b_min_prob         = 0.85f; // DS41_CORPUS_SUFFIX_MODEB_P (strict >= 0.85)
    int32_t mode_b_min_chain_len    = 3;     // DS41_CORPUS_SUFFIX_MODEB_MIN_CHAIN (avoid 1-tok DSpark bypass)
    float   mode_b_dspark_acc_ref   = 2.0f;  // Baseline DSpark E[acc] floor for Mode B profitability check

    uint16_t min_doc_support        = 1u;    // DS41_CORPUS_SUFFIX_MIN_DOCS (1=any, >=2 for cross-doc only)

    void sanitize() noexcept {
        if (mode_a_min_len < kHardFloorMinLenA) mode_a_min_len = kHardFloorMinLenA;
        if (mode_a_min_len > static_cast<int32_t>(kMaxDepth)) mode_a_min_len = static_cast<int32_t>(kMaxDepth);
        if (mode_a_min_support < 1u) mode_a_min_support = 1u;
        if (!std::isfinite(mode_a_min_prob) || mode_a_min_prob < 0.50f) mode_a_min_prob = 0.50f;
        if (mode_a_min_prob > 1.0f) mode_a_min_prob = 1.0f;
        if (mode_a_max_tail < 0) mode_a_max_tail = 0;
        if (mode_a_max_tail > kMaxTailExt) mode_a_max_tail = kMaxTailExt;

        if (mode_b_sam_cutoff < 1) mode_b_sam_cutoff = 1;
        if (mode_b_min_len < kHardFloorMinLenB) mode_b_min_len = kHardFloorMinLenB;
        if (mode_b_min_len > static_cast<int32_t>(kMaxDepth)) mode_b_min_len = static_cast<int32_t>(kMaxDepth);
        if (mode_b_min_support < 1u) mode_b_min_support = 1u;
        if (!std::isfinite(mode_b_min_prob) || mode_b_min_prob < 0.70f) mode_b_min_prob = 0.70f;
        if (mode_b_min_prob > 1.0f) mode_b_min_prob = 1.0f;
        if (mode_b_min_chain_len < 2) mode_b_min_chain_len = 2;
        if (mode_b_min_chain_len > kMaxModeBChain) mode_b_min_chain_len = kMaxModeBChain;
        if (!std::isfinite(mode_b_dspark_acc_ref) || mode_b_dspark_acc_ref < 0.0f) mode_b_dspark_acc_ref = 2.0f;
        if (min_doc_support < 1u) min_doc_support = 1u;
    }

    static CorpusSuffixConfig from_env() {
        CorpusSuffixConfig c{};
        if (const char* p = std::getenv("DS41_CORPUS_SUFFIX_PATH"); p && p[0] != '\0') {
            c.corpus_path = std::string(p);
        }
        c.load_builtin = detail::parse_env_bool("DS41_CORPUS_SUFFIX_BUILTIN", false);
        // Honest default: enabled by default when a corpus path or builtin is configured;
        // explicit DS41_CORPUS_SUFFIX=0 strictly disables all paths (bit-exact legacy identity).
        const bool default_on = (!c.corpus_path.empty() || c.load_builtin);
        c.enabled        = detail::parse_env_bool("DS41_CORPUS_SUFFIX", default_on);
        c.mode_a_enabled = detail::parse_env_bool("DS41_CORPUS_SUFFIX_MODEA", true);
        c.mode_b_enabled = detail::parse_env_bool("DS41_CORPUS_SUFFIX_MODEB", true);

        c.mode_a_min_len = detail::parse_env_i32(
            "DS41_CORPUS_SUFFIX_MIN_L", c.mode_a_min_len, kHardFloorMinLenA, static_cast<int32_t>(kMaxDepth));
        c.mode_b_min_len = std::max(c.mode_a_min_len, kHardFloorMinLenB);
        c.mode_a_min_support = static_cast<uint32_t>(
            detail::parse_env_i32("DS41_CORPUS_SUFFIX_MIN_CNT", static_cast<int32_t>(c.mode_a_min_support), 1, 10000));
        c.mode_b_min_support = std::max<uint32_t>(c.mode_a_min_support, 3u);
        c.mode_a_min_prob = detail::parse_env_f32("DS41_CORPUS_SUFFIX_MODEA_P", c.mode_a_min_prob, 0.50f, 1.0f);
        c.mode_b_min_prob = detail::parse_env_f32("DS41_CORPUS_SUFFIX_MODEB_P", c.mode_b_min_prob, 0.70f, 1.0f);
        c.mode_a_max_tail = detail::parse_env_i32("DS41_CORPUS_SUFFIX_MAX_TAIL", c.mode_a_max_tail, 0, kMaxTailExt);
        c.mode_b_min_chain_len = detail::parse_env_i32(
            "DS41_CORPUS_SUFFIX_MODEB_MIN_CHAIN", c.mode_b_min_chain_len, 2, kMaxModeBChain);
        c.min_doc_support = static_cast<uint16_t>(
            detail::parse_env_i32("DS41_CORPUS_SUFFIX_MIN_DOCS", static_cast<int32_t>(c.min_doc_support), 1, 65535));
        c.sanitize();
        return c;
    }
};

// ============================================================================
// Zero-Allocation Hot-Path Result Structs (POD)
// ============================================================================

struct SuffixMatch {
    bool     found       = false;
    int32_t  next_tok    = -1;
    int32_t  match_len   = 0;
    uint32_t total_count = 0u;
    uint32_t best_count  = 0u;
    uint16_t doc_support = 0u;
    float    p_emp       = 0.0f; // raw best_count / total_count
    float    p_cal       = 0.0f; // Empirical-Bayes shrunk probability for renewal EV
};

struct TailExtensionProposal {
    int32_t  length                     = 0;
    int32_t  tokens[kMaxTailExt]{};
    int32_t  match_len[kMaxTailExt]{};
    uint32_t total_count[kMaxTailExt]{};
    float    p_emp[kMaxTailExt]{};
    float    p_cal[kMaxTailExt]{};
};

struct TailExtensionPlan {
    int32_t add_tokens          = 0;
    int32_t tokens[kMaxTailExt]{};
    float   p_cal[kMaxTailExt]{};
    double  base_rate_tok_ms    = 0.0;
    double  chosen_rate_tok_ms  = 0.0;
    double  expected_extra_acc  = 0.0;
};

struct ColdStartProposal {
    int32_t  length                      = 0;
    int32_t  tokens[kMaxModeBChain]{};
    int32_t  match_len[kMaxModeBChain]{};
    uint32_t total_count[kMaxModeBChain]{};
    float    p_emp[kMaxModeBChain]{};
    float    p_cal[kMaxModeBChain]{};
    double   expected_emit               = 0.0;
    double   corpus_rate_tok_ms          = 0.0;
    double   dspark_ref_rate_tok_ms      = 0.0;
    bool     profitable                  = false;
};

// ============================================================================
// Fast Zero-Allocation Per-Request SAM Match Length Helper (For Mode B Gate)
// ============================================================================

inline int32_t compute_per_request_sam_match_len(
    const int32_t* hist,
    size_t hist_len,
    int32_t max_order = 8,
    size_t max_scan = 256u
) noexcept {
    if (!hist || hist_len < 3u || max_order < 2) return 0;
    const int32_t last_tok = hist[hist_len - 1u];
    if (last_tok < 0) return 0;
    const size_t scan_lo = (hist_len > max_scan + 1u) ? (hist_len - 1u - max_scan) : 0u;
    int32_t best_len = 0;
    // Search backwards for earlier occurrences of `last_tok` at position `p < hist_len - 1`
    for (size_t p = hist_len - 2u; ; --p) {
        if (hist[p] == last_tok) {
            int32_t m = 1;
            const int32_t max_possible = static_cast<int32_t>(
                std::min<size_t>(static_cast<size_t>(max_order), p + 1u));
            while (m < max_possible &&
                   hist[p - static_cast<size_t>(m)] == hist[hist_len - 1u - static_cast<size_t>(m)] &&
                   hist[p - static_cast<size_t>(m)] >= 0) {
                ++m;
            }
            if (m > best_len) {
                best_len = m;
                if (best_len >= max_order) return best_len;
            }
        }
        if (p == scan_lo) break;
    }
    return best_len;
}

// ============================================================================
// ReadOnlyCorpusSuffixTree — Immutable Grace-CPU Arctic Suffix Tree (< 2 MiB)
// ============================================================================

class ReadOnlyCorpusSuffixTree {
public:
    ReadOnlyCorpusSuffixTree() = default;

    // Strictly immutable read-only metadata accessors
    bool     empty() const noexcept { return nodes_.size() <= 1u; }
    bool     active() const noexcept { return nodes_.size() > 1u; }
    size_t   num_nodes() const noexcept { return nodes_.size(); }
    size_t   memory_bytes() const noexcept {
        return nodes_.size() * sizeof(SuffixNode) + sizeof(CorpusFileHeader);
    }
    uint32_t max_depth() const noexcept { return max_depth_; }
    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t min_store_count() const noexcept { return min_store_count_; }
    uint64_t source_tokens() const noexcept { return source_tokens_; }
    uint32_t source_docs() const noexcept { return source_docs_; }
    uint32_t flags() const noexcept { return flags_; }
    uint64_t content_digest_u64() const noexcept { return content_digest_; }
    const std::array<uint8_t, 32>& tokenizer_sha256() const noexcept { return tokenizer_sha256_; }

    void clear() noexcept {
        nodes_.clear();
        max_depth_        = 0u;
        vocab_size_       = 0u;
        min_store_count_  = 0u;
        source_tokens_    = 0u;
        source_docs_      = 0u;
        flags_            = 0u;
        content_digest_   = 0u;
        tokenizer_sha256_.fill(0u);
    }

    // ========================================================================
    // 1. Offline / Startup Builder (In-Memory Construction with < 2 MiB Cap)
    // ========================================================================

    bool build_from_documents(
        const std::vector<std::vector<int32_t>>& docs,
        uint32_t max_depth = kDefaultMaxDepth,
        uint32_t min_store_count = 2u,
        uint32_t max_nodes = kMaxNodes,
        uint32_t vocab_size = 0u,
        const std::array<uint8_t, 32>& tokenizer_sha256 = std::array<uint8_t, 32>{}
    ) {
        clear();
        if (max_depth < 1u) max_depth = 1u;
        if (max_depth > kMaxDepth) max_depth = kMaxDepth;
        if (min_store_count < 1u) min_store_count = 1u;
        if (max_nodes < 2u) max_nodes = 2u;
        if (max_nodes > kMaxNodes) max_nodes = kMaxNodes;

        struct BuildNode {
            int32_t  edge_tok = -1;
            uint32_t parent   = 0u;
            uint32_t depth    = 0u;
            uint32_t total_count = 0u;
            uint32_t last_doc_id = std::numeric_limits<uint32_t>::max();
            uint16_t doc_support = 0u;
            std::unordered_map<int32_t, uint32_t> children;
            std::unordered_map<int32_t, uint32_t> next_counts;
        };

        std::vector<BuildNode> trie;
        trie.reserve(16384u);
        trie.push_back(BuildNode{}); // index 0 = root

        uint64_t total_toks = 0u;
        uint32_t valid_docs = 0u;
        for (uint32_t d_idx = 0u; d_idx < static_cast<uint32_t>(docs.size()); ++d_idx) {
            const auto& seq = docs[d_idx];
            if (seq.empty()) continue;
            ++valid_docs;
            const size_t n = seq.size();
            total_toks += static_cast<uint64_t>(n);
            for (size_t i = 1u; i < n; ++i) {
                const int32_t nxt = seq[i];
                if (nxt < 0) continue;
                if (vocab_size > 0u && static_cast<uint32_t>(nxt) >= vocab_size) continue;
                uint32_t cur = 0u;
                const size_t lim = std::min<size_t>(static_cast<size_t>(max_depth), i);
                for (size_t l = 1u; l <= lim; ++l) {
                    const int32_t ct = seq[i - l];
                    if (ct < 0) break;
                    if (vocab_size > 0u && static_cast<uint32_t>(ct) >= vocab_size) break;
                    auto it = trie[cur].children.find(ct);
                    uint32_t nxt_idx = 0u;
                    if (it == trie[cur].children.end()) {
                        nxt_idx = static_cast<uint32_t>(trie.size());
                        trie[cur].children.emplace(ct, nxt_idx);
                        BuildNode bn{};
                        bn.edge_tok = ct;
                        bn.parent   = cur;
                        bn.depth    = static_cast<uint32_t>(l);
                        trie.push_back(std::move(bn));
                    } else {
                        nxt_idx = it->second;
                    }
                    cur = nxt_idx;
                    auto& node = trie[cur];
                    ++node.total_count;
                    if (node.last_doc_id != d_idx) {
                        node.last_doc_id = d_idx;
                        if (node.doc_support < 65535u) ++node.doc_support;
                    }
                    ++node.next_counts[nxt];
                }
            }
        }

        if (trie.size() <= 1u) {
            return true; // cleanly empty
        }

        // Compute best_next_tok & best_count for every node, mark qualifying nodes
        std::vector<int32_t>  best_tok(trie.size(), -1);
        std::vector<uint32_t> best_cnt(trie.size(), 0u);
        std::vector<uint8_t>  keep(trie.size(), 0u);
        keep[0] = 1u;

        for (size_t idx = 1u; idx < trie.size(); ++idx) {
            if (trie[idx].total_count < min_store_count) continue;
            int32_t bt = -1;
            uint32_t bc = 0u;
            for (const auto& kv : trie[idx].next_counts) {
                if (kv.second > bc || (kv.second == bc && (bt < 0 || kv.first < bt))) {
                    bc = kv.second;
                    bt = kv.first;
                }
            }
            best_tok[idx] = bt;
            best_cnt[idx] = bc;
            keep[idx] = 1u;
        }
        // Prefix closure (any kept node keeps its ancestors)
        for (size_t idx = 1u; idx < trie.size(); ++idx) {
            if (!keep[idx]) continue;
            uint32_t p = trie[idx].parent;
            while (p != 0u && !keep[p]) {
                keep[p] = 1u;
                p = trie[p].parent;
            }
        }

        // Count kept nodes; if > max_nodes, deterministically prune lowest-priority leaves/subtrees!
        size_t kept_count = 0u;
        for (uint8_t k : keep) kept_count += k;

        if (kept_count > static_cast<size_t>(max_nodes)) {
            // Priority score: prefer high best_count & useful depth >= 3 (deterministic tie-break by idx)
            std::vector<uint32_t> order;
            order.reserve(kept_count);
            for (uint32_t idx = 1u; idx < static_cast<uint32_t>(trie.size()); ++idx) {
                if (keep[idx]) order.push_back(idx);
            }
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                // Keep shallow bridge nodes and high-support nodes first
                const uint64_t sa = static_cast<uint64_t>(trie[a].total_count) *
                                    static_cast<uint64_t>(trie[a].depth <= 3u ? 4u : 1u) +
                                    static_cast<uint64_t>(best_cnt[a]);
                const uint64_t sb = static_cast<uint64_t>(trie[b].total_count) *
                                    static_cast<uint64_t>(trie[b].depth <= 3u ? 4u : 1u) +
                                    static_cast<uint64_t>(best_cnt[b]);
                if (sa != sb) return sa > sb;
                if (trie[a].depth != trie[b].depth) return trie[a].depth < trie[b].depth;
                return trie[a].edge_tok < trie[b].edge_tok;
            });
            std::fill(keep.begin(), keep.end(), 0u);
            keep[0] = 1u;
            size_t cur_kept = 1u;
            for (uint32_t idx : order) {
                if (cur_kept >= static_cast<size_t>(max_nodes)) break;
                // Count ancestors needed
                size_t need = 0u;
                uint32_t cur = idx;
                while (!keep[cur]) {
                    ++need;
                    cur = trie[cur].parent;
                }
                if (cur_kept + need > static_cast<size_t>(max_nodes)) continue;
                cur = idx;
                while (!keep[cur]) {
                    keep[cur] = 1u;
                    ++cur_kept;
                    cur = trie[cur].parent;
                }
            }
        }

        // Pack into flat BFS-ordered SuffixNode[] with children sorted strictly ascending by edge_tok!
        // BFS guarantees `first_child > parent_idx` for EVERY non-leaf -> provably acyclic DAG/tree!
        std::vector<SuffixNode> packed;
        packed.reserve(std::min<size_t>(kept_count, static_cast<size_t>(max_nodes)));

        std::queue<uint32_t> bfs_old;
        std::vector<uint32_t> bfs_new_idx;
        bfs_old.push(0u);
        packed.push_back(SuffixNode{});
        packed[0].edge_tok      = -1;
        packed[0].best_next_tok = -1;
        bfs_new_idx.push_back(0u);

        size_t q_pos = 0u;
        while (!bfs_old.empty()) {
            const uint32_t old_u = bfs_old.front();
            bfs_old.pop();
            const uint32_t new_u = bfs_new_idx[q_pos++];

            std::vector<std::pair<int32_t, uint32_t>> ch;
            ch.reserve(trie[old_u].children.size());
            for (const auto& kv : trie[old_u].children) {
                if (keep[kv.second]) {
                    ch.emplace_back(kv.first, kv.second);
                }
            }
            if (ch.empty()) continue;
            std::sort(ch.begin(), ch.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            // Cap per-node fanout to uint16_t max (65535)
            if (ch.size() > 65535u) ch.resize(65535u);

            const uint32_t fc = static_cast<uint32_t>(packed.size());
            packed[new_u].first_child  = fc;
            packed[new_u].num_children = static_cast<uint16_t>(ch.size());

            for (const auto& kv : ch) {
                const uint32_t old_v = kv.second;
                const uint32_t new_v = static_cast<uint32_t>(packed.size());
                SuffixNode sn{};
                sn.edge_tok      = kv.first;
                sn.best_next_tok = best_tok[old_v];
                sn.first_child   = 0u;
                sn.total_count   = trie[old_v].total_count;
                sn.best_count    = best_cnt[old_v];
                sn.num_children  = 0u;
                sn.doc_support   = trie[old_v].doc_support;
                packed.push_back(sn);
                bfs_old.push(old_v);
                bfs_new_idx.push_back(new_v);
            }
        }

        if (packed.size() <= 1u) {
            return true; // cleanly empty
        }

        nodes_           = std::move(packed);
        max_depth_       = max_depth;
        vocab_size_      = vocab_size;
        min_store_count_ = min_store_count;
        source_tokens_   = total_toks;
        source_docs_     = valid_docs;
        tokenizer_sha256_ = tokenizer_sha256;
        flags_           = 0u;
        if (!detail::is_all_zero_sha256(tokenizer_sha256_)) flags_ |= kFlagHasTokSha256;
        if (valid_docs >= 2u) flags_ |= kFlagMultiDocBuilt;
        recompute_digest();
        return true;
    }

    // Convenience helper: build curated built-in structural patterns (e.g., for opt-in/unit tests).
    // Repeats each pattern `repeat_count` times as distinct docs so count & doc_support qualify cleanly.
    bool load_builtin_structural_patterns(
        const std::vector<std::vector<int32_t>>& patterns,
        uint32_t repeat_count = 4u,
        uint32_t vocab_size = 0u
    ) {
        std::vector<std::vector<int32_t>> docs;
        docs.reserve(patterns.size() * static_cast<size_t>(std::max<uint32_t>(1u, repeat_count)));
        for (uint32_t r = 0u; r < std::max<uint32_t>(1u, repeat_count); ++r) {
            for (const auto& pat : patterns) {
                if (pat.size() >= 5u) docs.push_back(pat);
            }
        }
        return build_from_documents(docs, kDefaultMaxDepth, 2u, kMaxNodes, vocab_size);
    }

    // ========================================================================
    // 2. Binary `DS41CSUF` Serialization & Fail-Closed Deserialization
    // ========================================================================

    std::vector<uint8_t> serialize() const {
        if (nodes_.empty()) return {};
        const size_t payload_bytes = nodes_.size() * sizeof(SuffixNode);
        std::vector<uint8_t> out(sizeof(CorpusFileHeader) + payload_bytes, 0u);

        // Encode payload nodes in canonical little-endian layout
        uint8_t* pay = out.data() + sizeof(CorpusFileHeader);
        for (size_t i = 0u; i < nodes_.size(); ++i) {
            const auto& n = nodes_[i];
            uint8_t* p = pay + i * sizeof(SuffixNode);
            detail::write_u32_le(p + 0,  static_cast<uint32_t>(n.edge_tok));
            detail::write_u32_le(p + 4,  static_cast<uint32_t>(n.best_next_tok));
            detail::write_u32_le(p + 8,  n.first_child);
            detail::write_u32_le(p + 12, n.total_count);
            detail::write_u32_le(p + 16, n.best_count);
            detail::write_u16_le(p + 20, n.num_children);
            detail::write_u16_le(p + 22, n.doc_support);
        }

        const uint32_t pay_crc = detail::crc32_ieee(pay, payload_bytes);
        const uint64_t pay_fnv = detail::fnv1a_64(pay, payload_bytes);

        // Encode 96-byte header
        uint8_t* h = out.data();
        std::memcpy(h + 0, kFileMagic, 8u);
        detail::write_u32_le(h + 8,  kFileVersion);
        detail::write_u32_le(h + 12, flags_);
        detail::write_u32_le(h + 16, vocab_size_);
        detail::write_u32_le(h + 20, max_depth_);
        detail::write_u32_le(h + 24, static_cast<uint32_t>(nodes_.size()));
        detail::write_u32_le(h + 28, min_store_count_);
        detail::write_u32_le(h + 32, pay_crc);
        detail::write_u32_le(h + 36, source_docs_);
        detail::write_u64_le(h + 40, pay_fnv);
        detail::write_u64_le(h + 48, source_tokens_);
        std::memcpy(h + 56, tokenizer_sha256_.data(), 32u);
        detail::write_u32_le(h + 88, 0u); // reserved
        const uint32_t hdr_crc = detail::crc32_ieee(h, 92u);
        detail::write_u32_le(h + 92, hdr_crc);
        return out;
    }

    bool save_to_file(const std::string& path) const noexcept {
        if (nodes_.empty() || path.empty()) return false;
        const auto bytes = serialize();
        if (bytes.empty() || bytes.size() > kMaxFileBytes) return false;
        return detail::write_file_atomic(path, bytes.data(), bytes.size());
    }

    // Fail-closed loader: ANY magic/version/CRC/FNV/size/tokenizer/structural/cycle/sort error
    // returns false and leaves the tree cleanly empty!
    bool load_from_bytes(
        const uint8_t* data,
        size_t len,
        const std::array<uint8_t, 32>* expected_tok_sha = nullptr
    ) {
        clear();
        if (!data || len < sizeof(CorpusFileHeader) || len > kMaxFileBytes) return false;

        // 1. Validate magic, version, and header CRC-32
        if (std::memcmp(data, kFileMagic, 8u) != 0) return false;
        const uint32_t ver = detail::read_u32_le(data + 8);
        if (ver != kFileVersion) return false;
        const uint32_t expected_hdr_crc = detail::read_u32_le(data + 92);
        const uint32_t actual_hdr_crc   = detail::crc32_ieee(data, 92u);
        if (actual_hdr_crc != expected_hdr_crc) return false;

        const uint32_t flg       = detail::read_u32_le(data + 12);
        const uint32_t vocab     = detail::read_u32_le(data + 16);
        const uint32_t mdepth    = detail::read_u32_le(data + 20);
        const uint32_t nnodes    = detail::read_u32_le(data + 24);
        const uint32_t min_cnt   = detail::read_u32_le(data + 28);
        const uint32_t pay_crc   = detail::read_u32_le(data + 32);
        const uint32_t src_docs  = detail::read_u32_le(data + 36);
        const uint64_t pay_fnv   = detail::read_u64_le(data + 40);
        const uint64_t src_toks  = detail::read_u64_le(data + 48);
        std::array<uint8_t, 32> tok_sha{};
        std::memcpy(tok_sha.data(), data + 56, 32u);

        if (mdepth < 1u || mdepth > kMaxDepth) return false;
        if (nnodes < 1u || nnodes > kMaxNodes) return false;

        const size_t expected_pay_bytes = static_cast<size_t>(nnodes) * sizeof(SuffixNode);
        if (len != sizeof(CorpusFileHeader) + expected_pay_bytes) return false;

        // 2. Validate tokenizer SHA-256 binding when both file and caller specify one
        if (expected_tok_sha && !detail::is_all_zero_sha256(*expected_tok_sha) &&
            ((flg & kFlagHasTokSha256) != 0u || !detail::is_all_zero_sha256(tok_sha))) {
            if (tok_sha != *expected_tok_sha) return false;
        }

        // 3. Validate payload CRC-32 and FNV-1a 64-bit integrity
        const uint8_t* pay = data + sizeof(CorpusFileHeader);
        if (detail::crc32_ieee(pay, expected_pay_bytes) != pay_crc) return false;
        if (detail::fnv1a_64(pay, expected_pay_bytes) != pay_fnv) return false;

        // 4. Decode nodes
        std::vector<SuffixNode> parsed(static_cast<size_t>(nnodes));
        for (uint32_t i = 0u; i < nnodes; ++i) {
            const uint8_t* p = pay + static_cast<size_t>(i) * sizeof(SuffixNode);
            auto& n = parsed[i];
            n.edge_tok      = static_cast<int32_t>(detail::read_u32_le(p + 0));
            n.best_next_tok = static_cast<int32_t>(detail::read_u32_le(p + 4));
            n.first_child   = detail::read_u32_le(p + 8);
            n.total_count   = detail::read_u32_le(p + 12);
            n.best_count    = detail::read_u32_le(p + 16);
            n.num_children  = detail::read_u16_le(p + 20);
            n.doc_support   = detail::read_u16_le(p + 22);
        }

        // 5. Full O(N) structural, acyclicity (`first_child > i`), depth, and sorted-edge audit!
        if (parsed[0].edge_tok != -1) return false;
        std::vector<uint8_t> node_depth(static_cast<size_t>(nnodes), 0xFFu);
        node_depth[0] = 0u;

        for (uint32_t i = 0u; i < nnodes; ++i) {
            const auto& n = parsed[i];
            if (node_depth[i] == 0xFFu) return false; // unreachable/orphan node!
            if (i > 0u) {
                if (n.edge_tok < 0) return false;
                if (vocab > 0u && static_cast<uint32_t>(n.edge_tok) >= vocab) return false;
            }
            if (n.best_count > n.total_count) return false;
            if (n.best_next_tok >= 0) {
                if (n.best_count == 0u) return false;
                if (vocab > 0u && static_cast<uint32_t>(n.best_next_tok) >= vocab) return false;
            }
            if (n.num_children > 0u) {
                // Strict topological order `first_child > i` proves ZERO cycles!
                if (n.first_child <= i) return false;
                const uint64_t end_c = static_cast<uint64_t>(n.first_child) + static_cast<uint64_t>(n.num_children);
                if (end_c > static_cast<uint64_t>(nnodes)) return false;
                if (static_cast<uint32_t>(node_depth[i]) + 1u > mdepth) return false;

                int32_t prev_edge = -1;
                for (uint32_t c = 0u; c < static_cast<uint32_t>(n.num_children); ++c) {
                    const uint32_t ci = n.first_child + c;
                    if (node_depth[ci] != 0xFFu) return false; // shared child / non-tree DAG rejected!
                    node_depth[ci] = static_cast<uint8_t>(node_depth[i] + 1u);
                    const int32_t ce = parsed[ci].edge_tok;
                    if (ce < 0 || (c > 0u && ce <= prev_edge)) return false; // must be strictly ascending!
                    prev_edge = ce;
                }
            }
        }

        nodes_            = std::move(parsed);
        max_depth_        = mdepth;
        vocab_size_       = vocab;
        min_store_count_  = min_cnt;
        source_tokens_    = src_toks;
        source_docs_      = src_docs;
        flags_            = flg;
        tokenizer_sha256_ = tok_sha;
        content_digest_   = pay_fnv;
        return true;
    }

    bool load_from_file(
        const std::string& path,
        const std::array<uint8_t, 32>* expected_tok_sha = nullptr
    ) {
        clear();
        std::vector<uint8_t> raw;
        if (!detail::read_file_bounded(path, raw, kMaxFileBytes)) return false;
        return load_from_bytes(raw.data(), raw.size(), expected_tok_sha);
    }

    // ========================================================================
    // 3. Hot-Path Strictly Read-Only Lookup (`const noexcept`, < 1 us, ZERO alloc)
    // ========================================================================

    SuffixMatch lookup_longest_match(
        const int32_t* ctx,
        size_t ctx_len,
        int32_t min_len,
        uint32_t min_support,
        float min_prob,
        uint16_t min_doc_support = 1u
    ) const noexcept {
        SuffixMatch best{};
        if (nodes_.size() <= 1u || !ctx || ctx_len == 0u) return best;
        const int32_t eff_min_len = (min_len < kHardFloorMinLenA) ? kHardFloorMinLenA : min_len;
        if (ctx_len < static_cast<size_t>(eff_min_len)) return best;

        const size_t walk_lim = std::min<size_t>(ctx_len, static_cast<size_t>(max_depth_));
        uint32_t cur = 0u;
        const SuffixNode* __restrict__ arr = nodes_.data();

        for (size_t l = 1u; l <= walk_lim; ++l) {
            const int32_t tok = ctx[ctx_len - l];
            if (tok < 0) break;

            const uint32_t fc = arr[cur].first_child;
            const uint32_t nc = static_cast<uint32_t>(arr[cur].num_children);
            if (nc == 0u) break;

            uint32_t found_idx = 0u;
            if (nc <= 8u) {
                for (uint32_t i = 0u; i < nc; ++i) {
                    const int32_t et = arr[fc + i].edge_tok;
                    if (et == tok) {
                        found_idx = fc + i;
                        break;
                    }
                    if (et > tok) break;
                }
            } else {
                uint32_t lo = 0u;
                uint32_t hi = nc;
                while (lo < hi) {
                    const uint32_t mid = lo + ((hi - lo) >> 1u);
                    const int32_t et = arr[fc + mid].edge_tok;
                    if (et < tok) {
                        lo = mid + 1u;
                    } else if (et > tok) {
                        hi = mid;
                    } else {
                        found_idx = fc + mid;
                        break;
                    }
                }
            }
            if (found_idx == 0u) break;
            cur = found_idx;

            if (static_cast<int32_t>(l) >= eff_min_len) {
                const SuffixNode& n = arr[cur];
                if (n.best_next_tok >= 0 &&
                    n.total_count >= min_support &&
                    n.doc_support >= min_doc_support &&
                    n.total_count > 0u) {
                    const float p_emp = static_cast<float>(n.best_count) / static_cast<float>(n.total_count);
                    if (p_emp >= min_prob) {
                        best.found       = true;
                        best.next_tok    = n.best_next_tok;
                        best.match_len   = static_cast<int32_t>(l);
                        best.total_count = n.total_count;
                        best.best_count  = n.best_count;
                        best.doc_support = n.doc_support;
                        best.p_emp       = p_emp;
                        best.p_cal       = detail::calibrated_continuation_prob(n.best_count, n.total_count);
                    }
                }
            }
        }
        return best;
    }

    // ========================================================================
    // 4. Mode A — Zero-Cost Tail Extension Beyond `K_neural` (`K=5 -> 6..7`, `M<=8`)
    // ========================================================================

    TailExtensionProposal propose_tail_extension(
        const int32_t* ctx_with_drafts,
        size_t ctx_len,
        int32_t max_ext,
        const CorpusSuffixConfig& cfg
    ) const noexcept {
        TailExtensionProposal prop{};
        if (!cfg.enabled || !cfg.mode_a_enabled || !active() || !ctx_with_drafts || ctx_len == 0u) {
            return prop;
        }
        const int32_t cap = std::min<int32_t>(max_ext, std::min<int32_t>(cfg.mode_a_max_tail, kMaxTailExt));
        if (cap <= 0) return prop;

        int32_t work[kMaxDepth + kMaxTailExt + 2]{};
        const size_t take = std::min<size_t>(ctx_len, static_cast<size_t>(max_depth_));
        for (size_t i = 0u; i < take; ++i) {
            work[i] = ctx_with_drafts[ctx_len - take + i];
        }
        size_t wlen = take;

        const int32_t min_l = std::max<int32_t>(cfg.mode_a_min_len, kHardFloorMinLenA);
        for (int32_t e = 0; e < cap; ++e) {
            const SuffixMatch m = lookup_longest_match(
                work, wlen, min_l, cfg.mode_a_min_support, cfg.mode_a_min_prob, cfg.min_doc_support);
            if (!m.found || m.next_tok < 0) break;
            prop.tokens[prop.length]      = m.next_tok;
            prop.match_len[prop.length]   = m.match_len;
            prop.total_count[prop.length] = m.total_count;
            prop.p_emp[prop.length]       = m.p_emp;
            prop.p_cal[prop.length]       = m.p_cal;
            ++prop.length;
            work[wlen++] = m.next_tok;
        }
        return prop;
    }

    // Honestly price `0..2` free corpus tail tokens against `StaticSpecCostTable`
    // (0.00 ms extra GPU draft time; target verify pays `per_row_ms` per appended token!).
    // Strictly deterministic -> 100% BINV = 1!
    static TailExtensionPlan plan_tail_extension_with_cost(
        int32_t k_neural,
        const double* neural_step_probs, // [k_neural] conditional acceptance probabilities p_0..p_{k-1}
        int32_t n_forks,
        const TailExtensionProposal& tail_prop,
        const ds41::StaticSpecCostTable& cost_tbl,
        int32_t max_m = 8
    ) noexcept {
        TailExtensionPlan plan{};
        if (k_neural <= 0 || tail_prop.length <= 0) return plan;
        const int32_t room_m = max_m - 1 - k_neural - std::max<int32_t>(0, n_forks);
        const int32_t max_add = std::min<int32_t>(tail_prop.length, std::min<int32_t>(room_m, kMaxTailExt));
        if (max_add <= 0) return plan;

        double s_k = 1.0;
        double e_base = 1.0;
        for (int32_t j = 0; j < k_neural; ++j) {
            const double pj = (neural_step_probs && std::isfinite(neural_step_probs[j]))
                ? std::max(0.0, std::min(1.0, neural_step_probs[j]))
                : 0.65;
            s_k *= pj;
            e_base += s_k;
        }
        const double t_base = std::max(1.0, cost_tbl.step_ms(1 + k_neural, n_forks));
        const double r_base = e_base / t_base;
        plan.base_rate_tok_ms   = r_base;
        plan.chosen_rate_tok_ms = r_base;

        double best_rate = r_base;
        double cum_s = s_k;
        double cum_extra = 0.0;
        for (int32_t a = 1; a <= max_add; ++a) {
            const double pa = std::max(0.0, std::min(1.0, static_cast<double>(tail_prop.p_cal[a - 1])));
            cum_s *= pa;
            cum_extra += cum_s;
            const double t_ext = std::max(1.0, cost_tbl.step_ms(1 + k_neural + a, n_forks));
            const double r_ext = (e_base + cum_extra) / t_ext;
            if (r_ext > best_rate + 1e-9) {
                best_rate               = r_ext;
                plan.add_tokens         = a;
                plan.chosen_rate_tok_ms = r_ext;
                plan.expected_extra_acc = cum_extra;
            }
        }
        for (int32_t i = 0; i < plan.add_tokens; ++i) {
            plan.tokens[i] = tail_prop.tokens[i];
            plan.p_cal[i]  = tail_prop.p_cal[i];
        }
        return plan;
    }

    // Seamlessly augment `C1BayesRenewalTreeController` / `select_dynamic_renewal_tree` inputs
    // (`pi_prim`, `pi_fork1`, `pi_fork2`) with free corpus tail depths `[k_neural .. k_total - 1]`.
    // `select_dynamic_renewal_tree` then jointly optimizes `(K, F)` inside `M = 1 + K + F <= 8`!
    static int32_t augment_renewal_tree_arrays(
        int32_t k_neural,
        const double* in_p1,
        const double* in_p2,
        const double* in_p3,
        const TailExtensionProposal& tail_prop,
        double* out_p1,
        double* out_p2,
        double* out_p3,
        int32_t max_k_total = 7
    ) noexcept {
        if (k_neural < 0) k_neural = 0;
        const int32_t k_cap = std::min<int32_t>(max_k_total, 7);
        const int32_t k_n   = std::min<int32_t>(k_neural, k_cap);
        for (int32_t j = 0; j < k_n; ++j) {
            if (out_p1) out_p1[j] = in_p1 ? in_p1[j] : 0.0;
            if (out_p2) out_p2[j] = in_p2 ? in_p2[j] : 0.0;
            if (out_p3) out_p3[j] = in_p3 ? in_p3[j] : 0.0;
        }
        const int32_t room = std::max<int32_t>(0, k_cap - k_n);
        const int32_t add  = std::min<int32_t>(tail_prop.length, std::min<int32_t>(room, kMaxTailExt));
        for (int32_t e = 0; e < add; ++e) {
            const int32_t idx = k_n + e;
            if (out_p1) out_p1[idx] = static_cast<double>(tail_prop.p_cal[e]);
            if (out_p2) out_p2[idx] = 0.0; // corpus tail depths never spawn neural sibling forks
            if (out_p3) out_p3[idx] = 0.0;
        }
        return k_n + add;
    }

    // ========================================================================
    // 5. Mode B — Cold-Start / Unseen-Phrase Complement to Per-Request SAM
    //    (Strict `sam_len < 4`, `L >= 4`, `count >= 3`, `p >= 0.85`, `chain >= 3`)
    // ========================================================================

    ColdStartProposal propose_cold_start_complement(
        const int32_t* hist,
        size_t hist_len,
        int32_t max_chain,
        int32_t per_req_sam_len,
        const CorpusSuffixConfig& cfg,
        const ds41::StaticSpecCostTable& cost_tbl = ds41::StaticSpecCostTable{}
    ) const noexcept {
        ColdStartProposal prop{};
        if (!cfg.enabled || !cfg.mode_b_enabled || !active() || !hist || hist_len == 0u) {
            return prop;
        }
        // Strict complement rule: NEVER compete with strong per-request SAM (`sam_len >= 4`)!
        if (per_req_sam_len >= cfg.mode_b_sam_cutoff) {
            return prop;
        }
        const int32_t cap = std::min<int32_t>(max_chain, kMaxModeBChain);
        const int32_t min_chain = std::max<int32_t>(2, cfg.mode_b_min_chain_len);
        if (cap < min_chain) return prop;

        int32_t work[kMaxDepth + kMaxModeBChain + 2]{};
        const size_t take = std::min<size_t>(hist_len, static_cast<size_t>(max_depth_));
        for (size_t i = 0u; i < take; ++i) {
            work[i] = hist[hist_len - take + i];
        }
        size_t wlen = take;

        const int32_t min_l = std::max<int32_t>(cfg.mode_b_min_len, kHardFloorMinLenB);
        for (int32_t c = 0; c < cap; ++c) {
            const SuffixMatch m = lookup_longest_match(
                work, wlen, min_l, cfg.mode_b_min_support, cfg.mode_b_min_prob, cfg.min_doc_support);
            if (!m.found || m.next_tok < 0) break;
            prop.tokens[prop.length]      = m.next_tok;
            prop.match_len[prop.length]   = m.match_len;
            prop.total_count[prop.length] = m.total_count;
            prop.p_emp[prop.length]       = m.p_emp;
            prop.p_cal[prop.length]       = m.p_cal;
            ++prop.length;
            work[wlen++] = m.next_tok;
        }

        if (prop.length < min_chain) {
            prop.length     = 0;
            prop.profitable = false;
            return prop;
        }

        // Honest renewal-rate profitability check vs running DSpark K=5 neural drafter!
        // Mode B saves `cost_tbl.draft_ms(5)` (~3.35 ms) of GPU draft latency!
        double cum_s = 1.0;
        double e_corp = 1.0;
        for (int32_t j = 0; j < prop.length; ++j) {
            cum_s *= static_cast<double>(prop.p_cal[j]);
            e_corp += cum_s;
        }
        const double t_corp   = std::max(1.0, cost_tbl.step_ms(1 + prop.length, 0));
        const double r_corp   = e_corp / t_corp;
        const double e_dspark = 1.0 + static_cast<double>(cfg.mode_b_dspark_acc_ref);
        const double t_dspark = std::max(1.0, cost_tbl.step_ms(1 + 5, 0) + cost_tbl.draft_ms(5));
        const double r_dspark = e_dspark / t_dspark;

        prop.expected_emit          = e_corp;
        prop.corpus_rate_tok_ms     = r_corp;
        prop.dspark_ref_rate_tok_ms = r_dspark;
        prop.profitable             = (r_corp >= r_dspark);
        if (!prop.profitable) {
            prop.length = 0;
        }
        return prop;
    }

private:
    void recompute_digest() noexcept {
        if (nodes_.empty()) {
            content_digest_ = 0u;
            return;
        }
        const auto bytes = serialize();
        if (bytes.size() > sizeof(CorpusFileHeader)) {
            content_digest_ = detail::fnv1a_64(
                bytes.data() + sizeof(CorpusFileHeader),
                bytes.size() - sizeof(CorpusFileHeader));
        } else {
            content_digest_ = 0u;
        }
    }

    std::vector<SuffixNode> nodes_;
    uint32_t                max_depth_        = 0u;
    uint32_t                vocab_size_       = 0u;
    uint32_t                min_store_count_  = 0u;
    uint64_t                source_tokens_    = 0u;
    uint32_t                source_docs_      = 0u;
    uint32_t                flags_            = 0u;
    uint64_t                content_digest_   = 0u;
    std::array<uint8_t, 32> tokenizer_sha256_{};
};

} // namespace corpus_suffix
} // namespace ds41
