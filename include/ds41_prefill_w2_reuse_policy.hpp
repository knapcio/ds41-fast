#pragma once

#include "ds41_config.h"
#include <cstdlib>
#include <cstring>

namespace ds41::p37b {

inline bool enabled(const char* name, bool fallback = false) noexcept {
    const char* s = std::getenv(name);
    return s && *s ? std::atoi(s) != 0 : fallback;
}

inline bool reuse_w2_weights() noexcept {
    static const bool on = enabled("DS41_W2_P24A_WEIGHT_REUSE", true);
    return on;
}

// GB10: M32/M64 tails help sparse CED experts, but slow the M=16384
// encoder. Keep the two schedules independently switchable.
inline int sized_w1w3_override() noexcept {
    static const int forced = [] {
        const char* s = std::getenv("DS41_W1W3_P24D_SIZED");
        return s && *s ? int(std::atoi(s) != 0) : -1;
    }();
    return forced;
}

inline bool sized_w1w3() noexcept {
    return sized_w1w3_override() > 0;
}

inline bool ced_sized_w1w3() noexcept {
    static const bool on = enabled("DS41_CED_W1W3_P24D_SIZED", true);
    return on;
}

#ifdef __CUDACC__
#define DS41_P37B_HD __host__ __device__
#else
#define DS41_P37B_HD
#endif

// P13C's mapped kernel has exactly 16 rows. The rest of the CED sparse
// bucket belongs to M32. A negative cutoff denotes ordinary encoder work.
DS41_P37B_HD constexpr int p13_rows(int cutoff) noexcept {
    return cutoff < 0 ? 0 : cutoff < 16 ? cutoff : 16;
}

DS41_P37B_HD constexpr int m32_rows(int cutoff) noexcept {
    return cutoff < 0 || cutoff > 32 ? 32 : cutoff;
}

DS41_P37B_HD constexpr int tail_tile(int rows, int cutoff) noexcept {
    if (rows <= p13_rows(cutoff)) return 0;
    const int tail = (rows - 1) % 96 + 1;
    return tail <= m32_rows(cutoff) ? 32 : tail <= 64 ? 64 : 96;
}

// Bound each compact queue independently by the M * top-k routed rows.
// Each M96 item covers >=65 rows. Each M64/M32 tail belongs to a distinct
// expert with >m32_rows / >p13_rows total rows, even after full M96 tiles.
constexpr int ced_grid_blocks(int m, int n_tiles, int tile, int cutoff, int limit) noexcept {
    if (cutoff < 0) return limit;
    if (tile == 32 && cutoff == 0) return 0;
    const int min_rows = tile == 96 ? 65 : 1 + (tile == 64 ? m32_rows(cutoff) : p13_rows(cutoff));
    const int blocks = (m * kTopK / min_rows) * n_tiles;
    return blocks < limit ? blocks : limit;
}

// One tail per expert and N tile per queue, plus one count word in
// a spare work item. The M96 queue stays at the original base.
constexpr int tail_stride(int n) noexcept { return kNumRoutedExperts * n + 1; }
constexpr int queue_capacity(int main_limit, int n) noexcept {
    return main_limit + 2 * tail_stride(n);
}

struct SwaSpan { int first, count; };
constexpr SwaSpan swa_span(int first_query, int queries) noexcept {
    const int start = first_query >= kSwaWindow ? first_query - (kSwaWindow - 1) : 0;
    return {start, queries > 0 ? first_query + queries - start : 0};
}

#undef DS41_P37B_HD
} // namespace ds41::p37b

// Pure host-side CQSP-64 environment parsers shared by runtime kernels and
// linked GPU test binaries (avoids pulling CUDA kernel definitions from
// `ds41_prefill_cqsp64_enc.cuh` into TUs linking `ds41_tp4_runtime.o`).
namespace ds41::prefill_cqsp64 {

inline int parse_prefill_cqsp64_qtiled_env(const char* v) noexcept {
    if (!v || !*v) return 1; // Pass 18D: Default ON (silicon-proven faster, 0-ULP exact!)
    return std::atoi(v);
}

inline int env_prefill_cqsp64_qtiled_mode() noexcept {
    static const int s_mode = parse_prefill_cqsp64_qtiled_env(std::getenv("DS41_PREFILL_CQSP64_QTILED"));
    return s_mode;
}

// DS41_PREFILL_FA_FAST_START (default 3): HalfRegQ kernels that load KV tile 0 while Q is still in
// flight and prefetch the next Q into L2. 1 = layers 0 and 1, which have only the window. 2 = layers
// 2-19 (window and CSA2) as well. 3 = as 2, with one query per CTA instead of four in layers 2-19.
// Output bytes are the same in every mode, so ranks need not agree. "0" or anything else is off.
inline int parse_prefill_fa_fast_start_env(const char* v) noexcept {
    if (!v || !*v) return 3;
    return v[0] >= '1' && v[0] <= '3' && v[1] == '\0' ? v[0] - '0' : 0;
}
inline constexpr bool prefill_fa_fast_start_applies(int mode, bool csa2) noexcept { return mode >= (csa2 ? 2 : 1); }

inline int env_prefill_fa_fast_start() noexcept {
    static const int mode = parse_prefill_fa_fast_start_env(std::getenv("DS41_PREFILL_FA_FAST_START"));
    return mode;
}

inline bool parse_cqsp64_all_chunks_env(const char* v) noexcept {
    // Default ON: unset, empty, or "1" enable all-chunks HalfRegQQ4; "0" or malformed disable.
    return !v || !*v || std::strcmp(v, "1") == 0;
}

inline bool env_cqsp64_all_chunks() noexcept {
    static const bool enabled = parse_cqsp64_all_chunks_env(
        std::getenv("DS41_PREFILL_CQSP64_ALL_CHUNKS"));
    return enabled;
}

inline constexpr uint64_t fold_cqsp64_all_chunks_startup_digest(
    uint64_t h,
    bool all_chunks
) noexcept {
    const uint64_t tag = (0x43514143ULL << 32) | (all_chunks ? 1ULL : 0ULL); // "CQAC"
    for (unsigned i = 0u; i < 8u; ++i) {
        h ^= (tag >> (i * 8u)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool env_cqsp64_swa_bf16_reuse() noexcept {
    static const bool reuse = p37b::enabled("DS41_CQSP64_SWA_BF16_REUSE");
    return reuse;
}

} // namespace ds41::prefill_cqsp64
