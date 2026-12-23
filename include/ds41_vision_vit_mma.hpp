#pragma once
// ============================================================================
// include/ds41_vision_vit_mma.hpp: switch and tiling of the tensor-core ViT
// attention kernel (DS41_VISION_VIT_MMA=1, vit_attn_mma_d64_kernel in
// vision/ds41_vision_kernels.cu).
//
// Zero-CUDA header (host-testable on macOS and Linux). Nothing here depends on
// the number of ranks: rank-0 vision, DS41_VISION_DP and DS41_VISION_TP launch
// the same kernel, TP with its 4 local heads instead of 16.
//
// One thread block computes kQueryTile query rows of one head against all keys,
// kKeyTile keys at a time. A launch covers the query rows [begin, end) and
// writes no other row. A row does not depend on the launch that computes it, so
// an encode cut into several launches gives the bytes of one launch.
// ============================================================================

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

namespace ds41::vision_vit_mma {

inline constexpr uint32_t kQueryTile = 128u; // 4 warps x 32 rows
inline constexpr uint32_t kKeyTile   = 64u;

// Default ON (unset, empty, or "1" enable; "0" or anything else disables).
inline bool enabled_from_str(const char* val) noexcept { return val == nullptr || val[0] == '\0' || std::strcmp(val, "1") == 0; }
inline bool env_enabled() noexcept { return enabled_from_str(std::getenv("DS41_VISION_VIT_MMA")); }

struct QueryRange {
    uint32_t begin = 0u;
    uint32_t end   = 0u;
    constexpr uint32_t rows() const noexcept { return end > begin ? end - begin : 0u; }
};

inline constexpr uint32_t ceil_div(uint32_t n, uint32_t d) noexcept { return n / d + (n % d != 0u ? 1u : 0u); }

// Launch grid of one query range: query_blocks x heads thread blocks.
struct Tiling {
    uint32_t query_blocks = 0u; // the last one may hold fewer than kQueryTile rows
    uint32_t heads        = 0u;
};

// False for a range that is empty, reversed or past the sequence. `out` is then unchanged.
inline constexpr bool make_tiling(uint32_t seq_len, uint32_t heads, QueryRange q, Tiling& out) noexcept {
    if (heads == 0u || q.begin >= q.end || q.end > seq_len) return false;
    out.query_blocks = ceil_div(q.rows(), kQueryTile);
    out.heads        = heads;
    return true;
}

// Cuts [0, seq_len) into launches of about rows_per_slice query rows. The size is rounded up to whole query
// tiles: any other cut leaves part of a thread block idle in every slice.
struct SlicePlan {
    uint32_t seq_len = 0u;
    uint32_t rows    = kQueryTile;
    constexpr SlicePlan(uint32_t seq_len_, uint32_t rows_per_slice) noexcept : seq_len(seq_len_) {
        const uint32_t want = rows_per_slice < seq_len_ ? rows_per_slice : seq_len_;
        const uint32_t tiles = ceil_div(want, kQueryTile);
        rows = (tiles != 0u ? tiles : 1u) * kQueryTile;
    }
    constexpr uint32_t count() const noexcept { return ceil_div(seq_len, rows); }
    constexpr QueryRange slice(uint32_t i) const noexcept {
        if (i >= count()) return {seq_len, seq_len};
        const uint32_t b = i * rows;
        return {b, seq_len - b < rows ? seq_len : b + rows};
    }
};

// Startup agreement: unchanged while off, so existing clusters keep their digest. All ranks need the same value,
// because the features of an image must not depend on the rank that encodes it. The digit is the revision of the
// kernel's arithmetic.
inline uint64_t fold_startup_agreement(uint64_t digest, bool active) noexcept {
    if (!active) return digest;
    for (const uint8_t b : {uint8_t('V'), uint8_t('M'), uint8_t('A'), uint8_t('1')}) {
        digest = (digest ^ b) * 1099511628211ULL;
    }
    return digest;
}

} // namespace ds41::vision_vit_mma
