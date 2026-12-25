#pragma once

// ============================================================================
// include/ds41_packed_bf16.hpp — Exact 12-Bit Lossless Packed BF16 (0-ULP!)
//
// Attribution / Credit:
//   Technique originated by Christopher Owen (`spark-ds41f` `packed_bf16.py`,
//   Apache-2.0).
//
// Exact Bit Representation (2 BF16 values -> 3 bytes = -25% storage/BW):
//   Each BF16 `uint16_t x` has `[sign:1 | exp:8 | mant:7]`:
//     - `sm = ((x >> 8) & 0x80u) | (x & 0x7Fu)`  (8 bits: sign + 7-bit mantissa)
//     - `exp = (x >> 7) & 0xFFu`                 (8-bit biased exponent)
//   Per row, store 1-byte `base_exp`:
//     - Strict 16-Exponent Window mode (`Window16Strict`):
//         Every element MUST satisfy `base_exp <= exp <= base_exp + 15` (delta in 0..15).
//         Packs 2 BF16 values into 3 bytes: `[sm0, sm1, delta0 | (delta1 << 4)]`.
//         If ANY weight falls outside the 16-value exponent window, FAILS CLOSED!
//     - Exact 16-Bit Escape mode (`Window15PlusEscape`):
//         Optimal `base_exp` covers `[base_exp .. base_exp + 14]` (delta in 0..14);
//         delta == 15 (`0xF`) escapes to a sorted per-row exact `uint16_t` list
//         (handling exact `0.0` or rare exponent outliers with 100% 0-ULP identity!).
//         Fails closed if exception rate exceeds `max_exception_frac`.
//
// TP=2 Impact (DeepSeek-V4.1-Flash-1214, `V_local=64,640`, `H=5,120`):
//   - `lm_head`:      631.25 MiB -> 473.44 MiB (-157.81 MiB, -25% BW!)
//   - `embed_tokens`: 631.25 MiB -> 473.44 MiB (-157.81 MiB)
//   - KV compressor:  ~160 MiB   -> ~120 MiB   (-40 MiB)
//   - Total reclaimed per Spark at W=2: ~316–356 MiB, 0-ULP bit-identical!
// ============================================================================

#define DS41_PACKED_BF16_HPP_INCLUDED 1

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__CUDACC__)
#define DS41_PBF16_HD __host__ __device__ __forceinline__
#else
#define DS41_PBF16_HD inline
#endif

namespace ds41::packed_bf16 {

inline constexpr uint8_t  kEscapeDelta              = 0x0Fu; // 15 = exact 16-bit escape sentinel in escape mode
inline constexpr uint32_t kStrictWindowSpan         = 16u;   // delta in [0..15]
inline constexpr uint32_t kEscapeWindowSpan         = 15u;   // delta in [0..14], 15 = escape
inline constexpr uint64_t kTp2LmHeadReclaimMiB      = 158ULL;
inline constexpr uint64_t kTp2EmbedReclaimMiB       = 158ULL;
inline constexpr uint64_t kTp2KvCompReclaimMiB      = 40ULL;
inline constexpr uint64_t kTp2TotalReclaimMiB       = 356ULL; // 316 MiB (head+embed) .. 356 MiB (+comp)
inline constexpr uint32_t kPackedBf16VirtualDType   = 0x12BFu;

enum class PackMode : uint8_t {
    // 16-value exponent window `[base .. base + 15]`, zero exceptions; fails closed if > 16 span.
    Window16Strict     = 0u,
    // 15-value exponent window `[base .. base + 14]` + delta=15 exact 16-bit exception list.
    Window15PlusEscape = 1u,
};

enum class PackStatus : uint8_t {
    Ok                    = 0u,
    InvalidDimensions     = 1u,
    ExponentRangeExceeded = 2u,
    TooManyExceptions     = 3u,
    RoundTripMismatch     = 4u,
};

struct PackOptions {
    PackMode mode               = PackMode::Window16Strict;
    double   max_exception_frac = 0.02; // Fail closed in escape mode if > 2% weights escape
};

inline bool resolve_packed_bf16_enabled(const char* env_override) noexcept {
    if (!env_override || env_override[0] == '\0') return false;
    return std::strcmp(env_override, "1") == 0 ||
           std::strcmp(env_override, "true") == 0 ||
           std::strcmp(env_override, "TRUE") == 0 ||
           std::strcmp(env_override, "on") == 0;
}

inline bool env_packed_bf16_enabled() noexcept {
    return resolve_packed_bf16_enabled(std::getenv("DS41_PACKED_BF16"));
}

// ============================================================================
// Core Scalar & Vector Bit-Exact Pack / Unpack Primitives (`__host__ __device__`)
// ============================================================================

DS41_PBF16_HD uint8_t bf16_extract_sm(uint16_t bits) noexcept {
    return static_cast<uint8_t>(((bits >> 8u) & 0x80u) | (bits & 0x7Fu));
}

DS41_PBF16_HD uint8_t bf16_extract_exp(uint16_t bits) noexcept {
    return static_cast<uint8_t>((bits >> 7u) & 0xFFu);
}

// Reconstructs exact 16-bit IEEE BF16 from 8-bit (sign|mant7), 4-bit delta, and 8-bit base_exp.
DS41_PBF16_HD uint16_t unpack_bf16_u16(uint8_t sm, uint8_t delta4, uint8_t base_exp) noexcept {
    const uint32_t sign = static_cast<uint32_t>(sm & 0x80u) << 8u;
    const uint32_t exp  = static_cast<uint32_t>(static_cast<uint8_t>(base_exp + delta4)) << 7u;
    const uint32_t mant = static_cast<uint32_t>(sm & 0x7Fu);
    return static_cast<uint16_t>(sign | exp | mant);
}

// Packs 2 BF16 values into 3 bytes (assumes caller validated deltas in [0..15]).
DS41_PBF16_HD void pack_bf16_pair_3b(
    uint16_t x0,
    uint16_t x1,
    uint8_t base_exp,
    uint8_t out3[3]
) noexcept {
    const uint8_t d0 = static_cast<uint8_t>(bf16_extract_exp(x0) - base_exp);
    const uint8_t d1 = static_cast<uint8_t>(bf16_extract_exp(x1) - base_exp);
    out3[0] = bf16_extract_sm(x0);
    out3[1] = bf16_extract_sm(x1);
    out3[2] = static_cast<uint8_t>((d0 & 0x0Fu) | ((d1 & 0x0Fu) << 4u));
}

// Unpacks 2 BF16 values from 3 bytes into a packed bf16x2 uint32 (`lo16=x0`, `hi16=x1`).
DS41_PBF16_HD uint32_t unpack_bf16_pair_u32(
    uint8_t b0,
    uint8_t b1,
    uint8_t b2,
    uint8_t base_exp
) noexcept {
    const uint16_t x0 = unpack_bf16_u16(b0, static_cast<uint8_t>(b2 & 0x0Fu), base_exp);
    const uint16_t x1 = unpack_bf16_u16(b1, static_cast<uint8_t>(b2 >> 4u), base_exp);
    return static_cast<uint32_t>(x0) | (static_cast<uint32_t>(x1) << 16u);
}

// Fast vectorized unpack of 8 consecutive BF16s from 3 aligned `uint32_t` words (12 bytes)
// into 4 packed `bf16x2` `uint32_t` words (`uint4` layout for Tensor-Core LM head!).
DS41_PBF16_HD void unpack_bf16x8_words(
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint8_t base_exp,
    uint32_t out4[4]
) noexcept {
    const uint8_t b0  = static_cast<uint8_t>(w0 & 0xFFu);
    const uint8_t b1  = static_cast<uint8_t>((w0 >> 8u) & 0xFFu);
    const uint8_t b2  = static_cast<uint8_t>((w0 >> 16u) & 0xFFu);
    const uint8_t b3  = static_cast<uint8_t>((w0 >> 24u) & 0xFFu);

    const uint8_t b4  = static_cast<uint8_t>(w1 & 0xFFu);
    const uint8_t b5  = static_cast<uint8_t>((w1 >> 8u) & 0xFFu);
    const uint8_t b6  = static_cast<uint8_t>((w1 >> 16u) & 0xFFu);
    const uint8_t b7  = static_cast<uint8_t>((w1 >> 24u) & 0xFFu);

    const uint8_t b8  = static_cast<uint8_t>(w2 & 0xFFu);
    const uint8_t b9  = static_cast<uint8_t>((w2 >> 8u) & 0xFFu);
    const uint8_t b10 = static_cast<uint8_t>((w2 >> 16u) & 0xFFu);
    const uint8_t b11 = static_cast<uint8_t>((w2 >> 24u) & 0xFFu);

    out4[0] = unpack_bf16_pair_u32(b0, b1, b2, base_exp);
    out4[1] = unpack_bf16_pair_u32(b3, b4, b5, base_exp);
    out4[2] = unpack_bf16_pair_u32(b6, b7, b8, base_exp);
    out4[3] = unpack_bf16_pair_u32(b9, b10, b11, base_exp);
}

// ============================================================================
// Device-Consumable POD View + Inline Unpack Helpers (Zero Overhead When Inactive)
// ============================================================================

struct PackedBf16DeviceView {
    const uint8_t*  packed_bytes  = nullptr; // [rows, (cols / 2) * 3]
    const uint8_t*  row_base_exp  = nullptr; // [rows]
    const uint32_t* row_exc_offs  = nullptr; // [rows + 1], nullptr when has_exceptions == false
    const uint16_t* exc_cols      = nullptr; // [num_exceptions], sorted ascending per row
    const uint16_t* exc_vals      = nullptr; // [num_exceptions], exact uint16 BF16 bits
    int             rows          = 0;
    int             cols          = 0;       // must be even (and multiple of 8 for vector loads)
    bool            has_exceptions = false;

    DS41_PBF16_HD bool valid() const noexcept {
        return packed_bytes != nullptr && row_base_exp != nullptr &&
               rows > 0 && cols > 0 && (cols & 1) == 0;
    }

    DS41_PBF16_HD size_t row_stride_bytes() const noexcept {
        return (static_cast<size_t>(cols) >> 1u) * 3u;
    }
};

// Binary-search exact 16-bit escape lookup for a single `(row, col)` (only invoked when delta == 15
// in `Window15PlusEscape` mode; completely bypassed when `has_exceptions == false`).
DS41_PBF16_HD uint16_t lookup_exception_bf16(
    const PackedBf16DeviceView& view,
    int row,
    uint16_t col
) noexcept {
    uint32_t lo = view.row_exc_offs[row];
    uint32_t hi = view.row_exc_offs[row + 1];
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1u);
        const uint16_t mc  = view.exc_cols[mid];
        if (mc == col) return view.exc_vals[mid];
        if (mc < col) lo = mid + 1u;
        else hi = mid;
    }
    return 0u;
}

// Exact single-element 12-bit BF16 load (`0-ULP` bit-exact in both strict and escape modes).
DS41_PBF16_HD uint16_t load_packed12_bf16_u16(
    const PackedBf16DeviceView& view,
    int row,
    int col
) noexcept {
    const uint8_t base_exp = view.row_base_exp[row];
    const size_t pair_idx  = static_cast<size_t>(col) >> 1u;
    const uint8_t* p       = view.packed_bytes + static_cast<size_t>(row) * view.row_stride_bytes() + pair_idx * 3u;
    const uint8_t sm       = p[col & 1];
    const uint8_t exp_byte = p[2];
    const uint8_t delta    = (col & 1) ? static_cast<uint8_t>(exp_byte >> 4u)
                                       : static_cast<uint8_t>(exp_byte & 0x0Fu);
    if (view.has_exceptions && delta == kEscapeDelta) {
        return lookup_exception_bf16(view, row, static_cast<uint16_t>(col));
    }
    return unpack_bf16_u16(sm, delta, base_exp);
}

// Exact 8-element (`uint4`) 12-bit BF16 load for group `g8 = col / 8` (12 bytes = 3 aligned uint32s).
DS41_PBF16_HD void load_packed12_bf16x8_words(
    const PackedBf16DeviceView& view,
    int row,
    int group8,
    uint32_t out4[4]
) noexcept {
    const uint8_t base_exp = view.row_base_exp[row];
    const uint8_t* row_ptr = view.packed_bytes + static_cast<size_t>(row) * view.row_stride_bytes();
    const uint32_t* p32    = reinterpret_cast<const uint32_t*>(row_ptr + static_cast<size_t>(group8) * 12u);
    const uint32_t w0      = p32[0];
    const uint32_t w1      = p32[1];
    const uint32_t w2      = p32[2];
    unpack_bf16x8_words(w0, w1, w2, base_exp, out4);

    if (view.has_exceptions) {
        // Fast check: only patch lanes whose 4-bit delta nibble equals 0xF (typically 0 lanes!).
        const uint8_t e01 = static_cast<uint8_t>((w0 >> 16u) & 0xFFu);
        const uint8_t e23 = static_cast<uint8_t>((w1 >> 8u)  & 0xFFu);
        const uint8_t e45 = static_cast<uint8_t>(w2 & 0xFFu);
        const uint8_t e67 = static_cast<uint8_t>((w2 >> 24u) & 0xFFu);
        const uint8_t es[4] = {e01, e23, e45, e67};
        const uint16_t c0 = static_cast<uint16_t>(group8 * 8);
        for (int p = 0; p < 4; ++p) {
            const uint8_t d0 = static_cast<uint8_t>(es[p] & 0x0Fu);
            const uint8_t d1 = static_cast<uint8_t>(es[p] >> 4u);
            if (d0 == kEscapeDelta || d1 == kEscapeDelta) {
                uint16_t lo = static_cast<uint16_t>(out4[p] & 0xFFFFu);
                uint16_t hi = static_cast<uint16_t>(out4[p] >> 16u);
                if (d0 == kEscapeDelta) lo = lookup_exception_bf16(view, row, static_cast<uint16_t>(c0 + 2 * p));
                if (d1 == kEscapeDelta) hi = lookup_exception_bf16(view, row, static_cast<uint16_t>(c0 + 2 * p + 1));
                out4[p] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16u);
            }
        }
    }
}

// ============================================================================
// Host Packer / Unpacker / Round-Trip Verifier (`PackedBf16Matrix`)
// ============================================================================

struct PackedBf16Matrix {
    int                   rows            = 0;
    int                   cols            = 0;
    PackMode              mode            = PackMode::Window16Strict;
    std::vector<uint8_t>  packed_bytes;   // [rows * (cols / 2) * 3]
    std::vector<uint8_t>  row_base_exp;   // [rows]
    std::vector<uint32_t> row_exc_offs;   // [rows + 1] (empty if zero exceptions)
    std::vector<uint16_t> exc_cols;       // sorted per row
    std::vector<uint16_t> exc_vals;       // exact BF16 uint16 bits

    bool valid() const noexcept {
        return rows > 0 && cols > 0 && (cols & 1) == 0 &&
               row_base_exp.size() == static_cast<size_t>(rows) &&
               packed_bytes.size() == static_cast<size_t>(rows) * (static_cast<size_t>(cols) / 2u) * 3u;
    }

    size_t original_bf16_bytes() const noexcept {
        return static_cast<size_t>(rows) * static_cast<size_t>(cols) * sizeof(uint16_t);
    }

    size_t total_packed_bytes() const noexcept {
        return packed_bytes.size() +
               row_base_exp.size() +
               row_exc_offs.size() * sizeof(uint32_t) +
               exc_cols.size() * sizeof(uint16_t) +
               exc_vals.size() * sizeof(uint16_t);
    }

    double compression_ratio() const noexcept {
        const size_t orig = original_bf16_bytes();
        return (orig > 0u) ? (static_cast<double>(total_packed_bytes()) / static_cast<double>(orig)) : 1.0;
    }

    PackedBf16DeviceView host_view() const noexcept {
        PackedBf16DeviceView v{};
        v.packed_bytes   = packed_bytes.empty() ? nullptr : packed_bytes.data();
        v.row_base_exp   = row_base_exp.empty() ? nullptr : row_base_exp.data();
        v.has_exceptions = !exc_cols.empty();
        v.row_exc_offs   = v.has_exceptions ? row_exc_offs.data() : nullptr;
        v.exc_cols       = v.has_exceptions ? exc_cols.data() : nullptr;
        v.exc_vals       = v.has_exceptions ? exc_vals.data() : nullptr;
        v.rows           = rows;
        v.cols           = cols;
        return v;
    }
};

// Finds the optimal `base_exp` maximizing coverage inside `[base_exp .. base_exp + span - 1]`.
inline uint8_t find_optimal_base_exp(const uint16_t* row_bf16, int cols, uint32_t span) noexcept {
    std::array<uint32_t, 256> hist{};
    for (int c = 0; c < cols; ++c) {
        ++hist[bf16_extract_exp(row_bf16[c])];
    }
    const uint32_t max_base = (span <= 256u) ? (256u - span) : 0u;
    uint32_t cur = 0u;
    for (uint32_t e = 0u; e < span && e < 256u; ++e) cur += hist[e];
    uint32_t best_cov  = cur;
    uint32_t best_base = 0u;
    for (uint32_t b = 1u; b <= max_base; ++b) {
        cur = cur - hist[b - 1u] + hist[b + span - 1u];
        if (cur > best_cov) {
            best_cov  = cur;
            best_base = b;
        }
    }
    return static_cast<uint8_t>(best_base);
}

// Packs a `[rows, cols]` BF16 matrix (`uint16_t` bit representation) into 12-bit exact packed form.
// Fail-closed: verifies 100% 0-ULP round-trip bit identity before committing `out_mat`.
// Leaves `out_mat` untouched/empty on any error (e.g., >16 exponent span in strict mode).
inline PackStatus pack_bf16_matrix_12bit(
    const uint16_t* src_bf16,
    int rows,
    int cols,
    PackedBf16Matrix& out_mat,
    PackOptions opts = {}
) {
    if (!src_bf16 || rows <= 0 || cols <= 0 || (cols & 1) != 0) {
        return PackStatus::InvalidDimensions;
    }
    if (opts.mode == PackMode::Window15PlusEscape && cols > 65535) {
        return PackStatus::InvalidDimensions;
    }

    PackedBf16Matrix tmp{};
    tmp.rows = rows;
    tmp.cols = cols;
    tmp.mode = opts.mode;
    const size_t row_bytes = (static_cast<size_t>(cols) / 2u) * 3u;
    tmp.packed_bytes.resize(static_cast<size_t>(rows) * row_bytes);
    tmp.row_base_exp.resize(static_cast<size_t>(rows));
    if (opts.mode == PackMode::Window15PlusEscape) {
        tmp.row_exc_offs.resize(static_cast<size_t>(rows) + 1u, 0u);
    }

    const uint64_t total_elems = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
    const uint64_t max_exc_allowed = (opts.max_exception_frac > 0.0)
        ? static_cast<uint64_t>(static_cast<double>(total_elems) * opts.max_exception_frac)
        : 0ULL;

    for (int r = 0; r < rows; ++r) {
        const uint16_t* row = src_bf16 + static_cast<size_t>(r) * static_cast<size_t>(cols);
        uint8_t* dst_row    = tmp.packed_bytes.data() + static_cast<size_t>(r) * row_bytes;

        if (opts.mode == PackMode::Window16Strict) {
            uint8_t min_e = 255u;
            uint8_t max_e = 0u;
            for (int c = 0; c < cols; ++c) {
                const uint8_t e = bf16_extract_exp(row[c]);
                if (e < min_e) min_e = e;
                if (e > max_e) max_e = e;
            }
            if (static_cast<uint32_t>(max_e) - static_cast<uint32_t>(min_e) >= kStrictWindowSpan) {
                return PackStatus::ExponentRangeExceeded;
            }
            // Clamp base_exp <= 240 so base_exp + delta (0..15) never wraps uint8.
            const uint8_t base_exp = (min_e > 240u) ? 240u : min_e;
            if (static_cast<uint32_t>(max_e) - static_cast<uint32_t>(base_exp) >= kStrictWindowSpan) {
                return PackStatus::ExponentRangeExceeded;
            }
            tmp.row_base_exp[static_cast<size_t>(r)] = base_exp;

            for (int c = 0; c < cols; c += 2) {
                pack_bf16_pair_3b(row[c], row[c + 1], base_exp, dst_row + (static_cast<size_t>(c) / 2u) * 3u);
            }
        } else {
            // Window15PlusEscape: delta in [0..14], delta == 15 -> exact 16-bit escape table.
            uint8_t base_exp = find_optimal_base_exp(row, cols, kEscapeWindowSpan);
            if (base_exp > 241u) base_exp = 241u;
            tmp.row_base_exp[static_cast<size_t>(r)] = base_exp;
            tmp.row_exc_offs[static_cast<size_t>(r)] = static_cast<uint32_t>(tmp.exc_cols.size());

            for (int c = 0; c < cols; c += 2) {
                uint8_t d[2];
                uint8_t sm[2];
                for (int k = 0; k < 2; ++k) {
                    const uint16_t x = row[c + k];
                    const uint8_t  e = bf16_extract_exp(x);
                    sm[k] = bf16_extract_sm(x);
                    if (e >= base_exp && static_cast<uint32_t>(e - base_exp) < kEscapeWindowSpan) {
                        d[k] = static_cast<uint8_t>(e - base_exp);
                    } else {
                        d[k] = kEscapeDelta;
                        tmp.exc_cols.push_back(static_cast<uint16_t>(c + k));
                        tmp.exc_vals.push_back(x);
                        if (tmp.exc_cols.size() > max_exc_allowed) {
                            return PackStatus::TooManyExceptions;
                        }
                    }
                }
                uint8_t* p = dst_row + (static_cast<size_t>(c) / 2u) * 3u;
                p[0] = sm[0];
                p[1] = sm[1];
                p[2] = static_cast<uint8_t>(d[0] | (d[1] << 4u));
            }
        }
    }

    if (opts.mode == PackMode::Window15PlusEscape) {
        tmp.row_exc_offs[static_cast<size_t>(rows)] = static_cast<uint32_t>(tmp.exc_cols.size());
        if (tmp.exc_cols.empty()) {
            // Zero exceptions: drop empty offset table so unpack takes the zero-branch fast path!
            tmp.row_exc_offs.clear();
        }
    }

    // Fail-closed 0-ULP bit-identity round-trip check across every single element!
    const PackedBf16DeviceView view = tmp.host_view();
    for (int r = 0; r < rows; ++r) {
        const uint16_t* row = src_bf16 + static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int c = 0; c < cols; ++c) {
            if (load_packed12_bf16_u16(view, r, c) != row[c]) {
                return PackStatus::RoundTripMismatch;
            }
        }
    }

    out_mat = std::move(tmp);
    return PackStatus::Ok;
}

inline bool unpack_bf16_matrix_12bit(
    const PackedBf16Matrix& mat,
    std::vector<uint16_t>& out_bf16
) {
    if (!mat.valid()) return false;
    const PackedBf16DeviceView view = mat.host_view();
    out_bf16.resize(static_cast<size_t>(mat.rows) * static_cast<size_t>(mat.cols));

    const bool can_vec8 = ((mat.cols & 7) == 0);
    for (int r = 0; r < mat.rows; ++r) {
        uint16_t* dst = out_bf16.data() + static_cast<size_t>(r) * static_cast<size_t>(mat.cols);
        if (can_vec8) {
            const int groups = mat.cols >> 3;
            for (int g = 0; g < groups; ++g) {
                uint32_t words[4];
                load_packed12_bf16x8_words(view, r, g, words);
                std::memcpy(dst + g * 8, words, sizeof(words));
            }
        } else {
            for (int c = 0; c < mat.cols; ++c) {
                dst[c] = load_packed12_bf16_u16(view, r, c);
            }
        }
    }
    return true;
}

} // namespace ds41::packed_bf16
