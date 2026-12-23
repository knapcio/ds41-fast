#pragma once

#include <cstddef>
#include <cstdint>

// Decode-only descriptors. Existing prefill offsets and hybrid bytes stay intact.
namespace ds41::inline_w2 {

inline constexpr unsigned kScales = 18;
inline constexpr uint32_t kMask = (1u << kScales) - 1u;
inline constexpr uint32_t kFallback = 1u << 31;
inline constexpr uint32_t kReserved = 0x7c000000u;

#ifdef __CUDACC__
#define DS41_W2_HD __host__ __device__
#else
#define DS41_W2_HD
#endif

DS41_W2_HD inline constexpr bool is_inline(uint32_t word) noexcept {
    return (word & kFallback) == 0;
}

// Bits 25..18 store the base. Bit i is the delta of scale i, little-endian.
DS41_W2_HD inline bool pack(uint8_t base, uint32_t deltas, uint32_t& word) noexcept {
    if (deltas > kMask || (base == 255 && deltas != 0)) return false;
    word = (uint32_t(base) << kScales) | deltas;
    return true;
}

// The caller supplies the byte offset of the original hybrid row for a
// non-inline span. All 31 low bits are available to fallback descriptors.
inline bool encode(const uint8_t* row, size_t offset, uint32_t& word) noexcept {
    if (!row) return false;
    uint8_t base = row[0];
    for (unsigned i = 1; i < kScales; ++i)
        if (row[i] < base) base = row[i];
    uint32_t deltas = 0;
    for (unsigned i = 0; i < kScales; ++i) {
        const unsigned delta = row[i] - base;
        if (delta > 1) {
            if (offset >= kFallback) return false;
            word = kFallback | static_cast<uint32_t>(offset);
            return true;
        }
        deltas |= delta << i;
    }
    return pack(base, deltas, word);
}

DS41_W2_HD inline bool decode(uint32_t word, uint8_t* row,
                              const uint8_t* hybrid = nullptr, size_t bytes = 0) noexcept {
    if (!row) return false;
    if (is_inline(word)) {
        const auto base = static_cast<uint8_t>(word >> kScales);
        if ((word & kReserved) || (base == 255 && (word & kMask))) return false;
        for (unsigned i = 0; i < kScales; ++i)
            row[i] = static_cast<uint8_t>(base + ((word >> i) & 1u));
        return true;
    }
    const size_t off = word & ~kFallback;
    if (!hybrid || off >= bytes) return false;
    const uint8_t* p = hybrid + off;
    const unsigned mode = p[0];
    if (mode == 0) {
        if (bytes - off < 1 + kScales) return false;
        for (unsigned i = 0; i < kScales; ++i) row[i] = p[1 + i];
        return true;
    }
    if (mode > 2 || bytes - off < 2 + (kScales * mode + 7) / 8) return false;
    for (unsigned i = 0; i < kScales; ++i) {
        const unsigned bit = i * mode;
        const unsigned delta = (p[2 + bit / 8] >> (bit % 8)) & ((1u << mode) - 1u);
        if (p[1] + delta > 255) return false;
        row[i] = static_cast<uint8_t>(p[1] + delta);
    }
    return true;
}

// ----------------------------------------------------------------------------
// 64-bit inline W2 scale descriptors for TP=2 (I_rank = 1152 -> 36 UE8M0 scales):
//   - Bits 35..0  : 36 x 1-bit deltas (little-endian)
//   - Bits 43..36 : 8-bit base UE8M0 scale
//   - Bits 62..44 : reserved (must be 0 when inline)
//   - Bit  63     : fallback flag (1 => low 63 bits hold byte offset in hybrid blob)
// Total active bits when inline: 36 + 8 + 1 = 45 <= 64 bits.
// ----------------------------------------------------------------------------
inline constexpr unsigned kScales36    = 36u;
inline constexpr uint64_t kMask64      = (uint64_t{1} << kScales36) - uint64_t{1};
inline constexpr uint64_t kFallback64  = uint64_t{1} << 63;
inline constexpr uint64_t kReserved64  = ~kFallback64 & ~((uint64_t{0xFF} << kScales36) | kMask64);

DS41_W2_HD inline constexpr bool is_inline64(uint64_t word) noexcept {
    return (word & kFallback64) == 0u;
}

DS41_W2_HD inline bool pack36(uint8_t base, uint64_t deltas, uint64_t& word) noexcept {
    if (deltas > kMask64 || (base == 255 && deltas != 0u)) return false;
    word = (static_cast<uint64_t>(base) << kScales36) | deltas;
    return true;
}

inline bool encode36(const uint8_t* row, size_t offset, uint64_t& word) noexcept {
    if (!row) return false;
    uint8_t base = row[0];
    for (unsigned i = 1; i < kScales36; ++i)
        if (row[i] < base) base = row[i];
    uint64_t deltas = 0u;
    for (unsigned i = 0; i < kScales36; ++i) {
        const unsigned delta = row[i] - base;
        if (delta > 1u) {
            if (static_cast<uint64_t>(offset) >= kFallback64) return false;
            word = kFallback64 | static_cast<uint64_t>(offset);
            return true;
        }
        deltas |= static_cast<uint64_t>(delta) << i;
    }
    return pack36(base, deltas, word);
}

DS41_W2_HD inline bool decode36(uint64_t word, uint8_t* row,
                                const uint8_t* hybrid = nullptr, size_t bytes = 0) noexcept {
    if (!row) return false;
    if (is_inline64(word)) {
        const auto base = static_cast<uint8_t>((word >> kScales36) & 0xFFu);
        if ((word & kReserved64) != 0u || (base == 255 && (word & kMask64) != 0u)) return false;
        for (unsigned i = 0; i < kScales36; ++i)
            row[i] = static_cast<uint8_t>(base + static_cast<unsigned>((word >> i) & 1u));
        return true;
    }
    const size_t off = static_cast<size_t>(word & ~kFallback64);
    if (!hybrid || off >= bytes) return false;
    const uint8_t* p = hybrid + off;
    const unsigned mode = p[0];
    if (mode == 0u) {
        if (bytes - off < 1u + kScales36) return false;
        for (unsigned i = 0; i < kScales36; ++i) row[i] = p[1u + i];
        return true;
    }
    if (mode > 2u || bytes - off < 2u + (kScales36 * mode + 7u) / 8u) return false;
    for (unsigned i = 0; i < kScales36; ++i) {
        const unsigned bit = i * mode;
        const unsigned delta = (p[2u + bit / 8u] >> (bit % 8u)) & ((1u << mode) - 1u);
        if (p[1] + delta > 255u) return false;
        row[i] = static_cast<uint8_t>(p[1] + delta);
    }
    return true;
}

// Unpack one 18-block chunk (`kc in {0, 1}`) of an inline64 descriptor directly into 5 packed u32 scale words.
DS41_W2_HD inline void unpack36_inline_chunk(
    uint64_t word, int kc,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3, uint32_t& w4
) noexcept {
    const uint32_t base  = static_cast<uint32_t>((word >> kScales36) & 0xFFu);
    const uint32_t base4 = base * 0x01010101u;
    const uint32_t cbits = static_cast<uint32_t>((word >> (kc * 18)) & 0x3FFFFu);
    auto p4 = [&](uint32_t n) noexcept -> uint32_t {
        return base4 + ((n & 1u) | ((n & 2u) << 7) | ((n & 4u) << 14) | ((n & 8u) << 21));
    };
    w0 = p4(cbits >> 0);
    w1 = p4(cbits >> 4);
    w2 = p4(cbits >> 8);
    w3 = p4(cbits >> 12);
    w4 = (base + ((cbits >> 16) & 1u)) | ((base + ((cbits >> 17) & 1u)) << 8) | 0x7F7F0000u;
}

#undef DS41_W2_HD
} // namespace ds41::inline_w2

// ============================================================================
// 64-bit inline W2 scale descriptor for kScales > 23 (e.g. TP=2: I_rank=1152 -> 36 scales).
// 36 1-bit deltas + 8-bit base + 1-bit fallback = 45 bits (> 32, fits in uint64_t).
// Preserves ds41::inline_w2 (32-bit, kScales=18 for TP=4) completely untouched.
//
// Bit layout (kScales = 36):
//   [0..35]  : 36 little-endian 1-bit deltas (0 or 1 above base)
//   [36..43] : 8-bit base UE8M0 exponent
//   [44..62] : reserved (must be 0 when inline)
//   [63]     : kFallback (0 = inline 1-bit row; 1 = byte offset [0..62] into hybrid scale blob)
// ============================================================================
namespace ds41::inline_w2_u64 {

#ifdef __CUDACC__
#define DS41_W2_64_HD __host__ __device__
#else
#define DS41_W2_64_HD
#endif

inline constexpr unsigned kMaxU32Scales = 23u; // 23 + 8 + 1 = 32 bits max in uint32_t
inline constexpr unsigned kMaxU64Scales = 55u; // 55 + 8 + 1 = 64 bits max in uint64_t
inline constexpr unsigned kScales       = 36u; // TP=2: 1152 / 32 = 36 scale columns
inline constexpr uint64_t kMask         = (uint64_t{1} << kScales) - 1ULL;
inline constexpr uint64_t kFallback     = uint64_t{1} << 63;
inline constexpr uint64_t kBaseMask     = uint64_t{0xFF} << kScales;
inline constexpr uint64_t kReserved     = ~(kMask | kBaseMask | kFallback); // bits 62..44

DS41_W2_64_HD inline constexpr bool needs_u64(unsigned num_scales) noexcept {
    return num_scales > kMaxU32Scales && num_scales <= kMaxU64Scales;
}

template <unsigned N = kScales>
struct InlineW2Scale64 {
    static_assert(N >= 1u && N <= kMaxU64Scales, "InlineW2Scale64 supports 1..55 scales");
    static constexpr unsigned kNumScales   = N;
    static constexpr uint64_t kDeltaMask   = (uint64_t{1} << N) - 1ULL;
    static constexpr uint64_t kBaseShift   = N;
    static constexpr uint64_t kBaseBits    = uint64_t{0xFF} << N;
    static constexpr uint64_t kFallbackBit = uint64_t{1} << 63;
    static constexpr uint64_t kReservedBits = ~(kDeltaMask | kBaseBits | kFallbackBit);

    uint64_t word = 0ULL;

    DS41_W2_64_HD constexpr bool is_inline() const noexcept {
        return (word & kFallbackBit) == 0ULL;
    }
    DS41_W2_64_HD constexpr uint8_t base() const noexcept {
        return static_cast<uint8_t>((word >> kBaseShift) & 0xFFULL);
    }
    DS41_W2_64_HD constexpr uint64_t deltas() const noexcept {
        return word & kDeltaMask;
    }
    DS41_W2_64_HD constexpr uint64_t fallback_offset() const noexcept {
        return word & ~kFallbackBit;
    }

    DS41_W2_64_HD static inline bool pack(uint8_t base_val, uint64_t delta_bits, uint64_t& out) noexcept {
        if (delta_bits > kDeltaMask || (base_val == 255u && delta_bits != 0ULL)) return false;
        out = (static_cast<uint64_t>(base_val) << kBaseShift) | delta_bits;
        return true;
    }

    static inline bool encode(const uint8_t* row, size_t offset, uint64_t& out) noexcept {
        if (!row) return false;
        uint8_t base_val = row[0];
        for (unsigned i = 1u; i < N; ++i) {
            if (row[i] < base_val) base_val = row[i];
        }
        uint64_t delta_bits = 0ULL;
        for (unsigned i = 0u; i < N; ++i) {
            const unsigned delta = static_cast<unsigned>(row[i] - base_val);
            if (delta > 1u) {
                if (static_cast<uint64_t>(offset) >= kFallbackBit) return false;
                out = kFallbackBit | static_cast<uint64_t>(offset);
                return true;
            }
            delta_bits |= static_cast<uint64_t>(delta) << i;
        }
        return pack(base_val, delta_bits, out);
    }

    // Encodes directly from a DTYPE_SCALE_HYB row at `blob + offset`.
    // Mode-1 rows pack inline; mode-2 and raw rows store `kFallbackBit | offset`.
    DS41_W2_64_HD static inline bool encode_from_hybrid(const uint8_t* blob, size_t offset, size_t blob_bytes,
                                                        uint64_t& out) noexcept {
        if (!blob || offset >= blob_bytes || static_cast<uint64_t>(offset) >= kFallbackBit) return false;
        const uint8_t* p = blob + offset;
        if (p[0] == 1u) {
            const unsigned bit1_bytes = (N + 7u) / 8u;
            if (blob_bytes - offset < 2u + bit1_bytes) return false;
            uint64_t delta_bits = 0ULL;
            for (unsigned b = 0u; b < bit1_bytes; ++b) {
                delta_bits |= static_cast<uint64_t>(p[2u + b]) << (b * 8u);
            }
            delta_bits &= kDeltaMask;
            if (pack(p[1], delta_bits, out)) return true;
        }
        out = kFallbackBit | static_cast<uint64_t>(offset);
        return true;
    }

    DS41_W2_64_HD static inline bool decode(uint64_t w, uint8_t* row,
                                            const uint8_t* hybrid = nullptr, size_t bytes = 0) noexcept {
        if (!row) return false;
        if ((w & kFallbackBit) == 0ULL) {
            const uint8_t base_val = static_cast<uint8_t>((w >> kBaseShift) & 0xFFULL);
            if ((w & kReservedBits) != 0ULL || (base_val == 255u && (w & kDeltaMask) != 0ULL)) return false;
            for (unsigned i = 0u; i < N; ++i) {
                row[i] = static_cast<uint8_t>(base_val + ((w >> i) & 1ULL));
            }
            return true;
        }
        const uint64_t off_u64 = w & ~kFallbackBit;
        if (!hybrid || off_u64 >= static_cast<uint64_t>(bytes)) return false;
        const size_t off = static_cast<size_t>(off_u64);
        const uint8_t* p = hybrid + off;
        const unsigned mode = p[0];
        if (mode == 0u) {
            if (bytes - off < 1u + N) return false;
            for (unsigned i = 0u; i < N; ++i) row[i] = p[1u + i];
            return true;
        }
        if (mode > 2u || bytes - off < 2u + (N * mode + 7u) / 8u) return false;
        for (unsigned i = 0u; i < N; ++i) {
            const unsigned bit = i * mode;
            const unsigned delta = (p[2u + bit / 8u] >> (bit % 8u)) & ((1u << mode) - 1u);
            if (static_cast<unsigned>(p[1]) + delta > 255u) return false;
            row[i] = static_cast<uint8_t>(p[1] + delta);
        }
        return true;
    }
};

DS41_W2_64_HD inline constexpr bool is_inline(uint64_t word) noexcept {
    return (word & kFallback) == 0ULL;
}

DS41_W2_64_HD inline bool pack(uint8_t base, uint64_t deltas, uint64_t& word) noexcept {
    return InlineW2Scale64<kScales>::pack(base, deltas, word);
}

inline bool encode(const uint8_t* row, size_t offset, uint64_t& word) noexcept {
    return InlineW2Scale64<kScales>::encode(row, offset, word);
}

DS41_W2_64_HD inline bool encode_from_hybrid(const uint8_t* blob, size_t offset, size_t blob_bytes,
                                             uint64_t& word) noexcept {
    return InlineW2Scale64<kScales>::encode_from_hybrid(blob, offset, blob_bytes, word);
}

DS41_W2_64_HD inline bool decode(uint64_t word, uint8_t* row,
                                 const uint8_t* hybrid = nullptr, size_t bytes = 0) noexcept {
    return InlineW2Scale64<kScales>::decode(word, row, hybrid, bytes);
}

// Fast 4-scale packed uint32_t unpack for inline TP=2 descriptors (word_idx in 0..8 -> 9 x 4 = 36 scales).
DS41_W2_64_HD inline constexpr uint32_t unpack_4sc_word(uint64_t word, unsigned word_idx) noexcept {
    const uint32_t base4 = static_cast<uint32_t>((word >> kScales) & 0xFFULL) * 0x01010101u;
    const uint32_t nb4 = static_cast<uint32_t>((word >> (word_idx * 4u)) & 0x0FULL);
    return base4 + ((nb4 * 0x00204081u) & 0x01010101u);
}

DS41_W2_64_HD inline constexpr void unpack_9_words(uint64_t word, uint32_t (&out)[9]) noexcept {
    const uint32_t base4 = static_cast<uint32_t>((word >> kScales) & 0xFFULL) * 0x01010101u;
    for (unsigned w = 0u; w < 9u; ++w) {
        const uint32_t nb4 = static_cast<uint32_t>((word >> (w * 4u)) & 0x0FULL);
        out[w] = base4 + ((nb4 * 0x00204081u) & 0x01010101u);
    }
}

#undef DS41_W2_64_HD
} // namespace ds41::inline_w2_u64
