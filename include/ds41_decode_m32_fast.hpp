#pragma once

// ============================================================================
// include/ds41_decode_m32_fast.hpp — decode fast paths for M = 9..32 rows
//
// Several decode kernels have a tuned form that was only dispatched for
// M <= 8 (single-stream verify) or M <= 16, although nothing in the kernel
// needs the whole batch to be that small. `DS41_DECODE_M32_FAST` is a decimal
// bit mask that extends them. Default 14 (bits 2, 4 and 8) since v0.13.0; 0 =
// the v0.12.0 dispatch. On one GB10, bits 2 and 4 save 0.27 to 1.33 ms per step
// and bit 8 another 0.58 to 1.15 ms. Bit 1 was mixed or slower there and stays
// off.
//
//   1  M = 9..32   routed MoE, split LPT launches (modes 0 and 5, any sink):
//          choose the W1/W3 and W2 tile per expert. An expert with at most
//          eight rows takes the C1 tile (one A load shared by W1 and W3, no
//          smOut round trip in W2); an expert with more keeps the M16/M32 tile.
//   2  M = 9..32   sharded QKV, wq_b, wo_a: `DS41_P41B_DENSE=2` loads (32-byte
//          pairs, one shared W tile instead of two or three), and the register
//          form of the q/kv post-norm.
//   4  M = 17..32  programmatic dependent launch for the same four attention
//          kernels and FlashAttention. `DS41_DECODE_PDL=0` still wins.
//   8  M = 9..32   routed MoE, split LPT launches (modes 0 and 5, any sink):
//          W2 overlaps W1/W3 per expert, like the M <= 8 RedAsync pair. W2 runs
//          on its own stream, starts after a programmatic event, and waits for
//          the 18 W1/W3 tiles of the expert it claimed. The M16/M32 tiles stay
//          as they are, for every expert, so bit 1 has no effect where bit 8
//          applies. Needs DS41_C1_MOE_PDL_REDASYNC=1 and DS41_DECODE_PDL=1.
//
// Every bit keeps the inputs, the ascending-K accumulation order, the MMA
// operands of each live row and the reduction order, so outputs are
// bit-identical (`make test-m32-fast-gpu` compares them on a GB10). The
// decision depends only on the env value and M: it is the same on every rank
// and fixed for a captured graph, and no collective changes. Not part of the
// startup agreement, like the other output-neutral kernel switches.
// ============================================================================

#include <cstdlib>

namespace ds41::m32_fast {

enum Bits : unsigned {
    kMoeTile8    = 1u,
    kDenseWide   = 2u,
    kAttnPdl     = 4u,
    kMoeRedAsync = 8u,
    kAll         = 15u,
};

inline constexpr int kMinM    = 9;
inline constexpr int kPdlMinM = 17;
inline constexpr int kMaxM    = 32;

inline constexpr unsigned kDefaultMask = kDenseWide | kAttnPdl | kMoeRedAsync;

// Unset or empty: the default. Plain decimal 0..kAll, no sign, space or leading
// zero: that mask. Anything else is 0, and init prints a warning.
inline constexpr bool parse_into(const char* v, unsigned& out) noexcept {
    out = kDefaultMask;
    if (v == nullptr || v[0] == '\0') return true;
    out = 0u;
    unsigned m = 0u;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9' || (p != v && v[0] == '0')) return false;
        m = m * 10u + static_cast<unsigned>(*p - '0');
        if (m > kAll) return false;
    }
    out = m;
    return true;
}

inline constexpr unsigned parse(const char* v) noexcept {
    unsigned m = 0u;
    (void)parse_into(v, m);
    return m;
}

inline constexpr bool recognised(const char* v) noexcept {
    unsigned m = 0u;
    return parse_into(v, m);
}

inline unsigned mask() noexcept {
    static const unsigned m = parse(std::getenv("DS41_DECODE_M32_FAST"));
    return m;
}

inline constexpr bool moe_tile8_on(unsigned m, int M) noexcept {
    return (m & kMoeTile8) != 0u && M >= kMinM && M <= kMaxM;
}
inline constexpr bool dense_wide_on(unsigned m, int M) noexcept {
    return (m & kDenseWide) != 0u && M >= kMinM && M <= kMaxM;
}
inline constexpr bool attn_pdl_on(unsigned m, int M) noexcept {
    return (m & kAttnPdl) != 0u && M >= kPdlMinM && M <= kMaxM;
}
inline constexpr bool moe_redasync_on(unsigned m, int M) noexcept {
    return (m & kMoeRedAsync) != 0u && M >= kMinM && M <= kMaxM;
}

} // namespace ds41::m32_fast
