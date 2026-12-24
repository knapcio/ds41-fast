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
//
// `DS41_DECODE_M64_FAST` does the same for M = 33..64. Default 14, everything below
// (1 means the same). An even number from 2 to 12: only those bits. 0: off.
//
//   2  sharded QKV and wo_a read each weight once (two passes over them
//          before: QKV above 32 rows, wo_a above 48), wq_b keeps its single
//          pass. All three take the 32-byte pairs and one shared W tile, and
//          the q/kv post-norm its register form.
//   4  programmatic dependent launch for the same four kernels, FlashAttention
//          and the top-k row lookup. QKV, wq_b and wo_a have it only in the
//          form of bit 2.
//   8  the routed MoE goes the way of 13..32 rows: LPT mode 5, W2 overlapping
//          W1/W3 per expert, and the AllReduce in two waves of 2560 columns
//          instead of four of 1280. Same sums, other packets: this bit is part
//          of the startup agreement. Without the two-wave ring it does nothing.
//
// Rows 1..32 never look at it. `make test-m64-fast-g16-gpu` compares and times
// all of it on a GB10.
//
// `DS41_ROUTER_SHARED_M32_PDL` extends programmatic dependent launch to the router
// and the shared expert at M = 17..32. A sum, default 0 = the dispatch without it.
//
//   1  the grid of router and shared W1/W3 is a dependent launch and loads its
//          first weight tiles before it waits for the activations.
//   2  the top-6 and CSR kernel behind it is a dependent launch too.
//   4  the fused epilogue of a four-rank wormhole AllReduce lets the next kernel
//          start before its last stores. Without it the grid of bit 1 finds no
//          kernel to overlap in a decode step, only a shorter launch. Needs bit 1.
//
// These are the forms that M = 9..16 always runs. Start times move, operands and
// the ascending-K order do not, so outputs are bit-identical and the switch is not
// part of the startup agreement. `DS41_DECODE_PDL=0` still wins.
// `make bench-tp3-router-shared-gpu` compares and times bits 1 and 2 on a GB10.
// ============================================================================

#include <cstdint>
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

inline constexpr int kMinM64  = 33;
inline constexpr int kMaxM64  = 64;

inline constexpr unsigned kDefaultMask = kDenseWide | kAttnPdl | kMoeRedAsync;

// mask() carries the bits of DS41_DECODE_M64_FAST one byte up, so every gate
// below takes one word for both ranges.
inline constexpr unsigned kAll64    = kDenseWide | kAttnPdl | kMoeRedAsync;
inline constexpr unsigned kM64Shift = 8u;
inline constexpr unsigned kDefaultMask64 = kAll64;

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

// Unset, empty or "1": every bit. Plain decimal 0..14 without bit 1: that mask.
// Anything else is 0, and init prints a warning.
inline constexpr bool parse64_into(const char* v, unsigned& out) noexcept {
    out = kDefaultMask64;
    if (v == nullptr || v[0] == '\0' || (v[0] == '1' && v[1] == '\0')) return true;
    out = 0u;
    unsigned m = 0u;
    if (!parse_into(v, m) || (m & ~kAll64) != 0u) return false;
    out = m;
    return true;
}

inline constexpr unsigned parse64(const char* v) noexcept {
    unsigned m = 0u;
    (void)parse64_into(v, m);
    return m;
}

inline constexpr bool recognised64(const char* v) noexcept {
    unsigned m = 0u;
    return parse64_into(v, m);
}

inline constexpr unsigned join(unsigned m32, unsigned m64) noexcept {
    return (m32 & kAll) | ((m64 & kAll64) << kM64Shift);
}

inline unsigned mask() noexcept {
    static const unsigned m = join(parse(std::getenv("DS41_DECODE_M32_FAST")),
                                   parse64(std::getenv("DS41_DECODE_M64_FAST")));
    return m;
}

// The bits that apply to M rows.
inline constexpr unsigned bits_at(unsigned m, int M) noexcept {
    if (M < kMinM || M > kMaxM64) return 0u;
    return M <= kMaxM ? (m & kAll) : ((m >> kM64Shift) & kAll64);
}

inline constexpr bool moe_tile8_on(unsigned m, int M) noexcept {
    return (bits_at(m, M) & kMoeTile8) != 0u;
}
inline constexpr bool dense_wide_on(unsigned m, int M) noexcept {
    return (bits_at(m, M) & kDenseWide) != 0u;
}
inline constexpr bool attn_pdl_on(unsigned m, int M) noexcept {
    return (bits_at(m, M) & kAttnPdl) != 0u && M >= kPdlMinM;
}
inline constexpr bool moe_redasync_on(unsigned m, int M) noexcept {
    return (bits_at(m, M) & kMoeRedAsync) != 0u;
}
// M = 33..64: LPT and the two-wave AllReduce instead of the four-wave path.
inline constexpr bool moe_two_wave64_on(unsigned m, int M) noexcept {
    return M >= kMinM64 && moe_redasync_on(m, M);
}

// DS41_ROUTER_SHARED_M32_PDL.
enum RouterPdlBits : unsigned {
    kRouterGridPdl  = 1u,
    kRouterCsrPdl   = 2u,
    kRouterPreStart = 4u,
    kRouterPdlAll   = 7u,
};

// Unset, empty or "0": off. One digit up to 7: that mask. Anything else is off, and init prints a warning.
// Bit 4 has no use without bit 1, so "4" and "6" are not valid.
inline constexpr bool parse_router_pdl_into(const char* v, unsigned& out) noexcept {
    out = 0u;
    if (v == nullptr || v[0] == '\0') return true;
    if (v[1] != '\0' || v[0] < '0' || v[0] > '0' + static_cast<int>(kRouterPdlAll)) return false;
    const unsigned m = static_cast<unsigned>(v[0] - '0');
    if ((m & kRouterPreStart) != 0u && (m & kRouterGridPdl) == 0u) return false;
    out = m;
    return true;
}

// Read once per process: a captured graph must not outlive a change of the variable.
struct RouterPdl {
    unsigned mask  = 0u;
    bool     known = true; // false: not a valid value, so off
};
inline const RouterPdl& router_pdl_snapshot() noexcept {
    static const RouterPdl s = [] {
        RouterPdl r;
        r.known = parse_router_pdl_into(std::getenv("DS41_ROUTER_SHARED_M32_PDL"), r.mask);
        return r;
    }();
    return s;
}
inline unsigned router_pdl_mask() noexcept { return router_pdl_snapshot().mask; }

inline constexpr bool router_pdl_on(unsigned m, unsigned bit, int M) noexcept {
    return (m & bit) != 0u && M >= kPdlMinM && M <= kMaxM;
}

// DS41_MOE_REDASYNC_FAST_M8 (default 3 since v0.18.0, 0 disables): inside the
// M = 9..64 RedAsync routed MoE kernels (GENERAL = true), run experts with
// m_cnt <= 8 on the C1 fast M8 path (interleaved W1+W3 sharing smA8, ldmatrix.x2,
// no SMEM zero-padding, direct 32-byte pair_out stores in W2). Bit-identical to
// the general tile; not in startup agreement.
enum MoeRedAsyncFastM8Bits : unsigned {
    kFastM8W1W3 = 1u,
    kFastM8W2   = 2u,
    kFastM8All  = 3u,
};

// Unset or empty: default (3 = both). "0".."3": that mask. Anything else is off (0), and init prints a warning.
inline constexpr bool parse_moe_redasync_fast_m8_into(const char* v, unsigned& out) noexcept {
    out = kFastM8All;
    if (v == nullptr || v[0] == '\0') return true;
    out = 0u;
    if (v[1] != '\0' || v[0] < '0' || v[0] > '0' + static_cast<int>(kFastM8All)) return false;
    out = static_cast<unsigned>(v[0] - '0');
    return true;
}

struct MoeRedAsyncFastM8 {
    unsigned mask  = kFastM8All;
    bool     known = true;
};
inline const MoeRedAsyncFastM8& moe_redasync_fast_m8_snapshot() noexcept {
    static const MoeRedAsyncFastM8 s = [] {
        MoeRedAsyncFastM8 r;
        r.known = parse_moe_redasync_fast_m8_into(std::getenv("DS41_MOE_REDASYNC_FAST_M8"), r.mask);
        return r;
    }();
    return s;
}
inline unsigned moe_redasync_fast_m8_mask() noexcept {
    return moe_redasync_fast_m8_snapshot().mask;
}

// Only the bit that changes the AllReduce of 33..64 rows. Off keeps the digest of v0.13.0.
inline constexpr std::uint64_t startup_tag(unsigned m) noexcept {
    return moe_two_wave64_on(m, kMinM64) ? 0x4D363457415645ULL : 0ULL; // "M64WAVE"
}

inline constexpr std::uint64_t fold_startup_agreement(std::uint64_t digest, unsigned m) noexcept {
    const std::uint64_t tag = startup_tag(m);
    return tag == 0ULL ? digest : (digest ^ tag) * 1099511628211ULL;
}

} // namespace ds41::m32_fast
