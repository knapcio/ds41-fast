#pragma once

// ============================================================================
// include/ds41_decode_m192_fast.hpp — decode fast paths for M = 129..192 rows
//
// Most decode fast paths end at 128 rows, some at 64. Above that a verify step
// falls back to unsharded reads, more kernels per layer and a serial shared
// expert, so 160 rows cost far more than the slope from 64 to 128 predicts.
// `DS41_DECODE_M192_FAST` is a decimal bit mask that lifts these limits with
// kernels that already exist. Default 94 = bits 2, 4, 8, 16 and 64 since
// v0.15.0, the ones that were faster on a GB10; "1" means the same. 0 = off, the
// dispatch of v0.14.0. Any other value is the sum of the bits below.
//
//   2   M = 129..192  attention: wq_a + wkv are read by row shard and gathered,
//           with the fused q/kv norm + RoPE and the fused wq_b + RoPE behind
//           them. Also when the reads are not sharded.
//   4   M = 129..192  Engram wkv (layers 1 and 14) is read by row shard.
//   8   M = 129..192  the shared expert runs on the side stream, beside the
//           router and the routed W1/W3, with the kernels of 25..128 rows.
//   16  M = 129..192  router: the dense projection of 33..128 rows, then one
//           top-6 + CSR kernel instead of four.
//   32  M = 129..192  routed W1/W3 stay one kernel. Without it, passes from 160
//           rows on split the experts by size into three kernels. SLOWER, so not
//           part of the default: with skewed routing one GB10 took 10.5 ms more
//           per step at 160 rows and 11.7 ms more at 192. Kept for comparisons.
//   64  M = 65..192   LM head: the 4-bit head (at most 64 rows) runs in 2 or 3
//           parts, instead of the INT8 or the BF16 head.
//   128 planner only: the profiled budget prices 80, 96, 128, 160 and 192 rows
//           one by one instead of with a flat price per row above 64. Opt-in: its
//           built-in prices were measured without the other bits, and on four nodes
//           222 (the default plus this bit) was slower at C=64 than 94.
//
// Bits 2 to 32 need DS41_BATCH_INVARIANT_EXACT=1. There every kernel on either
// side of the switch accumulates in ascending K, so outputs are bit-identical
// (`make test-m192-fast-gpu` compares them on a GB10). They apply to decode
// passes only: a prefill chunk of 129..192 rows keeps its kernels. Bit 64 is
// exact by its certificate, and bit 128 only changes how many rows are verified.
//
// Bits 2, 4 and 64 change the number or size of collectives, and bits 2 and 4
// the size of a buffer, so the whole mask is part of the startup agreement. Off
// leaves the digest of v0.14.0. The decision depends only on the mask, M and the
// class of the pass: it is the same on every rank and fixed for a captured graph.
// ============================================================================

#include <cstdint>
#include <cstdlib>

namespace ds41::m192_fast {

enum Bits : unsigned {
    kQkv        = 2u,
    kEngramWkv  = 4u,
    kSharedSide = 8u,
    kRouter     = 16u,
    kOneW1W3    = 32u,
    kHeadParts  = 64u,
    kCostKnots  = 128u,
    kAll        = kQkv | kEngramWkv | kSharedSide | kRouter | kHeadParts, // "1"
    kKnown      = kAll | kOneW1W3 | kCostKnots,                           // every bit there is
    kKernels    = kQkv | kEngramWkv | kSharedSide | kRouter | kOneW1W3,
};
static_assert(kAll == 94u && kKnown == 254u);

inline constexpr unsigned kDefaultMask = kAll; // since v0.15.0

inline constexpr int kBaseMaxM = 128; // where these paths end without their bit
inline constexpr int kMinM     = 129;
inline constexpr int kMaxM     = 192;
inline constexpr int kMinHeadM = 65;

// Unset or empty: kDefaultMask. "0": off. "1": kAll. An even decimal number up to kKnown, without
// sign, space or leading zero: that mask. Anything else is off, and init prints a warning.
inline constexpr bool parse_into(const char* v, unsigned& out) noexcept {
    out = kDefaultMask;
    if (v == nullptr || v[0] == '\0') return true;
    out = 0u;
    if (v[0] == '1' && v[1] == '\0') { out = kAll; return true; }
    unsigned bits = 0u;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9' || (p != v && v[0] == '0')) return false;
        bits = bits * 10u + static_cast<unsigned>(*p - '0');
        if (bits > kKnown) return false;
    }
    if ((bits & ~static_cast<unsigned>(kKnown)) != 0u) return false;
    out = bits;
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

inline unsigned from_env() noexcept { return parse(std::getenv("DS41_DECODE_M192_FAST")); }

// Read once per process. The kernels, the planner prices and the startup agreement of every engine use
// this value, also when the variable changes before a second engine is created.
struct Snapshot {
    unsigned mask  = kDefaultMask;
    bool     known = true; // false: not a valid value, so off
};
inline const Snapshot& snapshot() noexcept {
    static const Snapshot s = [] {
        Snapshot v;
        v.known = parse_into(std::getenv("DS41_DECODE_M192_FAST"), v.mask);
        return v;
    }();
    return s;
}
inline unsigned mask() noexcept { return snapshot().mask; }

// Is a kernel bit on for this pass? `decode`: a verify or decode pass on the decode kernels, not a
// prefill chunk of the same size. `binv`: batch_invariant_exact > 0.
inline constexpr bool kernel_on(unsigned m, unsigned bit, int M, bool decode, bool binv) noexcept {
    return (m & bit & kKernels) != 0u && decode && binv && M >= kMinM && M <= kMaxM;
}

// Last row count of a decode fast path that ends at 128 rows without the bit.
inline constexpr int max_m(bool on) noexcept { return on ? kMaxM : kBaseMaxM; }

// Rows the shard buffers must hold. Only the two sharded reads need more than `base`.
inline constexpr int shard_scratch_rows(unsigned m, int base) noexcept {
    return (m & (kQkv | kEngramWkv)) != 0u && base < kMaxM ? kMaxM : base;
}

// Largest pass that may run the 4-bit LM head in parts. 0 = never. Needs the 64-row head: with a lower
// DS41_LMHEAD_G16_MAX_M the other heads stay, instead of many small parts.
inline constexpr int head_parts_max_rows(unsigned m, int g16_max_rows) noexcept {
    return (m & kHeadParts) != 0u && g16_max_rows >= kMinHeadM - 1 ? kMaxM : 0;
}

// Parts of equal size, the last one may be smaller: 80 = 40 + 40, 160 = 54 + 54 + 52.
inline constexpr int head_part_rows(int rows, int widest) noexcept {
    if (rows <= widest) return rows;
    const int parts = (rows + widest - 1) / widest;
    return (rows + parts - 1) / parts;
}

inline constexpr std::uint64_t startup_tag(unsigned m) noexcept {
    return (m & kKnown) == 0u ? 0ULL : (0x4D31393246000000ULL | (m & kKnown)); // "M192F", mask
}

inline constexpr std::uint64_t fold_startup_agreement(std::uint64_t digest, unsigned m) noexcept {
    const std::uint64_t tag = startup_tag(m);
    return tag == 0ULL ? digest : (digest ^ tag) * 1099511628211ULL;
}

} // namespace ds41::m192_fast
