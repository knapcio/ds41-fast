#pragma once
// ============================================================================
// include/ds41_ring4_opt.hpp: opt-in transfers for the switchless four-rank ring (0-1-2-3-0).
//
// On that ring rank ^ 2 has no cable. A plain send to it goes through the CPU relay of a neighbour,
// and a full all-gather of S bytes per rank puts 4S on the wire for every rank.
//
//   DS41_RING4_BF16_AG_MIN_BYTES=<bytes> (default 65536 on ring4; 0 = off)
//     BF16 all-gathers (ALLGATHER_BF16_1HOP and each Wormhole Round 2 wave) with at least this many
//     bytes per rank send to the two neighbours only. Each neighbour then forwards one half to the
//     opposite rank from its own rx_buf: 3S per rank, no relay.
//   DS41_RING4_SPARSE_SWA=1 (default 1 on ring4; 0 = off)
//     The SWA boundary exchange (DS41_PREFILL_SWA_BOUNDARY_AG) sends only the parts that a rank
//     reads: six neighbour transfers in place of a full all-gather.
//   DS41_RING4_DECODE_AR_MIN_BYTES=<bytes> (default 0 = off; opt-in on ring4)
//     Decode AllReduce gathers (ALLREDUCE_F32_1HOP, ALLREDUCE_BF16_1HOP, RS_F32_AG_BF16_2ROUND
//     Round 2 with uniform quarters, WORMHOLE_LOW_M_1HOP_AR waves, and the WORMHOLE_2WAVE striped
//     1-hop tail) with at least this many bytes per rank send to the two neighbours only and forward
//     opposite halves from rx_buf: 3S per rank, zero opposite-rank CPU relay, 0-ULP bit-identical.
//
// All only move bytes. Every byte that is read is the same and lands at the same address. On a
// switched or three-node cluster all are ignored, and they do not change its startup agreement.
// ============================================================================

#include "ds41_config.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace ds41::ring4_opt {

inline constexpr size_t kMaxBf16AgMinBytes     = size_t{16} << 20;
// Below this a half would not split over two rails in whole 16-byte pieces.
inline constexpr size_t kBf16AgFloorBytes      = 64u;
inline constexpr size_t kDefaultBf16AgMinBytes = 65536u;
inline constexpr bool   kDefaultSparseSwa      = true;

// Plain decimal bytes. Unset or empty: default (65536 on ring4). Explicit 0, malformed or above 16 MiB: 0 (off).
inline constexpr size_t parse_bf16_ag_min_bytes(const char* v) noexcept {
    if (!v || v[0] == '\0') return kDefaultBf16AgMinBytes;
    size_t bytes = 0u;
    for (; *v != '\0'; ++v) {
        if (*v < '0' || *v > '9') return 0u;
        bytes = bytes * 10u + static_cast<size_t>(*v - '0');
        if (bytes > kMaxBf16AgMinBytes) return 0u;
    }
    return bytes;
}

// Opt-in plain decimal bytes for decode AllReduce gathers. Unset, empty, explicit 0, malformed or above 16 MiB: 0 (off).
inline constexpr size_t parse_decode_ar_min_bytes(const char* v) noexcept {
    if (!v || v[0] == '\0') return 0u;
    size_t bytes = 0u;
    for (; *v != '\0'; ++v) {
        if (*v < '0' || *v > '9') return 0u;
        bytes = bytes * 10u + static_cast<size_t>(*v - '0');
        if (bytes > kMaxBf16AgMinBytes) return 0u;
    }
    return bytes;
}

struct Options {
    size_t bf16_ag_min_bytes   = 0u; // 0: off
    bool   sparse_swa          = false;
    size_t decode_ar_min_bytes = 0u; // 0: off (opt-in)
    constexpr bool any() const noexcept {
        return bf16_ag_min_bytes != 0u || sparse_swa || decode_ar_min_bytes != 0u;
    }
};

// What the environment asks for, limited to a switchless four-rank ring.
inline Options from_env(bool ring4) noexcept {
    if (!ring4) return {};
    return {parse_bf16_ag_min_bytes(std::getenv("DS41_RING4_BF16_AG_MIN_BYTES")),
            ds41::parse_bool_with_default(std::getenv("DS41_RING4_SPARSE_SWA"), kDefaultSparseSwa),
            parse_decode_ar_min_bytes(std::getenv("DS41_RING4_DECODE_AR_MIN_BYTES"))};
}

// Each changes who sends what, so all ranks must agree. Off leaves the digest as it was.
inline constexpr uint64_t fold_startup_agreement(uint64_t digest, const Options& o) noexcept {
    const auto fold = [&](uint64_t v) {
        digest ^= v;
        digest *= 1099511628211ull;
    };
    if (o.bf16_ag_min_bytes != 0u) {
        fold(0x5234424631364147ull); // "R4BF16AG"
        fold(static_cast<uint64_t>(o.bf16_ag_min_bytes));
    }
    if (o.sparse_swa) fold(0x5234535753574131ull); // "R4SWSWA1"
    if (o.decode_ar_min_bytes != 0u) {
        fold(0x5234444543415231ull); // "R4DECAR1"
        fold(static_cast<uint64_t>(o.decode_ar_min_bytes));
    }
    return digest;
}

// Does `rank` read `origin`'s 128 boundary rows? Every rank but 0 reads those of the rank before it
// (its attention window), every rank but 3 reads those of rank 3 (the ring commit). This must match
// rt_swa_boundary_scatter_mxfp8_kernel and prefill_swa_boundary::is_row_required_for_rank.
inline constexpr bool swa_boundary_needed(int rank, int origin) noexcept {
    return origin != rank && (origin == rank - 1 || origin == 3);
}

// The rank that puts `origin`'s part on the cable to `dst`: `origin` itself for a neighbour. Only
// 3 -> 1 has no cable, and rank 2 passes it on.
inline constexpr int swa_boundary_sender(int origin, int dst) noexcept {
    return (origin ^ dst) == 2 ? dst + 1 : origin;
}

inline constexpr int swa_boundary_transfers() noexcept {
    int n = 0;
    for (int dst = 0; dst < 4; ++dst) {
        for (int origin = 0; origin < 4; ++origin) n += swa_boundary_needed(dst, origin) ? 1 : 0;
    }
    return n;
}
static_assert(swa_boundary_transfers() == 6, "0->1, 1->2, 2->3, 3->0, 3->2 and 3->1 through rank 2");
static_assert(swa_boundary_needed(1, 3) && swa_boundary_sender(3, 1) == 2, "only rank 3 -> 1 is forwarded");

} // namespace ds41::ring4_opt
