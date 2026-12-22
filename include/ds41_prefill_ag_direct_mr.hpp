#pragma once
// ============================================================================
// include/ds41_prefill_ag_direct_mr.hpp — zero-copy MoE-input AllGather for the
//   paired-32K encoder range (DS41_PREFILL_AG_DIRECT_MR, default 0)
//
// The packed MoE input (5376 B/row) of each microbatch A1, B1, A2, B2 is gathered
// once per layer. The staged path copies the own quarter into a ring TX slot and
// three peer quarters out of ring RX slots. With the flag set the four gather
// buffers live inside the registered ring slab: the router pack kernel writes the
// own quarter where the NIC reads it, and peers write their quarters where W1/W3
// and the CSR build read them. The bytes and the kernels that read them are the same.
//
// Region layout, identical on all ranks (it is part of the slab checksum):
//   [chunk 0: A1 | B1 | unused][chunk 1: A2 | B2 | unused]   84 MiB per chunk
// B starts at the padded length of A, as in the staged chunk-1 buffer.
//
// What makes a peer write into a live buffer safe:
//   1. A rank rings its doorbell for a buffer only after its own router pack has run on
//      the compute stream, behind every reader of the previous layer.
//   2. Peers write only after this rank's proxy has entered the same sequence number:
//      K4 phases wait for phase_ready_flag, ring4 for its pre-barrier. Small gathers
//      normally skip that handshake, so in-place gathers always take the paced path.
//   3. The next router pack waits until the NIC has finished reading (or, on ring4,
//      forwarding) the previous contents: ds41_ring_wait_ag_dmr_tx_credit_kernel.
//   4. After a fault a late peer write may still change the expert ids between the CSR
//      histogram and the scatter. The counts are therefore zeroed when the ring has
//      faulted, which leaves no work for the kernels behind them.
// ============================================================================

#include "ds41_prefill_paired_32k.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::prefill_ag_dmr {

inline constexpr int    kMicrobatches     = 4; // A1, B1, A2, B2
inline constexpr size_t kRowBytes         = static_cast<size_t>(ds41::pingpong::kSpMoeAgRowBytes);
inline constexpr size_t kChunkRegionBytes = static_cast<size_t>(ds41::paired_32k::kFullChunkTokens) * kRowBytes;
inline constexpr size_t kRegionBytes      = 2u * kChunkRegionBytes;
// Every paired microbatch is far above this. ring4 relies on it: only dual-rail gathers
// travel hop by hop, and a single-rail one would go through the relay instead.
inline constexpr size_t kMinQuarterBytes  = size_t{1} << 20;

static_assert(kRowBytes == 5376u && kRowBytes % 128u == 0u,
              "quarters must start on 128 B lines so that the NIC and the GPU never share one");
static_assert(kChunkRegionBytes == 88080384u, "84 MiB per 16K chunk");

// Only the literal "1" enables it.
inline bool parse_env(const char* raw) noexcept {
    return raw != nullptr && std::strcmp(raw, "1") == 0;
}
inline bool env_requested() noexcept { return parse_env(std::getenv("DS41_PREFILL_AG_DIRECT_MR")); }

// Bytes to add to the ring slab. Only the paired path uses them.
inline constexpr size_t slab_region_bytes(bool requested, bool paired_32k, bool direct_mr_possible) noexcept {
    return (requested && paired_32k && direct_mr_possible) ? kRegionBytes : 0u;
}

// ring4 forwards in-place gathers only when they are split over both rails.
inline constexpr bool transport_supported(bool ring4, bool rsbal, size_t rsbal_min_bytes) noexcept {
    return !ring4 || (rsbal && rsbal_min_bytes <= kMinQuarterBytes);
}

struct Layout {
    bool                  valid = false;
    std::array<size_t, 4> offset{};        // microbatch start within the region
    std::array<size_t, 4> quarter_bytes{}; // bytes per rank
};

inline Layout plan_layout(int ma1, int mb1, int ma2, int mb2, size_t region_bytes) noexcept {
    Layout out{};
    if (region_bytes < kRegionBytes) return out;
    const int rows[kMicrobatches] = {ma1, mb1, ma2, mb2};
    for (int i = 0; i < kMicrobatches; ++i) {
        if (rows[i] <= 0 || rows[i] > ds41::paired_32k::kFullChunkTokens) return Layout{};
        const size_t q = static_cast<size_t>((rows[i] + 3) / 4) * kRowBytes;
        if (q < kMinQuarterBytes) return Layout{};
        out.quarter_bytes[static_cast<size_t>(i)] = q;
    }
    for (size_t c = 0; c < 2u; ++c) {
        const size_t a = 4u * out.quarter_bytes[2u * c];
        const size_t b = 4u * out.quarter_bytes[2u * c + 1u];
        if (a + b > kChunkRegionBytes) return Layout{};
        out.offset[2u * c]      = c * kChunkRegionBytes;
        out.offset[2u * c + 1u] = c * kChunkRegionBytes + a;
    }
    out.valid = true;
    return out;
}

// Part of the startup agreement: a rank with a different setting must not serve.
inline constexpr uint64_t kAgreeTag = 0x5033324B41474D52ULL; // "P32KAGMR"

inline uint64_t fold_startup_agreement(uint64_t h, bool requested) noexcept {
    return requested ? ds41::paired_32k::fold_u64_fnv1a(h, kAgreeTag) : h;
}

} // namespace ds41::prefill_ag_dmr
