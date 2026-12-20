#pragma once

// Included inside the P24A kernel namespace and directly by the host fixture.
// No CUDA headers or library declarations inside the runtime's anonymous namespace.
#ifdef __CUDACC__
#define DS41_PP_HD __host__ __device__ __forceinline__
#else
#define DS41_PP_HD inline
#endif

namespace p39e {

// Each half-warp stores four rows of eight floats. Rotate by eight banks
// per row so the four stores occupy disjoint quarters of the 32 banks.
// XOR is its own inverse for the warp-wide float4 readback.
DS41_PP_HD constexpr int out_vec(int row, int vec) noexcept {
    return vec ^ ((row & 3) << 1);
}

// Default split W2 uses two sibling N tiles, short Mode 1 uses four.
// Keep the original division for override widths and partial groups.
DS41_PP_HD constexpr int tile_row(int work, int siblings) noexcept {
    return siblings == 2 ? work >> 1 : siblings == 4 ? work >> 2 :
           siblings == 1 ? work : work / siblings;
}

#ifndef DS41_GPU_DIRECT_RING_SLOTS
#define DS41_GPU_DIRECT_RING_SLOTS 5u
#endif

// Only the shared projection is independent of the TX descriptor. B0 can
// wait for the A tail and B1 for its deferred drains. From band kGpuDirectRingSlots on,
// a reservation recycles a slot from this half and can trail a lag-1 RX.
// Do not change the actual reserve, signal, wait or reduce sequence.
inline constexpr bool stage_before_credit(bool enabled, int band, bool previous_drain,
                                           bool lag1, bool ahead,
                                           int ring_slots = static_cast<int>(DS41_GPU_DIRECT_RING_SLOTS)) noexcept {
    return enabled && lag1 && !ahead && (band >= ring_slots || (previous_drain && band < 2));
}

enum class Addend { none, band, external };

// A may have an external shared projection while B uses the band. Without
// shared work, slot zero is a bitwise copy (adding +0 changes negative zero).
template<bool Fused>
DS41_PP_HD constexpr Addend addend(unsigned slot, bool in_band, bool external,
                                   int limit, int token) noexcept {
    if (Fused || slot != 0u) return Addend::band;
    if (external && (!in_band || token < limit)) return Addend::external;
    return in_band ? Addend::band : Addend::none;
}

// Match the canonical router's initial (-1e30, 1<<29) candidate. Zero
// means ineligible (including NaN), so a winner can be masked in place.
// Equal scores, including opposite signed zeros, share a key.
inline constexpr int missing_expert = 1 << 29;
DS41_PP_HD constexpr unsigned router_key(float score, unsigned bits) noexcept {
    if (!(score >= -1e30f)) return 0u;
    if (score == 0.0f) return 0x80000000u;
    return bits & 0x80000000u ? ~bits : (bits ^ 0x80000000u);
}

DS41_PP_HD constexpr int precedes(int id, int index, int other, int other_index) noexcept {
    return other < id || (other == id && other_index < index);
}

} // namespace p39e

#undef DS41_PP_HD
