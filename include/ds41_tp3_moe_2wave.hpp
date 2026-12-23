#pragma once

// ============================================================================
// ds41_tp3_moe_2wave.hpp: DS41_TP3_MOE_2WAVE_AR (default 0), the MoE all-reduce of three ranks in two waves.
//
// The routed W2 kernel computes 80 tiles of 64 columns. Without this switch the all-reduce of its output
// starts after the last tile. With it, W2 computes the first 60 tiles of every expert before any of the
// last 20, and each group is sent as soon as it is complete:
//
//   W2 on the GPU   [ columns 0..3839          ][ 3840..5119 ]
//   network                                     [ wave 0      ][ wave 1 ]
//
// Three ranks have a cable per peer, so a wave is one FP32 write per peer: no relay, no reduce-scatter.
// Both waves of a peer go through the same queue pairs in order. The flag of wave 1 therefore covers both,
// and the GPU waits with the kernel it already uses for a one-hop all-reduce.
//
// Bits: every rank gets the raw FP32 operands of the other two and computes RN(RN(r0 + r1) + r2) in rank
// order after the last flag. Only the order in memory differs from the one-wave all-reduce: [4][M][1280]
// (`index`) in place of [M][5120]. A wave holds whole bands, so each is one contiguous write.
//
// Three ranks, 17..64 rows, routed experts of width 768. The ranks have to agree (startup_tag).
// This part has no CUDA launches. The kernel is in ds41_tp3_moe_2wave.cuh, the wire op is MESH3_2WAVE_F32_1HOP.
// ============================================================================

#include "ds41_config.h"
#include "ds41_gpu_direct_ring.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ds41::tp3_moe_2wave {

inline constexpr const char* kEnv = "DS41_TP3_MOE_2WAVE_AR";

// Only "1" turns it on.
constexpr bool parse(const char* v) noexcept { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
constexpr bool recognised(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || ((v[0] == '0' || v[0] == '1') && v[1] == '\0');
}
constexpr bool applies(int world) noexcept { return world == 3; }
inline bool enabled(int world) noexcept { return applies(world) && parse(std::getenv(kEnv)); }

inline constexpr int kMinM    = 17; // up to 16 rows the all-reduce is short and W2 has few tiles to hide it behind
inline constexpr int kMaxM    = 64; // the lock-free W2 tiles of width 768 end here (moe_w2::lpt_mode_768)
inline constexpr int kHidden  = static_cast<int>(comm::kRingWormholeHiddenSize);
inline constexpr int kBand    = static_cast<int>(comm::kRingWormholeWaveCols);
inline constexpr int kW0Cols  = static_cast<int>(comm::kRingWormhole2WaveStripeW0Cols);
inline constexpr int kWaves   = static_cast<int>(comm::kRingWormhole2WaveNumWaves);
static_assert(kHidden == ds41::kHiddenSize);
static_assert(kW0Cols % kBand == 0 && kHidden % kBand == 0 && kW0Cols % 64 == 0 && kW0Cols < kHidden);

constexpr bool rows_ok(int M) noexcept { return M >= kMinM && M <= kMaxM; }

// Where column `col` of row `m` lies, in FP32 values. The same in the send and the receive buffers.
DS41_RING_HD inline constexpr size_t index(int M, int m, int col) noexcept {
    const int band = col / kBand;
    return (static_cast<size_t>(band) * static_cast<size_t>(M) + static_cast<size_t>(m)) * static_cast<size_t>(kBand) +
           static_cast<size_t>(col - band * kBand);
}

struct Wave {
    size_t off   = 0; // bytes
    size_t bytes = 0;
};
constexpr Wave wave(size_t M, int w) noexcept {
    const size_t w0 = M * static_cast<size_t>(kW0Cols) * sizeof(float);
    return w == 0 ? Wave{0, w0} : Wave{w0, M * static_cast<size_t>(kHidden - kW0Cols) * sizeof(float)};
}
constexpr size_t total_bytes(size_t M) noexcept { return M * static_cast<size_t>(kHidden) * sizeof(float); }

// Rows of a submitted slot, 0 if its description is not one this op can have.
inline size_t slot_rows(const comm::GpuDirectRingSlot& slot) noexcept {
    const size_t M = comm::ring_wormhole_2wave_unpack_M(slot.reserved0);
    const bool ok = M > 0u && slot.reserved0 == comm::ring_wormhole_2wave_pack_meta(static_cast<uint32_t>(M), kW0Cols) &&
                    slot.elem_count == static_cast<uint64_t>(M) * static_cast<uint64_t>(kHidden) &&
                    slot.dtype_bytes == sizeof(float) &&
                    total_bytes(M) <= slot.tx_capacity_bytes && total_bytes(M) <= slot.rx_capacity_bytes;
    return ok ? M : 0u;
}

// 0 unless the all-reduce really runs in two waves. Then it names everything the wire format depends on.
constexpr uint64_t startup_tag(bool on) noexcept {
    if (!on) return 0ull;
    uint64_t h = 0x5450334d32574156ull; // "TP3M2WAV"
    for (const uint64_t v : {uint64_t{1} /* format */, uint64_t{kMinM}, uint64_t{kMaxM}, uint64_t{kW0Cols}, uint64_t{kBand}})
        h = (h ^ v) * 1099511628211ull;
    return h;
}

// --- What the kernels do, for host tests --------------------------------------
// W1/W3 submits the op before W2 has computed anything. Returns the slot, null without a credit.
inline comm::GpuDirectRingSlot* host_begin(comm::GpuDirectRingControl* ctrl, int M, uint32_t flags, uint64_t* seq_out) noexcept {
    if (ctrl == nullptr || M <= 0) return nullptr;
    const uint64_t seq = ctrl->gpu_seq_counter + 1ull;
    if (!comm::ring_host_wait_send_credit(ctrl, seq)) return nullptr;
    comm::GpuDirectRingSlot& slot = ctrl->slots[comm::ring_slot_index(seq, ctrl->initial_seq)];
    slot.reserved0 = comm::ring_wormhole_2wave_pack_meta(static_cast<uint32_t>(M), static_cast<uint32_t>(kW0Cols));
    return comm::ring_host_try_submit_slot(ctrl, comm::GpuDirectRingOp::MESH3_2WAVE_F32_1HOP,
                                           static_cast<uint64_t>(M) * static_cast<uint64_t>(kHidden),
                                           static_cast<uint32_t>(sizeof(float)), flags, seq_out)
        ? &slot : nullptr;
}
// The CTA that finished the last tile of wave `w`.
inline void host_ring_wave(comm::GpuDirectRingSlot& slot, int w, uint64_t seq) noexcept {
    comm::ring_host_store_release(&slot.gpu_wave_ready_seq[w].seq, seq);
}
// `own`: this rank's operand in the same layout. `out` is [M][5120].
inline void host_reduce(const comm::GpuDirectRingSlot& slot, int self, const float* own, int M, float* out) noexcept {
    const comm::RingRankPtrs<float> p(slot, self, own);
    for (int m = 0; m < M; ++m)
        for (int c = 0; c < kHidden; ++c)
            out[static_cast<size_t>(m) * static_cast<size_t>(kHidden) + static_cast<size_t>(c)] =
                p.sum(index(M, m, c), [](float x) { return x; });
}

} // namespace ds41::tp3_moe_2wave
