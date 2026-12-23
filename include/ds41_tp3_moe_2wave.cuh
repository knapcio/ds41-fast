#pragma once

// ============================================================================
// ds41_tp3_moe_2wave.cuh: the all-reduce of DS41_TP3_MOE_2WAVE_AR where the epilogue does not take it over
// (ds41_tp3_moe_2wave.hpp). Launch it after ds41_ring_wait_peer_flags_1thread_kernel<3> on the same stream.
//
// The operands of the three ranks lie in [4][M][1280] order, the result is [M][5120]. The kernel is a template,
// so it exists only where it is launched.
// ============================================================================

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_tp3_moe_2wave.hpp"

#include <algorithm>
#include <cstdint>

namespace ds41::tp3_moe_2wave {

template <int W>
static __global__ void reduce_f32_kernel(
    const comm::GpuRingDevState* __restrict__ ds, float* __restrict__ out, int M, uint64_t seq_lag
) {
    static_assert(W == 3);
    using namespace ds41::comm;
    if (ds->fault_cached != 0u) return;
    const uint32_t sidx = ring_slot_index(ds->gpu_seq_counter - seq_lag, ds->initial_seq);
    const int self = static_cast<int>(ds->self_rank);
    const float4* r[W];
    r[self] = reinterpret_cast<const float4*>(ds->tx_buf[sidx]);
    for (int k = 0; k < W - 1; ++k) r[ring_peer_rank(self, k, W)] = reinterpret_cast<const float4*>(ds->rx_buf[sidx][k]);
    const float4* const r0 = r[0];
    const float4* const r1 = r[1];
    const float4* const r2 = r[2];

    // `i` runs over the operands in memory order, four columns at a time.
    constexpr int kBand4 = kBand / 4;
    float4* const dst = reinterpret_cast<float4*>(out);
    const int n = M * (kHidden / 4);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < n; i += static_cast<int>(gridDim.x * blockDim.x)) {
        const int row  = i / kBand4; // band * M + m
        const int band = row / M;
        const float4 a = __ldcv(r0 + i), b = __ldcv(r1 + i), c = __ldcv(r2 + i);
        dst[(row - band * M) * (kHidden / 4) + band * kBand4 + (i - row * kBand4)] = make_float4(
            ds41_ring_canonical_sum<W>(a.x, b.x, c.x, 0.0f), ds41_ring_canonical_sum<W>(a.y, b.y, c.y, 0.0f),
            ds41_ring_canonical_sum<W>(a.z, b.z, c.z, 0.0f), ds41_ring_canonical_sum<W>(a.w, b.w, c.w, 0.0f));
    }
}

inline cudaError_t launch_reduce_f32(const comm::GpuRingDevState* ds, float* out, int M, cudaStream_t stream) {
    if (ds == nullptr || out == nullptr || M <= 0 || (reinterpret_cast<uintptr_t>(out) & 15u) != 0u) return cudaErrorInvalidValue;
    const unsigned blocks = static_cast<unsigned>(std::min(48, std::max(1, (M * (kHidden / 4) + 255) / 256)));
    reduce_f32_kernel<3><<<blocks, 256, 0, stream>>>(ds, out, M, 0ull);
    return cudaPeekAtLastError();
}

} // namespace ds41::tp3_moe_2wave
