#pragma once
// DS41_IDX_SPLIT: the exchange of the decode history search (see IdxSplit in ds41_decode_graph.hpp).
// Each rank sends the top-512 lists of its own rows. Only logical key IDs travel: every rank
// resolves its own physical pages afterwards. One packet row per row a rank may own, so the
// size of the AllGather depends on the row count alone.

#include "ds41_config.h"
#include "ds41_decode_graph.hpp"

#include <cstdint>

namespace ds41::longctx {
using ds41::runtime::IdxSplit;

// rows: this rank's rows in packet order, -1 for an empty packet row.
static __global__ void idx_split_pack_kernel(const int32_t* __restrict__ top, const int32_t* __restrict__ counts,
                                             const int32_t* __restrict__ rows, int32_t* __restrict__ packet) {
    const int j = static_cast<int>(blockIdx.x);
    const int row = rows[j];
    const int n = row >= 0 ? counts[row] : 0;
    int32_t* out = packet + static_cast<size_t>(j) * IdxSplit::words;
    for (int k = static_cast<int>(threadIdx.x); k < IdxSplit::words; k += static_cast<int>(blockDim.x)) {
        out[k] = k < n ? top[static_cast<size_t>(row) * kIndexTopK + k]
               : k == kIndexTopK ? n : k == kIndexTopK + 1 ? row : 0;
    }
}

// packets: [ranks][cap][words]. Writes the lists of every owned row; readers stop at the count.
static __global__ void idx_split_unpack_kernel(const int32_t* __restrict__ packets, int32_t* __restrict__ top,
                                               int32_t* __restrict__ counts, int cap) {
    const int j = static_cast<int>(blockIdx.x), rank = static_cast<int>(blockIdx.y);
    const int32_t* in = packets + (static_cast<size_t>(rank) * cap + j) * IdxSplit::words;
    const int row = in[kIndexTopK + 1];
    if (row < 0) return;
    const int n = in[kIndexTopK];
    for (int k = static_cast<int>(threadIdx.x); k < n; k += static_cast<int>(blockDim.x))
        top[static_cast<size_t>(row) * kIndexTopK + k] = in[k];
    if (threadIdx.x == 0) counts[row] = n;
}

template<class Gather>
inline bool launch_idx_split_exchange(const IdxSplit& plan, int32_t* top, int32_t* counts, const int32_t* rows,
                                      int32_t* packet, int32_t* gathered, cudaStream_t stream, const Gather& gather) {
    const int cap = plan.cap();
    idx_split_pack_kernel<<<cap, 256, 0, stream>>>(top, counts, rows, packet);
    if (cudaPeekAtLastError() != cudaSuccess || !gather(packet, gathered, plan.bytes(), stream)) return false;
    idx_split_unpack_kernel<<<dim3(cap, IdxSplit::ranks), 256, 0, stream>>>(gathered, top, counts, cap);
    return cudaPeekAtLastError() == cudaSuccess;
}
} // namespace ds41::longctx
