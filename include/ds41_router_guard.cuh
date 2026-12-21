#pragma once
// GPU side of the numerical fault reports, and the repair of unroutable MoE rows.
//
// Reports. Kernels store into a host-mapped FaultSink, only for a bad row, so healthy rows cost a
// compare. The host prints every report on every rank ("numerical fault rank=R ...") and decides
// what it means:
//   slot_fault  NaN/Inf in a KV latent that is stored for this slot. Ends the request.
//   head_row    NaN/Inf hidden state or logit in a sampled row. For the log; the request ends
//               through the fault score (ds41_numeric_guard.hpp), which knows its owner.
//   router_row  A row without a valid routing. For the log only: kernel rows are not batch rows
//               once a prefill is sharded or cropped, and such a row already has NaN in its hidden
//               state, so the KV latent or the head check reports it with the right owner.
//
// Repair. Rows with fewer than six eligible experts (NaN router scores, or scores below -1e30) and
// rows whose score sum is not finite have no valid routing. The top-k selectors mark a missing
// expert with 1 << 29. Passed on, that ID made the CSR packers read an unset expert offset and
// write through it. The helpers below run in every selector, between selection and output: an
// invalid row gets distinct, in-range expert IDs and weight 0, so every consumer of the CSR keeps
// its invariants. Valid rows are untouched.
#include "ds41_config.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#include <cstdint>

namespace ds41::router_guard {

struct FaultSink {
    // Number of the forward that wrote the bad latent, 0 = never. A word counts only if it is newer
    // than the last reset of the slot, so a late kernel cannot blame the slot's next user.
    uint32_t slot_fault[kMaxSlots];
    // Earliest token position of a bad KV latent recorded for this slot (UINT32_MAX = none).
    // Prevents an unreachable speculative KV fault on row r+1 from poisoning a completed row r.
    uint32_t slot_fault_pos[kMaxSlots];
    // Host-mirrored last-cleared generation per slot (read by replay-safe Segment-C pack kernel).
    uint32_t slot_cleared[kMaxSlots];
    // Current forward generation written by host before launch (read by captured CUDA graphs).
    uint32_t current_fault_seq;
    uint32_t head_row;   // kernel row + 1 of the last report, 0 = none
    uint32_t router_row; // same
};

#if defined(__CUDACC__)
static __constant__ FaultSink* g_fault_sink = nullptr; // set once by the runtime; null = no report

__device__ inline void report(int m) { if (FaultSink* const s = g_fault_sink) s->router_row = static_cast<uint32_t>(m) + 1u; }
__device__ inline void report_head(int m) { if (FaultSink* const s = g_fault_sink) s->head_row = static_cast<uint32_t>(m) + 1u; }

// Selectors that hold a row's K winners in one thread, sorted by ID (a missing one sorts last).
// Returns true for an invalid row; the caller then writes weight 0.
template <int K_MAX>
__device__ __forceinline__ bool repair_sorted(
    int32_t (&id)[K_MAX], double denom, int m, int k = K_MAX, int n_experts = kNumRoutedExperts,
    bool report_row = true
) {
    if (id[k - 1] < n_experts && denom < 1e300) return false;
    uint32_t used = 0u;
    int valid = 0;
    for (int i = 0; i < k; ++i) {
        if (id[i] >= n_experts) continue;
        ++valid;
        if (id[i] < 32) used |= 1u << id[i];
    }
    for (int i = valid; i < k; ++i) {
        const int e = __ffs(static_cast<int>(~used)) - 1;
        used |= 1u << e;
        int at = i; // keep ascending order; all weights of the row are 0
        for (; at > 0 && id[at - 1] > e; --at) id[at] = id[at - 1];
        id[at] = e;
    }
    if (report_row) report(m);
    return true;
}

// Selectors that hold winner `lane` in lane 0..5 of a warp. Only these six lanes may call it.
__device__ __forceinline__ bool repair_lanes(int32_t& my_id, double denom, int lane, int m) {
    const unsigned missing = __ballot_sync(0x3Fu, my_id >= kNumRoutedExperts);
    if (missing == 0u && denom < 1e300) return false;
    uint32_t used = 0u;
    for (int j = 0; j < kTopK; ++j) {
        const int32_t id = __shfl_sync(0x3Fu, my_id, j);
        if (id < 32) used |= 1u << id;
    }
    if ((missing >> lane) & 1u) {
        uint32_t free_ids = ~used;
        for (int skip = __popc(missing & ((1u << lane) - 1u)); skip > 0; --skip) free_ids &= free_ids - 1u;
        my_id = __ffs(static_cast<int>(free_ids)) - 1;
    }
    if (lane == 0) report(m);
    return true;
}
#endif

} // namespace ds41::router_guard
