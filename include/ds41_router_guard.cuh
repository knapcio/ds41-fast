#pragma once
// Rows with fewer than six eligible experts (NaN router scores, or scores below -1e30) and rows
// whose score sum is not finite have no valid routing.
//
// The top-k selectors mark a missing expert with 1 << 29. Passed on, that ID made the CSR
// packers read an unset expert offset and write through it. The helpers below run in every
// selector, between selection and output: an invalid row gets distinct, in-range expert IDs and
// weight 0, so every consumer of the CSR keeps its invariants, and the row is reported for the
// request-level quarantine (ds41_numeric_guard.hpp). Valid rows are untouched.
#include "ds41_config.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#include <cstdint>

namespace ds41::router_guard {

inline constexpr int kMaxRows = 128; // decode batches (kDecodeGraphMaxM)

// Host-mapped. The host sets the mode before each forward, after the previous one has been
// synchronized; kernels only write the fault words, and only for invalid rows.
struct FaultSink {
    enum Mode : int32_t {
        kRow,     // decode: kernel row m is batch row m -> row_fault[m]
        kSlot,    // the whole forward belongs to `slot`
        kRowSlot, // batched prefill: kernel row m belongs to row_slot[m]
        kAnySlot, // sharded batched prefill: the row is not known, report every slot in `slots`
    };
    int32_t        mode;
    int32_t        slot;
    int32_t        rows;
    uint64_t       slots;
    const int32_t* row_slot;
    uint32_t       row_fault[kMaxRows];
    uint32_t       slot_fault[kMaxSlots]; // sticky until the slot is reset
};

#if defined(__CUDACC__)
static __constant__ FaultSink* g_fault_sink = nullptr; // set once by the runtime; null = no report

__device__ inline void report(int m) {
    FaultSink* const s = g_fault_sink;
    if (s == nullptr || m < 0) return;
    auto mark = [&](int slot) { if (slot >= 0 && slot < kMaxSlots) s->slot_fault[slot] = 1u; };
    switch (s->mode) {
        case FaultSink::kRow:     if (m < kMaxRows) s->row_fault[m] = 1u; break;
        case FaultSink::kSlot:    mark(s->slot); break;
        case FaultSink::kRowSlot: if (m < s->rows) mark(s->row_slot[m]); break;
        default:
            for (int i = 0; i < kMaxSlots; ++i) if ((s->slots >> i) & 1u) mark(i);
    }
}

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
