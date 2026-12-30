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
//
// Rows from the ring. After a ring fault the receive buffer keeps whatever it held before. The second
// expert step adds the six parts of a row in the order of their slots, and each part waits for the one
// before it, so a row with a missing or repeated expert would never end. ring_row_* look at the six
// numbers when they come out of the buffer: a row that no router can have written gets experts of its
// own and weight 0 (rt_moe_pack_csr_kernel leaves the weight). The pass ends, and the host then fails it with the ring's fault.
// If the ring has no fault yet, the row itself raises one (kBadRowFault), so no answer goes on with stand-ins.
#include "ds41_arm64_wfet.hpp"
#include "ds41_config.h"

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace ds41::router_guard {

// The fault code of such a row in the ring's fault word (kRingStatusBadRow).
inline constexpr uint32_t kBadRowFault = 8u;

// Frozen 64-slot GPU fault store used verbatim whenever cfg_.max_slots <= kMaxActiveRequests (64).
// Keeping these field sizes and offsets immutable guarantees 0-byte PTX/SASS diff and zero extra
// memory on the default <= 64-slot path.
struct FaultSink {
    // Number of the forward that wrote the bad latent, 0 = never. A word counts only if it is newer
    // than the last reset of the slot, so a late kernel cannot blame the slot's next user.
    uint32_t slot_fault[kMaxActiveRequests];
    // Earliest token position of a bad KV latent recorded for this slot (UINT32_MAX = none).
    // Prevents an unreachable speculative KV fault on row r+1 from poisoning a completed row r.
    uint32_t slot_fault_pos[kMaxActiveRequests];
    // Host-mirrored last-cleared generation per slot (read by replay-safe Segment-C pack kernel).
    uint32_t slot_cleared[kMaxActiveRequests];
    // Current forward generation written by host before launch (read by captured CUDA graphs).
    uint32_t current_fault_seq;
    uint32_t head_row;   // kernel row + 1 of the last report, 0 = none
    uint32_t router_row; // same
    uint32_t ring_word;  // stands in for the ring's fault word when several nodes run without the GPU ring
};

static_assert(sizeof(FaultSink) == 784u, "FaultSink size must remain frozen at 784 bytes");
static_assert(offsetof(FaultSink, slot_fault) == 0u, "FaultSink::slot_fault offset frozen");
static_assert(offsetof(FaultSink, slot_fault_pos) == 256u, "FaultSink::slot_fault_pos offset frozen");
static_assert(offsetof(FaultSink, slot_cleared) == 512u, "FaultSink::slot_cleared offset frozen");
static_assert(offsetof(FaultSink, current_fault_seq) == 768u, "FaultSink::current_fault_seq offset frozen");
static_assert(offsetof(FaultSink, head_row) == 772u, "FaultSink::head_row offset frozen");
static_assert(offsetof(FaultSink, router_row) == 776u, "FaultSink::router_row offset frozen");
static_assert(offsetof(FaultSink, ring_word) == 780u, "FaultSink::ring_word offset frozen");

// Opt-in 128-slot pinned fault table allocated ONLY when cfg_.max_slots > kMaxActiveRequests (64).
// Scalar fields (current_fault_seq, head_row, router_row, ring_word) remain in FaultSink so
// g_fault_sink and all non-slot fault checks stay untouched.
struct FaultSinkExt {
    uint32_t slot_fault[kMaxSlots];
    uint32_t slot_fault_pos[kMaxSlots];
    uint32_t slot_cleared[kMaxSlots];
};

static_assert(sizeof(FaultSinkExt) == 1536u, "FaultSinkExt size must be 3 * 128 * 4 bytes");
static_assert(offsetof(FaultSinkExt, slot_fault) == 0u);
static_assert(offsetof(FaultSinkExt, slot_fault_pos) == 512u);
static_assert(offsetof(FaultSinkExt, slot_cleared) == 1024u);

// Pure-host accessors shared by Ds41Tp4Runtime and host unit tests so both exercise identical
// low-bank (<= 64) vs extended-bank (65..128) slot-fault indexing and rollback isolation.
inline int fault_slot_cap(const FaultSinkExt* ext) noexcept {
    return ext != nullptr ? kMaxSlots : kMaxActiveRequests;
}
inline uint32_t* fault_slot_arr(FaultSink* low, FaultSinkExt* ext) noexcept {
    return ext != nullptr ? ext->slot_fault : (low != nullptr ? low->slot_fault : nullptr);
}
inline const uint32_t* fault_slot_arr(const FaultSink* low, const FaultSinkExt* ext) noexcept {
    return ext != nullptr ? ext->slot_fault : (low != nullptr ? low->slot_fault : nullptr);
}
inline uint32_t* fault_slot_pos_arr(FaultSink* low, FaultSinkExt* ext) noexcept {
    return ext != nullptr ? ext->slot_fault_pos : (low != nullptr ? low->slot_fault_pos : nullptr);
}
inline const uint32_t* fault_slot_pos_arr(const FaultSink* low, const FaultSinkExt* ext) noexcept {
    return ext != nullptr ? ext->slot_fault_pos : (low != nullptr ? low->slot_fault_pos : nullptr);
}
inline uint32_t* fault_slot_cleared_arr(FaultSink* low, FaultSinkExt* ext) noexcept {
    return ext != nullptr ? ext->slot_cleared : (low != nullptr ? low->slot_cleared : nullptr);
}
inline const uint32_t* fault_slot_cleared_arr(const FaultSink* low, const FaultSinkExt* ext) noexcept {
    return ext != nullptr ? ext->slot_cleared : (low != nullptr ? low->slot_cleared : nullptr);
}
inline bool slot_faulted(const FaultSink* low, const FaultSinkExt* ext,
                         const uint32_t* cleared_seq, int slot_id) noexcept {
    const uint32_t* const arr = fault_slot_arr(low, ext);
    if (arr == nullptr || cleared_seq == nullptr || slot_id < 0 || slot_id >= fault_slot_cap(ext)) {
        return false;
    }
    return __atomic_load_n(arr + slot_id, __ATOMIC_ACQUIRE) >
           __atomic_load_n(cleared_seq + slot_id, __ATOMIC_ACQUIRE);
}
inline bool slot_faulted_at(const FaultSink* low, const FaultSinkExt* ext,
                            const uint32_t* cleared_seq, int slot_id, int32_t pos) noexcept {
    if (!slot_faulted(low, ext, cleared_seq, slot_id)) return false;
    const uint32_t* const pos_arr = fault_slot_pos_arr(low, ext);
    const uint32_t fpos = __atomic_load_n(pos_arr + slot_id, __ATOMIC_ACQUIRE);
    return pos < 0 || fpos <= static_cast<uint32_t>(pos);
}
inline void clear_slot_fault(FaultSink* low, FaultSinkExt* ext,
                             uint32_t* cleared_seq, int slot_id, uint32_t fault_seq) noexcept {
    const int cap = fault_slot_cap(ext);
    if (slot_id < 0 || slot_id >= cap) return;
    if (cleared_seq != nullptr) {
        __atomic_store_n(cleared_seq + slot_id, fault_seq, __ATOMIC_RELEASE);
    }
    if (uint32_t* const cl = fault_slot_cleared_arr(low, ext)) {
        __atomic_store_n(cl + slot_id, fault_seq, __ATOMIC_RELEASE);
    }
    if (uint32_t* const fp = fault_slot_pos_arr(low, ext)) {
        __atomic_store_n(fp + slot_id, UINT32_MAX, __ATOMIC_RELEASE);
    }
    if (low != nullptr || ext != nullptr) {
        ds41::arm64_dsb_sy();
    }
}
inline bool clear_rolled_back_slot_fault(FaultSink* low, FaultSinkExt* ext,
                                         uint32_t* cleared_seq, int slot_id,
                                         int32_t new_len, uint32_t fault_seq) noexcept {
    if (new_len < 0 || !slot_faulted(low, ext, cleared_seq, slot_id)) return false;
    const uint32_t* const pos_arr = fault_slot_pos_arr(low, ext);
    const uint32_t fpos = __atomic_load_n(pos_arr + slot_id, __ATOMIC_ACQUIRE);
    if (fpos >= static_cast<uint32_t>(new_len)) {
        clear_slot_fault(low, ext, cleared_seq, slot_id, fault_seq);
        return true;
    }
    return false;
}
inline void record_host_slot_fault(FaultSink* low, FaultSinkExt* ext,
                                   uint32_t& fault_seq, int slot_id) noexcept {
    uint32_t* const arr = fault_slot_arr(low, ext);
    if (arr == nullptr || slot_id < 0 || slot_id >= fault_slot_cap(ext)) return;
    ++fault_seq;
    __atomic_store_n(arr + slot_id, fault_seq, __ATOMIC_RELEASE);
    ds41::arm64_dsb_sy();
}

// Several nodes without the GPU ring still exchange the experts of a long prompt, over the host. The word for a
// refused row is then FaultSink::ring_word, and every check at the end of a pass or a slice looks at it, after
// the transport's own check. The caller has waited for the kernels.
template <class Hooks, class Read>
void check_ring_word(Hooks& hooks, Read word, int rank) {
    const auto add = [&](auto& check, auto poison) {
        if (!check) return;
        check = [check, word, rank, poison](auto... streams) -> bool {
            if (!check(streams...)) return false;
            if (word() == 0u) return true;
            std::fprintf(stderr, "[ds41_tp4] rank=%d FATAL: damaged expert numbers in a received row\n", rank);
            if (poison) poison();
            return false;
        };
    };
    add(hooks.check_fault, hooks.poison_ring);
    add(hooks.check_fault_joined, hooks.poison_ring);
    add(hooks.probe_fault, decltype(hooks.poison_ring){}); // a probe only asks
}

#if defined(__CUDACC__)
#define DS41_RING_ROW_HD __host__ __device__ __forceinline__
#else
#define DS41_RING_ROW_HD inline
#endif

// Every router writes its six experts in ascending order.
DS41_RING_ROW_HD bool ring_row_ok(int32_t e0, int32_t e1, int32_t e2, int32_t e3, int32_t e4, int32_t e5) {
    return e0 >= 0 && e0 < e1 && e1 < e2 && e2 < e3 && e3 < e4 && e4 < e5 && e5 < kNumRoutedExperts;
}
// The experts of a refused row: ascending, and other ones for the next rows, so that none gets them all.
DS41_RING_ROW_HD int32_t ring_row_stand_in(int row, int slot) {
    static_assert(kNumRoutedExperts == 64 * kTopK, "64 rows cover every expert once");
    return (row & 63) * kTopK + slot;
}
// The tail of a packed row as it is on the wire: six experts, then six weights. False for a refused row.
DS41_RING_ROW_HD bool ring_row_accept(uint32_t (&w)[12], int row) {
    if (ring_row_ok(static_cast<int32_t>(w[0]), static_cast<int32_t>(w[1]), static_cast<int32_t>(w[2]),
                    static_cast<int32_t>(w[3]), static_cast<int32_t>(w[4]), static_cast<int32_t>(w[5]))) return true;
    for (int s = 0; s < 6; ++s) {
        w[s]     = static_cast<uint32_t>(ring_row_stand_in(row, s));
        w[6 + s] = 0u;
    }
    return false;
}

#if defined(__CUDACC__)
static __constant__ uint32_t* g_ring_fault = nullptr; // the word that check_fault reads, set once by the runtime; null = one node

// For a refused row. The first fault stays, so a row that is bad because the ring failed keeps the ring's reason.
__device__ inline void report_ring_row() {
    uint32_t* const f = g_ring_fault;
    if (f != nullptr && *const_cast<const volatile uint32_t*>(f) == 0u) atomicCAS_system(f, 0u, kBadRowFault);
}

// Expert `slot` of row `row`. `ids` are its six experts in the packed row, 16-byte aligned: 24 bytes of one sector.
__device__ __forceinline__ int32_t ring_row_expert(const int32_t* ids, int row, int slot, bool& ok) {
    const uint4 a = __ldg(reinterpret_cast<const uint4*>(ids));
    const uint2 b = __ldg(reinterpret_cast<const uint2*>(ids + 4));
    const int32_t e[6] = {static_cast<int32_t>(a.x), static_cast<int32_t>(a.y), static_cast<int32_t>(a.z),
                          static_cast<int32_t>(a.w), static_cast<int32_t>(b.x), static_cast<int32_t>(b.y)};
    ok = ring_row_ok(e[0], e[1], e[2], e[3], e[4], e[5]);
    if (!ok && slot == 0) report_ring_row();
    return ok ? (slot < 3 ? (slot == 0 ? e[0] : slot == 1 ? e[1] : e[2]) : (slot == 3 ? e[3] : slot == 4 ? e[4] : e[5]))
              : ring_row_stand_in(row, slot);
}
// Third `part` (0..2) of the 48-byte tail `tail` of a packed row, into the lists of the experts and weights.
__device__ __forceinline__ void ring_row_unpack(const uint4* tail, int part, int row, int32_t* eids6, float* rw6) {
    uint32_t w[12];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const uint4 v = tail[i];
        w[4 * i] = v.x; w[4 * i + 1] = v.y; w[4 * i + 2] = v.z; w[4 * i + 3] = v.w;
    }
    if (!ring_row_accept(w, row) && part == 0) report_ring_row();
    uint32_t* const ep = reinterpret_cast<uint32_t*>(eids6);
    uint32_t* const rp = reinterpret_cast<uint32_t*>(rw6);
    if (part == 0) {
        ep[0] = w[0]; ep[1] = w[1]; ep[2] = w[2]; ep[3] = w[3];
    } else if (part == 1) {
        ep[4] = w[4]; ep[5] = w[5]; rp[0] = w[6]; rp[1] = w[7];
    } else {
        rp[2] = w[8]; rp[3] = w[9]; rp[4] = w[10]; rp[5] = w[11];
    }
}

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
