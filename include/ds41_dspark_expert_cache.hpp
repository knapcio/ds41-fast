#pragma once
// Routed experts of the draft model that are read from the drive on demand (one node, DS41_TP1_DSPARK_EXPERT_CACHE).
//
// The three draft layers share a pool of slots that is smaller than their 384 experts. The GPU looks at the experts a
// layer has chosen. If one is missing, one thread of one block asks the host through DsparkExpertPage and waits until the
// expert is there. No expert is ever left out, so the draft is the same as with all experts in memory.
//
//   this file                       the page that both sides share
//   ds41_dspark_expert_wait.cuh     the GPU side, a kernel between the router and the experts
//   ds41_dspark_expert_store.hpp    the host side: slots, replacement, reads, checks
//
// No CUDA types here: host tests include it directly.

#include "ds41_config.h"

#include <cstddef>
#include <cstdint>

namespace ds41::dspark_expert_cache {

inline constexpr int      kLayers  = ds41::kDsparkLayers;        // 3
inline constexpr int      kExperts = ds41::kDsparkRoutedExperts; // 128
inline constexpr int      kParts   = 3;                          // w1, w3, w2
inline constexpr int      kWords   = kExperts / 64;
inline constexpr uint64_t kUnit    = 256u; // addresses in the page count in these units from the start of the pool

// One page that both sides see. Every field has one writer.
struct alignas(64) DsparkExpertPage {
    // GPU -> host
    uint64_t req_seq;       // written last
    uint32_t call;          // the call that asks. Experts with this stamp are in use.
    uint32_t layer;
    uint64_t miss[kWords];  // experts the layer needs and does not have
    uint32_t gpu_fault;     // sticky: the GPU stopped waiting
    uint32_t live;          // number of the last call, so that the host knows when to look often
    uint64_t pad0[3];
    // host -> GPU
    alignas(64) uint64_t done_seq; // written last
    uint32_t fault;                // sticky
    uint32_t pad1;
    uint64_t evict[kLayers][kWords];          // experts that lose their slot
    alignas(64) uint32_t at[kParts][kExperts]; // where every expert in `miss` is now
    // GPU -> host: number of the last call that used an expert (least recently used goes first)
    alignas(64) uint32_t last_call[kLayers][kExperts];
};
static_assert(offsetof(DsparkExpertPage, done_seq) == 64u);
static_assert(offsetof(DsparkExpertPage, at) == 128u);
static_assert(sizeof(DsparkExpertPage) <= 4096u);

enum Fault : uint32_t { kFaultNone = 0u, kFaultRead = 1u << 0, kFaultTimeout = 1u << 1, kFaultStopped = 1u << 2 };

// What the wait kernel needs. `page` and the memory at `pool` are host memory, everything else is device memory.
inline constexpr int kStateWords = 3;
struct DsparkExpertWait {
    DsparkExpertPage* page    = nullptr;
    uint64_t*         d_state = nullptr;           // [kStateWords]: calls so far, requests so far, the fault that ended it
    const uint8_t*    pool    = nullptr;
    const uint8_t*    zero    = nullptr;           // as large as one tensor. Nobody writes it.
    const uint8_t**   d_weight[kParts][kLayers] = {}; // the pointer tables of the layers. w1 == nullptr: not resident
    int               layer = 0;
    constexpr bool active() const { return page != nullptr; }
};

} // namespace ds41::dspark_expert_cache
