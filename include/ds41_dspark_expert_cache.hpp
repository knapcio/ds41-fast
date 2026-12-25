#pragma once
// Routed experts of the draft model that are read from the drive on demand (one node, DS41_TP1_DSPARK_EXPERT_CACHE).
//
// The three draft layers hold as many experts as fit into `slots`. The GPU looks at the experts a layer has chosen. If one
// is missing, one thread of one block asks the host through DsparkExpertPage and waits until the expert is there. No expert
// is ever left out, so the draft is the same as with all experts in memory.
//
// This header has no CUDA types: host tests include it directly.

#include "ds41_config.h"

#include <cstddef>
#include <cstdint>

namespace ds41::dspark_expert_cache {

inline constexpr int      kLayers  = ds41::kDsparkLayers;        // 3
inline constexpr int      kExperts = ds41::kDsparkRoutedExperts; // 128
inline constexpr int      kWords   = kExperts / 64;
inline constexpr uint16_t kNoSlot  = 0xFFFFu;

// One page that both sides see. Every field has one writer.
struct alignas(64) DsparkExpertPage {
    // GPU -> host
    uint64_t req_seq;       // written last
    uint32_t call;          // the call that asks. Experts with this stamp are in use.
    uint32_t layer;
    uint64_t miss[kWords];  // experts the layer needs and does not have
    uint64_t pad0[4];
    // host -> GPU
    alignas(64) uint64_t done_seq; // written last
    uint32_t fault;                // sticky
    uint32_t pad1;
    uint64_t evict[kLayers][kWords]; // experts that lose their slot
    alignas(64) uint16_t slot[kExperts]; // the slot of every expert in `miss`
    // GPU -> host: number of the last call that used an expert (least recently used goes first)
    alignas(64) uint32_t last_call[kLayers][kExperts];
};
static_assert(offsetof(DsparkExpertPage, done_seq) == 64u);
static_assert(offsetof(DsparkExpertPage, slot) == 128u);
static_assert(offsetof(DsparkExpertPage, last_call) == 384u);
static_assert(sizeof(DsparkExpertPage) <= 4096u);

enum Fault : uint32_t { kFaultNone = 0u, kFaultRead = 1u << 0, kFaultTimeout = 1u << 1, kFaultStopped = 1u << 2 };

// What the wait kernel needs. `page` is host memory, all other pointers are device memory.
struct DsparkExpertWait {
    DsparkExpertPage* page = nullptr;
    uint64_t*         d_state = nullptr;   // [0] calls so far, [1] requests so far
    uint32_t*         d_fault = nullptr;   // sticky copy of the fault
    const uint8_t**   d_w1[kLayers] = {};  // the pointer tables of the layers. w1 == nullptr: not resident
    const uint8_t**   d_w3[kLayers] = {};
    const uint8_t**   d_w2[kLayers] = {};
    const uint8_t*    slot_base = nullptr;
    uint64_t          slot_bytes = 0u;
    uint32_t          off_w3 = 0u, off_w2 = 0u; // w1 is at the start of a slot
    int               layer = 0;
    constexpr bool active() const { return page != nullptr; }
};

} // namespace ds41::dspark_expert_cache
