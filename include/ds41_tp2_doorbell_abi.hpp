#pragma once

// ============================================================================
// include/ds41_tp2_doorbell_abi.hpp — Canonical Single-Source-of-Truth TP=2
//   GPU <-> CPU 4-Slot Ring Doorbell ABI & Split Resident/Staging Slot Table
//
// Shared by BOTH:
//   - CUDA split-dispatch MoE kernels (`include/ds41_tp2_split_moe.cuh`)
//   - Host NVMe io_uring proxy thread  (`include/ds41_tp2_nvme_proxy.hpp`)
//
// Memory Placement & Coherence Contract (Grace-Blackwell GB10 Unified Memory):
//   - `Tp2DoorbellAbi` is a 4,096 B (`alignas(128)`) standard-layout POD struct
//     placed in coherent `HOST_NUMA` VMM memory.
//   - Cache lines are strictly partitioned by writer to avoid C2C false sharing:
//       * CL0 (0..127)    : GPU -> CPU monotonic `req_seq` & `promo_done_seq`
//       * CL1 (128..255)  : CPU -> GPU `done_seq` (`w2_done_seq`), sticky `fault`/`fault_code`,
//                           `out_cold_served`, `out_num_promotions`, `out_promo_seq`,
//                           and `w13_done_seq` (Role-Major W13 6.000 MiB early wakeup;
//                           credit: Christopher Owen `spark-ds41f` `_reader.c` ABI v5)
//       * CL2 (256..383)  : GPU -> CPU non-blocking lookahead seqlock
//       * CL3..6 (384..895): 4-slot GPU -> CPU request ring (`slots[seq & 3]`),
//                           128 B (1 cache line) per slot!
//       * CL7..31 (896..4095): CPU -> GPU Mode A `out_promotions[100]` (32 B each)
//   - Producer backpressure: before writing `slots[next_seq & 3]`, the GPU
//     (or host submitter) MUST wait until `done_seq >= next_seq - 4` (for
//     `next_seq > 4`). This eliminates overwrite races on fire-and-forget
//     all-hot LRU updates (`nc == 0`) while keeping strict sequential lockstep!
//   - ARM64 C2C release ordering: CPU issues `dmb osh` (`abi_host_to_gpu_dma_fence`)
//     immediately BEFORE `done_seq` release store, and GPU reads slot pointers
//     via `ld.acquire.sys.global.u64`.
//   - Clean split pointer tables (`Tp2SplitSlotTable`):
//       * `hot_slot_ptrs[40][384]`     : persistent resident experts ONLY
//         (`cudaMalloc` in Mode A, or persistent 4x1,008 MiB VMM in Mode B)
//       * `cold_staging_ptrs[40][384]` : transient single-layer cold staging
//         pointers ONLY, cleared back to `nullptr` after Phase B / promotion!
//     Staged entries address 9.000 MiB (`9,437,184 B`) raw-UE8M0 expert blobs with
//     sub-offsets `kTp2AbiOffW1..kTp2AbiOffS2`. A resident entry is a slot reference:
//     the same raw blob, or a compact slot when bit 0 is set (`ds41_tp2_compact_slot.hpp`).
// ============================================================================

#include "ds41_arm64_wfet.hpp"
#include "ds41_config.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace ds41::tp2 {

// ============================================================================
// 1. Canonical Doorbell & Uniform 9.000 MiB Raw-UE8M0 Blob Constants
// ============================================================================

inline constexpr uint32_t kTp2DoorbellCacheLine     = 128u;  // GB10 128 B coherence granule
inline constexpr uint32_t kTp2DoorbellRingSlots     = 4u;    // 4-slot GPU -> CPU request ring
inline constexpr uint32_t kTp2DoorbellRingMask      = kTp2DoorbellRingSlots - 1u;
inline constexpr size_t   kTp2DoorbellBytes         = 4096u; // Single 4 KiB HOST_NUMA page
inline constexpr uint32_t kTp2DoorbellNumLayers     = static_cast<uint32_t>(ds41::kNumLayers);        // 40
inline constexpr uint32_t kTp2DoorbellNumExperts    = static_cast<uint32_t>(ds41::kNumRoutedExperts); // 384
inline constexpr uint32_t kTp2DoorbellBitmapWords   = (kTp2DoorbellNumExperts + 63u) / 64u;           // 6
inline constexpr uint32_t kTp2DoorbellLookaheadMaxK = 6u;
inline constexpr uint32_t kTp2DoorbellLookaheadLayer2 = 1u << 16; // in prefetch_eids: of layer prefetch_layer + 1
inline constexpr uint32_t kTp2DoorbellMaxPromotions = 100u;  // 100 x 32 B = 3,200 B -> 4,096 B exact!

// Mirrors ds41::comm::kRingStatusTransportFailed (= 3u) without pulling in ring headers.
inline constexpr uint32_t kTp2RingStatusTransportFailed = 3u;
// Stops the ring after a failed read. An earlier fault keeps its code, which says what went wrong first.
inline void latch_ring_fault(uint32_t* word) noexcept {
    uint32_t none = 0u;
    (void)__atomic_compare_exchange_n(word, &none, kTp2RingStatusTransportFailed, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    ds41::arm64_dsb_sy();
}

// Uniform 9.000 MiB Role-Major W13/W2 raw-UE8M0 expert blob geometry (packer, kernels, NVMe proxy).
//   W13 block (6.000 MiB = 48 x 128 KiB): [W1, W3, S1, S3, 24 KiB zero pad]
//   W2  block (3.000 MiB = 24 x 128 KiB): [W2, S2, 12 KiB zero tail pad]
inline constexpr size_t kTp2AbiW1Bytes        = 2949120u; // [1152, 2560] MXFP4
inline constexpr size_t kTp2AbiW3Bytes        = 2949120u; // [1152, 2560] MXFP4
inline constexpr size_t kTp2AbiW2Bytes        = 2949120u; // [5120,  576] MXFP4
inline constexpr size_t kTp2AbiS1Bytes        =  184320u; // [1152,  160] UE8M0
inline constexpr size_t kTp2AbiS3Bytes        =  184320u; // [1152,  160] UE8M0
inline constexpr size_t kTp2AbiS2Bytes        =  184320u; // [5120,   36] UE8M0
inline constexpr size_t kTp2AbiOffW1          = 0u;
inline constexpr size_t kTp2AbiOffW3          = kTp2AbiOffW1 + kTp2AbiW1Bytes;    // 2,949,120 B (64 KiB TMA)
inline constexpr size_t kTp2AbiOffS1          = kTp2AbiOffW3 + kTp2AbiW3Bytes;    // 5,898,240 B (64 KiB / 4 KiB)
inline constexpr size_t kTp2AbiOffS3          = kTp2AbiOffS1 + kTp2AbiS1Bytes;    // 6,082,560 B (4 KiB)
inline constexpr size_t kTp2AbiW13BlockBytes  = 6u * 1024u * 1024u;               // 6,291,456 B (6.000 MiB = 48 x 128 KiB)
inline constexpr size_t kTp2AbiW13PadBytes    = kTp2AbiW13BlockBytes - (kTp2AbiOffS3 + kTp2AbiS3Bytes); // 24,576 B
inline constexpr size_t kTp2AbiOffW2          = kTp2AbiW13BlockBytes;             // 6,291,456 B (1 MiB / 64 KiB TMA)
inline constexpr size_t kTp2AbiOffS2          = kTp2AbiOffW2 + kTp2AbiW2Bytes;    // 9,240,576 B (64 KiB / 4 KiB)
inline constexpr size_t kTp2AbiRawRecordBytes = kTp2AbiOffS2 + kTp2AbiS2Bytes;    // 9,424,896 B (Role-Major payload)
inline constexpr size_t kTp2AbiW2BlockBytes   = 3u * 1024u * 1024u;               // 3,145,728 B (3.000 MiB = 24 x 128 KiB)
inline constexpr size_t kTp2AbiSlotStrideBytes = 9u * 1024u * 1024u;              // 9,437,184 B (9.000 MiB = 72 x 128 KiB)
inline constexpr uint32_t kTp2AbiW13MdtsChunks = 48u;                             // 48 x 128 KiB = 6 x 8 mod-8 SQEs
inline constexpr uint32_t kTp2AbiW2MdtsChunks  = 24u;                             // 24 x 128 KiB = 3 x 8 mod-8 SQEs

static_assert(kTp2DoorbellNumLayers == 40u);
static_assert(kTp2DoorbellNumExperts == 384u);
static_assert(kTp2DoorbellBitmapWords == 6u);
static_assert(kTp2AbiOffW1 == 0u && kTp2AbiOffW3 == 2949120u &&
              kTp2AbiOffS1 == 5898240u && kTp2AbiOffS3 == 6082560u &&
              kTp2AbiOffW2 == 6291456u && kTp2AbiOffS2 == 9240576u);
static_assert(kTp2AbiW13PadBytes == 24576u);
static_assert(kTp2AbiRawRecordBytes == 9424896u);
static_assert(kTp2AbiSlotStrideBytes == 9437184u);
static_assert(kTp2AbiW13BlockBytes + kTp2AbiW2BlockBytes == kTp2AbiSlotStrideBytes);
static_assert(kTp2AbiW13MdtsChunks * (128u * 1024u) == kTp2AbiW13BlockBytes && (kTp2AbiW13MdtsChunks % 8u) == 0u);
static_assert(kTp2AbiW2MdtsChunks * (128u * 1024u) == kTp2AbiW2BlockBytes && (kTp2AbiW2MdtsChunks % 8u) == 0u);

enum Tp2DoorbellFault : uint32_t {
    kTp2FaultNone    = 0u,
    kTp2FaultTimeout = 1u,
    kTp2FaultIoError = 2u,
    kTp2FaultInvalid = 3u,
    kTp2FaultOverCap = 4u,
    kTp2FaultAborted = 5u,
};

enum Tp2DoorbellFlags : uint32_t {
    kTp2DoorbellFlagNone           = 0u,
    kTp2DoorbellFlagNoAdmit        = 1u << 0, // Stage-only without mutating decode directory
    kTp2DoorbellFlagScratchSubpass = 1u << 1, // Wide batch (M*6 > min_layer_cap) sub-pass
    kTp2DoorbellFlagLruOnly        = 1u << 2, // All-hot LRU update (nc == 0, fire-and-forget)
    kTp2DoorbellFlagRoleMajorSplit = 1u << 3, // Two-phase W13 (6 MiB) -> W2 (3 MiB) pipelined wakeup
    kTp2DoorbellFlagEarlyPromote   = 1u << 4, // Role-major, Mode A: promotion records come with W13, see early_promo_seq
    kTp2DoorbellFlagRecordsTaken   = 1u << 5, // the GPU has its own copy of all earlier out_promotions[], not yet their buffers
};

enum Tp2DoorbellPhaseKind : uint16_t {
    kTp2PhaseDecodeSplit = 0u,
    kTp2PhasePrefillBank = 1u,
};

// ============================================================================
// 2. Host & Device System-Scope Coherency Helpers
// ============================================================================

inline void abi_host_to_gpu_dma_fence() noexcept {
#if defined(__aarch64__) && !defined(__CUDA_ARCH__)
    asm volatile("dmb osh" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

inline uint64_t abi_host_load_acquire_u64(const uint64_t* ptr) noexcept {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

inline void abi_host_store_release_u64(uint64_t* ptr, uint64_t val) noexcept {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
    ds41::arm64_dsb_sy();
}

inline uint64_t abi_host_load_relaxed_u64(const uint64_t* ptr) noexcept {
    return __atomic_load_n(ptr, __ATOMIC_RELAXED);
}

inline void abi_host_store_relaxed_u64(uint64_t* ptr, uint64_t val) noexcept {
    __atomic_store_n(ptr, val, __ATOMIC_RELAXED);
}

inline uint32_t abi_host_load_acquire_u32(const uint32_t* ptr) noexcept {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

inline void abi_host_store_release_u32(uint32_t* ptr, uint32_t val) noexcept {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
    ds41::arm64_dsb_sy();
}

inline uint32_t abi_host_load_relaxed_u32(const uint32_t* ptr) noexcept {
    return __atomic_load_n(ptr, __ATOMIC_RELAXED);
}

inline void abi_host_store_relaxed_u32(uint32_t* ptr, uint32_t val) noexcept {
    __atomic_store_n(ptr, val, __ATOMIC_RELAXED);
}

inline int32_t abi_host_load_acquire_i32(const int32_t* ptr) noexcept {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

inline void abi_host_store_release_i32(int32_t* ptr, int32_t val) noexcept {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
    ds41::arm64_dsb_sy();
}

inline const uint8_t* abi_host_load_acquire_ptr(const uint8_t* const* ptr) noexcept {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

inline void abi_host_store_release_ptr(const uint8_t** ptr, const uint8_t* val) noexcept {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
    ds41::arm64_dsb_sy();
}

#ifdef __CUDACC__

__device__ __forceinline__ const uint8_t* abi_dev_ld_acquire_sys_ptr(const uint8_t* const* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned long long val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
    return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(val));
#else
    return *reinterpret_cast<const uint8_t* const volatile*>(addr);
#endif
}

__device__ __forceinline__ void abi_dev_st_release_sys_ptr(const uint8_t** addr, const uint8_t* val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    const unsigned long long raw = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(val));
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(addr), "l"(raw) : "memory");
#else
    *reinterpret_cast<const uint8_t* volatile*>(addr) = val;
#endif
}

__device__ __forceinline__ int32_t abi_dev_ld_acquire_sys_i32(const int32_t* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    int32_t val;
    asm volatile("ld.acquire.sys.global.s32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
#else
    return *reinterpret_cast<const volatile int32_t*>(addr);
#endif
}

__device__ __forceinline__ uint32_t abi_dev_ld_acquire_sys_u32(const uint32_t* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t val;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
#else
    return *reinterpret_cast<const volatile uint32_t*>(addr);
#endif
}

__device__ __forceinline__ uint32_t abi_dev_ld_relaxed_sys_u32(const uint32_t* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t val;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
#else
    return *reinterpret_cast<const volatile uint32_t*>(addr);
#endif
}

__device__ __forceinline__ uint64_t abi_dev_ld_acquire_sys_u64(const uint64_t* addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned long long val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(addr) : "memory");
    return static_cast<uint64_t>(val);
#else
    return *reinterpret_cast<const volatile uint64_t*>(addr);
#endif
}

__device__ __forceinline__ void abi_dev_st_release_sys_u64(uint64_t* addr, uint64_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u64 [%0], %1;"
                 :: "l"(addr), "l"(static_cast<unsigned long long>(val)) : "memory");
#else
    *reinterpret_cast<volatile uint64_t*>(addr) = val;
#endif
}

__device__ __forceinline__ void abi_dev_fence_acq_rel_sys() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint32_t abi_dev_atomic_or_sys_u32(uint32_t* addr, uint32_t mask) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
    return atomicOr_system(addr, mask);
#else
    return atomicOr(addr, mask);
#endif
}

#endif // __CUDACC__

// ============================================================================
// 3. Mode A GPU D2D Promotion Descriptor (32 B Standard-Layout POD)
// ============================================================================

// `staging_slot` of a record that moves an expert which was resident already (DS41_TP1_ROTATE_SLOTS). All of its bytes are there
// when the record is written, so its copy need not wait for the drive.
inline constexpr int16_t kTp2PromotionOfResident = -2;
inline constexpr int16_t kTp2ParkedResident = -3; // source held separately in the tail of the miss ring
inline constexpr uint32_t kTp2IdleSlots = 8u;
inline constexpr uint32_t kTp2IdleRowsShift = 8u; // flags bits 8..10, zero outside solo decode

struct alignas(8) Tp2PromotionRecord {
    uint32_t       layer;            // offset  0: MoE layer index [0..39]
    uint16_t       expert_id;        // offset  4: logical expert ID [0..383]
    int16_t        staging_slot;     // offset  6: staging ring slot index (-1 if none), or kTp2PromotionOfResident
    int32_t        resident_slot_id; // offset  8: destination resident slot index (-1 if not admitted)
    int32_t        victim_eid;       // offset 12: evicted logical expert ID (-1 if none)
    const uint8_t* src_staging_ptr;  // offset 16: HOST_NUMA staging source (9.000 MiB raw UE8M0)
    uint8_t*       dst_resident_ptr; // offset 24: cudaMalloc resident slot reference (raw or compact)
};

static_assert(std::is_standard_layout<Tp2PromotionRecord>::value);
static_assert(std::is_trivially_copyable<Tp2PromotionRecord>::value);
static_assert(alignof(Tp2PromotionRecord) == 8);
static_assert(sizeof(Tp2PromotionRecord) == 32);
static_assert(offsetof(Tp2PromotionRecord, layer) == 0);
static_assert(offsetof(Tp2PromotionRecord, expert_id) == 4);
static_assert(offsetof(Tp2PromotionRecord, staging_slot) == 6);
static_assert(offsetof(Tp2PromotionRecord, resident_slot_id) == 8);
static_assert(offsetof(Tp2PromotionRecord, victim_eid) == 12);
static_assert(offsetof(Tp2PromotionRecord, src_staging_ptr) == 16);
static_assert(offsetof(Tp2PromotionRecord, dst_resident_ptr) == 24);

// ============================================================================
// 4. Single 128 B Request Ring Slot (`slots[seq & 3]`)
// ============================================================================

struct alignas(kTp2DoorbellCacheLine) Tp2DoorbellSlot {
    uint64_t step_id;                                 // offset   0 (8 B)
    uint32_t layer;                                   // offset   8 (4 B)
    uint32_t flags;                                   // offset  12 (4 B)
    uint16_t phase_kind;                              // offset  16 (2 B)
    uint16_t bank_half;                               // offset  18 (2 B)
    uint16_t num_hot;                                 // offset  20 (2 B)
    uint16_t num_cold;                                // offset  22 (2 B)
    uint16_t num_nvme_misses;                         // offset  24 (2 B)
    uint16_t reserved0;                               // offset  26 (2 B)
    uint32_t gen_seq;                                 // offset  28 (4 B)
    uint64_t hot_bm[kTp2DoorbellBitmapWords];         // offset  32 (48 B)
    uint64_t cold_bm[kTp2DoorbellBitmapWords];        // offset  80 (48 B)
};

static_assert(std::is_standard_layout<Tp2DoorbellSlot>::value);
static_assert(std::is_trivially_copyable<Tp2DoorbellSlot>::value);
static_assert(alignof(Tp2DoorbellSlot) == 128);
static_assert(sizeof(Tp2DoorbellSlot) == 128);
static_assert(offsetof(Tp2DoorbellSlot, step_id) == 0);
static_assert(offsetof(Tp2DoorbellSlot, layer) == 8);
static_assert(offsetof(Tp2DoorbellSlot, flags) == 12);
static_assert(offsetof(Tp2DoorbellSlot, phase_kind) == 16);
static_assert(offsetof(Tp2DoorbellSlot, bank_half) == 18);
static_assert(offsetof(Tp2DoorbellSlot, num_hot) == 20);
static_assert(offsetof(Tp2DoorbellSlot, num_cold) == 22);
static_assert(offsetof(Tp2DoorbellSlot, num_nvme_misses) == 24);
static_assert(offsetof(Tp2DoorbellSlot, gen_seq) == 28);
static_assert(offsetof(Tp2DoorbellSlot, hot_bm) == 32);
static_assert(offsetof(Tp2DoorbellSlot, cold_bm) == 80);

// ============================================================================
// 5. Canonical 4,096 B `Tp2DoorbellAbi` (`HOST_NUMA` VMM Page)
// ============================================================================

struct alignas(kTp2DoorbellCacheLine) Tp2DoorbellAbi {
    // Cache Line 0 (bytes 0..127): GPU -> CPU sequence triggers
    uint64_t req_seq;            // offset   0: GPU publishes request `seq` in `slots[seq & 3]`
    uint64_t promo_done_seq;     // offset   8: GPU releases staging slots & out_promotions[] up to `seq`
    uint64_t idle_pending;       // parked copies still holding the miss ring after promo_done_seq
    uint64_t idle_carried;       // cumulative copies left unfinished in their own layer
    uint64_t idle_drained;       // ... finished at a segment boundary
    uint8_t  pad_cl0[128 - 40];

    // Cache Line 1 (bytes 128..255): CPU -> GPU completion & sticky fault status
    // Note: Raw 64-bit fields accessed atomically via `__atomic_load_n`/`__atomic_store_n`
    // on host and `ld.acquire.sys.global.u64`/`st.release.sys.global.u64` on GPU so the
    // struct stays standard-layout, trivially copyable, and CUDA-device-compatible.
    // Credit: Role-Major W13 -> W2 two-phase wakeup inspired by Christopher Owen (`spark-ds41f` `_reader.c` ABI v5).
    uint64_t done_seq;           // offset 128: CPU completed all requests (W13+W2) <= done_seq (alias: w2_done_seq)
    uint32_t fault;              // offset 136: 0 = OK, non-zero = Tp2DoorbellFault (sticky)
    uint32_t fault_code;         // offset 140: detailed NvmeFaultCode (sticky)
    uint32_t out_cold_served;    // offset 144: number of cold experts landed in latest cold request
    uint32_t out_probation_hits; // offset 148: probation hits in latest cold request
    uint32_t out_num_promotions; // offset 152: count of entries in out_promotions[]
    uint32_t out_movers_behind;  // offset 156: DS41_TP1_ROTATE_BEHIND_MIB, not 0: no copy in front of the wait. Comes with early_promo_seq
    uint64_t out_promo_seq;      // offset 160: req_seq that produced out_promotions[]
    uint64_t w13_done_seq;       // offset 168: CPU completed Role-0 W13 (6.000 MiB) <= w13_done_seq
    uint64_t early_promo_seq;    // offset 176: req_seq whose out_promotions[] are complete before its W13 is published
    uint8_t  pad_cl1[128 - 56];

    // Cache Line 2 (bytes 256..383): GPU -> CPU non-blocking lookahead seqlock
    // Odd prefetch_seq = writer active, even = committed snapshot.
    uint64_t prefetch_seq;                             // offset 256
    uint32_t prefetch_layer;                           // offset 264
    uint32_t prefetch_count;                           // offset 268
    uint32_t prefetch_eids[kTp2DoorbellLookaheadMaxK]; // offset 272 (24 B)
    uint64_t prefetch_bm[kTp2DoorbellBitmapWords];     // offset 296 (48 B)
    uint64_t prefetch_after_seq;                       // offset 344: read ahead only once this request is served
    uint8_t  pad_cl2[128 - 96];

    // Cache Lines 3..6 (bytes 384..895): 4-slot GPU -> CPU request ring
    Tp2DoorbellSlot slots[kTp2DoorbellRingSlots];      // offset 384 (512 B)

    // Cache Lines 7..31 (bytes 896..4095): CPU -> GPU Mode A promotion descriptors
    Tp2PromotionRecord out_promotions[kTp2DoorbellMaxPromotions]; // offset 896 (3,200 B)

    void reset() noexcept {
        std::memset(this, 0, sizeof(*this));
        for (uint32_t i = 0u; i < kTp2DoorbellMaxPromotions; ++i) {
            out_promotions[i].expert_id        = 0xFFFFu;
            out_promotions[i].staging_slot     = -1;
            out_promotions[i].resident_slot_id = -1;
            out_promotions[i].victim_eid       = -1;
        }
    }

    Tp2DoorbellSlot& slot_for_seq(uint64_t seq) noexcept {
        return slots[seq & kTp2DoorbellRingMask];
    }

    const Tp2DoorbellSlot& slot_for_seq(uint64_t seq) const noexcept {
        return slots[seq & kTp2DoorbellRingMask];
    }

    uint64_t load_req_seq_acquire() const noexcept { return abi_host_load_acquire_u64(&req_seq); }
    void     store_req_seq_release(uint64_t v) noexcept { abi_host_store_release_u64(&req_seq, v); }

    uint64_t load_promo_done_seq_acquire() const noexcept { return abi_host_load_acquire_u64(&promo_done_seq); }
    void     store_promo_done_seq_release(uint64_t v) noexcept { abi_host_store_release_u64(&promo_done_seq, v); }

    uint64_t load_done_seq_acquire() const noexcept { return abi_host_load_acquire_u64(&done_seq); }
    void     store_done_seq_release(uint64_t v) noexcept { abi_host_store_release_u64(&done_seq, v); }

    uint64_t load_w13_done_seq_acquire() const noexcept { return abi_host_load_acquire_u64(&w13_done_seq); }
    void     store_w13_done_seq_release(uint64_t v) noexcept { abi_host_store_release_u64(&w13_done_seq, v); }

    // Canonical alias for Role-1 W2 completion (`done_seq`).
    uint64_t load_w2_done_seq_acquire() const noexcept { return load_done_seq_acquire(); }
    void     store_w2_done_seq_release(uint64_t v) noexcept { store_done_seq_release(v); }

    uint32_t load_fault_acquire() const noexcept { return abi_host_load_acquire_u32(&fault); }
    void     store_fault_release(uint32_t v) noexcept { abi_host_store_release_u32(&fault, v); }

    uint32_t load_fault_code_acquire() const noexcept { return abi_host_load_acquire_u32(&fault_code); }
    void     store_fault_code_release(uint32_t v) noexcept { abi_host_store_release_u32(&fault_code, v); }

    // Non-blocking producer backpressure check: returns true iff slot `next_seq & 3` is free.
    bool can_write_slot_acquire(uint64_t next_seq) const noexcept {
        if (next_seq <= static_cast<uint64_t>(kTp2DoorbellRingSlots)) return true;
        return load_done_seq_acquire() >= (next_seq - static_cast<uint64_t>(kTp2DoorbellRingSlots));
    }
};

static_assert(std::is_standard_layout<Tp2DoorbellAbi>::value);
static_assert(std::is_trivially_copyable<Tp2DoorbellAbi>::value);
static_assert(alignof(Tp2DoorbellAbi) == 128);
static_assert(sizeof(Tp2DoorbellAbi) == kTp2DoorbellBytes);
static_assert(offsetof(Tp2DoorbellAbi, req_seq) == 0);
static_assert(offsetof(Tp2DoorbellAbi, promo_done_seq) == 8);
static_assert(offsetof(Tp2DoorbellAbi, done_seq) == 128);
static_assert(offsetof(Tp2DoorbellAbi, fault) == 136);
static_assert(offsetof(Tp2DoorbellAbi, fault_code) == 140);
static_assert(offsetof(Tp2DoorbellAbi, out_cold_served) == 144);
static_assert(offsetof(Tp2DoorbellAbi, out_probation_hits) == 148);
static_assert(offsetof(Tp2DoorbellAbi, out_num_promotions) == 152);
static_assert(offsetof(Tp2DoorbellAbi, out_movers_behind) == 156);
static_assert(offsetof(Tp2DoorbellAbi, out_promo_seq) == 160);
static_assert(offsetof(Tp2DoorbellAbi, w13_done_seq) == 168);
static_assert(offsetof(Tp2DoorbellAbi, early_promo_seq) == 176);
static_assert(offsetof(Tp2DoorbellAbi, prefetch_seq) == 256);
static_assert(offsetof(Tp2DoorbellAbi, prefetch_layer) == 264);
static_assert(offsetof(Tp2DoorbellAbi, prefetch_count) == 268);
static_assert(offsetof(Tp2DoorbellAbi, prefetch_eids) == 272);
static_assert(offsetof(Tp2DoorbellAbi, prefetch_bm) == 296);
static_assert(offsetof(Tp2DoorbellAbi, prefetch_after_seq) == 344);
static_assert(offsetof(Tp2DoorbellAbi, slots) == 384);
static_assert(offsetof(Tp2DoorbellAbi, out_promotions) == 896);

// ============================================================================
// 6. Clean Split Resident (`hot_slot_ptrs`) vs Transient Staging
//    (`cold_staging_ptrs`) Pointer Table (`HOST_NUMA` VMM Coherent Memory)
//
//      - `hot_slot_ptrs[L][e]`     : persistent resident slot reference ONLY, raw or
//                                    compact (never staging!)
//      - `cold_staging_ptrs[L][e]` : transient single-layer raw 9.000 MiB cold slot ONLY
//                                    (cleared to nullptr after Phase B / promote!)
// ============================================================================

struct alignas(kTp2DoorbellCacheLine) Tp2SplitSlotTable {
    const uint8_t* hot_slot_ptrs[kTp2DoorbellNumLayers][kTp2DoorbellNumExperts];
    const uint8_t* cold_staging_ptrs[kTp2DoorbellNumLayers][kTp2DoorbellNumExperts];
    int32_t        hot_slot_ids[kTp2DoorbellNumLayers][kTp2DoorbellNumExperts];
    int32_t        cold_staging_slots[kTp2DoorbellNumLayers][kTp2DoorbellNumExperts];

    void clear() noexcept {
        for (uint32_t l = 0u; l < kTp2DoorbellNumLayers; ++l) {
            for (uint32_t e = 0u; e < kTp2DoorbellNumExperts; ++e) {
                __atomic_store_n(&hot_slot_ptrs[l][e], nullptr, __ATOMIC_RELAXED);
                __atomic_store_n(&cold_staging_ptrs[l][e], nullptr, __ATOMIC_RELAXED);
                __atomic_store_n(&hot_slot_ids[l][e], -1, __ATOMIC_RELAXED);
                __atomic_store_n(&cold_staging_slots[l][e], -1, __ATOMIC_RELAXED);
            }
        }
    }

    void publish_hot(uint32_t layer, uint16_t eid, const uint8_t* ptr, int32_t slot_id) noexcept {
        if (layer >= kTp2DoorbellNumLayers || eid >= kTp2DoorbellNumExperts) return;
        abi_host_store_release_i32(&hot_slot_ids[layer][eid], slot_id);
        abi_host_store_release_ptr(&hot_slot_ptrs[layer][eid], ptr);
    }

    void clear_hot(uint32_t layer, uint16_t eid) noexcept {
        if (layer >= kTp2DoorbellNumLayers || eid >= kTp2DoorbellNumExperts) return;
        abi_host_store_release_ptr(&hot_slot_ptrs[layer][eid], nullptr);
        abi_host_store_release_i32(&hot_slot_ids[layer][eid], -1);
    }

    void publish_cold_staging(uint32_t layer, uint16_t eid, const uint8_t* ptr, int32_t staging_slot) noexcept {
        if (layer >= kTp2DoorbellNumLayers || eid >= kTp2DoorbellNumExperts) return;
        // Plain release stores: dmb osh + hardened w13_done_seq / done_seq follow the loop.
        __atomic_store_n(&cold_staging_slots[layer][eid], staging_slot, __ATOMIC_RELEASE);
        __atomic_store_n(&cold_staging_ptrs[layer][eid], ptr, __ATOMIC_RELEASE);
    }

    void clear_cold_staging(uint32_t layer, uint16_t eid) noexcept {
        if (layer >= kTp2DoorbellNumLayers || eid >= kTp2DoorbellNumExperts) return;
        __atomic_store_n(&cold_staging_ptrs[layer][eid], nullptr, __ATOMIC_RELEASE);
        __atomic_store_n(&cold_staging_slots[layer][eid], -1, __ATOMIC_RELEASE);
    }

    void clear_layer_cold_staging(uint32_t layer) noexcept {
        if (layer >= kTp2DoorbellNumLayers) return;
        for (uint32_t e = 0u; e < kTp2DoorbellNumExperts; ++e) {
            if (abi_host_load_acquire_ptr(&cold_staging_ptrs[layer][e]) != nullptr) {
                __atomic_store_n(&cold_staging_ptrs[layer][e], nullptr, __ATOMIC_RELEASE);
                __atomic_store_n(&cold_staging_slots[layer][e], -1, __ATOMIC_RELEASE);
            }
        }
    }

    const uint8_t* load_hot_ptr_acquire(uint32_t layer, uint16_t eid) const noexcept {
        if (layer >= kTp2DoorbellNumLayers || eid >= kTp2DoorbellNumExperts) return nullptr;
        return abi_host_load_acquire_ptr(&hot_slot_ptrs[layer][eid]);
    }

    const uint8_t* load_cold_staging_ptr_acquire(uint32_t layer, uint16_t eid) const noexcept {
        if (layer >= kTp2DoorbellNumLayers || eid >= kTp2DoorbellNumExperts) return nullptr;
        return abi_host_load_acquire_ptr(&cold_staging_ptrs[layer][eid]);
    }

    int32_t load_hot_slot_id_acquire(uint32_t layer, uint16_t eid) const noexcept {
        if (layer >= kTp2DoorbellNumLayers || eid >= kTp2DoorbellNumExperts) return -1;
        return abi_host_load_acquire_i32(&hot_slot_ids[layer][eid]);
    }

    const uint8_t** layer_hot_ptrs(uint32_t layer) noexcept {
        return (layer < kTp2DoorbellNumLayers) ? &hot_slot_ptrs[layer][0] : nullptr;
    }

    const uint8_t* const* layer_hot_ptrs(uint32_t layer) const noexcept {
        return (layer < kTp2DoorbellNumLayers) ? &hot_slot_ptrs[layer][0] : nullptr;
    }

    const uint8_t** layer_cold_staging_ptrs(uint32_t layer) noexcept {
        return (layer < kTp2DoorbellNumLayers) ? &cold_staging_ptrs[layer][0] : nullptr;
    }

    const uint8_t* const* layer_cold_staging_ptrs(uint32_t layer) const noexcept {
        return (layer < kTp2DoorbellNumLayers) ? &cold_staging_ptrs[layer][0] : nullptr;
    }
};

static_assert(std::is_standard_layout<Tp2SplitSlotTable>::value);
static_assert(alignof(Tp2SplitSlotTable) == 128);
static_assert(offsetof(Tp2SplitSlotTable, hot_slot_ptrs) == 0);
static_assert(offsetof(Tp2SplitSlotTable, cold_staging_ptrs) ==
              static_cast<size_t>(kTp2DoorbellNumLayers) * kTp2DoorbellNumExperts * sizeof(const uint8_t*));
static_assert(offsetof(Tp2SplitSlotTable, hot_slot_ids) ==
              2u * static_cast<size_t>(kTp2DoorbellNumLayers) * kTp2DoorbellNumExperts * sizeof(const uint8_t*));
static_assert(offsetof(Tp2SplitSlotTable, cold_staging_slots) ==
              offsetof(Tp2SplitSlotTable, hot_slot_ids) +
              static_cast<size_t>(kTp2DoorbellNumLayers) * kTp2DoorbellNumExperts * sizeof(int32_t));

} // namespace ds41::tp2
