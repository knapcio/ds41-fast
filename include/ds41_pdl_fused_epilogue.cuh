#pragma once

// ============================================================================
// Pass 15C: Blackwell sm_121a PDL & Fused GPU-Direct Ring AllReduce-Epilogue
//           (mHC Post-Update + Next Pre-Mix + RMSNorm + Block-32 MXFP8 Quant)
//
// Clean-room header in `namespace ds41::pdl_epilogue`:
//   1. Blackwell sm_121a Programmatic Dependent Launch (PDL) primitives:
//        - `ds41_pdl_wait<bool USE_PDL>()`
//        - `ds41_pdl_launch_dependents<bool USE_PDL>()`
//        - `launch_pdl_kernel<bool USE_PDL>(...)`
//      CRITICAL RULE: PDL (`griddepcontrol`) is compiled IN ONLY for small-M
//      graphed decode (`M <= 16`) and compiled OUT completely for `M >= 17`!
//   2. `ds41_ring_reduce4_f32_fused_mhc_epilogue_kernel<bool USE_PDL>`
//      (zero-workspace 1-CTA/row, general `H <= 6144`) AND
//      `ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel<bool USE_PDL, int CTAS_PER_ROW>`
//      (1-iter/warp Blackwell sm_121a multi-CTA cooperative epilogue for `H == 5120`,
//       `CTAS_PER_ROW in {5, 10, 20}`):
//      Reads the 4 ranks' partial FP32 outputs directly from the GPU-Direct
//      Ring slot with L1-bypassing `__ldcv`, computes the canonical 0-ULP
//      `((r0+r1)+(r2+r3))` FP32 sum in registers WITHOUT writing `[M, 5120]`
//      `d_sub_out` to DRAM, and immediately executes:
//        - mHC 4-stream post-update (`h4_new = comb * h4_old + post * bf16(sub_out)`)
//        - exact FP64 `sum_sq_h4` (`out_rsqrt`) & `sum_sq_x` (`inv_rms`)
//        - next-sublayer pre-mix collapse (`x_pre = sum_s pre_mix_next[s] * h4_new[s]`)
//        - register-resident RMSNorm (`x_out`) + Block-32 MXFP8 Quant (`act_fp8`, `act_sc`)
//      0-ULP bit-exact with separate `ds41_ring_reduce4_f32 + rt_mhc_post_update_rsqrt_premix`
//      AND strictly 0-ULP batch-invariant across `M = 1, 2, 6, 8, 12, 16`!
//   3. `ds41_ring_unpack_bf16ag_fused_mhc_epilogue_kernel<bool USE_PDL>`
//      (+ multi-CTA `_mcta_kernel<bool USE_PDL, int CTAS_PER_ROW>`):
//      Same fused mHC + RMSNorm + MXFP8 epilogue for the 2-round `RS_F32_AG_BF16`
//      decode AllReduce path, eliminating the `[M, 5120]` BF16-AG unpack DRAM
//      round-trip!
//   4. `ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel<bool USE_PDL>`:
//      Ultra-low-latency single-CTA (`<<<1, 256>>>`) fused wait + reduce4 + mHC
//      epilogue for `M == 1` (warp 0 polls NIC peer_rx_flag while warps 1..7
//      prefetch `h4_in` and `next_norm_w` into L2).
// ============================================================================

#include "ds41_config.h"
#include "ds41_cuda_primitives.cuh"
#include "ds41_gpu_direct_ring.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <utility>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#endif

#define DS41_HAS_PDL_FUSED_RING_EPILOGUE 1

namespace ds41::pdl_epilogue {

// Critical sm_121a PDL policy: PDL is compiled IN ONLY for M <= 16 graphed decode.
inline constexpr int kPdlMaxM = 16;
// Pass 20C: Decouple Fused Ring-mHC Epilogue from kPdlMaxM=16 -> M <= 96
// (USE_PDL stays strictly M <= 16; M = 17..96 uses USE_PDL=false, 0-ULP bit-exact!).
inline constexpr int kFusedEpilogueMaxM     = 96;
inline constexpr int kFusedEpilogueMctaMaxM = 28; // GB10 silicon-verified: mcta<5> wins M=13..28 (-0.82..-1.00ms), 1-CTA wins M=29..96 (-0.66..-1.48ms)!
inline constexpr int kHiddenWarps5120 = ds41::kHiddenSize / (8 * 32); // 5120 / 256 = 20 warps

constexpr inline bool pdl_enabled_for_m(int M) noexcept {
    return M >= 1 && M <= kPdlMaxM;
}

inline int parse_fused_epilogue_max_m(const char* v) noexcept {
    if (!v || !*v) return kFusedEpilogueMaxM;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (!end || end == v) return kFusedEpilogueMaxM;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return kFusedEpilogueMaxM;
    if (x < 0L) return 0;
    if (x > static_cast<long>(kFusedEpilogueMaxM)) return kFusedEpilogueMaxM;
    return static_cast<int>(x);
}

inline int fused_epilogue_max_m_env() noexcept {
    static const int lim = parse_fused_epilogue_max_m(std::getenv("DS41_FUSED_EPILOGUE_MAX_M"));
    return lim;
}

inline bool fused_epilogue_enabled_for_m(int M, int max_m_override = -1) noexcept {
    const int lim = (max_m_override >= 0)
        ? ((max_m_override > kFusedEpilogueMaxM) ? kFusedEpilogueMaxM : max_m_override)
        : fused_epilogue_max_m_env();
    return M >= 1 && M <= lim;
}

// Self-resetting L2-resident scratch for multi-CTA-per-row fused epilogue (32,128 B total, <= 32 KiB).
// Zero-initialize once at allocation (`cudaMemset(scratch, 0, sizeof(PdlEpilogueScratch))`).
// 100% CUDA-Graph replay safe: the last arriving CTA per row resets `arrive[m] = 0` and
// increments `epoch[m]` with release semantics before exiting; fused wait+epilogue advances
// `wait_epoch_ok` (on its own 128B cache line) and `grid_epoch` via `rows_done`.
struct alignas(128) PdlEpilogueScratch {
    double   sq_h4[kFusedEpilogueMaxM][kHiddenWarps5120];
    double   sq_x[kFusedEpilogueMaxM][kHiddenWarps5120];
    float    inv_rms[kFusedEpilogueMaxM];
    uint32_t arrive[kFusedEpilogueMaxM];
    uint32_t epoch[kFusedEpilogueMaxM];
    alignas(128) uint64_t wait_epoch_ok; // ((expected_epoch & kWaitEpochMask) << 1) | wait_ok
    uint64_t wait_pad0[15];
    alignas(128) uint64_t grid_epoch;    // monotonic launch generation in [0, kWaitEpochMask]
    uint32_t rows_done;                  // success-path row completion counter
    uint32_t abort_ctas_done;            // abort-path CTA completion counter (isolated from arrive[])
    uint32_t scratch_faulted;            // sticky fail-closed latch if any row barrier ever aborts
    uint32_t wait_pad1[27];
};

static_assert(alignof(PdlEpilogueScratch) == 128u, "PdlEpilogueScratch must be 128B aligned");
static_assert(sizeof(PdlEpilogueScratch) == 32128u, "PdlEpilogueScratch must be 32,128 B (<= 32 KiB L2)");
static_assert(kFusedEpilogueMctaMaxM <= kFusedEpilogueMaxM, "mcta cutoff must fit in PdlEpilogueScratch");

// 63-bit generation tag matching `wait_epoch_ok` and `grid_epoch` widths (bit 0 = ok flag).
inline constexpr uint64_t kWaitEpochMask = (1ull << 63) - 1ull;

#ifdef __CUDACC__
#define DS41_EPILOGUE_HD __host__ __device__
#else
#define DS41_EPILOGUE_HD
#endif

DS41_EPILOGUE_HD constexpr inline uint64_t next_wait_epoch(uint64_t cur_epoch) noexcept {
    return (cur_epoch + 1ull) & kWaitEpochMask;
}

DS41_EPILOGUE_HD constexpr inline uint64_t pack_wait_epoch_ok(uint64_t expected_epoch, bool ok) noexcept {
    return ((expected_epoch & kWaitEpochMask) << 1) | (ok ? 1ull : 0ull);
}

DS41_EPILOGUE_HD constexpr inline uint64_t unpack_wait_epoch(uint64_t packed) noexcept {
    return packed >> 1;
}

DS41_EPILOGUE_HD constexpr inline bool unpack_wait_ok(uint64_t packed) noexcept {
    return (packed & 1ull) != 0ull;
}

#undef DS41_EPILOGUE_HD

// Env knob for fused single-kernel Wait + HC_RES_EARLY + 7-warp L2PF + mHC Epilogue (M <= 8, H == 5120):
//   0 = off (disables 1-kernel wait fusion; retains parallel dual-RMSNorm, coalesced 1-hop FP32,
//            S=20 M<=8 mcta epilogue, and legacy M=1 1-hop 1-CTA wait+epilogue when L2PF is absent)
//   1 = auto (default: 1-kernel fused wait+epilogue on RSAG M<=8 and !attach_pf M<=8;
//             2-kernel wait + S=20 epilogue on 1-hop with attached L2PF)
//   2 = force 1-kernel fused wait+epilogue on ALL eligible M<=8 (1-hop + RSAG)
inline int parse_fused_wait_epilogue_mode(const char* v) noexcept {
    if (!v || !*v) return 1;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (!end || end == v) return 1;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return 1;
    if (x <= 0L) return 0;
    if (x >= 2L) return 2;
    return 1;
}

inline int fused_wait_epilogue_mode_env() noexcept {
    static const int mode = parse_fused_wait_epilogue_mode(std::getenv("DS41_FUSED_WAIT_EPILOGUE"));
    return mode;
}

#ifdef __CUDACC__

// ============================================================================
// Blackwell sm_121a / Hopper sm_90+ PDL Primitives (compiled OUT when !USE_PDL)
// ============================================================================

template <bool USE_PDL>
__device__ __forceinline__ void ds41_pdl_wait() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
    }
}

template <bool USE_PDL>
__device__ __forceinline__ void ds41_pdl_launch_dependents() {
    if constexpr (USE_PDL) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    }
}

template <bool USE_PDL, typename... ExpTypes, typename... ActTypes>
inline cudaError_t launch_pdl_kernel(
    dim3 grid,
    dim3 block,
    size_t smem,
    cudaStream_t stream,
    void (*kernel)(ExpTypes...),
    ActTypes&&... args
) {
    if constexpr (USE_PDL) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1u;
        return cudaLaunchKernelEx(&cfg, kernel, std::forward<ActTypes>(args)...);
    } else {
        kernel<<<grid, block, smem, stream>>>(std::forward<ActTypes>(args)...);
        return cudaPeekAtLastError();
    }
}

namespace detail {

// Shared MXFP8/UE8M0 primitives (bit-identical to src/ds41_tp4_runtime.cu)
using ds41::prim::ue8m0_to_inv_float;
using ds41::prim::ue8m0_from_amax_fp8;
using ds41::prim::float_to_fp8_e4m3;

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
#else
    v = *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
    uint64_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
#else
    v = *reinterpret_cast<const volatile uint64_t*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ void st_release_gpu_u64(uint64_t* ptr, uint64_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile uint64_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
#else
    v = *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint64_t cas_acq_rel_gpu_u64(
    uint64_t* ptr, uint64_t expected, uint64_t desired
) {
    uint64_t prev = 0ull;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("atom.acq_rel.gpu.global.cas.b64 %0, [%1], %2, %3;"
                 : "=l"(prev) : "l"(ptr), "l"(expected), "l"(desired) : "memory");
#else
    prev = static_cast<uint64_t>(atomicCAS(
        reinterpret_cast<unsigned long long*>(ptr),
        static_cast<unsigned long long>(expected),
        static_cast<unsigned long long>(desired)));
    __threadfence();
#endif
    return prev;
}

// Single-winner terminal publication for `expected_gep`.
// Transitions `wait_epoch_ok` to tag `expected_gep` at most once per launch so
// the poller and every follower CTA (even under a timeout race) ALWAYS observe
// the exact same canonical `(expected_gep, ok)` outcome.
__device__ __forceinline__ uint64_t publish_wait_epoch_once(
    uint64_t* ptr, uint64_t expected_gep, bool ok
) {
    const uint64_t desired = pack_wait_epoch_ok(expected_gep, ok);
    uint64_t cur = ld_acquire_gpu_u64(ptr);
    while (unpack_wait_epoch(cur) != expected_gep) {
        const uint64_t prev = cas_acq_rel_gpu_u64(ptr, cur, desired);
        if (prev == cur) return desired;
        cur = prev;
    }
    return cur;
}

// GPU-scope acq_rel arrival RMW with atomic relaxed reset on the last arriver.
// Joins all prior CTA publications at the final arriving lane; callers that
// fan out reads across additional lanes of warp 0 MUST issue `__syncwarp()`.
__device__ __forceinline__ bool arrival_is_last_gpu(uint32_t* counter, uint32_t expected) {
    uint32_t prev = 0u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev) : "l"(counter) : "memory");
    if (prev + 1u != expected) return false;
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                 :: "l"(counter), "r"(0u) : "memory");
    return true;
#else
    __threadfence();
    prev = atomicAdd(counter, 1u);
    if (prev + 1u != expected) return false;
    atomicExch(counter, 0u);
    return true;
#endif
}

__device__ __forceinline__ double ld_cg_f64(const double* ptr) {
    double v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.cg.f64 %0, [%1];" : "=d"(v) : "l"(ptr));
#else
    v = *ptr;
#endif
    return v;
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
#else
    v = *ptr;
#endif
    return v;
}

// Resolve rank-ordered FP32 ring pointers into 4 scalar registers (0-byte stack frame!).
// Reads GPU-HBM `ds` when provided (zero HOST_NUMA reads), falling back to `ctrl`.
__device__ __forceinline__ bool resolve_ring_f32_ptrs(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const float* __restrict__ self_f32,
    const float*& r0,
    const float*& r1,
    const float*& r2,
    const float*& r3
) {
    int self_rank = 0;
    const uint8_t* tx_p = nullptr;
    const uint8_t* rx0_p = nullptr;
    const uint8_t* rx1_p = nullptr;
    const uint8_t* rx2_p = nullptr;

    if (ds) {
        if (ds->fault_cached != 0u) return false;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_p  = self_f32 ? reinterpret_cast<const uint8_t*>(self_f32) : ds->tx_buf[sidx];
        rx0_p = ds->rx_buf[sidx][0];
        rx1_p = ds->rx_buf[sidx][1];
        rx2_p = ds->rx_buf[sidx][2];
    } else {
        if (!ctrl) return false;
        const uint32_t fault = *reinterpret_cast<const volatile uint32_t*>(&ctrl->fault);
        if (fault != 0u) return false;
        const uint64_t seq = (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ctrl->initial_seq);
        const ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_p  = self_f32 ? reinterpret_cast<const uint8_t*>(self_f32) : slot->dev_tx_buf;
        rx0_p = slot->dev_rx_buf[0];
        rx1_p = slot->dev_rx_buf[1];
        rx2_p = slot->dev_rx_buf[2];
    }

    const float* tx  = reinterpret_cast<const float*>(tx_p);
    const float* rx0 = reinterpret_cast<const float*>(rx0_p);
    const float* rx1 = reinterpret_cast<const float*>(rx1_p);
    const float* rx2 = reinterpret_cast<const float*>(rx2_p);
    // Exact 1-factorization mapping: peer_rank = self_rank ^ (peer_idx + 1)
    if (self_rank == 0) {
        r0 = tx;  r1 = rx0; r2 = rx1; r3 = rx2;
    } else if (self_rank == 1) {
        r0 = rx0; r1 = tx;  r2 = rx2; r3 = rx1;
    } else if (self_rank == 2) {
        r0 = rx1; r1 = rx2; r2 = tx;  r3 = rx0;
    } else {
        r0 = rx2; r1 = rx1; r2 = rx0; r3 = tx;
    }
    return true;
}

// Resolve quarter-ordered BF16-AG pointers into 4 scalar registers (0-byte stack frame!).
__device__ __forceinline__ bool resolve_ring_bf16ag_ptrs(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const uint16_t*& q0,
    const uint16_t*& q1,
    const uint16_t*& q2,
    const uint16_t*& q3
) {
    int self_rank = 0;
    const uint8_t* aux_p = nullptr;
    const uint8_t* rx0_p = nullptr;
    const uint8_t* rx1_p = nullptr;
    const uint8_t* rx2_p = nullptr;

    if (ds) {
        if (ds->fault_cached != 0u) return false;
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        aux_p = ds->aux_buf[sidx];
        rx0_p = ds->rx_buf[sidx][0];
        rx1_p = ds->rx_buf[sidx][1];
        rx2_p = ds->rx_buf[sidx][2];
    } else {
        if (!ctrl) return false;
        const uint32_t fault = *reinterpret_cast<const volatile uint32_t*>(&ctrl->fault);
        if (fault != 0u) return false;
        const uint64_t seq = (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ctrl->initial_seq);
        const ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
        self_rank = static_cast<int>(ctrl->self_rank);
        aux_p = slot->dev_aux_buf;
        rx0_p = slot->dev_rx_buf[0];
        rx1_p = slot->dev_rx_buf[1];
        rx2_p = slot->dev_rx_buf[2];
    }

    const uint16_t* aux = reinterpret_cast<const uint16_t*>(aux_p);
    const uint16_t* rx0 = reinterpret_cast<const uint16_t*>(rx0_p);
    const uint16_t* rx1 = reinterpret_cast<const uint16_t*>(rx1_p);
    const uint16_t* rx2 = reinterpret_cast<const uint16_t*>(rx2_p);
    if (self_rank == 0) {
        q0 = aux; q1 = rx0; q2 = rx1; q3 = rx2;
    } else if (self_rank == 1) {
        q0 = rx0; q1 = aux; q2 = rx2; q3 = rx1;
    } else if (self_rank == 2) {
        q0 = rx1; q1 = rx2; q2 = aux; q3 = rx0;
    } else {
        q0 = rx2; q1 = rx1; q2 = rx0; q3 = aux;
    }
    return true;
}

// Canonical 4-way FP32 sum of 8 consecutive elements at `elem_off`, rounded to BF16
// identically to `ds41_ring_reduce4_f32_ordered_body` + `rt_mhc_post_update_rsqrt_premix_kernel`.
__device__ __forceinline__ void load_reduce4_f32_as_bf16_pairs(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    size_t elem_off,
    float2& sub0,
    float2& sub1,
    float2& sub2,
    float2& sub3
) {
    const float4 a0 = __ldcv(reinterpret_cast<const float4*>(r0 + elem_off));
    const float4 a1 = __ldcv(reinterpret_cast<const float4*>(r1 + elem_off));
    const float4 a2 = __ldcv(reinterpret_cast<const float4*>(r2 + elem_off));
    const float4 a3 = __ldcv(reinterpret_cast<const float4*>(r3 + elem_off));

    const float s0 = __fadd_rn(__fadd_rn(a0.x, a1.x), __fadd_rn(a2.x, a3.x));
    const float s1 = __fadd_rn(__fadd_rn(a0.y, a1.y), __fadd_rn(a2.y, a3.y));
    const float s2 = __fadd_rn(__fadd_rn(a0.z, a1.z), __fadd_rn(a2.z, a3.z));
    const float s3 = __fadd_rn(__fadd_rn(a0.w, a1.w), __fadd_rn(a2.w, a3.w));

    const float4 b0 = __ldcv(reinterpret_cast<const float4*>(r0 + elem_off + 4u));
    const float4 b1 = __ldcv(reinterpret_cast<const float4*>(r1 + elem_off + 4u));
    const float4 b2 = __ldcv(reinterpret_cast<const float4*>(r2 + elem_off + 4u));
    const float4 b3 = __ldcv(reinterpret_cast<const float4*>(r3 + elem_off + 4u));

    const float s4 = __fadd_rn(__fadd_rn(b0.x, b1.x), __fadd_rn(b2.x, b3.x));
    const float s5 = __fadd_rn(__fadd_rn(b0.y, b1.y), __fadd_rn(b2.y, b3.y));
    const float s6 = __fadd_rn(__fadd_rn(b0.z, b1.z), __fadd_rn(b2.z, b3.z));
    const float s7 = __fadd_rn(__fadd_rn(b0.w, b1.w), __fadd_rn(b2.w, b3.w));

    sub0 = __bfloat1622float2(__floats2bfloat162_rn(s0, s1));
    sub1 = __bfloat1622float2(__floats2bfloat162_rn(s2, s3));
    sub2 = __bfloat1622float2(__floats2bfloat162_rn(s4, s5));
    sub3 = __bfloat1622float2(__floats2bfloat162_rn(s6, s7));
}

// Contiguous warp-coalesced 4-way FP32 load from coherent HOST_NUMA ring buffers +
// BF16 warp shuffle redistribution (eliminates 16B-gap strided __ldcv; 0-ULP bit-exact!).
__device__ __forceinline__ void load_reduce4_f32_as_bf16_pairs_coalesced(
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    size_t warp_elem_off,
    int lane,
    float2& sub0,
    float2& sub1,
    float2& sub2,
    float2& sub3
) {
    const size_t off_lo = warp_elem_off + static_cast<size_t>(lane) * 4u;
    const float4 a0 = __ldcv(reinterpret_cast<const float4*>(r0 + off_lo));
    const float4 a1 = __ldcv(reinterpret_cast<const float4*>(r1 + off_lo));
    const float4 a2 = __ldcv(reinterpret_cast<const float4*>(r2 + off_lo));
    const float4 a3 = __ldcv(reinterpret_cast<const float4*>(r3 + off_lo));

    const float s0 = __fadd_rn(__fadd_rn(a0.x, a1.x), __fadd_rn(a2.x, a3.x));
    const float s1 = __fadd_rn(__fadd_rn(a0.y, a1.y), __fadd_rn(a2.y, a3.y));
    const float s2 = __fadd_rn(__fadd_rn(a0.z, a1.z), __fadd_rn(a2.z, a3.z));
    const float s3 = __fadd_rn(__fadd_rn(a0.w, a1.w), __fadd_rn(a2.w, a3.w));

    const __nv_bfloat162 lo01 = __floats2bfloat162_rn(s0, s1);
    const __nv_bfloat162 lo23 = __floats2bfloat162_rn(s2, s3);

    const size_t off_hi = warp_elem_off + 128u + static_cast<size_t>(lane) * 4u;
    const float4 b0 = __ldcv(reinterpret_cast<const float4*>(r0 + off_hi));
    const float4 b1 = __ldcv(reinterpret_cast<const float4*>(r1 + off_hi));
    const float4 b2 = __ldcv(reinterpret_cast<const float4*>(r2 + off_hi));
    const float4 b3 = __ldcv(reinterpret_cast<const float4*>(r3 + off_hi));

    const float s4 = __fadd_rn(__fadd_rn(b0.x, b1.x), __fadd_rn(b2.x, b3.x));
    const float s5 = __fadd_rn(__fadd_rn(b0.y, b1.y), __fadd_rn(b2.y, b3.y));
    const float s6 = __fadd_rn(__fadd_rn(b0.z, b1.z), __fadd_rn(b2.z, b3.z));
    const float s7 = __fadd_rn(__fadd_rn(b0.w, b1.w), __fadd_rn(b2.w, b3.w));

    const __nv_bfloat162 hi01 = __floats2bfloat162_rn(s4, s5);
    const __nv_bfloat162 hi23 = __floats2bfloat162_rn(s6, s7);

    const uint32_t ulo01 = *reinterpret_cast<const uint32_t*>(&lo01);
    const uint32_t ulo23 = *reinterpret_cast<const uint32_t*>(&lo23);
    const uint32_t uhi01 = *reinterpret_cast<const uint32_t*>(&hi01);
    const uint32_t uhi23 = *reinterpret_cast<const uint32_t*>(&hi23);

    const int src0 = (lane & 15) * 2;
    const int src1 = src0 + 1;
    const uint32_t t0_lo = __shfl_sync(0xFFFFFFFFu, ulo01, src0);
    const uint32_t t1_lo = __shfl_sync(0xFFFFFFFFu, ulo23, src0);
    const uint32_t t2_lo = __shfl_sync(0xFFFFFFFFu, ulo01, src1);
    const uint32_t t3_lo = __shfl_sync(0xFFFFFFFFu, ulo23, src1);
    const uint32_t t0_hi = __shfl_sync(0xFFFFFFFFu, uhi01, src0);
    const uint32_t t1_hi = __shfl_sync(0xFFFFFFFFu, uhi23, src0);
    const uint32_t t2_hi = __shfl_sync(0xFFFFFFFFu, uhi01, src1);
    const uint32_t t3_hi = __shfl_sync(0xFFFFFFFFu, uhi23, src1);

    const uint32_t u0 = (lane < 16) ? t0_lo : t0_hi;
    const uint32_t u1 = (lane < 16) ? t1_lo : t1_hi;
    const uint32_t u2 = (lane < 16) ? t2_lo : t2_hi;
    const uint32_t u3 = (lane < 16) ? t3_lo : t3_hi;

    sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
    sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
    sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
    sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));
}

// Direct 128-bit `__ldcv` load of 8 consecutive BF16s from the 4-quarter `RS_F32_AG_BF16`
// buffers without materializing `[M, H]` in DRAM (0-byte stack frame!).
// Exact whenever `(H & 31) == 0` (which guarantees every quarter offset is a multiple of 8!).
__device__ __forceinline__ void load_bf16ag_quarter_pairs(
    const uint16_t* q0,
    const uint16_t* q1,
    const uint16_t* q2,
    const uint16_t* q3,
    size_t q_off1,
    size_t q_off2,
    size_t q_off3,
    size_t elem_off,
    float2& sub0,
    float2& sub1,
    float2& sub2,
    float2& sub3
) {
    const uint16_t* src = q0;
    size_t local_off = elem_off;
    if (elem_off >= q_off2) {
        if (elem_off >= q_off3) {
            src = q3;
            local_off = elem_off - q_off3;
        } else {
            src = q2;
            local_off = elem_off - q_off2;
        }
    } else if (elem_off >= q_off1) {
        src = q1;
        local_off = elem_off - q_off1;
    }

    const uint4 sv = __ldcv(reinterpret_cast<const uint4*>(src + local_off));
    sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
    sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
    sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
    sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
}

// Pass 17D-B: Direct 128-bit `__ldcv` load of 8 consecutive BF16s from 2-wave
// Wormhole sub-quarter buffers (symmetric 2560+2560 [640+640] or asymmetric
// 4096+1024 [1024+256], 0-ULP bit-exact; leaves 4-wave 1280/320 helper untouched!).
__device__ __forceinline__ void load_wormhole_2wave_subq_bf16_pairs(
    const uint16_t* q0,
    const uint16_t* q1,
    const uint16_t* q2,
    const uint16_t* q3,
    int M,
    int m,
    int col,
    int w0_cols,
    float2& sub0,
    float2& sub1,
    float2& sub2,
    float2& sub3
) {
    const int w0_subq = w0_cols >> 2;
    int owner = 0;
    int c_in_q = 0;
    size_t wave_off = 0u;
    int cur_subq = w0_subq;
    if (col < w0_cols) {
        owner    = col / w0_subq;
        c_in_q   = col - owner * w0_subq;
    } else {
        const int w1_subq = (ds41::kHiddenSize - w0_cols) >> 2;
        const int rem     = col - w0_cols;
        owner    = rem / w1_subq;
        c_in_q   = rem - owner * w1_subq;
        wave_off = static_cast<size_t>(M) * static_cast<size_t>(w0_subq);
        cur_subq = w1_subq;
    }
    const uint16_t* src = (owner == 0) ? q0 : ((owner == 1) ? q1 : ((owner == 2) ? q2 : q3));
    const size_t local_off =
        wave_off + static_cast<size_t>(m) * static_cast<size_t>(cur_subq) + static_cast<size_t>(c_in_q);
    const uint4 sv = __ldcv(reinterpret_cast<const uint4*>(src + local_off));
    sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
    sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
    sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
    sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
}

__device__ __forceinline__ int resolve_ring_wormhole_2wave_w0_cols(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag
) {
    if (ds) {
        const uint64_t seq  = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
        return static_cast<int>(ds->slot_w0_cols[sidx]);
    }
    if (ctrl) {
        const uint64_t seq  = (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ctrl->initial_seq);
        return static_cast<int>(ds41::comm::ring_wormhole_2wave_unpack_w0_cols(ctrl->slots[sidx].reserved0));
    }
    return static_cast<int>(ds41::comm::kRingWormhole2WaveSymW0Cols);
}

// Pass 15Q: Direct 128-bit `__ldcv` load of 8 consecutive BF16s from 4-wave 320-col
// Wormhole sub-quarter buffers `[4 waves][M][320]` (0-ULP bit-exact!).
__device__ __forceinline__ void load_wormhole_subq_bf16_pairs(
    const uint16_t* q0,
    const uint16_t* q1,
    const uint16_t* q2,
    const uint16_t* q3,
    int M,
    int m,
    int col,
    float2& sub0,
    float2& sub1,
    float2& sub2,
    float2& sub3
) {
    const int wave   = col / 1280;
    const int rem    = col - wave * 1280;
    const int owner  = rem / 320;
    const int c_in_q = rem - owner * 320;
    const uint16_t* src = (owner == 0) ? q0 : ((owner == 1) ? q1 : ((owner == 2) ? q2 : q3));
    const size_t local_off =
        (static_cast<size_t>(wave) * static_cast<size_t>(M) + static_cast<size_t>(m)) * 320u +
        static_cast<size_t>(c_in_q);
    const uint4 sv = __ldcv(reinterpret_cast<const uint4*>(src + local_off));
    sub0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.x));
    sub1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.y));
    sub2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.z));
    sub3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv.w));
}

__device__ __forceinline__ size_t wormhole_wave_major_f32_off(int M, int m, int col) {
    const int wave   = col / 1280;
    const int c_in_w = col - wave * 1280;
    return (static_cast<size_t>(wave) * static_cast<size_t>(M) + static_cast<size_t>(m)) * 1280u +
           static_cast<size_t>(c_in_w);
}

// Exact pair step matching `rt_mhc_post_update_rsqrt_premix_kernel` bit-for-bit.
__device__ __forceinline__ void mhc_process_pair(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    float2 sub_p,
    float c00, float c01, float c02, float c03,
    float c10, float c11, float c12, float c13,
    float c20, float c21, float c22, float c23,
    float c30, float c31, float c32, float c33,
    float p0,  float p1,  float p2,  float p3,
    float pm0, float pm1, float pm2, float pm3,
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t& rx_out,
    double& d_sq_h4,
    double& d_sq_x
) {
    const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
    const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
    const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
    const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));

    const __nv_bfloat162 b0 = __floats2bfloat162_rn(
        c00 * s0.x + c10 * s1.x + c20 * s2.x + c30 * s3.x + p0 * sub_p.x,
        c00 * s0.y + c10 * s1.y + c20 * s2.y + c30 * s3.y + p0 * sub_p.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(
        c01 * s0.x + c11 * s1.x + c21 * s2.x + c31 * s3.x + p1 * sub_p.x,
        c01 * s0.y + c11 * s1.y + c21 * s2.y + c31 * s3.y + p1 * sub_p.y);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(
        c02 * s0.x + c12 * s1.x + c22 * s2.x + c32 * s3.x + p2 * sub_p.x,
        c02 * s0.y + c12 * s1.y + c22 * s2.y + c32 * s3.y + p2 * sub_p.y);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(
        c03 * s0.x + c13 * s1.x + c23 * s2.x + c33 * s3.x + p3 * sub_p.x,
        c03 * s0.y + c13 * s1.y + c23 * s2.y + c33 * s3.y + p3 * sub_p.y);

    r0 = *reinterpret_cast<const uint32_t*>(&b0);
    r1 = *reinterpret_cast<const uint32_t*>(&b1);
    r2 = *reinterpret_cast<const uint32_t*>(&b2);
    r3 = *reinterpret_cast<const uint32_t*>(&b3);

    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);

    // BF16*BF16 has <=16 significand bits -> FP32 square is 100% 0-ULP exact vs FP64 dmul,
    // eliminating 40 FP64 multiplies/thread on Blackwell GB10's 1:64 FP64 pipe!
    d_sq_h4 += static_cast<double>(f0.x * f0.x) + static_cast<double>(f0.y * f0.y);
    d_sq_h4 += static_cast<double>(f1.x * f1.x) + static_cast<double>(f1.y * f1.y);
    d_sq_h4 += static_cast<double>(f2.x * f2.x) + static_cast<double>(f2.y * f2.y);
    d_sq_h4 += static_cast<double>(f3.x * f3.x) + static_cast<double>(f3.y * f3.y);

    const __nv_bfloat162 bx = __floats2bfloat162_rn(
        pm0 * f0.x + pm1 * f1.x + pm2 * f2.x + pm3 * f3.x,
        pm0 * f0.y + pm1 * f1.y + pm2 * f2.y + pm3 * f3.y);
    rx_out = *reinterpret_cast<const uint32_t*>(&bx);
    const float2 bxf = __bfloat1622float2(bx);
    d_sq_x += static_cast<double>(bxf.x * bxf.x) + static_cast<double>(bxf.y * bxf.y);
}

// Canonical 20-warp FP64 sum matching the exact 8-warp reduction order of `H == 5120`:
//   group w (0..3) = s[w] + s[w+8] + s[w+16]; group w (4..7) = s[w] + s[w+8].
// Guarantees identical bit-exact FP64 total independent of CTA count S in {5, 10, 20} and M!
__device__ __forceinline__ double sum_20_warps_canonical_cg(const double* sq_row) {
    const double g0 = (ld_cg_f64(sq_row + 0) + ld_cg_f64(sq_row + 8))  + ld_cg_f64(sq_row + 16);
    const double g1 = (ld_cg_f64(sq_row + 1) + ld_cg_f64(sq_row + 9))  + ld_cg_f64(sq_row + 17);
    const double g2 = (ld_cg_f64(sq_row + 2) + ld_cg_f64(sq_row + 10)) + ld_cg_f64(sq_row + 18);
    const double g3 = (ld_cg_f64(sq_row + 3) + ld_cg_f64(sq_row + 11)) + ld_cg_f64(sq_row + 19);
    const double g4 =  ld_cg_f64(sq_row + 4) + ld_cg_f64(sq_row + 12);
    const double g5 =  ld_cg_f64(sq_row + 5) + ld_cg_f64(sq_row + 13);
    const double g6 =  ld_cg_f64(sq_row + 6) + ld_cg_f64(sq_row + 14);
    const double g7 =  ld_cg_f64(sq_row + 7) + ld_cg_f64(sq_row + 15);
    return g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7;
}

// Parallel warp-0 dual RMSNorm reduction (lanes 0..7 for sq_x, lanes 8..15 for sq_h4,
// strict left-to-right fold -> 0-ULP bit-exact with `sum_20_warps_canonical_cg`!).
// Must be invoked by ALL 32 lanes of warp 0 (`local_wid == 0`).
template <int CTAS_PER_ROW, bool CHECK_FAULT = true>
__device__ __forceinline__ float barrier_and_dual_rmsnorm_warp0(
    PdlEpilogueScratch* __restrict__ scratch,
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    float* __restrict__ out_rsqrt,
    int m,
    int H,
    float eps,
    uint32_t ep_lane0,
    int lane,
    bool* out_is_last_cta = nullptr,
    bool* out_aborted = nullptr
) {
    int is_last = 0;
    if (lane == 0) {
        is_last = arrival_is_last_gpu(&scratch->arrive[m], static_cast<uint32_t>(CTAS_PER_ROW)) ? 1 : 0;
    }
    is_last = __shfl_sync(0xFFFFFFFFu, is_last, 0);
    if (out_is_last_cta) *out_is_last_cta = (is_last != 0);

    float inv_rms_lane0 = 0.0f;
    int aborted_lane0 = 0;
    if (is_last) {
        // Transfer lane 0's GPU-scope acq_rel arrival ordering to lanes 0..15
        // before they read `sq_x[m]` and `sq_h4[m]` (shuffle carries no memory order).
        __syncwarp(0xFFFFFFFFu);
        double g = 0.0;
        if (lane < 16) {
            const int grp = lane & 7;
            const double* sq_ptr = (lane < 8) ? scratch->sq_x[m] : scratch->sq_h4[m];
            double v = ld_cg_f64(sq_ptr + grp) + ld_cg_f64(sq_ptr + grp + 8);
            if (grp < 4) {
                v = v + ld_cg_f64(sq_ptr + grp + 16);
            }
            g = v;
        }
        const int base_lane = (lane & 8);
        const double g0 = __shfl_sync(0xFFFFFFFFu, g, base_lane + 0);
        const double g1 = __shfl_sync(0xFFFFFFFFu, g, base_lane + 1);
        const double g2 = __shfl_sync(0xFFFFFFFFu, g, base_lane + 2);
        const double g3 = __shfl_sync(0xFFFFFFFFu, g, base_lane + 3);
        const double g4 = __shfl_sync(0xFFFFFFFFu, g, base_lane + 4);
        const double g5 = __shfl_sync(0xFFFFFFFFu, g, base_lane + 5);
        const double g6 = __shfl_sync(0xFFFFFFFFu, g, base_lane + 6);
        const double g7 = __shfl_sync(0xFFFFFFFFu, g, base_lane + 7);

        if (lane == 0 || lane == 8) {
            const double tot = ((((((g0 + g1) + g2) + g3) + g4) + g5) + g6) + g7;
            const double denom = (lane == 0) ? static_cast<double>(H) : static_cast<double>(4 * H);
            const float r = static_cast<float>(1.0 / sqrt(tot / denom + static_cast<double>(eps)));
            if (lane == 0) {
                scratch->inv_rms[m] = r;
                st_release_gpu_u32(&scratch->epoch[m], ep_lane0 + 1u);
                inv_rms_lane0 = r;
            } else {
                out_rsqrt[m] = r;
            }
        }
    } else if (lane == 0) {
        uint32_t spins = 0u;
        while (ld_acquire_gpu_u32(&scratch->epoch[m]) == ep_lane0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(16u);
#endif
            ++spins;
            if ((spins & 63u) == 63u) {
                bool faulted = false;
                if constexpr (CHECK_FAULT) {
                    faulted = (ds && ds->fault_cached != 0u) ||
                        (ctrl && ld_acquire_sys_u32(&ctrl->fault) != 0u);
                }
                if (faulted || spins >= 4000000u) {
                    aborted_lane0 = 1;
                    break;
                }
            }
        }
        if (aborted_lane0) {
            // Fail-closed latch: poison ring fault + scratch latch so no later launch
            // on this scratch can ever fold stale `arrive[m]` partials and host
            // `check_ring_fault()` immediately poisons and aborts the cluster.
            st_release_gpu_u32(&scratch->scratch_faulted, 1u);
            if (ctrl) {
                atomicOr_system(
                    const_cast<unsigned int*>(reinterpret_cast<const unsigned int*>(&ctrl->fault)),
                    static_cast<unsigned int>(ds41::comm::kRingStatusTimeout));
                __threadfence_system();
            }
            if (ds) {
                *const_cast<volatile uint32_t*>(&ds->fault_cached) = 1u;
            }
        } else {
            inv_rms_lane0 = ld_cg_f32(&scratch->inv_rms[m]);
        }
    }
    const int aborted = __shfl_sync(0xFFFFFFFFu, aborted_lane0, 0);
    if (out_aborted) *out_aborted = (aborted != 0);
    return __shfl_sync(0xFFFFFFFFu, inv_rms_lane0, 0);
}

// HC_RES_EARLY pre-wait/post-wait exact FMA split of `mhc_process_pair` (0-ULP bit-exact!).
struct MhcEarlyPair {
    float2 a0, a1, a2, a3;
};

__device__ __forceinline__ MhcEarlyPair mhc_pre_comb_pair(
    uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
    float c00, float c01, float c02, float c03,
    float c10, float c11, float c12, float c13,
    float c20, float c21, float c22, float c23,
    float c30, float c31, float c32, float c33
) {
    const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
    const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
    const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u2));
    const float2 s3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u3));

    MhcEarlyPair e;
    e.a0 = make_float2(
        c00 * s0.x + c10 * s1.x + c20 * s2.x + c30 * s3.x,
        c00 * s0.y + c10 * s1.y + c20 * s2.y + c30 * s3.y);
    e.a1 = make_float2(
        c01 * s0.x + c11 * s1.x + c21 * s2.x + c31 * s3.x,
        c01 * s0.y + c11 * s1.y + c21 * s2.y + c31 * s3.y);
    e.a2 = make_float2(
        c02 * s0.x + c12 * s1.x + c22 * s2.x + c32 * s3.x,
        c02 * s0.y + c12 * s1.y + c22 * s2.y + c32 * s3.y);
    e.a3 = make_float2(
        c03 * s0.x + c13 * s1.x + c23 * s2.x + c33 * s3.x,
        c03 * s0.y + c13 * s1.y + c23 * s2.y + c33 * s3.y);
    return e;
}

__device__ __forceinline__ void mhc_post_add_pair(
    const MhcEarlyPair& e,
    float2 sub_p,
    float p0,  float p1,  float p2,  float p3,
    float pm0, float pm1, float pm2, float pm3,
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
    uint32_t& rx_out,
    double& d_sq_h4,
    double& d_sq_x
) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(e.a0.x + p0 * sub_p.x, e.a0.y + p0 * sub_p.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(e.a1.x + p1 * sub_p.x, e.a1.y + p1 * sub_p.y);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(e.a2.x + p2 * sub_p.x, e.a2.y + p2 * sub_p.y);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(e.a3.x + p3 * sub_p.x, e.a3.y + p3 * sub_p.y);

    r0 = *reinterpret_cast<const uint32_t*>(&b0);
    r1 = *reinterpret_cast<const uint32_t*>(&b1);
    r2 = *reinterpret_cast<const uint32_t*>(&b2);
    r3 = *reinterpret_cast<const uint32_t*>(&b3);

    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);

    d_sq_h4 += static_cast<double>(f0.x * f0.x) + static_cast<double>(f0.y * f0.y);
    d_sq_h4 += static_cast<double>(f1.x * f1.x) + static_cast<double>(f1.y * f1.y);
    d_sq_h4 += static_cast<double>(f2.x * f2.x) + static_cast<double>(f2.y * f2.y);
    d_sq_h4 += static_cast<double>(f3.x * f3.x) + static_cast<double>(f3.y * f3.y);

    const __nv_bfloat162 bx = __floats2bfloat162_rn(
        pm0 * f0.x + pm1 * f1.x + pm2 * f2.x + pm3 * f3.x,
        pm0 * f0.y + pm1 * f1.y + pm2 * f2.y + pm3 * f3.y);
    rx_out = *reinterpret_cast<const uint32_t*>(&bx);
    const float2 bxf = __bfloat1622float2(bx);
    d_sq_x += static_cast<double>(bxf.x * bxf.x) + static_cast<double>(bxf.y * bxf.y);
}

// Multi-warp GPU-epoch L2 prefetch helper for fused wait+epilogue (checks wait_epoch_ok before any
// prefetch so wire_delay==0 has zero prefetch overhead, and every 64 lines = 8 KiB!).
__device__ __forceinline__ bool epoch_l2_prefetch_span(
    const void* ptr,
    size_t bytes,
    const uint64_t* wait_epoch_ok,
    uint64_t expected_gep,
    int worker_id,
    int num_workers,
    int lane
) {
    if (!ptr || bytes == 0u || worker_id < 0 || worker_id >= num_workers) return false;
    const size_t clamped = (bytes > ds41::comm::kGpuDirectRingWaitL2PfMaxBytes)
        ? ds41::comm::kGpuDirectRingWaitL2PfMaxBytes : bytes;
    const uint64_t total_lines = (static_cast<uint64_t>(clamped) + 127ull) >> 7;
    if (total_lines == 0ull) return false;

    const uint8_t* base = static_cast<const uint8_t*>(ptr);
    const uint64_t stride = static_cast<uint64_t>(num_workers) * 32ull;
    uint64_t lb = static_cast<uint64_t>(worker_id) * 32ull;
    uint32_t iter = 0u;
    while (lb < total_lines) {
        if ((iter & 1u) == 0u) {
            int done = 0;
            if (lane == 0) {
                done = (unpack_wait_epoch(ld_acquire_gpu_u64(wait_epoch_ok)) == expected_gep) ? 1 : 0;
            }
            if (__shfl_sync(0xFFFFFFFFu, done, 0) != 0) return true;
        }
        const uint64_t line = lb + static_cast<uint64_t>(lane);
        if (line < total_lines) {
            const uint64_t off = line << 7;
            if (off < static_cast<uint64_t>(clamped)) {
                ds41::comm::ds41_ring_prefetch_l2_128b(base + off);
            }
        }
        lb += stride;
        ++iter;
    }
    return false;
}

// Validate slot pointers once in the poller before publishing wait success.
template <bool IS_RSAG>
__device__ __forceinline__ bool ring_slot_ptrs_valid(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const float* __restrict__ self_f32
) {
    if (ds) {
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
        const uint8_t* p0 = IS_RSAG ? ds->aux_buf[sidx]
                                    : (self_f32 ? reinterpret_cast<const uint8_t*>(self_f32) : ds->tx_buf[sidx]);
        return p0 != nullptr && ds->rx_buf[sidx][0] != nullptr &&
               ds->rx_buf[sidx][1] != nullptr && ds->rx_buf[sidx][2] != nullptr;
    }
    if (!ctrl) return false;
    const uint64_t seq = (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
    const uint32_t sidx = ds41::comm::ring_slot_index(seq, ctrl->initial_seq);
    const ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
    const uint8_t* p0 = IS_RSAG ? slot->dev_aux_buf
                                : (self_f32 ? reinterpret_cast<const uint8_t*>(self_f32) : slot->dev_tx_buf);
    return p0 != nullptr && slot->dev_rx_buf[0] != nullptr &&
           slot->dev_rx_buf[1] != nullptr && slot->dev_rx_buf[2] != nullptr;
}

// Unchecked pointer resolvers for CTAs after the poller has validated pointers
// and release-published wait success (zero per-thread fault checks or early exits).
__device__ __forceinline__ void resolve_ring_f32_ptrs_unchecked(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const float* __restrict__ self_f32,
    const float*& r0,
    const float*& r1,
    const float*& r2,
    const float*& r3
) {
    int self_rank = 0;
    const uint8_t* tx_p = nullptr;
    const uint8_t* rx0_p = nullptr;
    const uint8_t* rx1_p = nullptr;
    const uint8_t* rx2_p = nullptr;

    if (ds) {
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        tx_p  = self_f32 ? reinterpret_cast<const uint8_t*>(self_f32) : ds->tx_buf[sidx];
        rx0_p = ds->rx_buf[sidx][0];
        rx1_p = ds->rx_buf[sidx][1];
        rx2_p = ds->rx_buf[sidx][2];
    } else {
        const uint64_t seq = (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ctrl->initial_seq);
        const ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
        self_rank = static_cast<int>(ctrl->self_rank);
        tx_p  = self_f32 ? reinterpret_cast<const uint8_t*>(self_f32) : slot->dev_tx_buf;
        rx0_p = slot->dev_rx_buf[0];
        rx1_p = slot->dev_rx_buf[1];
        rx2_p = slot->dev_rx_buf[2];
    }

    const float* tx  = reinterpret_cast<const float*>(tx_p);
    const float* rx0 = reinterpret_cast<const float*>(rx0_p);
    const float* rx1 = reinterpret_cast<const float*>(rx1_p);
    const float* rx2 = reinterpret_cast<const float*>(rx2_p);
    if (self_rank == 0) {
        r0 = tx;  r1 = rx0; r2 = rx1; r3 = rx2;
    } else if (self_rank == 1) {
        r0 = rx0; r1 = tx;  r2 = rx2; r3 = rx1;
    } else if (self_rank == 2) {
        r0 = rx1; r1 = rx2; r2 = tx;  r3 = rx0;
    } else {
        r0 = rx2; r1 = rx1; r2 = rx0; r3 = tx;
    }
}

__device__ __forceinline__ void resolve_ring_bf16ag_ptrs_unchecked(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const uint16_t*& q0,
    const uint16_t*& q1,
    const uint16_t*& q2,
    const uint16_t*& q3
) {
    int self_rank = 0;
    const uint8_t* aux_p = nullptr;
    const uint8_t* rx0_p = nullptr;
    const uint8_t* rx1_p = nullptr;
    const uint8_t* rx2_p = nullptr;

    if (ds) {
        const uint64_t seq = ds->gpu_seq_counter - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ds->initial_seq);
        self_rank = static_cast<int>(ds->self_rank);
        aux_p = ds->aux_buf[sidx];
        rx0_p = ds->rx_buf[sidx][0];
        rx1_p = ds->rx_buf[sidx][1];
        rx2_p = ds->rx_buf[sidx][2];
    } else {
        const uint64_t seq = (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter)) - seq_lag;
        const uint32_t sidx = ds41::comm::ring_slot_index(seq, ctrl->initial_seq);
        const ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
        self_rank = static_cast<int>(ctrl->self_rank);
        aux_p = slot->dev_aux_buf;
        rx0_p = slot->dev_rx_buf[0];
        rx1_p = slot->dev_rx_buf[1];
        rx2_p = slot->dev_rx_buf[2];
    }

    const uint16_t* aux = reinterpret_cast<const uint16_t*>(aux_p);
    const uint16_t* rx0 = reinterpret_cast<const uint16_t*>(rx0_p);
    const uint16_t* rx1 = reinterpret_cast<const uint16_t*>(rx1_p);
    const uint16_t* rx2 = reinterpret_cast<const uint16_t*>(rx2_p);
    if (self_rank == 0) {
        q0 = aux; q1 = rx0; q2 = rx1; q3 = rx2;
    } else if (self_rank == 1) {
        q0 = rx0; q1 = aux; q2 = rx2; q3 = rx1;
    } else if (self_rank == 2) {
        q0 = rx1; q1 = rx2; q2 = aux; q3 = rx0;
    } else {
        q0 = rx2; q1 = rx1; q2 = rx0; q3 = aux;
    }
}

// Register-resident 4-lane-per-Block-32 RMSNorm + MXFP8 Quant (pre-loaded `wv`!)
// Strictly 0-ULP bit-exact with 8-lane-per-Block-32 `rt_mhc_post_update_rsqrt_premix_kernel`!
__device__ __forceinline__ void rmsnorm_and_mxfp8_quant_vec8_preloaded(
    uint4 xv,
    uint4 wv,
    int i,
    int lane,
    float inv_rms,
    __nv_bfloat16* __restrict__ x_row,
    uint8_t* __restrict__ fp8_row,
    uint8_t* __restrict__ sc_row
) {
    const float2 fx0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 fx1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    const float2 fx2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
    const float2 fx3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));

    const float2 fw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 fw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 fw2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 fw3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));

    const __nv_bfloat162 b0 = __floats2bfloat162_rn(fw0.x * (fx0.x * inv_rms), fw0.y * (fx0.y * inv_rms));
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(fw1.x * (fx1.x * inv_rms), fw1.y * (fx1.y * inv_rms));
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(fw2.x * (fx2.x * inv_rms), fw2.y * (fx2.y * inv_rms));
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(fw3.x * (fx3.x * inv_rms), fw3.y * (fx3.y * inv_rms));

    if (x_row) {
        reinterpret_cast<uint4*>(x_row)[i] = make_uint4(
            *reinterpret_cast<const uint32_t*>(&b0),
            *reinterpret_cast<const uint32_t*>(&b1),
            *reinterpret_cast<const uint32_t*>(&b2),
            *reinterpret_cast<const uint32_t*>(&b3));
    }

    const float2 fv0 = __bfloat1622float2(b0);
    const float2 fv1 = __bfloat1622float2(b1);
    const float2 fv2 = __bfloat1622float2(b2);
    const float2 fv3 = __bfloat1622float2(b3);

    const float amax01 = fmaxf(fmaxf(fabsf(fv0.x), fabsf(fv0.y)), fmaxf(fabsf(fv1.x), fabsf(fv1.y)));
    const float amax23 = fmaxf(fmaxf(fabsf(fv2.x), fabsf(fv2.y)), fmaxf(fabsf(fv3.x), fabsf(fv3.y)));
    float amax = fmaxf(amax01, amax23);

    // 4 consecutive lanes hold 4 * 8 = 32 elements = 1 exact MXFP8 Block-32 group!
    const unsigned qmask = 0xFu << (lane & 28);
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(qmask, amax, 1));

    const uint8_t s = ue8m0_from_amax_fp8(amax);
    const float inv_s = ue8m0_to_inv_float(s);

    const uint32_t q0 = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.x * inv_s)));
    const uint32_t q1 = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv0.y * inv_s)));
    const uint32_t q2 = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.x * inv_s)));
    const uint32_t q3 = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv1.y * inv_s)));
    const uint32_t q4 = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv2.x * inv_s)));
    const uint32_t q5 = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv2.y * inv_s)));
    const uint32_t q6 = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv3.x * inv_s)));
    const uint32_t q7 = float_to_fp8_e4m3(fmaxf(-448.0f, fminf(448.0f, fv3.y * inv_s)));

    const uint32_t pk_lo = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    const uint32_t pk_hi = q4 | (q5 << 8) | (q6 << 16) | (q7 << 24);
    reinterpret_cast<uint2*>(fp8_row)[i] = make_uint2(pk_lo, pk_hi);

    if ((lane & 3) == 0) {
        sc_row[i >> 2] = s;
    }
}

__device__ __forceinline__ void rmsnorm_and_mxfp8_quant_vec8(
    uint4 xv,
    int i,
    int lane,
    float inv_rms,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ x_row,
    uint8_t* __restrict__ fp8_row,
    uint8_t* __restrict__ sc_row
) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm_w) + i);
    rmsnorm_and_mxfp8_quant_vec8_preloaded(xv, wv, i, lane, inv_rms, x_row, fp8_row, sc_row);
}

} // namespace detail

// ============================================================================
// 1. Single-CTA-per-Row (Zero Workspace!) Fused Ring FP32 AllReduce + mHC
//    Post-Update + rsqrt + Next Pre-Mix + RMSNorm + Block-32 MXFP8 Quant
//
//    Grid:  dim3(M)      (1 CTA per token row, 0 global workspace!)
//    Block: dim3(256)    (8 warps, register-resident `ox0..ox2`, ~228 B SMEM!)
//    Works for ANY `(H & 31) == 0 && H <= 6144` and ANY `M >= 1` (`USE_PDL=false` for M>=17).
// ============================================================================
template <bool USE_PDL, bool WORMHOLE_WAVE_MAJOR = false>
__global__ __launch_bounds__(256, 2) void ds41_ring_reduce4_f32_fused_mhc_epilogue_kernel(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const float* __restrict__ self_f32,
    const __nv_bfloat16* __restrict__ h4_in,       // [M, 4, H]
    const float* __restrict__ hc_post,             // [M, 4]
    const float* __restrict__ hc_comb,             // [M, 16]
    const float* __restrict__ next_pre_mix,        // [M, 4]
    const __nv_bfloat16* __restrict__ next_norm_w, // [H] BF16
    __nv_bfloat16* __restrict__ h4_out,            // [M, 4, H]
    float* __restrict__ out_rsqrt,                 // [M]
    __nv_bfloat16* __restrict__ x_out,             // [M, H] (nullable)
    uint8_t* __restrict__ act_fp8_out,             // [M, H]
    uint8_t* __restrict__ act_sc_out,              // [M, H/32]
    int M,
    int H,
    float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n8   = H >> 3;
    const int n_blks = H >> 5;
    const size_t base = static_cast<size_t>(m) * 4u * static_cast<size_t>(H);
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(H);

    __shared__ float    sm_hc[24];
    __shared__ double   sm_w_h4[8];
    __shared__ double   sm_w_x[8];
    __shared__ float    sm_inv_rms;
    __shared__ uint32_t sm_ok;

    // Wait for predecessor (e.g., `ds41_ring_wait_peer_flags_1thread_kernel`) BEFORE
    // reading `ds`/`ctrl`, `rx_buf`, or any predecessor-produced inputs.
    ds41_pdl_wait<USE_PDL>();

    if (tid == 0) {
        const bool ok = (ds ? (ds->fault_cached == 0u)
                            : (ctrl != nullptr && detail::ld_acquire_sys_u32(&ctrl->fault) == 0u)) &&
                        detail::ring_slot_ptrs_valid<false>(ctrl, ds, seq_lag, self_f32);
        sm_ok = ok ? 1u : 0u;
    }
    __syncthreads();
    if (!sm_ok) return;

    const float *r0 = nullptr, *r1 = nullptr, *r2 = nullptr, *r3 = nullptr;
    detail::resolve_ring_f32_ptrs_unchecked(ctrl, ds, seq_lag, self_f32, r0, r1, r2, r3);

    if (tid < 16) {
        sm_hc[tid] = __ldg(hc_comb + static_cast<size_t>(m) * 16u + tid);
    } else if (tid < 20) {
        sm_hc[tid] = __ldg(hc_post + static_cast<size_t>(m) * 4u + (tid - 16));
    } else if (tid < 24) {
        sm_hc[tid] = __ldg(next_pre_mix + static_cast<size_t>(m) * 4u + (tid - 20));
    }
    __syncthreads();

    const float c00 = sm_hc[0],  c01 = sm_hc[1],  c02 = sm_hc[2],  c03 = sm_hc[3];
    const float c10 = sm_hc[4],  c11 = sm_hc[5],  c12 = sm_hc[6],  c13 = sm_hc[7];
    const float c20 = sm_hc[8],  c21 = sm_hc[9],  c22 = sm_hc[10], c23 = sm_hc[11];
    const float c30 = sm_hc[12], c31 = sm_hc[13], c32 = sm_hc[14], c33 = sm_hc[15];
    const float p0  = sm_hc[16], p1  = sm_hc[17], p2  = sm_hc[18], p3  = sm_hc[19];
    const float pm0 = sm_hc[20], pm1 = sm_hc[21], pm2 = sm_hc[22], pm3 = sm_hc[23];

    const uint4* in0 = reinterpret_cast<const uint4*>(h4_in + base + 0 * H);
    const uint4* in1 = reinterpret_cast<const uint4*>(h4_in + base + 1 * H);
    const uint4* in2 = reinterpret_cast<const uint4*>(h4_in + base + 2 * H);
    const uint4* in3 = reinterpret_cast<const uint4*>(h4_in + base + 3 * H);
    uint4* out0 = reinterpret_cast<uint4*>(h4_out + base + 0 * H);
    uint4* out1 = reinterpret_cast<uint4*>(h4_out + base + 1 * H);
    uint4* out2 = reinterpret_cast<uint4*>(h4_out + base + 2 * H);
    uint4* out3 = reinterpret_cast<uint4*>(h4_out + base + 3 * H);

    double d_sq_h4 = 0.0;
    double d_sq_x  = 0.0;
    uint4 ox0{}, ox1{}, ox2{};

    #pragma unroll 1
    for (int it = 0; it < 3; ++it) {
        const int i = tid + it * 256;
        if (i < n8) {
            const uint4 v0 = __ldg(in0 + i);
            const uint4 v1 = __ldg(in1 + i);
            const uint4 v2 = __ldg(in2 + i);
            const uint4 v3 = __ldg(in3 + i);

            float2 sub0, sub1, sub2, sub3;
            const size_t f32_off = WORMHOLE_WAVE_MAJOR
                ? detail::wormhole_wave_major_f32_off(M, m, i * 8)
                : (row_off + static_cast<size_t>(i) * 8u);
            detail::load_reduce4_f32_as_bf16_pairs(
                r0, r1, r2, r3, f32_off, sub0, sub1, sub2, sub3);

            uint4 o0, o1, o2, o3, ox;
            detail::mhc_process_pair(v0.x, v1.x, v2.x, v3.x, sub0,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.x, o1.x, o2.x, o3.x, ox.x, d_sq_h4, d_sq_x);
            detail::mhc_process_pair(v0.y, v1.y, v2.y, v3.y, sub1,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.y, o1.y, o2.y, o3.y, ox.y, d_sq_h4, d_sq_x);
            detail::mhc_process_pair(v0.z, v1.z, v2.z, v3.z, sub2,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.z, o1.z, o2.z, o3.z, ox.z, d_sq_h4, d_sq_x);
            detail::mhc_process_pair(v0.w, v1.w, v2.w, v3.w, sub3,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.w, o1.w, o2.w, o3.w, ox.w, d_sq_h4, d_sq_x);

            out0[i] = o0;
            out1[i] = o1;
            out2[i] = o2;
            out3[i] = o3;
            if (it == 0) ox0 = ox;
            else if (it == 1) ox1 = ox;
            else ox2 = ox;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) {
        sm_w_h4[wid] = d_sq_h4;
        sm_w_x[wid]  = d_sq_x;
    }
    __syncthreads();

    if (tid == 0) {
        const double tot_h4 = sm_w_h4[0] + sm_w_h4[1] + sm_w_h4[2] + sm_w_h4[3]
                            + sm_w_h4[4] + sm_w_h4[5] + sm_w_h4[6] + sm_w_h4[7];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
    } else if (tid == 32) {
        const double tot_x = sm_w_x[0] + sm_w_x[1] + sm_w_x[2] + sm_w_x[3]
                           + sm_w_x[4] + sm_w_x[5] + sm_w_x[6] + sm_w_x[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();

    ds41_pdl_launch_dependents<USE_PDL>();

    const float inv_rms = sm_inv_rms;
    __nv_bfloat16* x_row = x_out ? (x_out + row_off) : nullptr;
    uint8_t* fp8_row = act_fp8_out + row_off;
    uint8_t* sc_row  = act_sc_out + static_cast<size_t>(m) * static_cast<size_t>(n_blks);

    if (tid < n8)       detail::rmsnorm_and_mxfp8_quant_vec8(ox0, tid,       lane, inv_rms, next_norm_w, x_row, fp8_row, sc_row);
    if (tid + 256 < n8) detail::rmsnorm_and_mxfp8_quant_vec8(ox1, tid + 256, lane, inv_rms, next_norm_w, x_row, fp8_row, sc_row);
    if (tid + 512 < n8) detail::rmsnorm_and_mxfp8_quant_vec8(ox2, tid + 512, lane, inv_rms, next_norm_w, x_row, fp8_row, sc_row);
}

// ============================================================================
// 2. Blackwell sm_121a 1-Iter/Warp Multi-CTA Cooperative Fused Ring FP32
//    AllReduce + mHC Post-Update + rsqrt + Pre-Mix + RMSNorm + MXFP8 (`H==5120`)
//
//    Grid:  dim3(CTAS_PER_ROW, M)     with CTAS_PER_ROW in {5, 10, 20}
//    Block: dim3(640 / CTAS_PER_ROW)  (128T for S=5, 64T for S=10, 32T for S=20)
//    Key Blackwell sm_121a optimizations:
//      - Exactly 1 iteration per thread (640 threads * 8 elems = 5120 = H!):
//        3x fewer FP64 instructions per SM (critical for GB10 1/64 FP64 rate!)
//        and ZERO warp-load imbalance!
//      - Pre-loads static `next_norm_w` (`wv`) BEFORE the epoch barrier (and
//        BEFORE `ds41_pdl_wait<USE_PDL>()`) so norm weight loads hide behind
//        predecessor tail & barrier!
//      - Early epoch release: last CTA publishes `inv_rms` and releases `epoch`
//        BEFORE computing `out_rsqrt[m]` (not needed by Loop 2!), cutting
//        inter-CTA barrier stall in half!
//      - Exact canonical 20-warp FP64 reduction -> 0-ULP bit-exact across ALL
//        `CTAS_PER_ROW in {5, 10, 20}` and strictly batch-invariant across M!
// ============================================================================
template <bool USE_PDL, int CTAS_PER_ROW, bool WORMHOLE_WAVE_MAJOR = false>
__global__ __launch_bounds__(640 / CTAS_PER_ROW, (CTAS_PER_ROW == 20 ? 8 : (CTAS_PER_ROW == 10 ? 4 : 2)))
void ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const float* __restrict__ self_f32,
    const __nv_bfloat16* __restrict__ h4_in,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    PdlEpilogueScratch* __restrict__ scratch,
    int M,
    int H,
    float eps
) {
    static_assert(CTAS_PER_ROW == 5 || CTAS_PER_ROW == 10 || CTAS_PER_ROW == 20,
                  "CTAS_PER_ROW must be 5, 10, or 20 for H == 5120");
    constexpr int kThreadsPerCta = 640 / CTAS_PER_ROW;
    constexpr int kWarpsPerCta   = kThreadsPerCta / 32;

    const int s_id = static_cast<int>(blockIdx.x);
    const int m    = static_cast<int>(blockIdx.y);
    if (m >= M || s_id >= CTAS_PER_ROW) return;

    const int local_tid = static_cast<int>(threadIdx.x);
    const int local_wid = local_tid >> 5;
    const int lane      = local_tid & 31;
    const int gwid      = s_id * kWarpsPerCta + local_wid; // 0..19
    const int gtid      = s_id * kThreadsPerCta + local_tid; // 0..639

    const int n_blks = H >> 5;
    const size_t base    = static_cast<size_t>(m) * 4u * static_cast<size_t>(H);
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(H);

    __shared__ float    sm_inv_rms;
    __shared__ uint32_t sm_ok;
    __shared__ uint32_t sm_aborted;

    // Preload static read-only `next_norm_w` BEFORE `pdl_wait` to overlap with predecessor tail!
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm_w) + gtid);

    // Wait for predecessor BEFORE touching `ds`/`ctrl`, `rx_buf`, `h4_in`, or `scratch->epoch[m]`.
    ds41_pdl_wait<USE_PDL>();

    // CTA-uniform fault & pointer check so async host fault on `ds == nullptr`
    // can never cause intra-CTA divergence before barriers or corrupt `arrive[m]`.
    if constexpr (kWarpsPerCta > 1) {
        if (local_tid == 0) {
            const bool ok = (ds ? (ds->fault_cached == 0u)
                                : (ctrl != nullptr && detail::ld_acquire_sys_u32(&ctrl->fault) == 0u)) &&
                            (detail::ld_acquire_gpu_u32(&scratch->scratch_faulted) == 0u) &&
                            detail::ring_slot_ptrs_valid<false>(ctrl, ds, seq_lag, self_f32);
            sm_ok = ok ? 1u : 0u;
        }
        __syncthreads();
        if (!sm_ok) return;
    } else {
        int cta_ok = 0;
        if (lane == 0) {
            cta_ok = ((ds ? (ds->fault_cached == 0u)
                          : (ctrl != nullptr && detail::ld_acquire_sys_u32(&ctrl->fault) == 0u)) &&
                      (detail::ld_acquire_gpu_u32(&scratch->scratch_faulted) == 0u) &&
                      detail::ring_slot_ptrs_valid<false>(ctrl, ds, seq_lag, self_f32)) ? 1 : 0;
        }
        if (__shfl_sync(0xFFFFFFFFu, cta_ok, 0) == 0) return;
    }

    const float *r0 = nullptr, *r1 = nullptr, *r2 = nullptr, *r3 = nullptr;
    detail::resolve_ring_f32_ptrs_unchecked(ctrl, ds, seq_lag, self_f32, r0, r1, r2, r3);

    uint32_t my_ep = 0u;
    if (local_tid == 0) {
        my_ep = detail::ld_acquire_gpu_u32(&scratch->epoch[m]);
    }

    const float* hc_c = hc_comb + static_cast<size_t>(m) * 16u;
    const float* hc_p = hc_post + static_cast<size_t>(m) * 4u;
    const float* hc_m = next_pre_mix + static_cast<size_t>(m) * 4u;
    const float c00 = __ldg(hc_c + 0),  c01 = __ldg(hc_c + 1),  c02 = __ldg(hc_c + 2),  c03 = __ldg(hc_c + 3);
    const float c10 = __ldg(hc_c + 4),  c11 = __ldg(hc_c + 5),  c12 = __ldg(hc_c + 6),  c13 = __ldg(hc_c + 7);
    const float c20 = __ldg(hc_c + 8),  c21 = __ldg(hc_c + 9),  c22 = __ldg(hc_c + 10), c23 = __ldg(hc_c + 11);
    const float c30 = __ldg(hc_c + 12), c31 = __ldg(hc_c + 13), c32 = __ldg(hc_c + 14), c33 = __ldg(hc_c + 15);
    const float p0  = __ldg(hc_p + 0),  p1  = __ldg(hc_p + 1),  p2  = __ldg(hc_p + 2),  p3  = __ldg(hc_p + 3);
    const float pm0 = __ldg(hc_m + 0),  pm1 = __ldg(hc_m + 1),  pm2 = __ldg(hc_m + 2),  pm3 = __ldg(hc_m + 3);

    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 0 * H) + gtid);
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 1 * H) + gtid);
    const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 2 * H) + gtid);
    const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 3 * H) + gtid);

    float2 sub0, sub1, sub2, sub3;
    const size_t warp_f32_off = WORMHOLE_WAVE_MAJOR
        ? detail::wormhole_wave_major_f32_off(M, m, gwid * 256)
        : (row_off + static_cast<size_t>(gwid) * 256u);
    detail::load_reduce4_f32_as_bf16_pairs_coalesced(
        r0, r1, r2, r3, warp_f32_off, lane, sub0, sub1, sub2, sub3);

    double d_sq_h4 = 0.0;
    double d_sq_x  = 0.0;
    uint4 o0, o1, o2, o3, ox;
    detail::mhc_process_pair(v0.x, v1.x, v2.x, v3.x, sub0,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
        p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.x, o1.x, o2.x, o3.x, ox.x, d_sq_h4, d_sq_x);
    detail::mhc_process_pair(v0.y, v1.y, v2.y, v3.y, sub1,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
        p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.y, o1.y, o2.y, o3.y, ox.y, d_sq_h4, d_sq_x);
    detail::mhc_process_pair(v0.z, v1.z, v2.z, v3.z, sub2,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
        p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.z, o1.z, o2.z, o3.z, ox.z, d_sq_h4, d_sq_x);
    detail::mhc_process_pair(v0.w, v1.w, v2.w, v3.w, sub3,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
        p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.w, o1.w, o2.w, o3.w, ox.w, d_sq_h4, d_sq_x);

    reinterpret_cast<uint4*>(h4_out + base + 0 * H)[gtid] = o0;
    reinterpret_cast<uint4*>(h4_out + base + 1 * H)[gtid] = o1;
    reinterpret_cast<uint4*>(h4_out + base + 2 * H)[gtid] = o2;
    reinterpret_cast<uint4*>(h4_out + base + 3 * H)[gtid] = o3;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) {
        scratch->sq_h4[m][gwid] = d_sq_h4;
        scratch->sq_x[m][gwid]  = d_sq_x;
    }
    if constexpr (kWarpsPerCta > 1) {
        __syncthreads();
    } else {
        __syncwarp(0xFFFFFFFFu);
    }

    float inv_rms = 0.0f;
    bool row_aborted = false;
    if (local_wid == 0) {
        inv_rms = detail::barrier_and_dual_rmsnorm_warp0<CTAS_PER_ROW>(
            scratch, ctrl, ds, out_rsqrt, m, H, eps, my_ep, lane, nullptr, &row_aborted);
        if constexpr (kWarpsPerCta > 1) {
            if (lane == 0) {
                sm_inv_rms = inv_rms;
                sm_aborted = row_aborted ? 1u : 0u;
            }
        }
    }
    if constexpr (kWarpsPerCta > 1) {
        __syncthreads();
        if (sm_aborted) return;
        inv_rms = sm_inv_rms;
    } else if (row_aborted) {
        return;
    }

    // Launch downstream PDL-enabled kernels while our CTAs complete Loop 2!
    ds41_pdl_launch_dependents<USE_PDL>();

    __nv_bfloat16* x_row = x_out ? (x_out + row_off) : nullptr;
    uint8_t* fp8_row = act_fp8_out + row_off;
    uint8_t* sc_row  = act_sc_out + static_cast<size_t>(m) * static_cast<size_t>(n_blks);

    detail::rmsnorm_and_mxfp8_quant_vec8_preloaded(
        ox, wv, gtid, lane, inv_rms, x_row, fp8_row, sc_row);
}

// ============================================================================
// 3. Fused Ring BF16-AG Unpack (`RS_F32_AG_BF16_2ROUND`) + mHC Post-Update +
//    rsqrt + Next Pre-Mix + RMSNorm + Block-32 MXFP8 Quant (Zero Workspace!)
// ============================================================================
template <bool USE_PDL, bool WORMHOLE_SUBQ = false, bool WORMHOLE_2WAVE = false>
__global__ __launch_bounds__(256, 2) void ds41_ring_unpack_bf16ag_fused_mhc_epilogue_kernel(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const __nv_bfloat16* __restrict__ h4_in,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int M,
    int H,
    float eps
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n8   = H >> 3;
    const int n_blks = H >> 5;
    const size_t base = static_cast<size_t>(m) * 4u * static_cast<size_t>(H);
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(H);

    __shared__ float    sm_hc[24];
    __shared__ double   sm_w_h4[8];
    __shared__ double   sm_w_x[8];
    __shared__ float    sm_inv_rms;
    __shared__ uint32_t sm_ok;

    ds41_pdl_wait<USE_PDL>();

    if (tid == 0) {
        const bool ok = (ds ? (ds->fault_cached == 0u)
                            : (ctrl != nullptr && detail::ld_acquire_sys_u32(&ctrl->fault) == 0u)) &&
                        detail::ring_slot_ptrs_valid<true>(ctrl, ds, seq_lag, nullptr);
        sm_ok = ok ? 1u : 0u;
    }
    __syncthreads();
    if (!sm_ok) return;

    const uint16_t *q0 = nullptr, *q1 = nullptr, *q2 = nullptr, *q3 = nullptr;
    detail::resolve_ring_bf16ag_ptrs_unchecked(ctrl, ds, seq_lag, q0, q1, q2, q3);
    const int wh2_w0_cols = WORMHOLE_2WAVE ? detail::resolve_ring_wormhole_2wave_w0_cols(ctrl, ds, seq_lag) : 2560;
    const size_t q_base = (static_cast<size_t>(M) * static_cast<size_t>(H) / 4u) & ~static_cast<size_t>(3u);
    const size_t q_off1 = q_base;
    const size_t q_off2 = 2u * q_base;
    const size_t q_off3 = 3u * q_base;

    if (tid < 16) {
        sm_hc[tid] = __ldg(hc_comb + static_cast<size_t>(m) * 16u + tid);
    } else if (tid < 20) {
        sm_hc[tid] = __ldg(hc_post + static_cast<size_t>(m) * 4u + (tid - 16));
    } else if (tid < 24) {
        sm_hc[tid] = __ldg(next_pre_mix + static_cast<size_t>(m) * 4u + (tid - 20));
    }
    __syncthreads();

    const float c00 = sm_hc[0],  c01 = sm_hc[1],  c02 = sm_hc[2],  c03 = sm_hc[3];
    const float c10 = sm_hc[4],  c11 = sm_hc[5],  c12 = sm_hc[6],  c13 = sm_hc[7];
    const float c20 = sm_hc[8],  c21 = sm_hc[9],  c22 = sm_hc[10], c23 = sm_hc[11];
    const float c30 = sm_hc[12], c31 = sm_hc[13], c32 = sm_hc[14], c33 = sm_hc[15];
    const float p0  = sm_hc[16], p1  = sm_hc[17], p2  = sm_hc[18], p3  = sm_hc[19];
    const float pm0 = sm_hc[20], pm1 = sm_hc[21], pm2 = sm_hc[22], pm3 = sm_hc[23];

    const uint4* in0 = reinterpret_cast<const uint4*>(h4_in + base + 0 * H);
    const uint4* in1 = reinterpret_cast<const uint4*>(h4_in + base + 1 * H);
    const uint4* in2 = reinterpret_cast<const uint4*>(h4_in + base + 2 * H);
    const uint4* in3 = reinterpret_cast<const uint4*>(h4_in + base + 3 * H);
    uint4* out0 = reinterpret_cast<uint4*>(h4_out + base + 0 * H);
    uint4* out1 = reinterpret_cast<uint4*>(h4_out + base + 1 * H);
    uint4* out2 = reinterpret_cast<uint4*>(h4_out + base + 2 * H);
    uint4* out3 = reinterpret_cast<uint4*>(h4_out + base + 3 * H);

    double d_sq_h4 = 0.0;
    double d_sq_x  = 0.0;
    uint4 ox0{}, ox1{}, ox2{};

    #pragma unroll 1
    for (int it = 0; it < 3; ++it) {
        const int i = tid + it * 256;
        if (i < n8) {
            const uint4 v0 = __ldg(in0 + i);
            const uint4 v1 = __ldg(in1 + i);
            const uint4 v2 = __ldg(in2 + i);
            const uint4 v3 = __ldg(in3 + i);

            float2 sub0, sub1, sub2, sub3;
            if constexpr (WORMHOLE_2WAVE) {
                detail::load_wormhole_2wave_subq_bf16_pairs(q0, q1, q2, q3, M, m, i * 8, wh2_w0_cols, sub0, sub1, sub2, sub3);
            } else if constexpr (WORMHOLE_SUBQ) {
                detail::load_wormhole_subq_bf16_pairs(q0, q1, q2, q3, M, m, i * 8, sub0, sub1, sub2, sub3);
            } else {
                detail::load_bf16ag_quarter_pairs(
                    q0, q1, q2, q3, q_off1, q_off2, q_off3,
                    row_off + static_cast<size_t>(i) * 8u,
                    sub0, sub1, sub2, sub3);
            }

            uint4 o0, o1, o2, o3, ox;
            detail::mhc_process_pair(v0.x, v1.x, v2.x, v3.x, sub0,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.x, o1.x, o2.x, o3.x, ox.x, d_sq_h4, d_sq_x);
            detail::mhc_process_pair(v0.y, v1.y, v2.y, v3.y, sub1,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.y, o1.y, o2.y, o3.y, ox.y, d_sq_h4, d_sq_x);
            detail::mhc_process_pair(v0.z, v1.z, v2.z, v3.z, sub2,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.z, o1.z, o2.z, o3.z, ox.z, d_sq_h4, d_sq_x);
            detail::mhc_process_pair(v0.w, v1.w, v2.w, v3.w, sub3,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.w, o1.w, o2.w, o3.w, ox.w, d_sq_h4, d_sq_x);

            out0[i] = o0;
            out1[i] = o1;
            out2[i] = o2;
            out3[i] = o3;
            if (it == 0) ox0 = ox;
            else if (it == 1) ox1 = ox;
            else ox2 = ox;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) {
        sm_w_h4[wid] = d_sq_h4;
        sm_w_x[wid]  = d_sq_x;
    }
    __syncthreads();

    if (tid == 0) {
        const double tot_h4 = sm_w_h4[0] + sm_w_h4[1] + sm_w_h4[2] + sm_w_h4[3]
                            + sm_w_h4[4] + sm_w_h4[5] + sm_w_h4[6] + sm_w_h4[7];
        out_rsqrt[m] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
    } else if (tid == 32) {
        const double tot_x = sm_w_x[0] + sm_w_x[1] + sm_w_x[2] + sm_w_x[3]
                           + sm_w_x[4] + sm_w_x[5] + sm_w_x[6] + sm_w_x[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();

    ds41_pdl_launch_dependents<USE_PDL>();

    const float inv_rms = sm_inv_rms;
    __nv_bfloat16* x_row = x_out ? (x_out + row_off) : nullptr;
    uint8_t* fp8_row = act_fp8_out + row_off;
    uint8_t* sc_row  = act_sc_out + static_cast<size_t>(m) * static_cast<size_t>(n_blks);

    if (tid < n8)       detail::rmsnorm_and_mxfp8_quant_vec8(ox0, tid,       lane, inv_rms, next_norm_w, x_row, fp8_row, sc_row);
    if (tid + 256 < n8) detail::rmsnorm_and_mxfp8_quant_vec8(ox1, tid + 256, lane, inv_rms, next_norm_w, x_row, fp8_row, sc_row);
    if (tid + 512 < n8) detail::rmsnorm_and_mxfp8_quant_vec8(ox2, tid + 512, lane, inv_rms, next_norm_w, x_row, fp8_row, sc_row);
}

// ============================================================================
// 4. Blackwell sm_121a 1-Iter/Warp Multi-CTA Cooperative Fused Ring BF16-AG
//    Unpack + mHC Post-Update + rsqrt + Pre-Mix + RMSNorm + MXFP8 (`H==5120`)
// ============================================================================
template <bool USE_PDL, int CTAS_PER_ROW, bool WORMHOLE_SUBQ = false, bool WORMHOLE_2WAVE = false>
__global__ __launch_bounds__(640 / CTAS_PER_ROW, (CTAS_PER_ROW == 20 ? 8 : (CTAS_PER_ROW == 10 ? 4 : 2)))
void ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel(
    const ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    const ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const __nv_bfloat16* __restrict__ h4_in,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    PdlEpilogueScratch* __restrict__ scratch,
    int M,
    int H,
    float eps
) {
    static_assert(CTAS_PER_ROW == 5 || CTAS_PER_ROW == 10 || CTAS_PER_ROW == 20,
                  "CTAS_PER_ROW must be 5, 10, or 20 for H == 5120");
    constexpr int kThreadsPerCta = 640 / CTAS_PER_ROW;
    constexpr int kWarpsPerCta   = kThreadsPerCta / 32;

    const int s_id = static_cast<int>(blockIdx.x);
    const int m    = static_cast<int>(blockIdx.y);
    if (m >= M || s_id >= CTAS_PER_ROW) return;

    const int local_tid = static_cast<int>(threadIdx.x);
    const int local_wid = local_tid >> 5;
    const int lane      = local_tid & 31;
    const int gwid      = s_id * kWarpsPerCta + local_wid;
    const int gtid      = s_id * kThreadsPerCta + local_tid;

    const int n_blks = H >> 5;
    const size_t base    = static_cast<size_t>(m) * 4u * static_cast<size_t>(H);
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(H);

    __shared__ float    sm_inv_rms;
    __shared__ uint32_t sm_ok;
    __shared__ uint32_t sm_aborted;

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm_w) + gtid);

    ds41_pdl_wait<USE_PDL>();

    // CTA-uniform fault & pointer check so async host fault on `ds == nullptr`
    // can never cause intra-CTA divergence before barriers or corrupt `arrive[m]`.
    if constexpr (kWarpsPerCta > 1) {
        if (local_tid == 0) {
            const bool ok = (ds ? (ds->fault_cached == 0u)
                                : (ctrl != nullptr && detail::ld_acquire_sys_u32(&ctrl->fault) == 0u)) &&
                            (detail::ld_acquire_gpu_u32(&scratch->scratch_faulted) == 0u) &&
                            detail::ring_slot_ptrs_valid<true>(ctrl, ds, seq_lag, nullptr);
            sm_ok = ok ? 1u : 0u;
        }
        __syncthreads();
        if (!sm_ok) return;
    } else {
        int cta_ok = 0;
        if (lane == 0) {
            cta_ok = ((ds ? (ds->fault_cached == 0u)
                          : (ctrl != nullptr && detail::ld_acquire_sys_u32(&ctrl->fault) == 0u)) &&
                      (detail::ld_acquire_gpu_u32(&scratch->scratch_faulted) == 0u) &&
                      detail::ring_slot_ptrs_valid<true>(ctrl, ds, seq_lag, nullptr)) ? 1 : 0;
        }
        if (__shfl_sync(0xFFFFFFFFu, cta_ok, 0) == 0) return;
    }

    const uint16_t *q0 = nullptr, *q1 = nullptr, *q2 = nullptr, *q3 = nullptr;
    detail::resolve_ring_bf16ag_ptrs_unchecked(ctrl, ds, seq_lag, q0, q1, q2, q3);
    const int wh2_w0_cols = WORMHOLE_2WAVE ? detail::resolve_ring_wormhole_2wave_w0_cols(ctrl, ds, seq_lag) : 2560;
    const size_t q_base = (static_cast<size_t>(M) * static_cast<size_t>(H) / 4u) & ~static_cast<size_t>(3u);
    const size_t q_off1 = q_base;
    const size_t q_off2 = 2u * q_base;
    const size_t q_off3 = 3u * q_base;

    uint32_t my_ep = 0u;
    if (local_tid == 0) {
        my_ep = detail::ld_acquire_gpu_u32(&scratch->epoch[m]);
    }

    const float* hc_c = hc_comb + static_cast<size_t>(m) * 16u;
    const float* hc_p = hc_post + static_cast<size_t>(m) * 4u;
    const float* hc_m = next_pre_mix + static_cast<size_t>(m) * 4u;
    const float c00 = __ldg(hc_c + 0),  c01 = __ldg(hc_c + 1),  c02 = __ldg(hc_c + 2),  c03 = __ldg(hc_c + 3);
    const float c10 = __ldg(hc_c + 4),  c11 = __ldg(hc_c + 5),  c12 = __ldg(hc_c + 6),  c13 = __ldg(hc_c + 7);
    const float c20 = __ldg(hc_c + 8),  c21 = __ldg(hc_c + 9),  c22 = __ldg(hc_c + 10), c23 = __ldg(hc_c + 11);
    const float c30 = __ldg(hc_c + 12), c31 = __ldg(hc_c + 13), c32 = __ldg(hc_c + 14), c33 = __ldg(hc_c + 15);
    const float p0  = __ldg(hc_p + 0),  p1  = __ldg(hc_p + 1),  p2  = __ldg(hc_p + 2),  p3  = __ldg(hc_p + 3);
    const float pm0 = __ldg(hc_m + 0),  pm1 = __ldg(hc_m + 1),  pm2 = __ldg(hc_m + 2),  pm3 = __ldg(hc_m + 3);

    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 0 * H) + gtid);
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 1 * H) + gtid);
    const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 2 * H) + gtid);
    const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 3 * H) + gtid);

    float2 sub0, sub1, sub2, sub3;
    if constexpr (WORMHOLE_2WAVE) {
        detail::load_wormhole_2wave_subq_bf16_pairs(q0, q1, q2, q3, M, m, gtid * 8, wh2_w0_cols, sub0, sub1, sub2, sub3);
    } else if constexpr (WORMHOLE_SUBQ) {
        detail::load_wormhole_subq_bf16_pairs(q0, q1, q2, q3, M, m, gtid * 8, sub0, sub1, sub2, sub3);
    } else {
        detail::load_bf16ag_quarter_pairs(
            q0, q1, q2, q3, q_off1, q_off2, q_off3,
            row_off + static_cast<size_t>(gtid) * 8u,
            sub0, sub1, sub2, sub3);
    }

    double d_sq_h4 = 0.0;
    double d_sq_x  = 0.0;
    uint4 o0, o1, o2, o3, ox;
    detail::mhc_process_pair(v0.x, v1.x, v2.x, v3.x, sub0,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
        p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.x, o1.x, o2.x, o3.x, ox.x, d_sq_h4, d_sq_x);
    detail::mhc_process_pair(v0.y, v1.y, v2.y, v3.y, sub1,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
        p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.y, o1.y, o2.y, o3.y, ox.y, d_sq_h4, d_sq_x);
    detail::mhc_process_pair(v0.z, v1.z, v2.z, v3.z, sub2,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
        p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.z, o1.z, o2.z, o3.z, ox.z, d_sq_h4, d_sq_x);
    detail::mhc_process_pair(v0.w, v1.w, v2.w, v3.w, sub3,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
        p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.w, o1.w, o2.w, o3.w, ox.w, d_sq_h4, d_sq_x);

    reinterpret_cast<uint4*>(h4_out + base + 0 * H)[gtid] = o0;
    reinterpret_cast<uint4*>(h4_out + base + 1 * H)[gtid] = o1;
    reinterpret_cast<uint4*>(h4_out + base + 2 * H)[gtid] = o2;
    reinterpret_cast<uint4*>(h4_out + base + 3 * H)[gtid] = o3;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) {
        scratch->sq_h4[m][gwid] = d_sq_h4;
        scratch->sq_x[m][gwid]  = d_sq_x;
    }
    if constexpr (kWarpsPerCta > 1) {
        __syncthreads();
    } else {
        __syncwarp(0xFFFFFFFFu);
    }

    float inv_rms = 0.0f;
    bool row_aborted = false;
    if (local_wid == 0) {
        inv_rms = detail::barrier_and_dual_rmsnorm_warp0<CTAS_PER_ROW>(
            scratch, ctrl, ds, out_rsqrt, m, H, eps, my_ep, lane, nullptr, &row_aborted);
        if constexpr (kWarpsPerCta > 1) {
            if (lane == 0) {
                sm_inv_rms = inv_rms;
                sm_aborted = row_aborted ? 1u : 0u;
            }
        }
    }
    if constexpr (kWarpsPerCta > 1) {
        __syncthreads();
        if (sm_aborted) return;
        inv_rms = sm_inv_rms;
    } else if (row_aborted) {
        return;
    }

    ds41_pdl_launch_dependents<USE_PDL>();

    __nv_bfloat16* x_row = x_out ? (x_out + row_off) : nullptr;
    uint8_t* fp8_row = act_fp8_out + row_off;
    uint8_t* sc_row  = act_sc_out + static_cast<size_t>(m) * static_cast<size_t>(n_blks);

    detail::rmsnorm_and_mxfp8_quant_vec8_preloaded(
        ox, wv, gtid, lane, inv_rms, x_row, fp8_row, sc_row);
}

// ============================================================================
// 4b. Single-Kernel Fused Wait + HC_RES_EARLY + 7-Warp L2PF + Coalesced Reduce4
//     (or BF16-AG Unpack) + Idea #9 Dual RMSNorm + MXFP8 Quant (M <= 8, H == 5120)
// ============================================================================
template <bool USE_PDL, int CTAS_PER_ROW, bool IS_RSAG, int NUM_PF_WARPS = 7>
__global__ __launch_bounds__(640 / CTAS_PER_ROW, (CTAS_PER_ROW == 10 ? 4 : 2))
void ds41_ring_fused_wait_mhc_epilogue_mcta_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    uint32_t max_spin_iters,
    const void* __restrict__ pf_ptr0,
    size_t pf_bytes0,
    const void* __restrict__ pf_ptr1,
    size_t pf_bytes1,
    const float* __restrict__ self_f32,
    const __nv_bfloat16* __restrict__ h4_in,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    PdlEpilogueScratch* __restrict__ scratch,
    int M,
    int H,
    float eps
) {
    static_assert(CTAS_PER_ROW == 5 || CTAS_PER_ROW == 10,
                  "Fused wait+epilogue mcta requires CTAS_PER_ROW in {5, 10} (kWarpsPerCta >= 2)");
    constexpr int kThreadsPerCta = 640 / CTAS_PER_ROW;
    constexpr int kWarpsPerCta   = kThreadsPerCta / 32;

    const int s_id = static_cast<int>(blockIdx.x);
    const int m    = static_cast<int>(blockIdx.y);
    if (m >= M || s_id >= CTAS_PER_ROW) return;

    const int local_tid = static_cast<int>(threadIdx.x);
    const int local_wid = local_tid >> 5;
    const int lane      = local_tid & 31;
    const int gwid      = s_id * kWarpsPerCta + local_wid;
    const int gtid      = s_id * kThreadsPerCta + local_tid;

    const int n_blks     = H >> 5;
    const size_t base    = static_cast<size_t>(m) * 4u * static_cast<size_t>(H);
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(H);

    __shared__ uint64_t sm_expected_gep;
    __shared__ uint32_t sm_wait_ok;
    __shared__ float    sm_inv_rms;
    __shared__ uint32_t sm_aborted;

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(next_norm_w) + gtid);
    ds41_pdl_wait<USE_PDL>();

    uint32_t my_ep = 0u;
    if (local_tid == 0) {
        my_ep = detail::ld_acquire_gpu_u32(&scratch->epoch[m]);
        sm_expected_gep = next_wait_epoch(detail::ld_acquire_gpu_u64(&scratch->grid_epoch));
    }

    const float* hc_c = hc_comb + static_cast<size_t>(m) * 16u;
    const float* hc_p = hc_post + static_cast<size_t>(m) * 4u;
    const float* hc_m = next_pre_mix + static_cast<size_t>(m) * 4u;
    const float c00 = __ldg(hc_c + 0),  c01 = __ldg(hc_c + 1),  c02 = __ldg(hc_c + 2),  c03 = __ldg(hc_c + 3);
    const float c10 = __ldg(hc_c + 4),  c11 = __ldg(hc_c + 5),  c12 = __ldg(hc_c + 6),  c13 = __ldg(hc_c + 7);
    const float c20 = __ldg(hc_c + 8),  c21 = __ldg(hc_c + 9),  c22 = __ldg(hc_c + 10), c23 = __ldg(hc_c + 11);
    const float c30 = __ldg(hc_c + 12), c31 = __ldg(hc_c + 13), c32 = __ldg(hc_c + 14), c33 = __ldg(hc_c + 15);
    const float p0  = __ldg(hc_p + 0),  p1  = __ldg(hc_p + 1),  p2  = __ldg(hc_p + 2),  p3  = __ldg(hc_p + 3);
    const float pm0 = __ldg(hc_m + 0),  pm1 = __ldg(hc_m + 1),  pm2 = __ldg(hc_m + 2),  pm3 = __ldg(hc_m + 3);

    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 0 * H) + gtid);
    const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 1 * H) + gtid);
    const uint4 v2 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 2 * H) + gtid);
    const uint4 v3 = __ldg(reinterpret_cast<const uint4*>(h4_in + base + 3 * H) + gtid);

    // HC_RES_EARLY: compute sum(comb * h4_in) BEFORE peer-flag wait!
    const detail::MhcEarlyPair e0 = detail::mhc_pre_comb_pair(v0.x, v1.x, v2.x, v3.x,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33);
    const detail::MhcEarlyPair e1 = detail::mhc_pre_comb_pair(v0.y, v1.y, v2.y, v3.y,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33);
    const detail::MhcEarlyPair e2 = detail::mhc_pre_comb_pair(v0.z, v1.z, v2.z, v3.z,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33);
    const detail::MhcEarlyPair e3 = detail::mhc_pre_comb_pair(v0.w, v1.w, v2.w, v3.w,
        c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33);

    __syncthreads();
    const uint64_t expected_gep = sm_expected_gep;

    const bool is_poller = (s_id == 0 && m == 0);
    const bool has_pf = (pf_ptr0 != nullptr && pf_bytes0 > 0u) || (pf_ptr1 != nullptr && pf_bytes1 > 0u);
    const int pf_worker = (m == 0 && gwid >= 1 && gwid <= NUM_PF_WARPS) ? (gwid - 1) : -1;

    if (is_poller && local_wid == 0) {
        bool ok = false;
        int pre_fault = 0;
        if (lane == 0) {
            if (!ctrl || detail::ld_acquire_gpu_u32(&scratch->scratch_faulted) != 0u) {
                pre_fault = 1;
            } else if ((ds && ds->fault_cached != 0u) ||
                       detail::ld_acquire_sys_u32(&ctrl->fault) != 0u) {
                if (ds) ds->fault_cached = 1u;
                pre_fault = 1;
            }
        }
        pre_fault = __shfl_sync(0xFFFFFFFFu, pre_fault, 0);
        if (!pre_fault) {
            if (lane == 0) ds41::comm::ds41_ring_ensure_ds_cfg(ctrl, ds);
            __syncwarp(0xFFFFFFFFu);
            const uint64_t seq = (ds ? ds->gpu_seq_counter
                                     : (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
            const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
            const uint32_t sidx = ds41::comm::ring_slot_index(seq, init_seq);
            ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
            const uint64_t elem_count = static_cast<uint64_t>(M) * static_cast<uint64_t>(H);
            const uint64_t check_arg = IS_RSAG ? elem_count : (elem_count * sizeof(float));
            const bool direct_ok = ds ? ds41::comm::ds41_ring_slot_uses_direct_peer_flags_hbm(ds, sidx, check_arg)
                                      : ds41::comm::ring_slot_uses_direct_peer_flags(ctrl, slot);
            const bool trace = (lane == 0) && ds && ds->profile_decode_wait && !seq_lag;
            if (trace) ds->wait_begin_ns = ds41::comm::ring_timer_ns();
            if (direct_ok) {
                const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
                const bool rsbal_on = (ds ? ds->rsbal_enabled : ctrl->rsbal_enabled) != 0u;
                const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
                if constexpr (IS_RSAG) {
                    const ds41::comm::RingQuarterPartition qp =
                        ds41::comm::ring_make_quarter_partition(static_cast<size_t>(elem_count));
                    const int sr = static_cast<int>(ds ? ds->self_rank : ctrl->self_rank);
                    const bool d0 = ds41::comm::ring_use_dual_rail(
                        qp.q_len[ds41::comm::ring_peer_rank(sr, 0)] * sizeof(uint16_t), sflags, rsbal_on, rsbal_min);
                    const bool d1 = ds41::comm::ring_use_dual_rail(
                        qp.q_len[ds41::comm::ring_peer_rank(sr, 1)] * sizeof(uint16_t), sflags, rsbal_on, rsbal_min);
                    const bool d2 = ds41::comm::ring_use_dual_rail(
                        qp.q_len[ds41::comm::ring_peer_rank(sr, 2)] * sizeof(uint16_t), sflags, rsbal_on, rsbal_min);
                    ok = ds41::comm::ds41_ring_wait_peer_flags_warp_device<true>(
                        ctrl, slot, seq, d0, d1, d2, max_spin_iters, 16u, /*require_local_aux=*/true);
                } else {
                    const bool dual = ds41::comm::ring_use_dual_rail(
                        static_cast<size_t>(check_arg), sflags, rsbal_on, rsbal_min);
                    ok = ds41::comm::ds41_ring_wait_peer_flags_warp_device<true>(
                        ctrl, slot, seq, dual, dual, dual, max_spin_iters, 16u, /*require_local_aux=*/false);
                }
            } else {
                int done_ok = 0;
                if (lane == 0) done_ok = ds41::comm::ds41_ring_wait_done_device(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
                ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
            }
            // Converge poller warp AFTER lanes 0..6 finish system-scope peer/rail/local-aux
            // flag acquires and BEFORE lane 0 release-publishes `wait_epoch_ok`.
            __syncwarp(0xFFFFFFFFu);
            if (ok && lane == 0 && !detail::ring_slot_ptrs_valid<IS_RSAG>(ctrl, ds, seq_lag, self_f32)) {
                ok = false;
                atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                                static_cast<unsigned int>(ds41::comm::kRingStatusInvalidBounds));
                __threadfence_system();
            }
            if (trace && ok) {
                ds->wait_end_ns = ds41::comm::ring_timer_ns();
                ds->wait_seq = seq;
            }
            if (!ok && lane == 0 && ds) ds->fault_cached = 1u;
        }
        // Single-winner terminal success-or-failure publication for this launch.
        __syncwarp(0xFFFFFFFFu);
        if (lane == 0) {
            const uint64_t final_pub = detail::publish_wait_epoch_once(
                &scratch->wait_epoch_ok, expected_gep, ok);
            const bool final_ok = unpack_wait_ok(final_pub);
            if (!final_ok && ds) ds->fault_cached = 1u;
            sm_wait_ok = final_ok ? 1u : 0u;
        }
    } else {
        if (has_pf && pf_worker >= 0) {
            if (!detail::epoch_l2_prefetch_span(
                    pf_ptr0, pf_bytes0, &scratch->wait_epoch_ok, expected_gep, pf_worker, NUM_PF_WARPS, lane)) {
                (void)detail::epoch_l2_prefetch_span(
                    pf_ptr1, pf_bytes1, &scratch->wait_epoch_ok, expected_gep, pf_worker, NUM_PF_WARPS, lane);
            }
        }
        if (local_wid == 0 && lane == 0) {
            // Strictly >= 2x poller bound so the poller always publishes first in
            // any normal timeout; if the emergency bound is ever reached, race via
            // single-winner CAS so poller and all followers agree on the exact same
            // terminal outcome (zero split abort/success states!).
            const uint64_t max_follow = (static_cast<uint64_t>(max_spin_iters) << 1) + 131072ull;
            uint64_t spins = 0ull;
            uint64_t v = detail::ld_acquire_gpu_u64(&scratch->wait_epoch_ok);
            while (unpack_wait_epoch(v) != expected_gep && spins < max_follow) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                const uint32_t ns = (spins < 4096ull) ? 32u : ((spins < 16384ull) ? 256u : 1024u);
                __nanosleep(ns);
#endif
                v = detail::ld_acquire_gpu_u64(&scratch->wait_epoch_ok);
                ++spins;
            }
            if (unpack_wait_epoch(v) != expected_gep) {
                v = detail::publish_wait_epoch_once(&scratch->wait_epoch_ok, expected_gep, false);
                if (!unpack_wait_ok(v)) {
                    if (ctrl) {
                        atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                                        static_cast<unsigned int>(ds41::comm::kRingStatusTimeout));
                        __threadfence_system();
                    }
                    if (ds) ds->fault_cached = 1u;
                }
            }
            sm_wait_ok = unpack_wait_ok(v) ? 1u : 0u;
        }
    }

    __syncthreads();
    if (!sm_wait_ok) {
        // Uniform abort exit: NEVER touch `arrive[m]`, `epoch[m]`, or outputs!
        // Single-winner CAS guarantees 100% of CTAs agree on `sm_wait_ok == 0`,
        // so `abort_ctas_done` cleanly advances `grid_epoch` for graph replay.
        if (local_tid == 0) {
            if (detail::arrival_is_last_gpu(
                    &scratch->abort_ctas_done, static_cast<uint32_t>(CTAS_PER_ROW * M))) {
                detail::st_release_gpu_u64(&scratch->grid_epoch, expected_gep);
            }
        }
        return;
    }

    const float *r0 = nullptr, *r1 = nullptr, *r2 = nullptr, *r3 = nullptr;
    const uint16_t *q0 = nullptr, *q1 = nullptr, *q2 = nullptr, *q3 = nullptr;
    if constexpr (IS_RSAG) {
        detail::resolve_ring_bf16ag_ptrs_unchecked(ctrl, ds, seq_lag, q0, q1, q2, q3);
    } else {
        detail::resolve_ring_f32_ptrs_unchecked(ctrl, ds, seq_lag, self_f32, r0, r1, r2, r3);
    }

    float2 sub0, sub1, sub2, sub3;
    if constexpr (IS_RSAG) {
        const size_t q_base = (static_cast<size_t>(M) * static_cast<size_t>(H) / 4u) & ~static_cast<size_t>(3u);
        detail::load_bf16ag_quarter_pairs(
            q0, q1, q2, q3, q_base, 2u * q_base, 3u * q_base,
            row_off + static_cast<size_t>(gtid) * 8u, sub0, sub1, sub2, sub3);
    } else {
        detail::load_reduce4_f32_as_bf16_pairs_coalesced(
            r0, r1, r2, r3, row_off + static_cast<size_t>(gwid) * 256u, lane,
            sub0, sub1, sub2, sub3);
    }

    double d_sq_h4 = 0.0, d_sq_x = 0.0;
    uint4 o0, o1, o2, o3, ox;
    detail::mhc_post_add_pair(e0, sub0, p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.x, o1.x, o2.x, o3.x, ox.x, d_sq_h4, d_sq_x);
    detail::mhc_post_add_pair(e1, sub1, p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.y, o1.y, o2.y, o3.y, ox.y, d_sq_h4, d_sq_x);
    detail::mhc_post_add_pair(e2, sub2, p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.z, o1.z, o2.z, o3.z, ox.z, d_sq_h4, d_sq_x);
    detail::mhc_post_add_pair(e3, sub3, p0, p1, p2, p3, pm0, pm1, pm2, pm3,
        o0.w, o1.w, o2.w, o3.w, ox.w, d_sq_h4, d_sq_x);

    reinterpret_cast<uint4*>(h4_out + base + 0 * H)[gtid] = o0;
    reinterpret_cast<uint4*>(h4_out + base + 1 * H)[gtid] = o1;
    reinterpret_cast<uint4*>(h4_out + base + 2 * H)[gtid] = o2;
    reinterpret_cast<uint4*>(h4_out + base + 3 * H)[gtid] = o3;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) {
        scratch->sq_h4[m][gwid] = d_sq_h4;
        scratch->sq_x[m][gwid]  = d_sq_x;
    }
    __syncthreads();

    float inv_rms = 0.0f;
    bool is_last = false;
    bool row_aborted = false;
    if (local_wid == 0) {
        // Single-winner CAS already guaranteed uniform admission across all CTAs;
        // do not split a healthy row on an unrelated late async fault bit, only
        // keep the safety spin-limit escape (which latches fault fail-closed).
        inv_rms = detail::barrier_and_dual_rmsnorm_warp0<CTAS_PER_ROW, /*CHECK_FAULT=*/false>(
            scratch, ctrl, ds, out_rsqrt, m, H, eps, my_ep, lane, &is_last, &row_aborted);
        if (is_last && lane == 0) {
            if (detail::arrival_is_last_gpu(&scratch->rows_done, static_cast<uint32_t>(M))) {
                detail::st_release_gpu_u64(&scratch->grid_epoch, expected_gep);
            }
        }
        if (lane == 0) {
            sm_inv_rms = inv_rms;
            sm_aborted = row_aborted ? 1u : 0u;
        }
    }
    __syncthreads();
    if (sm_aborted) return;
    inv_rms = sm_inv_rms;

    ds41_pdl_launch_dependents<USE_PDL>();

    __nv_bfloat16* x_row = x_out ? (x_out + row_off) : nullptr;
    uint8_t* fp8_row = act_fp8_out + row_off;
    uint8_t* sc_row  = act_sc_out + static_cast<size_t>(m) * static_cast<size_t>(n_blks);
    detail::rmsnorm_and_mxfp8_quant_vec8_preloaded(
        ox, wv, gtid, lane, inv_rms, x_row, fp8_row, sc_row);
}

// ============================================================================
// 5. Ultra-Low-Latency Single-CTA Fused Wait + Reduce4 + mHC Epilogue (`M == 1`)
//    Warp 0 polls NIC `peer_rx_flag` while Warps 1..7 prefetch `h4_in` + `next_norm_w`
//    into L2, then all 256 threads immediately execute fused reduce4 + mHC epilogue!
// ============================================================================
template <bool USE_PDL, bool WORMHOLE_WAVES = false>
__global__ __launch_bounds__(256, 2) void ds41_ring_wait_reduce4_f32_fused_mhc_1cta_kernel(
    ds41::comm::GpuDirectRingControl* __restrict__ ctrl,
    ds41::comm::GpuRingDevState* __restrict__ ds,
    uint64_t seq_lag,
    const float* __restrict__ self_f32,
    const __nv_bfloat16* __restrict__ h4_in,
    const float* __restrict__ hc_post,
    const float* __restrict__ hc_comb,
    const float* __restrict__ next_pre_mix,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ h4_out,
    float* __restrict__ out_rsqrt,
    __nv_bfloat16* __restrict__ x_out,
    uint8_t* __restrict__ act_fp8_out,
    uint8_t* __restrict__ act_sc_out,
    int H,
    float eps,
    uint32_t max_spin_iters = 40000000u
) {
    if (blockIdx.x != 0) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int n8   = H >> 3;

    __shared__ int      s_ok;
    __shared__ uint32_t s_wait_done;
    __shared__ const float* s_r[4];
    __shared__ float    sm_hc[24];
    __shared__ double   sm_w_h4[8];
    __shared__ double   sm_w_x[8];
    __shared__ float    sm_inv_rms;

    ds41_pdl_wait<USE_PDL>();

    if (tid == 0) s_wait_done = 0u;
    if (tid < 16)      sm_hc[tid] = __ldg(hc_comb + tid);
    else if (tid < 20) sm_hc[tid] = __ldg(hc_post + (tid - 16));
    else if (tid < 24) sm_hc[tid] = __ldg(next_pre_mix + (tid - 20));
    __syncthreads();

    if (tid < 32) {
        bool ok = false;
        if (!ds || ds->fault_cached == 0u) {
            if (tid == 0) ds41::comm::ds41_ring_ensure_ds_cfg(ctrl, ds);
            __syncwarp(0xFFFFFFFFu);
            const uint64_t seq = (ds ? ds->gpu_seq_counter
                                     : (*reinterpret_cast<const volatile uint64_t*>(&ctrl->gpu_seq_counter))) - seq_lag;
            const uint64_t init_seq = ds ? ds->initial_seq : ctrl->initial_seq;
            const uint32_t sidx = ds41::comm::ring_slot_index(seq, init_seq);
            ds41::comm::GpuDirectRingSlot* slot = &ctrl->slots[sidx];
            const bool direct_ok = ds ? ds41::comm::ds41_ring_slot_uses_direct_peer_flags_hbm(ds, sidx, static_cast<uint64_t>(H))
                                      : ds41::comm::ring_slot_uses_direct_peer_flags(ctrl, slot);
            if (direct_ok) {
                const uint32_t sflags = ds ? ds->slot_flags[sidx] : slot->flags;
                const bool rsbal_on = (ds ? ds->rsbal_enabled : ctrl->rsbal_enabled) != 0u;
                const size_t rsbal_min = static_cast<size_t>(ds ? ds->rsbal_min_bytes : ctrl->rsbal_min_bytes);
                if constexpr (WORMHOLE_WAVES) {
                    const size_t wave_bytes = static_cast<size_t>(ds41::comm::kRingWormholeWaveCols) * sizeof(float);
                    const bool dual = ds41::comm::ring_use_dual_rail(wave_bytes, sflags, rsbal_on, rsbal_min);
                    ok = true;
                    #pragma unroll
                    for (int wi = 0; wi < static_cast<int>(ds41::comm::kRingWormholeNumWaves); ++wi) {
                        const int w = 3 - wi;
                        uint32_t spins = 0u;
                        for (;;) {
                            int my_ready = 1;
                            int my_fault = 0;
                            if (lane < 6) {
                                const uint32_t k    = static_cast<uint32_t>(lane >> 1);
                                const uint32_t rail = static_cast<uint32_t>(lane & 1);
                                if (rail == 0u || dual) {
                                    my_ready = ds41::comm::ring_seq_reached(
                                        ds41::comm::ds41_ld_acq_sys_u64(&slot->peer_wave_rx_flag[k][w][rail].seq),
                                        seq) ? 1 : 0;
                                }
                            } else if (lane == 7 && ((spins & 15u) == 0u)) {
                                my_fault = (ds41::comm::ds41_ring_load_fault_device(ctrl) != 0u) ? 1 : 0;
                            }
                            if (__ballot_sync(0xFFFFFFFFu, my_fault != 0) != 0u) { ok = false; break; }
                            if (__ballot_sync(0xFFFFFFFFu, my_ready != 0) == 0xFFFFFFFFu) break;
                            if (++spins >= max_spin_iters) {
                                if (lane == 0) {
                                    atomicOr_system(reinterpret_cast<unsigned int*>(&ctrl->fault),
                                                    static_cast<unsigned int>(ds41::comm::kRingStatusTimeout));
                                    __threadfence_system();
                                }
                                __syncwarp(0xFFFFFFFFu);
                                ok = false;
                                break;
                            }
                            __nanosleep((spins < 4096u) ? 16u : 256u);
                        }
                        if (!ok) break;
                    }
                } else {
                    const bool dual = ds41::comm::ring_use_dual_rail(
                        static_cast<size_t>(H) * sizeof(float), sflags, rsbal_on, rsbal_min);
                    ok = ds41::comm::ds41_ring_wait_peer_flags_warp_device(
                        ctrl, slot, seq, dual, dual, dual, max_spin_iters, 16u, /*require_local_aux=*/false);
                }
            } else {
                int done_ok = 0;
                if (tid == 0) done_ok = ds41::comm::ds41_ring_wait_done_device(ctrl, slot, seq, max_spin_iters) ? 1 : 0;
                ok = __shfl_sync(0xFFFFFFFFu, done_ok, 0) != 0;
            }
            if (tid == 0 && ok) {
                const int self_rank = static_cast<int>(ds ? ds->self_rank : ctrl->self_rank);
                const uint8_t* tx_p  = self_f32 ? reinterpret_cast<const uint8_t*>(self_f32)
                                                : (ds ? ds->tx_buf[sidx] : slot->dev_tx_buf);
                const uint8_t* rx0_p = ds ? ds->rx_buf[sidx][0] : slot->dev_rx_buf[0];
                const uint8_t* rx1_p = ds ? ds->rx_buf[sidx][1] : slot->dev_rx_buf[1];
                const uint8_t* rx2_p = ds ? ds->rx_buf[sidx][2] : slot->dev_rx_buf[2];
                s_r[self_rank]                                = reinterpret_cast<const float*>(tx_p);
                s_r[ds41::comm::ring_peer_rank(self_rank, 0)] = reinterpret_cast<const float*>(rx0_p);
                s_r[ds41::comm::ring_peer_rank(self_rank, 1)] = reinterpret_cast<const float*>(rx1_p);
                s_r[ds41::comm::ring_peer_rank(self_rank, 2)] = reinterpret_cast<const float*>(rx2_p);
            }
        }
        if (tid == 0) {
            if (ds) ds->fault_cached = ok ? 0u : 1u;
            s_ok = ok ? 1 : 0;
            ds41::comm::ds41_ring_cta_flag_store(&s_wait_done, 1u);
        }
    } else {
        ds41::comm::ds41_ring_wait_l2_prefetch_warps(
            h4_in, static_cast<size_t>(4 * H) * sizeof(__nv_bfloat16),
            next_norm_w, static_cast<size_t>(H) * sizeof(__nv_bfloat16),
            &s_wait_done);
    }
    __syncthreads();
    if (!s_ok) return;

    const float c00 = sm_hc[0],  c01 = sm_hc[1],  c02 = sm_hc[2],  c03 = sm_hc[3];
    const float c10 = sm_hc[4],  c11 = sm_hc[5],  c12 = sm_hc[6],  c13 = sm_hc[7];
    const float c20 = sm_hc[8],  c21 = sm_hc[9],  c22 = sm_hc[10], c23 = sm_hc[11];
    const float c30 = sm_hc[12], c31 = sm_hc[13], c32 = sm_hc[14], c33 = sm_hc[15];
    const float p0  = sm_hc[16], p1  = sm_hc[17], p2  = sm_hc[18], p3  = sm_hc[19];
    const float pm0 = sm_hc[20], pm1 = sm_hc[21], pm2 = sm_hc[22], pm3 = sm_hc[23];

    const uint4* in0 = reinterpret_cast<const uint4*>(h4_in + 0 * H);
    const uint4* in1 = reinterpret_cast<const uint4*>(h4_in + 1 * H);
    const uint4* in2 = reinterpret_cast<const uint4*>(h4_in + 2 * H);
    const uint4* in3 = reinterpret_cast<const uint4*>(h4_in + 3 * H);
    uint4* out0 = reinterpret_cast<uint4*>(h4_out + 0 * H);
    uint4* out1 = reinterpret_cast<uint4*>(h4_out + 1 * H);
    uint4* out2 = reinterpret_cast<uint4*>(h4_out + 2 * H);
    uint4* out3 = reinterpret_cast<uint4*>(h4_out + 3 * H);

    double d_sq_h4 = 0.0;
    double d_sq_x  = 0.0;
    uint4 ox0{}, ox1{}, ox2{};

    #pragma unroll 1
    for (int it = 0; it < 3; ++it) {
        const int i = tid + it * 256;
        if (i < n8) {
            const uint4 v0 = __ldg(in0 + i);
            const uint4 v1 = __ldg(in1 + i);
            const uint4 v2 = __ldg(in2 + i);
            const uint4 v3 = __ldg(in3 + i);

            float2 sub0, sub1, sub2, sub3;
            detail::load_reduce4_f32_as_bf16_pairs(
                s_r[0], s_r[1], s_r[2], s_r[3],
                static_cast<size_t>(i) * 8u,
                sub0, sub1, sub2, sub3);

            uint4 o0, o1, o2, o3, ox;
            detail::mhc_process_pair(v0.x, v1.x, v2.x, v3.x, sub0,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.x, o1.x, o2.x, o3.x, ox.x, d_sq_h4, d_sq_x);
            detail::mhc_process_pair(v0.y, v1.y, v2.y, v3.y, sub1,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.y, o1.y, o2.y, o3.y, ox.y, d_sq_h4, d_sq_x);
            detail::mhc_process_pair(v0.z, v1.z, v2.z, v3.z, sub2,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.z, o1.z, o2.z, o3.z, ox.z, d_sq_h4, d_sq_x);
            detail::mhc_process_pair(v0.w, v1.w, v2.w, v3.w, sub3,
                c00, c01, c02, c03, c10, c11, c12, c13, c20, c21, c22, c23, c30, c31, c32, c33,
                p0, p1, p2, p3, pm0, pm1, pm2, pm3,
                o0.w, o1.w, o2.w, o3.w, ox.w, d_sq_h4, d_sq_x);

            out0[i] = o0;
            out1[i] = o1;
            out2[i] = o2;
            out3[i] = o3;
            if (it == 0) ox0 = ox;
            else if (it == 1) ox1 = ox;
            else ox2 = ox;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        d_sq_h4 += __shfl_down_sync(0xFFFFFFFFu, d_sq_h4, off);
        d_sq_x  += __shfl_down_sync(0xFFFFFFFFu, d_sq_x, off);
    }
    if (lane == 0) {
        sm_w_h4[wid] = d_sq_h4;
        sm_w_x[wid]  = d_sq_x;
    }
    __syncthreads();

    if (tid == 0) {
        const double tot_h4 = sm_w_h4[0] + sm_w_h4[1] + sm_w_h4[2] + sm_w_h4[3]
                            + sm_w_h4[4] + sm_w_h4[5] + sm_w_h4[6] + sm_w_h4[7];
        out_rsqrt[0] = static_cast<float>(1.0 / sqrt(tot_h4 / static_cast<double>(4 * H) + static_cast<double>(eps)));
    } else if (tid == 32) {
        const double tot_x = sm_w_x[0] + sm_w_x[1] + sm_w_x[2] + sm_w_x[3]
                           + sm_w_x[4] + sm_w_x[5] + sm_w_x[6] + sm_w_x[7];
        sm_inv_rms = static_cast<float>(1.0 / sqrt(tot_x / static_cast<double>(H) + static_cast<double>(eps)));
    }
    __syncthreads();

    ds41_pdl_launch_dependents<USE_PDL>();

    const float inv_rms = sm_inv_rms;
    if (tid < n8)       detail::rmsnorm_and_mxfp8_quant_vec8(ox0, tid,       lane, inv_rms, next_norm_w, x_out, act_fp8_out, act_sc_out);
    if (tid + 256 < n8) detail::rmsnorm_and_mxfp8_quant_vec8(ox1, tid + 256, lane, inv_rms, next_norm_w, x_out, act_fp8_out, act_sc_out);
    if (tid + 512 < n8) detail::rmsnorm_and_mxfp8_quant_vec8(ox2, tid + 512, lane, inv_rms, next_norm_w, x_out, act_fp8_out, act_sc_out);
}

// ============================================================================
// Host Dispatch Wrappers (enforce PDL ONLY for M <= 16, compiled OUT for M >= 17!)
// ============================================================================
template <bool USE_PDL, bool WORMHOLE_WAVE_MAJOR = false>
inline cudaError_t launch_ring_reduce4_f32_fused_mhc_epilogue_impl(
    const ds41::comm::GpuDirectRingControl* ctrl,
    const ds41::comm::GpuRingDevState* ds,
    uint64_t seq_lag,
    const float* self_f32,
    const __nv_bfloat16* h4_in,
    const float* hc_post,
    const float* hc_comb,
    const float* next_pre_mix,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* h4_out,
    float* out_rsqrt,
    __nv_bfloat16* x_out,
    uint8_t* act_fp8_out,
    uint8_t* act_sc_out,
    PdlEpilogueScratch* scratch,
    int M,
    int H,
    float eps,
    cudaStream_t stream
) {
    if (M <= 0 || H <= 0 || (H & 31) != 0 || H > 6144) return cudaErrorInvalidValue;
    if (scratch != nullptr && M <= kFusedEpilogueMctaMaxM && H == ds41::kHiddenSize) {
        if (M <= 8) {
            return launch_pdl_kernel<USE_PDL>(
                dim3(20u, static_cast<unsigned int>(M)), dim3(32u), 0u, stream,
                ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel<USE_PDL, 20, WORMHOLE_WAVE_MAJOR>,
                ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
                h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps);
        }
        if (M <= 12) {
            return launch_pdl_kernel<USE_PDL>(
                dim3(10u, static_cast<unsigned int>(M)), dim3(64u), 0u, stream,
                ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel<USE_PDL, 10, WORMHOLE_WAVE_MAJOR>,
                ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
                h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps);
        }
        return launch_pdl_kernel<USE_PDL>(
            dim3(5u, static_cast<unsigned int>(M)), dim3(128u), 0u, stream,
            ds41_ring_reduce4_f32_fused_mhc_epilogue_mcta_kernel<USE_PDL, 5, WORMHOLE_WAVE_MAJOR>,
            ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
            h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps);
    }
    return launch_pdl_kernel<USE_PDL>(
        dim3(static_cast<unsigned int>(M)), dim3(256u), 0u, stream,
        ds41_ring_reduce4_f32_fused_mhc_epilogue_kernel<USE_PDL, WORMHOLE_WAVE_MAJOR>,
        ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
        h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, M, H, eps);
}

inline cudaError_t launch_ring_reduce4_f32_fused_mhc_epilogue(
    bool allow_pdl,
    const ds41::comm::GpuDirectRingControl* ctrl,
    const ds41::comm::GpuRingDevState* ds,
    uint64_t seq_lag,
    const float* self_f32,
    const __nv_bfloat16* h4_in,
    const float* hc_post,
    const float* hc_comb,
    const float* next_pre_mix,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* h4_out,
    float* out_rsqrt,
    __nv_bfloat16* x_out,
    uint8_t* act_fp8_out,
    uint8_t* act_sc_out,
    PdlEpilogueScratch* scratch,
    int M,
    int H,
    float eps,
    cudaStream_t stream,
    bool wormhole_wave_major = false
) {
    if (wormhole_wave_major) {
        if (allow_pdl && pdl_enabled_for_m(M)) {
            return launch_ring_reduce4_f32_fused_mhc_epilogue_impl<true, true>(
                ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
                h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps, stream);
        }
        return launch_ring_reduce4_f32_fused_mhc_epilogue_impl<false, true>(
            ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
            h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps, stream);
    }
    if (allow_pdl && pdl_enabled_for_m(M)) {
        return launch_ring_reduce4_f32_fused_mhc_epilogue_impl<true, false>(
            ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
            h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps, stream);
    }
    return launch_ring_reduce4_f32_fused_mhc_epilogue_impl<false, false>(
        ctrl, ds, seq_lag, self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
        h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps, stream);
}

template <bool USE_PDL, bool WORMHOLE_SUBQ = false, bool WORMHOLE_2WAVE = false>
inline cudaError_t launch_ring_unpack_bf16ag_fused_mhc_epilogue_impl(
    const ds41::comm::GpuDirectRingControl* ctrl,
    const ds41::comm::GpuRingDevState* ds,
    uint64_t seq_lag,
    const __nv_bfloat16* h4_in,
    const float* hc_post,
    const float* hc_comb,
    const float* next_pre_mix,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* h4_out,
    float* out_rsqrt,
    __nv_bfloat16* x_out,
    uint8_t* act_fp8_out,
    uint8_t* act_sc_out,
    PdlEpilogueScratch* scratch,
    int M,
    int H,
    float eps,
    cudaStream_t stream
) {
    if (M <= 0 || H <= 0 || (H & 31) != 0 || H > 6144) return cudaErrorInvalidValue;
    if (scratch != nullptr && M <= kFusedEpilogueMctaMaxM && H == ds41::kHiddenSize) {
        if (M <= 8) {
            return launch_pdl_kernel<USE_PDL>(
                dim3(20u, static_cast<unsigned int>(M)), dim3(32u), 0u, stream,
                ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel<USE_PDL, 20, WORMHOLE_SUBQ, WORMHOLE_2WAVE>,
                ctrl, ds, seq_lag, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
                h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps);
        }
        if (M <= 12) {
            return launch_pdl_kernel<USE_PDL>(
                dim3(10u, static_cast<unsigned int>(M)), dim3(64u), 0u, stream,
                ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel<USE_PDL, 10, WORMHOLE_SUBQ, WORMHOLE_2WAVE>,
                ctrl, ds, seq_lag, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
                h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps);
        }
        return launch_pdl_kernel<USE_PDL>(
            dim3(5u, static_cast<unsigned int>(M)), dim3(128u), 0u, stream,
            ds41_ring_unpack_bf16ag_fused_mhc_epilogue_mcta_kernel<USE_PDL, 5, WORMHOLE_SUBQ, WORMHOLE_2WAVE>,
            ctrl, ds, seq_lag, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
            h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps);
    }
    return launch_pdl_kernel<USE_PDL>(
        dim3(static_cast<unsigned int>(M)), dim3(256u), 0u, stream,
        ds41_ring_unpack_bf16ag_fused_mhc_epilogue_kernel<USE_PDL, WORMHOLE_SUBQ, WORMHOLE_2WAVE>,
        ctrl, ds, seq_lag, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
        h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, M, H, eps);
}

inline cudaError_t launch_ring_unpack_bf16ag_fused_mhc_epilogue(
    bool allow_pdl,
    const ds41::comm::GpuDirectRingControl* ctrl,
    const ds41::comm::GpuRingDevState* ds,
    uint64_t seq_lag,
    const __nv_bfloat16* h4_in,
    const float* hc_post,
    const float* hc_comb,
    const float* next_pre_mix,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* h4_out,
    float* out_rsqrt,
    __nv_bfloat16* x_out,
    uint8_t* act_fp8_out,
    uint8_t* act_sc_out,
    PdlEpilogueScratch* scratch,
    int M,
    int H,
    float eps,
    cudaStream_t stream,
    bool wormhole_subq = false,
    bool wormhole_2wave = false
) {
    if (wormhole_2wave) {
        if (allow_pdl && pdl_enabled_for_m(M)) {
            return launch_ring_unpack_bf16ag_fused_mhc_epilogue_impl<true, false, true>(
                ctrl, ds, seq_lag, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
                h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps, stream);
        }
        return launch_ring_unpack_bf16ag_fused_mhc_epilogue_impl<false, false, true>(
            ctrl, ds, seq_lag, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
            h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps, stream);
    }
    if (wormhole_subq) {
        if (allow_pdl && pdl_enabled_for_m(M)) {
            return launch_ring_unpack_bf16ag_fused_mhc_epilogue_impl<true, true, false>(
                ctrl, ds, seq_lag, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
                h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps, stream);
        }
        return launch_ring_unpack_bf16ag_fused_mhc_epilogue_impl<false, true, false>(
            ctrl, ds, seq_lag, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
            h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps, stream);
    }
    if (allow_pdl && pdl_enabled_for_m(M)) {
        return launch_ring_unpack_bf16ag_fused_mhc_epilogue_impl<true, false, false>(
            ctrl, ds, seq_lag, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
            h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps, stream);
    }
    return launch_ring_unpack_bf16ag_fused_mhc_epilogue_impl<false, false, false>(
        ctrl, ds, seq_lag, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
        h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps, stream);
}

// Single-kernel Variant C dispatcher (M <= 8, H == 5120, guaranteed co-resident on 48 SMs).
inline cudaError_t launch_ring_fused_wait_mhc_epilogue(
    bool allow_pdl,
    bool use_rsag,
    ds41::comm::GpuDirectRingControl* ctrl,
    ds41::comm::GpuRingDevState* ds,
    uint64_t seq_lag,
    uint32_t max_spin_iters,
    const void* pf_ptr0,
    size_t pf_bytes0,
    const void* pf_ptr1,
    size_t pf_bytes1,
    const float* self_f32,
    const __nv_bfloat16* h4_in,
    const float* hc_post,
    const float* hc_comb,
    const float* next_pre_mix,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* h4_out,
    float* out_rsqrt,
    __nv_bfloat16* x_out,
    uint8_t* act_fp8_out,
    uint8_t* act_sc_out,
    PdlEpilogueScratch* scratch,
    int M,
    int H,
    float eps,
    cudaStream_t stream
) {
    if (!scratch || M <= 0 || M > 8 || H != ds41::kHiddenSize) return cudaErrorInvalidValue;
    const bool use_pdl = allow_pdl && pdl_enabled_for_m(M);
    const dim3 grid(10u, static_cast<unsigned int>(M));
    const dim3 block(64u);
    if (use_rsag) {
        if (use_pdl) {
            return launch_pdl_kernel<true>(grid, block, 0u, stream,
                ds41_ring_fused_wait_mhc_epilogue_mcta_kernel<true, 10, true, 7>,
                ctrl, ds, seq_lag, max_spin_iters, pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1,
                self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
                h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps);
        }
        return launch_pdl_kernel<false>(grid, block, 0u, stream,
            ds41_ring_fused_wait_mhc_epilogue_mcta_kernel<false, 10, true, 7>,
            ctrl, ds, seq_lag, max_spin_iters, pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1,
            self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
            h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps);
    }
    if (use_pdl) {
        return launch_pdl_kernel<true>(grid, block, 0u, stream,
            ds41_ring_fused_wait_mhc_epilogue_mcta_kernel<true, 10, false, 7>,
            ctrl, ds, seq_lag, max_spin_iters, pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1,
            self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
            h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps);
    }
    return launch_pdl_kernel<false>(grid, block, 0u, stream,
        ds41_ring_fused_wait_mhc_epilogue_mcta_kernel<false, 10, false, 7>,
        ctrl, ds, seq_lag, max_spin_iters, pf_ptr0, pf_bytes0, pf_ptr1, pf_bytes1,
        self_f32, h4_in, hc_post, hc_comb, next_pre_mix, next_norm_w,
        h4_out, out_rsqrt, x_out, act_fp8_out, act_sc_out, scratch, M, H, eps);
}

#endif // __CUDACC__

} // namespace ds41::pdl_epilogue
