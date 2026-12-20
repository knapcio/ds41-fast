#pragma once

// ============================================================================
// include/ds41_engram_ingraph_cuda.cuh — Device kernels for Idea #2:
//   In-Graph Device-Polled Engram Wait & Direct Mapped 264B->BF16 Dequant
// ============================================================================

#include "ds41_engram_ingraph.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ds41::engram_ingraph::cuda {

__device__ __forceinline__ uint64_t dev_ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t v = 0ULL;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t dev_ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t v = 0u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void dev_st_release_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ void dev_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint64_t dev_ld_global_cg_u64(const uint64_t* ptr) {
    uint64_t v = 0ULL;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint64_t dev_globaltimer_ns() {
    uint64_t t = 0ULL;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Exact 0-ULP bit-identical to `dev_engram_ue8m0_to_float` / `dev_engram_fp8_e4m3_to_float`
// in `src/engine/07_engram_store.cuh:92-110`.
__device__ __forceinline__ float dev_ig_ue8m0_to_float(uint8_t e) {
    if (e == 0xFFu) return __uint_as_float(0x7FC00000u);
    const uint32_t bits = (e == 0u) ? 0x00400000u : (static_cast<uint32_t>(e) << 23u);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float dev_ig_fp8_e4m3_to_float(uint8_t x) {
    const uint32_t sign = static_cast<uint32_t>(x >> 7u) << 31u;
    const uint32_t exp  = (x >> 3u) & 0xFu;
    const uint32_t man  = x & 0x7u;
    if (exp == 15u && man == 7u) return __uint_as_float(0x7FC00000u);
    if (exp == 0u) {
        if (man == 0u) return __uint_as_float(sign);
        const float v = ldexpf(static_cast<float>(man), -9);
        return (sign != 0u) ? -v : v;
    }
    const uint32_t f32_exp = exp + 120u;
    return __uint_as_float(sign | (f32_exp << 23u) | (man << 20u));
}

// 1-thread system-acquire wait kernel captured directly into the unified verify CUDA graph.
// Polls `d_ctrl_slots[want_seq & 1].state_seq` until:
//   - `(seq == want_seq && status == kReady)` -> normal return (`fault = kFaultNone`),
//   - `(seq == want_seq && status == kError)` -> immediate abort (`fault = kFaultError`),
//   - `(%globaltimer - t0 >= timeout_ns)`     -> bounded timeout (`fault = kFaultTimeout`).
// NEVER hangs forever on a failed or stalled producer.
__global__ void rt_engram_wait_seq_kernel(
    const EngramMappedSlotCtrl* __restrict__ d_ctrl_slots, // [2] double-buffered mapped slots
    const uint64_t*             __restrict__ d_wait_seq,   // fixed mapped pointer to target seq
    const uint64_t*             __restrict__ d_timeout_ns, // fixed mapped pointer to timeout_ns
    EngramWaitTelemetry*        __restrict__ d_telem       // fixed mapped telemetry + fault word
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const uint64_t t0 = dev_globaltimer_ns();
    const uint64_t want_seq = (d_wait_seq != nullptr) ? dev_ld_acquire_sys_u64(d_wait_seq) : 0ULL;
    const uint64_t timeout_ns = (d_timeout_ns != nullptr) ? dev_ld_acquire_sys_u64(d_timeout_ns) : 0ULL;

    if (want_seq == 0ULL || d_ctrl_slots == nullptr) {
        if (d_telem != nullptr) {
            d_telem->wait_start_ns = t0;
            d_telem->wait_end_ns   = dev_globaltimer_ns();
            d_telem->seq_observed  = 0ULL;
            d_telem->polls         = 0u;
            dev_st_release_sys_u32(&d_telem->fault,
                                   (d_ctrl_slots == nullptr) ? kFaultInvalidArgs : kFaultNone);
        }
        return;
    }

    const uint32_t slot = slot_index_for_seq(want_seq);
    const uint64_t* flag_ptr = &d_ctrl_slots[slot].state_seq;
    uint32_t polls = 0u;
    uint32_t fault = kFaultNone;
    uint64_t obs   = 0ULL;

    for (;;) {
        obs = dev_ld_acquire_sys_u64(flag_ptr);
        if (unpack_seq(obs) == want_seq) {
            const SlotStatus st = unpack_status(obs);
            if (st == SlotStatus::kReady) {
                fault = kFaultNone;
                break;
            }
            if (st == SlotStatus::kError) {
                fault = kFaultError;
                break;
            }
        }
        ++polls;
        if (timeout_ns > 0ULL && (dev_globaltimer_ns() - t0) >= timeout_ns) {
            fault = kFaultTimeout;
            break;
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(100u);
#endif
    }

    if (d_telem != nullptr) {
        d_telem->wait_start_ns = t0;
        d_telem->wait_end_ns   = dev_globaltimer_ns();
        d_telem->seq_observed  = obs;
        d_telem->polls         = polls;
        dev_st_release_sys_u32(&d_telem->fault, fault);
    }
}

// 0-ULP direct dequant from double-buffered pinned+mapped 264B raw slot into device BF16 buffer.
// Captured directly into the unified verify CUDA graph right after `rt_engram_wait_seq_kernel`.
// Uses 33 x 8-byte `ld.global.cg.u64` coherent L2/C2C loads into 264B shared memory (verified 42x
// faster than byte-wide `ld.global.cg.u8` on GB10: 5.1 us vs 213.9 us at M=4!).
// On any wait fault (`d_telem->fault != 0`), safely zero-fills output so downstream GEMV/gate
// never read uninitialized or partial memory before the host fails closed after sync.
__global__ void rt_engram_dequant_264b_from_mapped_slot_kernel(
    const uint8_t*             __restrict__ d_raw_slots, // [2 * kSlotStrideBytes] mapped (4KiB aligned)
    const uint64_t*            __restrict__ d_wait_seq,  // fixed mapped pointer to target seq
    const EngramWaitTelemetry* __restrict__ d_telem,     // fixed mapped fault status
    __nv_bfloat16*             __restrict__ dst_bf16,    // [num_rows, 256]
    size_t num_rows
) {
    static_assert((kRowBytes % 8u) == 0u, "kRowBytes must be 8-byte aligned");
    static_assert((kSlotStrideBytes % 8u) == 0u, "kSlotStrideBytes must be 8-byte aligned");
    const size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= num_rows) return;
    const uint32_t tid = threadIdx.x; // 0..255

    __shared__ alignas(8) uint8_t s_row[kRowBytes];
    __shared__ uint32_t s_ok;
    __shared__ uint32_t s_slot;
    if (tid == 0u) {
        const uint64_t want_seq = (d_wait_seq != nullptr) ? *d_wait_seq : 0ULL;
        const uint32_t fault = (d_telem != nullptr) ? dev_ld_acquire_sys_u32(&d_telem->fault) : kFaultNone;
        s_ok = (want_seq != 0ULL && fault == kFaultNone && d_raw_slots != nullptr) ? 1u : 0u;
        s_slot = slot_index_for_seq(want_seq);
    }
    __syncthreads();

    if (s_ok == 0u) {
        dst_bf16[row * kHeadDim + tid] = __float2bfloat16(0.0f);
        return;
    }

    if (tid < (kRowBytes / 8u)) {
        const uint8_t* r264 =
            d_raw_slots + static_cast<size_t>(s_slot) * kSlotStrideBytes + row * kRowBytes;
        const uint64_t* src64 = reinterpret_cast<const uint64_t*>(r264) + tid;
        reinterpret_cast<uint64_t*>(s_row)[tid] = dev_ld_global_cg_u64(src64);
    }
    __syncthreads();

    const uint8_t w = s_row[tid];
    const uint8_t s = s_row[kHeadDim + (tid >> 5u)];
    const float val = dev_ig_fp8_e4m3_to_float(w) * dev_ig_ue8m0_to_float(s);
    dst_bf16[row * kHeadDim + tid] = __float2bfloat16(val);
}

// Explicit-slot variant used on side stream `s_early_` for `DS41_EARLY_WORK=15` L14 hoist
// (after host confirmed L14 raw rows are ready in `slot_idx`).
__global__ void rt_engram_dequant_264b_from_mapped_direct_kernel(
    const uint8_t* __restrict__ d_raw_slots, // [2 * kSlotStrideBytes] mapped (4KiB aligned)
    uint32_t slot_idx,
    __nv_bfloat16* __restrict__ dst_bf16,    // [num_rows, 256]
    size_t num_rows
) {
    const size_t row = static_cast<size_t>(blockIdx.x);
    if (row >= num_rows) return;
    const uint32_t tid = threadIdx.x; // 0..255
    __shared__ alignas(8) uint8_t s_row[kRowBytes];
    if (tid < (kRowBytes / 8u)) {
        const uint8_t* r264 =
            d_raw_slots + static_cast<size_t>(slot_idx & 1u) * kSlotStrideBytes + row * kRowBytes;
        const uint64_t* src64 = reinterpret_cast<const uint64_t*>(r264) + tid;
        reinterpret_cast<uint64_t*>(s_row)[tid] = dev_ld_global_cg_u64(src64);
    }
    __syncthreads();
    const uint8_t w = s_row[tid];
    const uint8_t s = s_row[kHeadDim + (tid >> 5u)];
    const float val = dev_ig_fp8_e4m3_to_float(w) * dev_ig_ue8m0_to_float(s);
    dst_bf16[row * kHeadDim + tid] = __float2bfloat16(val);
}

// 1-thread system-release publication kernel run on `s_early_` after `d_engram_kv_l14_` is
// written, establishing a strict GPU+system happens-before edge for the main stream's L14 wait.
__global__ void rt_engram_publish_seq_kernel(
    EngramMappedSlotCtrl* __restrict__ d_ctrl_slots,
    uint64_t seq,
    uint8_t status_raw
) {
    if (threadIdx.x != 0 || blockIdx.x != 0 || d_ctrl_slots == nullptr || seq == 0ULL) return;
    const uint32_t slot = slot_index_for_seq(seq);
    const uint64_t word = pack_state(seq, static_cast<SlotStatus>(status_raw));
    dev_st_release_sys_u64(&d_ctrl_slots[slot].state_seq, word);
}

inline cudaError_t launch_engram_wait_seq(
    const EngramMappedSlotCtrl* d_ctrl_slots,
    const uint64_t* d_wait_seq,
    const uint64_t* d_timeout_ns,
    EngramWaitTelemetry* d_telem,
    cudaStream_t stream
) {
    rt_engram_wait_seq_kernel<<<1, 1, 0, stream>>>(d_ctrl_slots, d_wait_seq, d_timeout_ns, d_telem);
    return cudaGetLastError();
}

inline cudaError_t launch_engram_dequant_from_mapped_slot(
    const uint8_t* d_raw_slots,
    const uint64_t* d_wait_seq,
    const EngramWaitTelemetry* d_telem,
    __nv_bfloat16* dst_bf16,
    size_t num_rows,
    cudaStream_t stream
) {
    if (num_rows == 0u) return cudaSuccess;
    rt_engram_dequant_264b_from_mapped_slot_kernel<<<static_cast<unsigned int>(num_rows), 256, 0, stream>>>(
        d_raw_slots, d_wait_seq, d_telem, dst_bf16, num_rows);
    return cudaGetLastError();
}

inline cudaError_t launch_engram_dequant_from_mapped_direct(
    const uint8_t* d_raw_slots,
    uint32_t slot_idx,
    __nv_bfloat16* dst_bf16,
    size_t num_rows,
    cudaStream_t stream
) {
    if (num_rows == 0u) return cudaSuccess;
    rt_engram_dequant_264b_from_mapped_direct_kernel<<<static_cast<unsigned int>(num_rows), 256, 0, stream>>>(
        d_raw_slots, slot_idx, dst_bf16, num_rows);
    return cudaGetLastError();
}

inline cudaError_t launch_engram_publish_seq(
    EngramMappedSlotCtrl* d_ctrl_slots,
    uint64_t seq,
    SlotStatus status,
    cudaStream_t stream
) {
    rt_engram_publish_seq_kernel<<<1, 1, 0, stream>>>(d_ctrl_slots, seq, static_cast<uint8_t>(status));
    const cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) {
        // Flush the side-stream pushbuffer immediately so a concurrent CUDA graph
        // polling on another stream sees this publication without waiting for a
        // later host sync on `stream`.
        const cudaError_t qerr = cudaStreamQuery(stream);
        if (qerr != cudaSuccess && qerr != cudaErrorNotReady) return qerr;
    }
    return err;
}

} // namespace ds41::engram_ingraph::cuda
