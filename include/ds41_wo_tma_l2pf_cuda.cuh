#pragma once

// ============================================================================
// include/ds41_wo_tma_l2pf_cuda.cuh — GB10 (sm_121a) 8 KiB TMA Bulk L2 Prefetch
//   Kernels & Device Helpers for Stateful Cross-Window `wo_a + wo_b` Warming
//
// Pure read-only hardware L2 prefetch hints (`cp.async.bulk.prefetch.L2.global`):
//   - Writes nothing read by any model compute kernel (0-ULP exact by construction).
//   - CUDA Graph capture & infinite replay safe via monotonic epoch handshake
//     (`w3_seen_epoch` / `w3_done_epoch`) and hard 48 us wall-clock bound.
// ============================================================================

#include "ds41_wo_tma_l2pf.hpp"

#if defined(__CUDACC__)

#include <cuda_runtime.h>
#include <cstdint>

namespace ds41::wo_tma_l2pf::cuda {

__device__ __forceinline__ uint64_t globaltimer_ns() {
    unsigned long long t = 0ull;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return static_cast<uint64_t>(t);
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v = 0u;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t*>(p);
#endif
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint32_t* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *reinterpret_cast<volatile uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void prefetch_l2_bulk(const void* addr, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                 :: "l"(addr), "r"(bytes) : "memory");
#else
    (void)addr;
    (void)bytes;
#endif
}

// Called at `flash_split_merge` (or 1-split `flash_decode`) exit from CTA (0,0,0) thread 0.
// Strictly 1-to-1 paired with every W3 launch on `s_wo_l2pf_`.
__device__ __forceinline__ void bump_w3_done_epoch(uint32_t* w3_done_epoch) {
    if (w3_done_epoch != nullptr) {
        const uint32_t next = ld_relaxed_gpu_u32(w3_done_epoch) + 1u;
        st_relaxed_gpu_u32(w3_done_epoch, next);
    }
}

// ============================================================================
// Wait-Kernel Overflow Helper (W1 `moe_ar` wait / W2 `q_ag` wait)
//   Called by worker warps (`threadIdx.x >= 32`) AFTER the primary wait-warp
//   spans (`wq_a+wkv` in W1, or `wq_b` in W2) complete.
//   - Only warp 1 participates (32 lanes issuing 8 KiB TMA bulk hints); warps
//     2..7 exit immediately so SM 0 stays quiet for warp 0's RDMA flag poll.
//   - Polls shared-memory `s_wait_done` every iteration (< 20 ns exit latency).
//   - Updates `ovf.state->cursor_chunks` even when `primary_stopped_early` is
//     true (storing 0 if `ovf.reset_cursor != 0`, preserving cursor otherwise).
// ============================================================================
template <typename ReadStopFn>
__device__ __forceinline__ void run_wait_overflow_warp(
    const WoTmaOverflowSpec& ovf,
    bool primary_stopped_early,
    ReadStopFn read_stop_u32
) {
    if (!ovf.valid()) return;
    if ((threadIdx.x >> 5) != 1u) return; // Warp 1 only
    const uint32_t lane = threadIdx.x & 31u;

    uint32_t c0 = 0u;
    if (lane == 0u) {
        c0 = (ovf.reset_cursor != 0u) ? 0u : ld_relaxed_gpu_u32(&ovf.state->cursor_chunks);
        if (c0 > ovf.queue.budget_chunks) c0 = ovf.queue.budget_chunks;
    }
    c0 = __shfl_sync(0xFFFFFFFFu, c0, 0);

    if (primary_stopped_early) {
        if (lane == 0u && ovf.reset_cursor != 0u) {
            st_relaxed_gpu_u32(&ovf.state->cursor_chunks, 0u);
        }
        return;
    }

    const uint32_t cap = c0 + ovf.max_chunks;
    const uint32_t last = (cap < ovf.queue.budget_chunks) ? cap : ovf.queue.budget_chunks;
    const uint32_t ns_chunk = (ovf.ns_per_chunk > 0u) ? ovf.ns_per_chunk : 41u;
    const uint64_t t0 = __shfl_sync(0xFFFFFFFFu, globaltimer_ns(), 0);
    uint32_t done = (c0 < last) ? c0 : last;

    while (done < last) {
        uint32_t stop = 0u;
        uint64_t t = 0ull;
        if (lane == 0u) {
            stop = read_stop_u32();
            if (stop == 0u) t = globaltimer_ns();
        }
        if (__shfl_sync(0xFFFFFFFFu, stop, 0) != 0u) break;
        t = __shfl_sync(0xFFFFFFFFu, t, 0);

        const uint64_t elapsed = elapsed_ns_wrap_safe(t, t0);
        const uint64_t by_now = static_cast<uint64_t>(c0) + (elapsed / ns_chunk) + 1ull;
        const uint32_t step_cap = (done + 32u < last) ? (done + 32u) : last;
        const uint32_t due = (by_now < static_cast<uint64_t>(step_cap))
            ? static_cast<uint32_t>(by_now) : step_cap;
        const uint32_t c = done + lane;
        if (c < due) {
            const uint8_t* addr = nullptr;
            uint32_t nbytes = 0u;
            if (lookup_chunk(ovf.queue, c, addr, nbytes)) {
                prefetch_l2_bulk(addr, nbytes);
            }
        }
        if (due > done) {
            done = due;
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(64);
#endif
        }
    }

    if (lane == 0u) {
        st_relaxed_gpu_u32(&ovf.state->cursor_chunks, done);
    }
}

// ============================================================================
// W3 Attention-Core Kernel (1 Warp on Dedicated Low-Priority `s_wo_l2pf_`)
//   Resumes from `state->cursor_chunks` (when `has_prior_cursor != 0`, else 0)
//   and streams 8 KiB `cp.async.bulk.prefetch.L2.global` chunks up to
//   `min(q.budget_chunks, c0 + w3_max_chunks)`, exiting immediately when:
//     1. `flash_split_merge` / 1-split `flash_decode` increments `w3_done_epoch`
//        (`ld_relaxed_gpu_u32(&state->w3_done_epoch) != my_epoch`), OR
//     2. `done == last` (budget reached), OR
//     3. `globaltimer - t0 >= max_duration_ns` (48 us hard safety cap).
// ============================================================================
static __global__ __launch_bounds__(32) void wo_tma_l2pf_w3_kernel(
    const __grid_constant__ WoTmaQueue q,
    WoTmaState* __restrict__ state,
    uint32_t has_prior_cursor,
    uint32_t w3_max_chunks,
    uint32_t ns_per_chunk,
    uint32_t max_duration_ns
) {
    const uint32_t lane = threadIdx.x & 31u;
    uint32_t my_epoch = 0u;
    uint32_t c0 = 0u;
    if (lane == 0u) {
        my_epoch = ld_relaxed_gpu_u32(&state->w3_seen_epoch);
        st_relaxed_gpu_u32(&state->w3_seen_epoch, my_epoch + 1u);
        c0 = (has_prior_cursor != 0u) ? ld_relaxed_gpu_u32(&state->cursor_chunks) : 0u;
        if (c0 > q.budget_chunks) c0 = q.budget_chunks;
    }
    my_epoch = __shfl_sync(0xFFFFFFFFu, my_epoch, 0);
    c0       = __shfl_sync(0xFFFFFFFFu, c0, 0);

    const uint32_t cap = c0 + w3_max_chunks;
    const uint32_t last = (cap < q.budget_chunks) ? cap : q.budget_chunks;
    const uint32_t ns_chunk = (ns_per_chunk > 0u) ? ns_per_chunk : 41u;
    const uint64_t t0 = __shfl_sync(0xFFFFFFFFu, globaltimer_ns(), 0);
    uint32_t done = (c0 < last) ? c0 : last;

    while (done < last) {
        uint32_t stop = 0u;
        uint64_t t = 0ull;
        if (lane == 0u) {
            t = globaltimer_ns();
            const uint32_t done_ep = ld_relaxed_gpu_u32(&state->w3_done_epoch);
            if (done_ep != my_epoch || elapsed_ns_wrap_safe(t, t0) >= static_cast<uint64_t>(max_duration_ns)) {
                stop = 1u;
            }
        }
        if (__shfl_sync(0xFFFFFFFFu, stop, 0) != 0u) break;
        t = __shfl_sync(0xFFFFFFFFu, t, 0);

        const uint64_t elapsed = elapsed_ns_wrap_safe(t, t0);
        const uint64_t by_now = static_cast<uint64_t>(c0) + (elapsed / ns_chunk) + 1ull;
        const uint32_t step_cap = (done + 32u < last) ? (done + 32u) : last;
        const uint32_t due = (by_now < static_cast<uint64_t>(step_cap))
            ? static_cast<uint32_t>(by_now) : step_cap;
        const uint32_t c = done + lane;
        if (c < due) {
            const uint8_t* addr = nullptr;
            uint32_t nbytes = 0u;
            if (lookup_chunk(q, c, addr, nbytes)) {
                prefetch_l2_bulk(addr, nbytes);
            }
        }
        if (due > done) {
            done = due;
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
            __nanosleep(64);
#endif
        }
    }

    if (lane == 0u) {
        st_relaxed_gpu_u32(&state->cursor_chunks, done);
    }
}

// Standalone stop kernel for non-lctx fallback callers or synthetic tests.
static __global__ __launch_bounds__(32) void wo_tma_l2pf_stop_kernel(
    uint32_t* __restrict__ w3_done_epoch
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        bump_w3_done_epoch(w3_done_epoch);
    }
}

inline cudaError_t launch_w3(
    const WoTmaQueue& q,
    WoTmaState* d_state,
    bool has_prior_cursor,
    uint32_t ns_per_chunk,
    cudaStream_t stream
) noexcept {
    if (!q.valid() || d_state == nullptr) return cudaErrorInvalidValue;
    const uint32_t w3_max = w3_max_chunks_for_pace(ns_per_chunk, q.budget_chunks);
    if (w3_max == 0u) return cudaErrorInvalidValue;
    wo_tma_l2pf_w3_kernel<<<1u, 32u, 0u, stream>>>(
        q, d_state, has_prior_cursor ? 1u : 0u, w3_max, ns_per_chunk, kW3MaxDurationNs);
    return cudaPeekAtLastError();
}

inline cudaError_t launch_stop(uint32_t* d_w3_done_epoch, cudaStream_t stream) noexcept {
    if (d_w3_done_epoch == nullptr) return cudaErrorInvalidValue;
    wo_tma_l2pf_stop_kernel<<<1u, 32u, 0u, stream>>>(d_w3_done_epoch);
    return cudaPeekAtLastError();
}

} // namespace ds41::wo_tma_l2pf::cuda

#endif // __CUDACC__
