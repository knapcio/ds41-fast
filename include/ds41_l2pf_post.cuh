#pragma once

// ============================================================================
// include/ds41_l2pf_post.cuh — post-arrival L2 prefetch (DS41_L2PF_WINDOWS bit 16)
//
// A wait kernel's spare warps prefetch the next weights until the collective
// lands. With a cursor attached they also record where each of them stopped;
// `l2pf_post_kernel`, forked on its own stream after the wait kernel, resumes
// every warp there and goes on until a fixed time after the arrival. The main
// stream never waits for it, except at the end of a graph segment.
//
// Read-only hints: it reads the cursor and the clock, and writes nothing. A
// cursor of another layer or a late start can only change which in-bounds
// bytes of immutable weights are hinted, never a result.
//
// Idea: MiaAI-Lab, DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks, commit fab1e46
// ("c3 wide collective post-arrival prefetch"). Implementation is our own.
// ============================================================================

#include "ds41_gpu_direct_ring.hpp"
#include "ds41_l2pf_windows.hpp"

#if defined(__CUDACC__)

namespace ds41::l2pf_windows {

struct alignas(64) PostCursor {
    uint32_t k[kPfWarps];
    uint32_t pad;
    uint64_t arrival_ns;
};

__device__ __forceinline__ uint64_t post_now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Worker warps 1..7 of a 256-thread wait kernel: the issue order and stop cadence of
// `ds41_ring_wait_l2_prefetch_warps`, plus the exported cursor.
__device__ __forceinline__ void wait_prefetch_warps_with_cursor(
    const PostSpans& s, const uint32_t* s_wait_done, PostCursor* cur
) {
    const uint32_t w = (threadIdx.x >> 5) - 1u, lane = threadIdx.x & 31u;
    if (threadIdx.x < 32u || w >= kPfWarps) return;
    const uint32_t total = pf_total_iters(s);
    uint32_t k = 0u;
    for (; k < total; ++k) {
        if ((k & 1u) == 0u) {
            const uint32_t stop = lane == 0u ? ds41::comm::ds41_ring_cta_flag_load(s_wait_done) : 0u;
            if (__shfl_sync(0xFFFFFFFFu, stop, 0) != 0u) break;
        }
        const PfChunk c = pf_chunk(s, k, w);
        if (lane * 128u < c.bytes) ds41::comm::ds41_ring_prefetch_l2_128b(s.ptr[c.span] + c.off + lane * 128u);
    }
    if (lane == 0u) cur->k[w] = k;
}

// One CTA, 7 warps. Each warp issues one 4 KiB bulk hint per iteration, paced.
// Internal linkage: the engine and the runtime TU both include this header.
static __global__ void l2pf_post_kernel(
    const __grid_constant__ PostSpans s, const PostCursor* __restrict__ cur, uint32_t budget_ns, uint32_t iter_ns
) {
    const uint32_t w = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    if (w >= kPfWarps) return;
    const uint64_t deadline = cur->arrival_ns + budget_ns;
    const uint32_t k0 = cur->k[w], total = pf_total_iters(s);
    const uint64_t t0 = __shfl_sync(0xFFFFFFFFu, post_now_ns(), 0);
    for (uint32_t k = k0; k < total; ++k) {
        uint64_t t = __shfl_sync(0xFFFFFFFFu, post_now_ns(), 0);
        while (t < t0 + static_cast<uint64_t>(k - k0) * iter_ns) {
            __nanosleep(32);
            t = __shfl_sync(0xFFFFFFFFu, post_now_ns(), 0);
        }
        if (t >= deadline) break;
        if (lane != 0u) continue;
        const PfChunk c = pf_chunk(s, k, w);
        const uint32_t bytes = c.bytes & ~15u;  // 16-byte aligned base (post_spans_ok), multiple of 16
        if (bytes != 0u) {
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(s.ptr[c.span] + c.off), "r"(bytes) : "memory");
        }
    }
}

// Bulk hints need 16-byte aligned addresses; chunks are 4 KiB apart, so only the bases matter.
inline bool post_spans_ok(const PostSpans& s) noexcept {
    return ((reinterpret_cast<uintptr_t>(s.ptr[0]) | reinterpret_cast<uintptr_t>(s.ptr[1])) & 15u) == 0u &&
           pf_total_iters(s) > 0u;
}

inline void launch_l2pf_post(const PostSpans& s, const PostCursor* cur, uint32_t budget_ns, cudaStream_t stream) {
    l2pf_post_kernel<<<1, kPfWarps * 32u, 0, stream>>>(s, cur, budget_ns, kPostIterNs);
}

} // namespace ds41::l2pf_windows

#endif // __CUDACC__
