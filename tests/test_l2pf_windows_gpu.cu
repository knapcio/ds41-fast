// tests/test_l2pf_windows_gpu.cu — DS41_L2PF_WINDOWS on one GB10 (no NIC, no model pack)
//
// 1. W2: the q-AG wait kernel with a prefetch span (256 threads) completes, in
//    eager mode and inside a captured graph, with peer flags already landed.
// 2. Stop on arrival: a "remote" kernel on another stream lands the flags after
//    T us. The waiting kernel must end about T us later, not after its 8 MiB span.
// 3. Value: after a T-us window, time a full-GPU streaming read of the span
//    (GEMV-like) against the same read with no prefetch (L2 flushed both ways).
// 4. Timeout: flags never land -> fault, no hang (prefetch warps exit too).
// 5. W3 hint: the attention-core prefetch kernel with evict_last vs
//    evict_normal. A later normal-priority prefetch must survive at least as
//    well after evict_normal lines as after evict_last lines (40 "layers").
// 6. Bulk (Z2B) path with both hints: misaligned bases and odd sizes (alignment enforced by the
//    planner + kernel check), graph capture, and the warm effect.
#include "ds41_gpu_direct_ring.hpp"
#include "ds41_router_l2_prefetch_cuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

using namespace ds41::comm;

namespace {

__device__ __forceinline__ uint64_t gt_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// The "peers": spin T ns, then land all three peer flags (rail 0) with release semantics.
__global__ void land_flags_after(GpuDirectRingControl* ctrl, uint64_t delay_ns, uint64_t seq) {
    const uint64_t t0 = gt_ns();
    while (gt_ns() - t0 < delay_ns) { }
    for (int p = 0; p < 3; ++p) {
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->slots[0].peer_rx_flag[p][0].seq), "l"(seq) : "memory");
    }
}

__global__ void stamp(uint64_t* out) { *out = gt_ns(); }

__global__ void spin_ns(uint64_t ns) {
    const uint64_t t0 = gt_ns();
    while (gt_ns() - t0 < ns) { }
}

// Mia-style alternative (test only): the prefetch runs on its own stream, polls the same
// peer flags read-only, and stops on arrival; the main stream keeps the plain 1-warp wait,
// so the prefetch's exit and drain are off the critical path.
__global__ void side_watch_prefetch(GpuDirectRingControl* ctrl, uint64_t seq, const void* p, size_t bytes) {
    __shared__ uint32_t s_done;
    if (threadIdx.x == 0) s_done = 0u;
    __syncthreads();
    if (threadIdx.x < 32) {
        const unsigned lane = threadIdx.x;
        int ready = lane >= 3;
        for (;;) {
            if (!ready) ready = ring_seq_reached(ds41_ld_acq_sys_u64(&ctrl->slots[0].peer_rx_flag[lane][0].seq), seq);
            if (__all_sync(0xFFFFFFFFu, ready)) break;
            __nanosleep(16);
        }
        if (lane == 0) ds41_ring_cta_flag_store(&s_done, 1u);
    } else {
        (void)ds41_ring_wait_l2_prefetch_span_warps(p, bytes, &s_done);
    }
    __syncthreads();
}

// GEMV-like streaming read over every byte (uint4), all SMs.
__global__ void stream_read(const uint4* __restrict__ p, size_t n16, unsigned long long* sink) {
    uint32_t acc = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = __ldcs(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) atomicAdd(sink, 1ull);
}

// Normal-priority loads over 96 MiB replace every line of the 24 MiB L2 with clean lines.
// (A streaming `__ldcs` read is evict-first and leaves earlier lines resident; a memset leaves
// dirty lines whose write-back would slow the measured reads.)
__global__ void flush_read(const uint4* __restrict__ p, size_t n16, unsigned long long* sink) {
    uint32_t acc = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += size_t(gridDim.x) * blockDim.x) {
        const uint4 v = __ldcg(p + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) atomicAdd(sink, 1ull);
}

void flush_l2(const uint4* big, size_t n16, unsigned long long* sink, cudaStream_t s) {
    flush_read<<<192, 256, 0, s>>>(big, n16, sink);
}

void reset_ring(GpuDirectRingControl* d_ctrl, GpuRingDevState* d_ds, bool landed) {
    static GpuDirectRingControl c{};
    static GpuRingDevState d{};
    std::memset(&c, 0, sizeof(c));
    std::memset(&d, 0, sizeof(d));
    d.direct_mr_enabled = 1u;
    d.gpu_seq_counter = 1u;  // seq 1 -> slot 0
    d.slot_op[0] = static_cast<uint32_t>(GpuDirectRingOp::ALLGATHER_BF16_1HOP);
    for (int p = 0; p < 3; ++p) c.slots[0].peer_rx_flag[p][0].seq = landed ? 1u : 0u;
    CHECK_CUDA(cudaMemcpy(d_ctrl, &c, sizeof(c), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ds, &d, sizeof(d), cudaMemcpyHostToDevice));
}

void expect_ok(GpuRingDevState* d_ds, GpuDirectRingControl* d_ctrl, bool want_fault) {
    GpuRingDevState d{};
    uint32_t fault = 0;
    CHECK_CUDA(cudaMemcpy(&d, d_ds, sizeof(d), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&fault, reinterpret_cast<const uint8_t*>(d_ctrl) + offsetof(GpuDirectRingControl, fault),
                          sizeof(fault), cudaMemcpyDeviceToHost));
    if (want_fault) {
        assert(d.fault_cached != 0u && fault == kRingStatusTimeout);
    } else {
        assert(d.fault_cached == 0u && fault == 0u);
    }
}

constexpr uint64_t kWireBytes = 2u * 448u * 2u;  // M=2 q AG: 2 x (320 + 128) bf16 per rank

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    cudaStream_t s_main{}, s_peer{};
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_main, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_peer, cudaStreamNonBlocking));
    GpuDirectRingControl* d_ctrl = nullptr;
    GpuRingDevState* d_ds = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ctrl, sizeof(GpuDirectRingControl)));
    CHECK_CUDA(cudaMalloc(&d_ds, sizeof(GpuRingDevState)));
    const size_t span = 8u << 20, big = 96u << 20;
    uint8_t *d_w = nullptr, *d_big = nullptr;
    unsigned long long* d_sink = nullptr;
    uint64_t* d_t = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, span));
    CHECK_CUDA(cudaMalloc(&d_big, big));
    CHECK_CUDA(cudaMalloc(&d_sink, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMalloc(&d_t, 2 * sizeof(uint64_t)));
    CHECK_CUDA(cudaMemset(d_w, 0x5a, span));
    CHECK_CUDA(cudaMemset(d_big, 0x33, big));
    const auto* big16 = reinterpret_cast<const uint4*>(d_big);

    // 1. Landed flags: eager (32 and 256 threads) and captured graph.
    for (unsigned thr : {32u, 256u}) {
        reset_ring(d_ctrl, d_ds, true);
        ds41_ring_wait_peer_flags_1thread_kernel<<<1, thr, 0, s_main>>>(
            d_ctrl, kWireBytes, 40000000u, 0ull, d_ds, thr > 32 ? d_w : nullptr, thr > 32 ? span : 0u);
        CHECK_CUDA(cudaStreamSynchronize(s_main));
        expect_ok(d_ds, d_ctrl, false);
    }
    {
        reset_ring(d_ctrl, d_ds, true);
        cudaGraph_t g{};
        cudaGraphExec_t ge{};
        CHECK_CUDA(cudaStreamBeginCapture(s_main, cudaStreamCaptureModeThreadLocal));
        ds41_ring_wait_peer_flags_1thread_kernel<<<1, 256, 0, s_main>>>(
            d_ctrl, kWireBytes, 40000000u, 0ull, d_ds, d_w, span);
        CHECK_CUDA(cudaStreamEndCapture(s_main, &g));
        CHECK_CUDA(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaGraphLaunch(ge, s_main));
        CHECK_CUDA(cudaStreamSynchronize(s_main));
        expect_ok(d_ds, d_ctrl, false);
        CHECK_CUDA(cudaGraphExecDestroy(ge));
        CHECK_CUDA(cudaGraphDestroy(g));
    }
    std::puts("PASS W2 AG wait + 8 MiB prefetch span: eager 32/256 threads and captured graph x5, no fault");

    // 2 + 3. Stop on arrival, and what a T-us window buys a following streaming read.
    std::printf("%-6s %-9s %-16s %-10s %-10s %-14s %-12s\n", "T_us", "pf", "wait_end-T(us)", "read_us", "saved_us",
                "warm_GB/s(T)", "net_path_us");
    cudaStream_t s_side{};
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_side, cudaStreamNonBlocking));
    cudaEvent_t e0{}, e1{};
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    const size_t read_bytes = span;  // the GEMV reads the whole slice
    for (uint64_t T_us : {3ull, 6ull, 10ull, 14ull, 20ull}) {
        float base_ms = 0.f, base_late = 0.f;
        // pf: 0 none, 1 in-wait 8 MiB (the shipped mechanism), 2 in-wait 256 KiB (done before
        // arrival: launch-shape cost only), 3 side-stream watcher 8 MiB (main stream: plain wait).
        static const char* kPfName[4] = {"none", "wait8M", "wait256K", "side8M"};
        for (int pf = 0; pf <= 3; ++pf) {
            const bool in_wait = pf == 1 || pf == 2;
            const size_t pf_bytes = pf == 2 ? (256u << 10) : span;
            std::vector<float> reads, lates;
            for (int rep = 0; rep < 9; ++rep) {
                reset_ring(d_ctrl, d_ds, false);
                flush_l2(big16, big / 16, d_sink, s_main);
                CHECK_CUDA(cudaStreamSynchronize(s_main));
                stamp<<<1, 1, 0, s_main>>>(d_t);
                CHECK_CUDA(cudaEventRecord(e0, s_main));
                CHECK_CUDA(cudaStreamWaitEvent(s_peer, e0, 0));
                land_flags_after<<<1, 1, 0, s_peer>>>(d_ctrl, T_us * 1000ull, 1ull);
                if (pf == 3) {
                    CHECK_CUDA(cudaStreamWaitEvent(s_side, e0, 0));
                    side_watch_prefetch<<<1, 256, 0, s_side>>>(d_ctrl, 1ull, d_w, span);
                }
                ds41_ring_wait_peer_flags_1thread_kernel<<<1, in_wait ? 256u : 32u, 0, s_main>>>(
                    d_ctrl, kWireBytes, 40000000u, 0ull, d_ds, in_wait ? d_w : nullptr, in_wait ? pf_bytes : 0u);
                stamp<<<1, 1, 0, s_main>>>(d_t + 1);
                CHECK_CUDA(cudaEventRecord(e0, s_main));
                stream_read<<<192, 256, 0, s_main>>>(reinterpret_cast<const uint4*>(d_w), read_bytes / 16, d_sink);
                CHECK_CUDA(cudaEventRecord(e1, s_main));
                CHECK_CUDA(cudaStreamSynchronize(s_main));
                CHECK_CUDA(cudaStreamSynchronize(s_peer));
                CHECK_CUDA(cudaStreamSynchronize(s_side));
                expect_ok(d_ds, d_ctrl, false);
                uint64_t t[2];
                CHECK_CUDA(cudaMemcpy(t, d_t, sizeof(t), cudaMemcpyDeviceToHost));
                float ms = 0.f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                reads.push_back(ms);
                lates.push_back(static_cast<float>((t[1] - t[0]) / 1000.0 - double(T_us)));
            }
            std::sort(reads.begin(), reads.end());
            std::sort(lates.begin(), lates.end());
            const float rd = reads[reads.size() / 2], late = lates[lates.size() / 2];
            if (!pf) base_ms = rd;
            const float saved_us = (base_ms - rd) * 1000.f;
            // Bytes the window warmed, inferred from the saved read time at the cold read rate.
            const float cold_gbs = static_cast<float>(read_bytes) / (base_ms * 1e6f);
            const float warm_gbs = pf ? cold_gbs * saved_us / static_cast<float>(T_us) : 0.f;
            if (!pf) base_late = late;
            // Net change of the critical path from flag arrival to the end of the read (< 0 = faster).
            const float net = (late - base_late) - saved_us;
            std::printf("%-6llu %-9s %-16.2f %-10.2f %-10.2f %-14.1f %-12.2f\n",
                        static_cast<unsigned long long>(T_us), kPfName[pf], late, rd * 1000.f,
                        pf ? saved_us : 0.f, warm_gbs, pf ? net : 0.f);
            // Stop on arrival: the prefetching wait ends within a few us of the no-prefetch
            // wait, never after its whole 8 MiB span (~35 us at 240 GB/s).
            // (The side-stream watcher is a comparison only: its prefetch is not on this stream.)
            if (in_wait) assert(late < base_late + 5.0f);
        }
    }
    std::puts("PASS stop on arrival (prefetching wait ends < 5 us after the plain wait at T = 3..20 us)");

    // 4. Timeout: no flags. Must fault, not hang, with and without the span.
    for (unsigned thr : {32u, 256u}) {
        reset_ring(d_ctrl, d_ds, false);
        ds41_ring_wait_peer_flags_1thread_kernel<<<1, thr, 0, s_main>>>(
            d_ctrl, kWireBytes, 4096u, 0ull, d_ds, thr > 32 ? d_w : nullptr, thr > 32 ? span : 0u);
        CHECK_CUDA(cudaStreamSynchronize(s_main));
        expect_ok(d_ds, d_ctrl, true);
    }
    std::puts("PASS timeout path faults with and without the prefetch span");

    // 5. W3 hint: 40 layers of {attention-core prefetch of 2 MiB (A_l, evict_last | evict_normal),
    //    16 MiB of streaming GEMV reads, normal-priority prefetch of 2 MiB (B_l, as the AR wait
    //    does), 4 MiB of reads, then read B_l}. Report the mean B_l read time per hint.
    {
        const size_t a_bytes = 2u << 20, b_bytes = 2u << 20, layers = 40;
        uint8_t *d_a = nullptr, *d_b = nullptr;
        CHECK_CUDA(cudaMalloc(&d_a, a_bytes * layers));
        CHECK_CUDA(cudaMalloc(&d_b, b_bytes * layers));
        CHECK_CUDA(cudaMemset(d_a, 1, a_bytes * layers));
        CHECK_CUDA(cudaMemset(d_b, 2, b_bytes * layers));
        float mean_ms[2] = {0.f, 0.f};
        for (int normal = 0; normal <= 1; ++normal) {
            flush_l2(big16, big / 16, d_sink, s_main);
            float sum = 0.f;
            for (size_t l = 0; l < layers; ++l) {
                ds41::p20bd::AttnWindowL2pfPlan plan{};
                plan.ptr0 = d_a + l * a_bytes;
                plan.bytes0 = a_bytes;
                ds41::p20bd::cuda::launch_attn_window_l2pf(plan, 1, 0u, s_main, false, normal != 0);
                stream_read<<<192, 256, 0, s_main>>>(reinterpret_cast<const uint4*>(d_a + l * a_bytes), a_bytes / 16, d_sink);
                stream_read<<<192, 256, 0, s_main>>>(big16 + ((l * (16u << 20)) % (big - (16u << 20))) / 16, (16u << 20) / 16, d_sink);
                {
                    ds41::p20bd::AttnWindowL2pfPlan pb{};
                    pb.ptr0 = d_b + l * b_bytes;
                    pb.bytes0 = b_bytes;
                    ds41::p20bd::cuda::launch_attn_window_l2pf(pb, 1, 0u, s_main, false, true);
                }
                stream_read<<<192, 256, 0, s_main>>>(big16 + ((l * (4u << 20) + (48u << 20)) % (big - (4u << 20))) / 16, (4u << 20) / 16, d_sink);
                CHECK_CUDA(cudaEventRecord(e0, s_main));
                stream_read<<<192, 256, 0, s_main>>>(reinterpret_cast<const uint4*>(d_b + l * b_bytes), b_bytes / 16, d_sink);
                CHECK_CUDA(cudaEventRecord(e1, s_main));
                CHECK_CUDA(cudaStreamSynchronize(s_main));
                float ms = 0.f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                sum += ms;
            }
            mean_ms[normal] = sum / layers;
        }
        std::printf("W3 hint: mean later-prefetch read of 2 MiB after 40 layers: evict_last %.2f us, evict_normal %.2f us\n",
                    mean_ms[0] * 1000.f, mean_ms[1] * 1000.f);
        CHECK_CUDA(cudaFree(d_a));
        CHECK_CUDA(cudaFree(d_b));
    }
    // 6. Bulk path (Z2B blobs, `cp.async.bulk.prefetch.L2`) with both hints: every base
    //    misalignment 0..15 and sizes that are not multiples of 16, eager and in a captured graph.
    //    The planner trims to 16-byte aligned, multiple-of-16 chunks inside the span; the kernel
    //    re-checks. Then the warm effect of an aligned 8 MiB bulk prefetch on a following read.
    {
        const size_t buf_bytes = 8u << 20;
        uint8_t* d_buf = nullptr;
        CHECK_CUDA(cudaMalloc(&d_buf, buf_bytes));
        CHECK_CUDA(cudaMemset(d_buf, 7, buf_bytes));
        int launches = 0;
        for (int normal = 0; normal <= 1; ++normal) {
            for (int mis = 0; mis < 16; ++mis) {
                for (size_t bytes : {size_t{1}, size_t{15}, size_t{17}, size_t{4095},
                                     ds41::p20bd::kZ2bBulkChunkBytes + 33, (size_t{2} << 20) - 5}) {
                    ds41::p20bd::AttnWindowL2pfPlan plan{};
                    plan.ptr0 = d_buf + 64 + mis;
                    plan.bytes0 = bytes;
                    plan.woa_is_z2b = true;
                    plan.ptr1 = d_buf + (3u << 20) + 16 - mis;
                    plan.bytes1 = bytes / 3 + 1;
                    plan.wob_is_z2b = true;
                    ds41::p20bd::cuda::launch_attn_window_l2pf(plan, 1 + (mis % 3), 0u, s_main, true, normal != 0);
                    ++launches;
                }
            }
        }
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaStreamSynchronize(s_main));
        {
            cudaGraph_t g{};
            cudaGraphExec_t ge{};
            CHECK_CUDA(cudaStreamBeginCapture(s_main, cudaStreamCaptureModeThreadLocal));
            for (int normal = 0; normal <= 1; ++normal) {
                ds41::p20bd::AttnWindowL2pfPlan plan{};
                plan.ptr0 = d_buf + 5;
                plan.bytes0 = (size_t{2} << 20) + 3;
                plan.woa_is_z2b = true;
                ds41::p20bd::cuda::launch_attn_window_l2pf(plan, 1, 0u, s_main, true, normal != 0);
            }
            CHECK_CUDA(cudaStreamEndCapture(s_main, &g));
            CHECK_CUDA(cudaGraphInstantiate(&ge, g, 0));
            for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaGraphLaunch(ge, s_main));
            CHECK_CUDA(cudaStreamSynchronize(s_main));
            CHECK_CUDA(cudaGraphExecDestroy(ge));
            CHECK_CUDA(cudaGraphDestroy(g));
        }
        std::printf("PASS bulk prefetch (evict_last + evict_normal): %d eager launches over base %% 16 = 0..15 and "
                    "sizes %% 16 != 0, plus a captured graph x5, no CUDA error\n", launches);
        const size_t warm_bytes = size_t{8} << 20;  // 2 MiB reads are partly latency-bound on GB10
        float t_ms[3] = {0.f, 0.f, 0.f};  // cold, bulk evict_last, bulk evict_normal
        for (int mode = 0; mode < 3; ++mode) {
            std::vector<float> v;
            for (int rep = 0; rep < 9; ++rep) {
                flush_l2(big16, big / 16, d_sink, s_main);
                if (mode) {
                    ds41::p20bd::AttnWindowL2pfPlan plan{};
                    plan.ptr0 = d_buf;
                    plan.bytes0 = warm_bytes;
                    plan.woa_is_z2b = true;
                    ds41::p20bd::cuda::launch_attn_window_l2pf(plan, 1, 0u, s_main, true, mode == 2);
                }
                spin_ns<<<1, 1, 0, s_main>>>(60000ull);  // 60 us for the hints to land
                CHECK_CUDA(cudaEventRecord(e0, s_main));
                stream_read<<<192, 256, 0, s_main>>>(reinterpret_cast<const uint4*>(d_buf), warm_bytes / 16, d_sink);
                CHECK_CUDA(cudaEventRecord(e1, s_main));
                CHECK_CUDA(cudaStreamSynchronize(s_main));
                float ms = 0.f;
                CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
                v.push_back(ms);
            }
            std::sort(v.begin(), v.end());
            t_ms[mode] = v[v.size() / 2];
        }
        std::printf("bulk 8 MiB read after prefetch: cold %.2f us, evict_last %.2f us, evict_normal %.2f us\n",
                    t_ms[0] * 1000.f, t_ms[1] * 1000.f, t_ms[2] * 1000.f);
        assert(t_ms[2] < 0.9f * t_ms[0] && t_ms[1] < 0.9f * t_ms[0]);  // both hints actually warm L2
        std::puts("PASS bulk prefetch warms L2 with both hints");
        CHECK_CUDA(cudaFree(d_buf));
    }
    CHECK_CUDA(cudaGetLastError());
    std::puts("PASS DS41_L2PF_WINDOWS GPU checks");
    return 0;
}
