// tests/test_mhc_side_stream_gpu.cu - DS41_MHC_SIDE_STREAM single-GPU check.
//
// Replays 80 synthetic decode sublayers in one CUDA graph. Each sublayer is
//   GEMV-like DRAM work (4 kernels) -> ring signal -> [mHC] -> ring wait (T_ar)
//   -> PDL-launched epilogue that reads pre/post/comb
// and uses the production BINV=1 projection kernel
// `rt_mhc_project_hilo_tc_split40_kernel<1,true,true>` with 80 distinct FP32
// hc_fn matrices (157 MB, beyond L2). pre/post/comb/scratch/counter are shared
// by all sublayers, as in the runtime, so a missing join shows up as stale data.
//
// argv: [work MB per sublayer, default 32] [latency-only gap in us, default 0]
//       ["prefill": prefill-shaped M=77/117 runs, graph and eager, instead]
// Variants:
//   serial    today: projection on the main stream inside the AR window
//   side-hi   fork at sublayer start on a greatest-priority stream, join in the window
//   side-hi+N same, graph instantiated with cudaGraphInstantiateFlagUseNodePriority
//   side-lo   fork on a least-priority stream
//   side-gap  side-hi, but forked right before the latency-only gap
//   serial-P  serial, but the AR wait is fused into the PDL epilogue, launched
//             directly after the projection (no wait kernel in between)
//   side-P    side-hi with the PDL epilogue (fused wait) launched directly
//             after the join's cudaStreamWaitEvent, as the C1 ring paths in
//             06_cluster_mesh.cuh do
//   none      no projection at all (lower bound, outputs not compared)
// Exactness: every epilogue output of every side variant must be bitwise equal
// to `serial`, and the arrive counter must be 0 after every replay.
#include "mhc_gpu_fixture.cuh"

#include <algorithm>
#include <array>
#include <cassert>
#include <string>

namespace ds41::runtime {
namespace {
#define DS41_P41A_SPLIT40_IMPL
#include "ds41_mhc_behind_ar.hpp"

constexpr int kSub = 2 * kNumLayers;         // 80 sublayers
constexpr int kWidth = 4 * kHiddenSize;      // 20480
constexpr int kWsize = kWidth * 24;          // floats per hc_fn
constexpr int kPerRow = 24;                  // 4 pre + 4 post + 16 comb
constexpr int kWorkKernels = 4;
constexpr int kRowsCap = 128;                // prefill-shaped runs use M up to 128

__global__ void work_read_kernel(const uint4* __restrict__ p, size_t n, float* __restrict__ sink) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint4 v = dev_ld_u4_pol(p + i, dev_evict_first_pol());
        acc ^= v.x + v.y + v.z + v.w;
    }
    if (acc == 0x9e3779b9u) sink[blockIdx.x] = 1.f;  // keeps the loads alive
}

__global__ void signal_kernel(unsigned long long* t0) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *t0 = t;
}

__global__ void wait_kernel(const unsigned long long* t0, unsigned long long ns) {
    const unsigned long long target = *t0 + ns;
    for (;;) {
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now >= target) break;
    }
}

// PDL secondary: nothing is read before griddepcontrol.wait.
__global__ void epilogue_kernel(const float* pre, const float* post, const float* comb, int m, float* out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int i = threadIdx.x; i < m * kPerRow; i += blockDim.x) {
        const int row = i / kPerRow, j = i % kPerRow;
        out[i] = j < 4 ? pre[row * 4 + j] : (j < 8 ? post[row * 4 + j - 4] : comb[row * 16 + j - 8]);
    }
}

// PDL secondary with the AR wait fused in (as the production C1 epilogues):
// griddepcontrol.wait, then the ring wait (here: until t0 + ns), then reads.
__global__ void epilogue_wait_kernel(const unsigned long long* t0, unsigned long long ns, const float* pre,
                                     const float* post, const float* comb, int m, float* out) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    if (threadIdx.x == 0) {
        const unsigned long long target = *t0 + ns;
        for (;;) {
            unsigned long long now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now >= target) break;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < m * kPerRow; i += blockDim.x) {
        const int row = i / kPerRow, j = i % kPerRow;
        out[i] = j < 4 ? pre[row * 4 + j] : (j < 8 ? post[row * 4 + j - 4] : comb[row * 16 + j - 8]);
    }
}

void launch_epilogue_wait_pdl(cudaStream_t s, const unsigned long long* t0, unsigned long long ns, const float* pre,
                              const float* post, const float* comb, int m, float* out) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1);
    cfg.blockDim = dim3(256);
    cfg.stream = s;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    CHECK_CUDA(cudaLaunchKernelEx(&cfg, epilogue_wait_kernel, t0, ns, pre, post, comb, m, out));
}

void launch_epilogue_pdl(cudaStream_t s, const float* pre, const float* post, const float* comb, int m, float* out) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(1);
    cfg.blockDim = dim3(256);
    cfg.stream = s;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    CHECK_CUDA(cudaLaunchKernelEx(&cfg, epilogue_kernel, pre, post, comb, m, out));
}

template <class T> struct Buf {
    T* p = nullptr;
    explicit Buf(size_t n) { CHECK_CUDA(cudaMalloc(&p, n * sizeof(T))); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

enum class Variant { Serial, SideHi, SideHiNodePrio, SideLo, SideAtGap, SerialPdl, SidePdl, None };
const char* name(Variant v) {
    switch (v) {
        case Variant::Serial: return "serial   ";
        case Variant::SideHi: return "side-hi  ";
        case Variant::SideHiNodePrio: return "side-hi+N";
        case Variant::SideLo: return "side-lo  ";
        case Variant::SideAtGap: return "side-gap ";
        case Variant::SerialPdl: return "serial-P ";
        case Variant::SidePdl: return "side-P   ";
        case Variant::None: return "none     ";
    }
    return "?";
}

struct Ctx {
    cudaStream_t main{}, side_hi{}, side_lo{};
    cudaEvent_t ev_fork{}, ev_join{};
    Buf<__nv_bfloat16> input{kRowsCap * static_cast<size_t>(kWidth)};
    Buf<float> bank{static_cast<size_t>(kSub) * kWsize};
    Buf<float> scale{3}, bias{24}, rsqrt{kRowsCap};
    Buf<float> split{static_cast<size_t>(mhc_behind_ar::kMhcSplitScratchElems)};
    Buf<float> pre{kRowsCap * 4}, post{kRowsCap * 4}, comb{kRowsCap * 16};
    Buf<uint32_t> counter{32};
    Buf<unsigned long long> t0{1};
    Buf<float> sink{4096};
    Buf<float> out{static_cast<size_t>(kSub) * kRowsCap * kPerRow};
    size_t work_u4 = 0;  // uint4 per work kernel
    Buf<uint4> work;
    explicit Ctx(size_t work_bytes_total) : work{work_bytes_total / sizeof(uint4)} {}
};

// Latency-only stretch on the main stream (no DRAM traffic): stands in for the
// q all-gather wait, norms and attention core between the dense GEMVs.
__global__ void gap_kernel(unsigned long long ns) {
    unsigned long long t0, now;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
    } while (now < t0 + ns);
}

void build(Ctx& c, Variant v, int m, unsigned long long t_ar_ns, size_t work_pool_u4, cudaGraphExec_t* exec,
           unsigned long long gap_ns, bool capture = true) {
    cudaStream_t side = v == Variant::SideLo ? c.side_lo : c.side_hi;
    const bool forked = v == Variant::SideHi || v == Variant::SideHiNodePrio || v == Variant::SideLo ||
                        v == Variant::SideAtGap || v == Variant::SidePdl;
    const bool fused_wait = v == Variant::SerialPdl || v == Variant::SidePdl;  // PDL right after the join
    const bool fork_late = v == Variant::SideAtGap;  // fork right before the latency-only gap
    cudaGraph_t g{};
    if (capture) CHECK_CUDA(cudaStreamBeginCapture(c.main, cudaStreamCaptureModeThreadLocal));
    size_t woff = 0;
    for (int l = 0; l < kSub; ++l) {
        auto proj = [&](cudaStream_t s) {  // same kernel choice as launch_mhc_proj_smallm_split (BINV=1)
            const float* wl = c.bank.p + static_cast<size_t>(l) * kWsize;
            if (m <= 8) {
                rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128, 0, s>>>(
                    c.input.p, wl, c.split.p, m, kHiddenSize, c.counter.p, c.rsqrt.p, c.scale.p, pack::DTYPE_F32,
                    c.bias.p, pack::DTYPE_F32, c.pre.p, c.post.p, c.comb.p);
            } else if (m <= 96) {
                rt_mhc_project_hilo_tc_split40_kernel<6, true><<<dim3(3, 1, 40), 192, 0, s>>>(
                    c.input.p, wl, c.split.p, m, kHiddenSize, c.counter.p, c.rsqrt.p, c.scale.p, pack::DTYPE_F32,
                    c.bias.p, pack::DTYPE_F32, c.pre.p, c.post.p, c.comb.p);
            } else {
                rt_mhc_project_hilo_tc_split40_kernel<8, true><<<dim3(3, 1, 40), 256, 0, s>>>(
                    c.input.p, wl, c.split.p, m, kHiddenSize, c.counter.p, c.rsqrt.p, c.scale.p, pack::DTYPE_F32,
                    c.bias.p, pack::DTYPE_F32, c.pre.p, c.post.p, c.comb.p);
            }
        };
        auto fork = [&]() {
            CHECK_CUDA(cudaEventRecord(c.ev_fork, c.main));
            CHECK_CUDA(cudaStreamWaitEvent(side, c.ev_fork, 0));
            proj(side);
            CHECK_CUDA(cudaEventRecord(c.ev_join, side));
        };
        if (forked && !fork_late) fork();  // arm: inputs are final at sublayer entry
        for (int k = 0; k < kWorkKernels; ++k) {
            if (k == 1 && fork_late) fork();
            if (k == 1 && gap_ns > 0) gap_kernel<<<1, 32, 0, c.main>>>(gap_ns);
            work_read_kernel<<<4 * 48, 256, 0, c.main>>>(c.work.p + woff, c.work_u4, c.sink.p);
            woff += c.work_u4;
            if (woff + c.work_u4 > work_pool_u4) woff = 0;
        }
        signal_kernel<<<1, 1, 0, c.main>>>(c.t0.p);
        if (v == Variant::Serial || v == Variant::SerialPdl) proj(c.main);
        if (forked) CHECK_CUDA(cudaStreamWaitEvent(c.main, c.ev_join, 0));  // AR-window callback
        float* out_l = c.out.p + static_cast<size_t>(l) * kRowsCap * kPerRow;
        if (fused_wait) {
            launch_epilogue_wait_pdl(c.main, c.t0.p, t_ar_ns, c.pre.p, c.post.p, c.comb.p, m, out_l);
        } else {
            wait_kernel<<<1, 32, 0, c.main>>>(c.t0.p, t_ar_ns);
            launch_epilogue_pdl(c.main, c.pre.p, c.post.p, c.comb.p, m, out_l);
        }
    }
    CHECK_CUDA(cudaGetLastError());
    if (!capture) return;
    CHECK_CUDA(cudaStreamEndCapture(c.main, &g));
    const unsigned long long flags = v == Variant::SideHiNodePrio ? cudaGraphInstantiateFlagUseNodePriority : 0ull;
    CHECK_CUDA(cudaGraphInstantiate(exec, g, flags));
    CHECK_CUDA(cudaGraphDestroy(g));
}

float replay(Ctx& c, cudaGraphExec_t exec, int reps, std::vector<float>* out_host, int m) {
    cudaEvent_t b{}, e{};
    CHECK_CUDA(cudaEventCreate(&b));
    CHECK_CUDA(cudaEventCreate(&e));
    CHECK_CUDA(cudaGraphLaunch(exec, c.main));
    CHECK_CUDA(cudaStreamSynchronize(c.main));
    std::vector<float> t(static_cast<size_t>(reps));
    for (auto& ms : t) {
        CHECK_CUDA(cudaEventRecord(b, c.main));
        CHECK_CUDA(cudaGraphLaunch(exec, c.main));
        CHECK_CUDA(cudaEventRecord(e, c.main));
        CHECK_CUDA(cudaEventSynchronize(e));
        CHECK_CUDA(cudaEventElapsedTime(&ms, b, e));
        uint32_t cnt = 1;
        CHECK_CUDA(cudaMemcpy(&cnt, c.counter.p, sizeof(cnt), cudaMemcpyDeviceToHost));
        if (cnt != 0) {
            std::fprintf(stderr, "FAIL arrive counter %u != 0\n", cnt);
            std::exit(1);
        }
    }
    if (out_host) {
        out_host->resize(static_cast<size_t>(kSub) * kRowsCap * kPerRow);
        CHECK_CUDA(cudaMemcpy(out_host->data(), c.out.p, out_host->size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int l = 0; l < kSub; ++l)  // rows >= m are never written; zero them for the compare
            std::fill(out_host->begin() + (static_cast<size_t>(l) * kRowsCap + m) * kPerRow,
                      out_host->begin() + static_cast<size_t>(l + 1) * kRowsCap * kPerRow, 0.f);
    }
    CHECK_CUDA(cudaEventDestroy(b));
    CHECK_CUDA(cudaEventDestroy(e));
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

}  // namespace
}  // namespace ds41::runtime

int main(int argc, char** argv) {
    using namespace ds41::runtime;
    // Per sublayer GEMV-like bytes (default 32 MB ~ attention sublayer at M<=2).
    const size_t work_mb = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 32;
    // Latency-only gap after the first GEMV, in us (default 0).
    const unsigned long long gap_us = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 0ull;
    const size_t pool_bytes = 384ull << 20;
    Ctx c(pool_bytes);
    c.work_u4 = (work_mb << 20) / kWorkKernels / sizeof(uint4);
    const size_t pool_u4 = pool_bytes / sizeof(uint4);
    int least = 0, greatest = 0;
    CHECK_CUDA(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CHECK_CUDA(cudaStreamCreateWithFlags(&c.main, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithPriority(&c.side_hi, cudaStreamNonBlocking, greatest));
    CHECK_CUDA(cudaStreamCreateWithPriority(&c.side_lo, cudaStreamNonBlocking, least));
    CHECK_CUDA(cudaEventCreateWithFlags(&c.ev_fork, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&c.ev_join, cudaEventDisableTiming));

    std::mt19937 rng(1217);
    std::vector<__nv_bfloat16> x(kRowsCap * static_cast<size_t>(kWidth));
    for (auto& v : x) v = __float2bfloat16((int(rng() % 8192) - 4096) / 4096.f);
    CHECK_CUDA(cudaMemcpy(c.input.p, x.data(), x.size() * sizeof(x[0]), cudaMemcpyHostToDevice));
    std::vector<float> w(kWsize);
    for (int l = 0; l < kSub; ++l) {
        for (auto& v : w) v = (int(rng() % 65536) - 32768) / 777777.f;
        CHECK_CUDA(cudaMemcpy(c.bank.p + static_cast<size_t>(l) * kWsize, w.data(), w.size() * sizeof(float),
                              cudaMemcpyHostToDevice));
    }
    float scales[] = {.015f, .02f, .01f}, biases[24], inv[kRowsCap];
    for (int j = 0; j < 24; ++j) biases[j] = .01f * (j - 12);
    for (int mm = 0; mm < kRowsCap; ++mm) inv[mm] = .6f + .003f * mm;
    CHECK_CUDA(cudaMemcpy(c.scale.p, scales, sizeof(scales), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(c.bias.p, biases, sizeof(biases), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(c.rsqrt.p, inv, sizeof(inv), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(c.counter.p, 0, 32 * sizeof(uint32_t)));
    CHECK_CUDA(cudaMemset(c.work.p, 0x3c, pool_bytes));

    // Prefill-shaped mode (short prompts, M 77/117, as in the TP4 TTFT runs):
    // graph vs eager, serial vs side stream. argv[3] = "prefill".
    if (argc > 3 && std::strcmp(argv[3], "prefill") == 0) {
        int fails = 0;
        for (unsigned long long t_ar_us : {20ull, 60ull}) {
            for (int m : {77, 117}) {
                for (bool capture : {true, false}) {
                    std::vector<float> ref, got;
                    std::string line;
                    for (Variant v : {Variant::Serial, Variant::SideHi, Variant::SideAtGap, Variant::None}) {
                        float ms = 0.f;
                        CHECK_CUDA(cudaMemset(c.out.p, 0xa5, static_cast<size_t>(kSub) * kRowsCap * kPerRow * 4));
                        if (capture) {
                            cudaGraphExec_t exec{};
                            build(c, v, m, t_ar_us * 1000ull, pool_u4, &exec, gap_us * 1000ull);
                            ms = replay(c, exec, 7, v == Variant::None ? nullptr : (v == Variant::Serial ? &ref : &got), m);
                            CHECK_CUDA(cudaGraphExecDestroy(exec));
                        } else {
                            cudaEvent_t b, e;
                            CHECK_CUDA(cudaEventCreate(&b));
                            CHECK_CUDA(cudaEventCreate(&e));
                            std::vector<float> t(7);
                            build(c, v, m, t_ar_us * 1000ull, pool_u4, nullptr, gap_us * 1000ull, false);
                            CHECK_CUDA(cudaStreamSynchronize(c.main));
                            for (auto& x : t) {
                                CHECK_CUDA(cudaEventRecord(b, c.main));
                                build(c, v, m, t_ar_us * 1000ull, pool_u4, nullptr, gap_us * 1000ull, false);
                                CHECK_CUDA(cudaEventRecord(e, c.main));
                                CHECK_CUDA(cudaEventSynchronize(e));
                                CHECK_CUDA(cudaEventElapsedTime(&x, b, e));
                            }
                            std::sort(t.begin(), t.end());
                            ms = t[t.size() / 2];
                            if (v != Variant::None) {
                                auto& dst = v == Variant::Serial ? ref : got;
                                dst.resize(static_cast<size_t>(kSub) * kRowsCap * kPerRow);
                                CHECK_CUDA(cudaMemcpy(dst.data(), c.out.p, dst.size() * 4, cudaMemcpyDeviceToHost));
                            }
                            CHECK_CUDA(cudaEventDestroy(b));
                            CHECK_CUDA(cudaEventDestroy(e));
                        }
                        if (v != Variant::Serial && v != Variant::None &&
                            std::memcmp(ref.data(), got.data(), ref.size() * 4) != 0) {
                            ++fails;
                            std::printf("FAIL prefill %s M=%d\n", name(v), m);
                        }
                        char buf[64];
                        std::snprintf(buf, sizeof(buf), " %s %.3f", name(v), ms);
                        line += buf;
                    }
                    std::printf("prefill-shaped %s T_ar=%2llu us M=%3d ms/80:%s\n", capture ? "graph" : "eager",
                                t_ar_us, m, line.c_str());
                }
            }
        }
        std::puts(fails ? "FAILED prefill-shaped" : "PASS prefill-shaped: 0 bit diffs vs serial (graph and eager)");
        return fails ? 1 : 0;
    }
    std::printf("80 sublayers/graph, work %zu MB/sublayer in %d kernels, gap %llu us, priorities least=%d greatest=%d\n",
                work_mb, kWorkKernels, gap_us, least, greatest);
    const Variant variants[] = {Variant::Serial, Variant::SideHi, Variant::SideHiNodePrio, Variant::SideLo,
                                Variant::SideAtGap, Variant::SerialPdl, Variant::SidePdl, Variant::None};
    int failures = 0;
    for (unsigned long long t_ar_us : {2ull, 6ull, 10ull, 14ull, 20ull}) {
        for (int m : {1, 2, 8}) {
            std::vector<float> ref, got;
            float t_serial = 0.f, t_none = 0.f;
            std::string line;
            for (Variant v : variants) {
                cudaGraphExec_t exec{};
                build(c, v, m, t_ar_us * 1000ull, pool_u4, &exec, gap_us * 1000ull);
                CHECK_CUDA(cudaMemset(c.out.p, 0xa5, static_cast<size_t>(kSub) * kRowsCap * kPerRow * sizeof(float)));
                const float ms = replay(c, exec, 9, v == Variant::None ? nullptr : (v == Variant::Serial ? &ref : &got), m);
                CHECK_CUDA(cudaGraphExecDestroy(exec));
                if (v == Variant::Serial) t_serial = ms;
                if (v == Variant::None) t_none = ms;
                if (v != Variant::Serial && v != Variant::None) {
                    const bool same = std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
                    if (!same) {
                        ++failures;
                        std::printf("FAIL %s M=%d T_ar=%llu us: epilogue outputs differ from serial\n", name(v), m, t_ar_us);
                    }
                }
                char buf[96];
                std::snprintf(buf, sizeof(buf), " %s %.3f", name(v), ms);
                line += buf;
            }
            std::printf("T_ar=%2llu us M=%d ms/80:%s | serial-none %.3f\n", t_ar_us, m, line.c_str(), t_serial - t_none);
        }
    }
    // Projection alone, 80 cold matrices, main stream (reference cost).
    for (int m : {1, 2, 4, 8}) {
        cudaGraph_t g{};
        cudaGraphExec_t exec{};
        CHECK_CUDA(cudaStreamBeginCapture(c.main, cudaStreamCaptureModeThreadLocal));
        for (int l = 0; l < kSub; ++l)
            rt_mhc_project_hilo_tc_split40_kernel<1, true, true><<<dim3(3, 1, 40), 128, 0, c.main>>>(
                c.input.p, c.bank.p + static_cast<size_t>(l) * kWsize, c.split.p, m, ds41::kHiddenSize, c.counter.p,
                c.rsqrt.p, c.scale.p, ds41::pack::DTYPE_F32, c.bias.p, ds41::pack::DTYPE_F32, c.pre.p, c.post.p,
                c.comb.p);
        CHECK_CUDA(cudaStreamEndCapture(c.main, &g));
        CHECK_CUDA(cudaGraphInstantiate(&exec, g, 0));
        const float ms = replay(c, exec, 9, nullptr, m);
        std::printf("projection only M=%d: %.3f ms / 80 (%.1f us each)\n", m, ms, 1000.f * ms / kSub);
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(g));
    }
    if (failures) {
        std::printf("FAILED (%d variant/shape mismatches)\n", failures);
        return 1;
    }
    std::puts("PASS DS41_MHC_SIDE_STREAM: side-stream fork/join in graph capture, PDL epilogue after join "
              "(also launched directly after the join with the wait fused), 0 bit diffs vs serial, counter reset");
    return 0;
}
